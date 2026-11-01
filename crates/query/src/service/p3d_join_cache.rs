//! Persistent Self-Validating `.p3djoin` Sidecar Cache (`pvault_query::service::p3d_join_cache`).
//!
//! Architecture & Invariants:
//! - Stores `P3dJoinEntry` (`12 bytes` aligned to `4 bytes`) records sorted by `(pvault_seq_id, chain_id)`
//!   with deduplicated `(pvault_seq_id, chain_id)` pairs to preserve multi-chain runs for existential
//!   3D predicate evaluation (`INV-P1-ORDER`).
//! - Decouples 3D join admission (`slice_len == 0` for unanchored subfragments) from 1D fast-path
//!   eligibility (`slice_len > 0` for full-length and Pfam `ACC/start-end` domain matches, `INV-P1-EQUIV`).
//! - Persists to `<vault>.p3djoin` via `<vault>.p3djoin.tmp.<pid>.<atomic_nonce>` + atomic `rename`,
//!   validating parent `.pvault` and `.p3d` header/metadata CRC32C checksums (`INV-P1-SIDECAR-BIND`).

use crate::backend::VaultStorage;
use crate::p3d::{LocalP3dMmapStorage, StructureVaultReader};
use crate::reader::VaultReader;
use memmap2::Mmap;
use pvault_core::types::{P3dChainId, P3dSectionKind, SectionKind};
use roaring::RoaringBitmap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

/// Magic bytes for the persistent `.p3djoin` sidecar header (`"P3DJOIN1"`).
pub const P3D_JOIN_MAGIC: [u8; 8] = *b"P3DJOIN1";

/// Format version for `.p3djoin` sidecars (`1`).
pub const P3D_JOIN_VERSION: u32 = 1;

static TEMP_FILE_NONCE: AtomicU64 = AtomicU64::new(1);

/// 12-byte span-aware cross-vault join entry mapping a `.pvault` sequence (`pvault_seq_id`)
/// to a `.p3d` chain (`chain_id`) and its optional anchored 1D coordinate window
/// (`[chain_start_0based .. chain_start_0based + slice_len)`).
///
/// When `slice_len == 0`, the join is an `UnanchoredSubfragment` (eligible for `has_3d` / `plddt`
/// metadata predicates, while 1D motif evaluation falls back to `.pvpack` delta decoding).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct P3dJoinEntry {
    pub pvault_seq_id: u32,
    pub chain_id: P3dChainId,
    pub chain_start_0based: u16,
    pub slice_len: u16,
}

const _: () = assert!(core::mem::size_of::<P3dJoinEntry>() == 12);
const _: () = assert!(core::mem::align_of::<P3dJoinEntry>() == 4);

impl P3dJoinEntry {
    /// Creates an anchored `P3dJoinEntry` with validated 0-based start offset and non-zero slice length.
    #[inline]
    #[must_use]
    pub const fn anchored(
        pvault_seq_id: u32,
        chain_id: P3dChainId,
        chain_start_0based: u16,
        slice_len: u16,
    ) -> Self {
        Self {
            pvault_seq_id,
            chain_id,
            chain_start_0based,
            slice_len,
        }
    }

    /// Creates an unanchored `P3dJoinEntry` (`slice_len = 0`) for a subfragment without explicit domain coordinates.
    #[inline]
    #[must_use]
    pub const fn unanchored(pvault_seq_id: u32, chain_id: P3dChainId) -> Self {
        Self {
            pvault_seq_id,
            chain_id,
            chain_start_0based: 0,
            slice_len: 0,
        }
    }

    /// Returns `true` if this entry carries an anchored 1D coordinate window (`slice_len > 0`).
    #[inline]
    #[must_use]
    pub const fn is_anchored(&self) -> bool {
        self.slice_len > 0
    }

    #[inline]
    #[must_use]
    pub const fn to_le_bytes(self) -> [u8; 12] {
        let s = self.pvault_seq_id.to_le_bytes();
        let c = self.chain_id.get().to_le_bytes();
        let st = self.chain_start_0based.to_le_bytes();
        let ln = self.slice_len.to_le_bytes();
        [
            s[0], s[1], s[2], s[3], c[0], c[1], c[2], c[3], st[0], st[1], ln[0], ln[1],
        ]
    }

    #[inline]
    #[must_use]
    pub const fn seq_id_from_le_chunk(b: [u8; 12]) -> u32 {
        u32::from_le_bytes([b[0], b[1], b[2], b[3]])
    }

    #[inline]
    #[must_use]
    pub const fn from_le_bytes(b: [u8; 12]) -> Option<Self> {
        let pvault_seq_id = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        let raw_cid = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
        let Some(chain_id) = P3dChainId::new(raw_cid) else {
            return None;
        };
        let chain_start_0based = u16::from_le_bytes([b[8], b[9]]);
        let slice_len = u16::from_le_bytes([b[10], b[11]]);
        Some(Self {
            pvault_seq_id,
            chain_id,
            chain_start_0based,
            slice_len,
        })
    }
}

/// Borrowed view over a [`P3dJoinEntries`] table (`INV-P3DJOIN-MMAP-ZEROCOPY-ENTRIES`).
#[derive(Copy, Clone, Debug)]
pub enum P3dJoinEntriesView<'a> {
    /// Eagerly decoded `P3dJoinEntry` slice (in-memory build or small sidecar).
    Decoded(&'a [P3dJoinEntry]),
    /// Zero-copy 12-byte little-endian records directly inside the `.p3djoin` `Mmap`.
    RawChunks(&'a [[u8; 12]]),
}

/// Zero-copy / lazily-materialized sorted `P3dJoinEntry` table (`INV-P3DJOIN-MMAP-ZEROCOPY-ENTRIES`).
pub struct P3dJoinEntries {
    inner: P3dJoinEntriesRepr,
}

enum P3dJoinEntriesRepr {
    Owned(Box<[P3dJoinEntry]>),
    Mmap {
        mmap: Arc<Mmap>,
        entries_count: usize,
        decoded: OnceLock<Box<[P3dJoinEntry]>>,
    },
}

impl P3dJoinEntries {
    /// Wraps an owned `Box<[P3dJoinEntry]>` slice.
    #[inline]
    #[must_use]
    pub const fn from_boxed(entries: Box<[P3dJoinEntry]>) -> Self {
        Self {
            inner: P3dJoinEntriesRepr::Owned(entries),
        }
    }

    /// Wraps a validated `.p3djoin` `Arc<Mmap>` containing `entries_count` 12-byte entries at offset `64`
    /// without allocating or decoding the entry array on open (`INV-P3DJOIN-MMAP-ZEROCOPY-ENTRIES`).
    #[inline]
    #[must_use]
    pub const fn from_mmap(mmap: Arc<Mmap>, entries_count: usize) -> Self {
        Self {
            inner: P3dJoinEntriesRepr::Mmap {
                mmap,
                entries_count,
                decoded: OnceLock::new(),
            },
        }
    }

    /// Returns the number of entries in $O(1)$ without materializing the `Mmap` entry array.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        match &self.inner {
            P3dJoinEntriesRepr::Owned(b) => b.len(),
            P3dJoinEntriesRepr::Mmap { entries_count, .. } => *entries_count,
        }
    }

    /// Returns `true` if the entry table is empty in $O(1)$ without materializing the `Mmap` entry array.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns a zero-allocation borrowed [`P3dJoinEntriesView`] over either the decoded slice
    /// or the raw 12-byte little-endian chunks in the `.p3djoin` `Mmap`.
    #[inline]
    #[must_use]
    pub fn view(&self) -> P3dJoinEntriesView<'_> {
        match &self.inner {
            P3dJoinEntriesRepr::Owned(b) => P3dJoinEntriesView::Decoded(b),
            P3dJoinEntriesRepr::Mmap {
                mmap,
                entries_count,
                decoded,
            } => {
                if let Some(b) = decoded.get() {
                    return P3dJoinEntriesView::Decoded(b);
                }
                let end = 64 + entries_count * 12;
                let chunks = mmap[64..end].as_chunks::<12>().0;
                P3dJoinEntriesView::RawChunks(chunks)
            }
        }
    }

    /// Returns the `pvault_seq_id` at `index` in $O(1)$ without materializing the `Mmap` entry array.
    #[inline]
    #[must_use]
    pub fn seq_id_at(&self, index: usize) -> Option<u32> {
        match self.view() {
            P3dJoinEntriesView::Decoded(s) => s.get(index).map(|e| e.pvault_seq_id),
            P3dJoinEntriesView::RawChunks(c) => c
                .get(index)
                .copied()
                .map(P3dJoinEntry::seq_id_from_le_chunk),
        }
    }

    /// Decodes and returns the [`P3dJoinEntry`] at `index` in $O(1)$ without materializing the `Mmap` entry array.
    #[inline]
    #[must_use]
    pub fn entry_at(&self, index: usize) -> Option<P3dJoinEntry> {
        match self.view() {
            P3dJoinEntriesView::Decoded(s) => s.get(index).copied(),
            P3dJoinEntriesView::RawChunks(c) => {
                c.get(index).copied().and_then(P3dJoinEntry::from_le_bytes)
            }
        }
    }

    /// Advances from `start` via $O(1)$ amortized exponential gallop + binary search to the first
    /// index `>= start` whose `pvault_seq_id >= raw_id`, operating directly on the `Mmap` chunks when unmaterialized.
    #[inline]
    #[must_use]
    pub fn gallop_find_seq_id_from(&self, start: usize, raw_id: u32) -> usize {
        match self.view() {
            P3dJoinEntriesView::Decoded(s) => {
                if start >= s.len() {
                    return s.len();
                }
                start + Self::gallop_find_decoded_slice(&s[start..], raw_id)
            }
            P3dJoinEntriesView::RawChunks(c) => {
                if start >= c.len() {
                    return c.len();
                }
                start + Self::gallop_find_raw_chunks(&c[start..], raw_id)
            }
        }
    }

    /// Advances within a non-empty decoded [`P3dJoinEntry`] sub-slice via $O(1)$ amortized exponential
    /// gallop + binary search to the relative offset of the first entry with `pvault_seq_id >= raw_id`.
    #[inline]
    #[must_use]
    pub fn gallop_find_decoded_slice(rem: &[P3dJoinEntry], raw_id: u32) -> usize {
        gallop_find_slice_by(rem, raw_id, |e| e.pvault_seq_id)
    }

    /// Advances within a non-empty raw 12-byte little-endian `.p3djoin` chunk sub-slice via $O(1)$
    /// amortized exponential gallop + binary search to the relative offset of the first entry with `pvault_seq_id >= raw_id`.
    #[inline]
    #[must_use]
    pub fn gallop_find_raw_chunks(rem: &[[u8; 12]], raw_id: u32) -> usize {
        gallop_find_slice_by(rem, raw_id, |&ch| P3dJoinEntry::seq_id_from_le_chunk(ch))
    }

    #[inline]
    fn as_decoded_slice(&self) -> &[P3dJoinEntry] {
        match &self.inner {
            P3dJoinEntriesRepr::Owned(b) => b,
            P3dJoinEntriesRepr::Mmap {
                mmap,
                entries_count,
                decoded,
            } => decoded.get_or_init(|| {
                let end = 64 + entries_count * 12;
                let chunks = mmap[64..end].as_chunks::<12>().0;
                chunks
                    .iter()
                    .copied()
                    .filter_map(P3dJoinEntry::from_le_bytes)
                    .collect::<Vec<_>>()
                    .into_boxed_slice()
            }),
        }
    }
}

#[inline]
fn gallop_find_slice_by<T>(rem: &[T], raw_id: u32, key_of: impl Fn(&T) -> u32) -> usize {
    if rem.is_empty() || key_of(&rem[0]) >= raw_id {
        return 0;
    }
    let mut step = 1usize;
    let mut lo = 0usize;
    while step < rem.len() && key_of(&rem[step]) < raw_id {
        lo = step;
        step <<= 1;
    }
    let hi = step.min(rem.len());
    lo + 1 + rem[lo + 1..hi].partition_point(|item| key_of(item) < raw_id)
}

impl Deref for P3dJoinEntries {
    type Target = [P3dJoinEntry];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_decoded_slice()
    }
}

impl<'a> IntoIterator for &'a P3dJoinEntries {
    type Item = &'a P3dJoinEntry;
    type IntoIter = core::slice::Iter<'a, P3dJoinEntry>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.as_decoded_slice().iter()
    }
}

impl From<Box<[P3dJoinEntry]>> for P3dJoinEntries {
    #[inline]
    fn from(entries: Box<[P3dJoinEntry]>) -> Self {
        Self::from_boxed(entries)
    }
}

impl From<Vec<P3dJoinEntry>> for P3dJoinEntries {
    #[inline]
    fn from(entries: Vec<P3dJoinEntry>) -> Self {
        Self::from_boxed(entries.into_boxed_slice())
    }
}

/// 64-byte parent-binding envelope header for `<vault>.p3djoin` sidecars (`INV-P1-SIDECAR-BIND`).
#[repr(C, align(64))]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawP3dJoinHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub pvault_header_crc32c: u32,
    pub pvault_metadata_crc32c: u32,
    pub p3d_header_crc32c: u32,
    pub p3d_metadata_crc32c: u32,
    pub entries_crc32c: u32,
    pub pvault_num_seqs: u64,
    pub p3d_num_chains: u64,
    pub entries_count: u64,
    pub bitmap_crc32c: u32,
    pub header_crc32c: u32,
}

const _: () = assert!(core::mem::size_of::<RawP3dJoinHeader>() == 64);
const _: () = assert!(core::mem::align_of::<RawP3dJoinHeader>() == 64);

/// Cryptographic / CRC32C parent-binding stamp extracted from a `.pvault` and `.p3d` pair.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct P3dJoinParentStamp {
    pub pvault_header_crc32c: u32,
    pub pvault_metadata_crc32c: u32,
    pub p3d_header_crc32c: u32,
    pub p3d_metadata_crc32c: u32,
    pub pvault_num_seqs: u64,
    pub p3d_num_chains: u64,
}

impl P3dJoinParentStamp {
    #[must_use]
    pub fn from_readers<S: VaultStorage>(
        pvault: &VaultReader<S>,
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    ) -> Self {
        let pv_view = pvault.index_view();
        let pv_hdr = pv_view.header();
        let p3d_view = p3d.index_view();
        let p3d_hdr = p3d_view.header();
        Self {
            pvault_header_crc32c: pv_hdr.descriptor(SectionKind::Header).crc32c,
            pvault_metadata_crc32c: pv_hdr.descriptor(SectionKind::MetadataArena).crc32c,
            p3d_header_crc32c: p3d_hdr.descriptor(P3dSectionKind::Header).crc32c,
            p3d_metadata_crc32c: p3d_hdr
                .descriptor(P3dSectionKind::ChainMetadataArena)
                .crc32c,
            pvault_num_seqs: pv_hdr.num_seqs,
            p3d_num_chains: p3d_hdr.num_chains,
        }
    }
}

/// Derives the companion `<vault>.p3djoin` sidecar path for a `.pvault` file path.
#[must_use]
pub fn p3djoin_companion_path(pvault_path: &Path) -> PathBuf {
    pvault_path.with_extension("p3djoin")
}

/// Maximum `.p3djoin` sidecar file size accepted on load (`512 MiB`).
const MAX_SIDECAR_FILE_BYTES: u64 = 512 * 1024 * 1024;

/// Maximum `.p3djoin` entry count for which `try_load_p3djoin_sidecar` executes a full
/// $O(N_{\text{entries}})$ `entries_crc32c` and per-entry monotonicity pass (`INV-P3DJOIN-SIDECAR-FAST-OPEN`).
/// Sidecars above this threshold validate header CRC32C, parent stamps, `bitmap_crc32c`, `NonMaxU32`
/// `chain_id` niches, and $O(1)$ first/last boundary ordering and bounds.
pub const MAX_FULL_VALIDATE_P3DJOIN_ENTRIES: usize = 1_024;

#[inline]
fn entry_within_parent_bounds(entry: P3dJoinEntry, stamp: &P3dJoinParentStamp) -> bool {
    u64::from(entry.pvault_seq_id) < stamp.pvault_num_seqs
        && u64::from(entry.chain_id.get()) < stamp.p3d_num_chains
}

enum ValidatedP3dJoinEntries {
    SmallDecoded(Box<[P3dJoinEntry]>),
    LargeMmapBoundsVerified,
}

fn validate_p3djoin_entries(
    entries_bytes: &[u8],
    expected_entries_crc32c: u32,
    stamp: &P3dJoinParentStamp,
) -> Option<ValidatedP3dJoinEntries> {
    let (chunks, rem) = entries_bytes.as_chunks::<12>();
    if !rem.is_empty() {
        return None;
    }
    let entries_count = chunks.len();
    if entries_count <= MAX_FULL_VALIDATE_P3DJOIN_ENTRIES {
        if crc32c::crc32c(entries_bytes) != expected_entries_crc32c {
            return None;
        }
        let mut entries = Vec::with_capacity(entries_count);
        let mut prev_key: Option<(u32, u32)> = None;
        for &chunk in chunks {
            let entry = P3dJoinEntry::from_le_bytes(chunk)?;
            if !entry_within_parent_bounds(entry, stamp) {
                return None;
            }
            let key = (entry.pvault_seq_id, entry.chain_id.get());
            if let Some(prev) = prev_key
                && key <= prev
            {
                return None;
            }
            prev_key = Some(key);
            entries.push(entry);
        }
        return Some(ValidatedP3dJoinEntries::SmallDecoded(
            entries.into_boxed_slice(),
        ));
    }

    let first = P3dJoinEntry::from_le_bytes(chunks[0])?;
    let last = P3dJoinEntry::from_le_bytes(chunks[entries_count - 1])?;
    if !entry_within_parent_bounds(first, stamp) || !entry_within_parent_bounds(last, stamp) {
        return None;
    }
    if (first.pvault_seq_id, first.chain_id.get()) >= (last.pvault_seq_id, last.chain_id.get()) {
        return None;
    }
    Some(ValidatedP3dJoinEntries::LargeMmapBoundsVerified)
}

/// Attempts to load and validate a cached [`super::P3dJoinIndex`] from `<vault>.p3djoin`
/// (`INV-P3DJOIN-MMAP-AND-UNCHECKED-ROARING`, `INV-P3DJOIN-MMAP-ZEROCOPY-ENTRIES`).
/// Returns `None` if the sidecar does not exist, fails CRC32C validation, or does not match `stamp`.
#[must_use]
pub fn try_load_p3djoin_sidecar(
    sidecar_path: &Path,
    stamp: &P3dJoinParentStamp,
    chain_lengths: &RoaringBitmap,
) -> Option<super::P3dJoinIndex> {
    let file = File::open(sidecar_path).ok()?;
    let file_len = file.metadata().ok()?.len();
    if !(64..=MAX_SIDECAR_FILE_BYTES).contains(&file_len) {
        return None;
    }
    #[expect(
        unsafe_code,
        reason = "Mmap::map over immutable .p3djoin sidecar written atomically via .tmp.<pid>.<nonce> rename"
    )]
    // SAFETY: `.p3djoin` sidecars are immutable snapshots persisted atomically via `.tmp.<pid>.<nonce>`
    // + `std::fs::rename` (`try_save_p3djoin_sidecar`), never modified or truncated in-place.
    let buf = unsafe { Mmap::map(&file).ok()? };
    if buf.len() < 64 {
        return None;
    }

    let hdr: RawP3dJoinHeader = bytemuck::pod_read_unaligned(&buf[..64]);
    if hdr.magic != P3D_JOIN_MAGIC || hdr.version != P3D_JOIN_VERSION {
        return None;
    }
    let expected_hdr_crc = crc32c::crc32c(&buf[..60]);
    if hdr.header_crc32c != expected_hdr_crc {
        return None;
    }
    if hdr.pvault_header_crc32c != stamp.pvault_header_crc32c
        || hdr.pvault_metadata_crc32c != stamp.pvault_metadata_crc32c
        || hdr.p3d_header_crc32c != stamp.p3d_header_crc32c
        || hdr.p3d_metadata_crc32c != stamp.p3d_metadata_crc32c
        || hdr.pvault_num_seqs != stamp.pvault_num_seqs
        || hdr.p3d_num_chains != stamp.p3d_num_chains
    {
        return None;
    }

    let entries_count = usize::try_from(hdr.entries_count).ok()?;
    let entries_byte_len = entries_count.checked_mul(12)?;
    let entries_end = 64usize.checked_add(entries_byte_len)?;
    if buf.len() < entries_end {
        return None;
    }

    let entries_bytes = &buf[64..entries_end];
    let bitmap_bytes = &buf[entries_end..];
    if crc32c::crc32c(bitmap_bytes) != hdr.bitmap_crc32c {
        return None;
    }

    let mut acc_matches = RoaringBitmap::deserialize_unchecked_from(bitmap_bytes).ok()?;
    acc_matches.remove_run_compression();
    let seq_to_chain = match validate_p3djoin_entries(entries_bytes, hdr.entries_crc32c, stamp)? {
        ValidatedP3dJoinEntries::SmallDecoded(boxed) => P3dJoinEntries::from_boxed(boxed),
        ValidatedP3dJoinEntries::LargeMmapBoundsVerified => {
            P3dJoinEntries::from_mmap(Arc::new(buf), entries_count)
        }
    };
    let has_multi_chain_seqs = (seq_to_chain.len() as u64) > acc_matches.len();
    Some(super::P3dJoinIndex {
        acc_matches,
        chain_lengths: chain_lengths.clone(),
        seq_to_chain,
        has_multi_chain_seqs,
    })
}

/// Atomically persists a [`super::P3dJoinIndex`] to `<vault>.p3djoin` via `<vault>.p3djoin.tmp.<pid>.<nonce>`.
/// Silently ignores write errors on read-only volumes (`EROFS` / `EACCES` / `ENOSPC`).
pub fn try_save_p3djoin_sidecar(
    sidecar_path: &Path,
    stamp: &P3dJoinParentStamp,
    join_idx: &super::P3dJoinIndex,
) {
    let Some(parent_dir) = sidecar_path.parent() else {
        return;
    };
    let Some(file_name) = sidecar_path.file_name().and_then(|s| s.to_str()) else {
        return;
    };
    let pid = std::process::id();
    let nonce = TEMP_FILE_NONCE.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent_dir.join(format!(".{file_name}.tmp.{pid}.{nonce}"));

    let write_res = (|| -> std::io::Result<()> {
        let mut bitmap_bytes = Vec::with_capacity(join_idx.acc_matches.serialized_size());
        join_idx.acc_matches.serialize_into(&mut bitmap_bytes)?;
        let bitmap_crc32c = crc32c::crc32c(&bitmap_bytes);

        let mut entries_bytes = Vec::with_capacity(join_idx.seq_to_chain.len().saturating_mul(12));
        match join_idx.seq_to_chain.view() {
            P3dJoinEntriesView::Decoded(entries) => {
                for entry in entries {
                    entries_bytes.extend_from_slice(&entry.to_le_bytes());
                }
            }
            P3dJoinEntriesView::RawChunks(chunks) => {
                for chunk in chunks {
                    entries_bytes.extend_from_slice(chunk);
                }
            }
        }
        let entries_crc32c = crc32c::crc32c(&entries_bytes);

        let mut hdr = RawP3dJoinHeader {
            magic: P3D_JOIN_MAGIC,
            version: P3D_JOIN_VERSION,
            pvault_header_crc32c: stamp.pvault_header_crc32c,
            pvault_metadata_crc32c: stamp.pvault_metadata_crc32c,
            p3d_header_crc32c: stamp.p3d_header_crc32c,
            p3d_metadata_crc32c: stamp.p3d_metadata_crc32c,
            entries_crc32c,
            pvault_num_seqs: stamp.pvault_num_seqs,
            p3d_num_chains: stamp.p3d_num_chains,
            entries_count: join_idx.seq_to_chain.len() as u64,
            bitmap_crc32c,
            header_crc32c: 0,
        };
        let hdr_bytes_pre = bytemuck::bytes_of(&hdr);
        hdr.header_crc32c = crc32c::crc32c(&hdr_bytes_pre[..60]);

        let tmp_file = File::create(&tmp_path)?;
        let mut writer = BufWriter::with_capacity(256 * 1024, tmp_file);
        writer.write_all(bytemuck::bytes_of(&hdr))?;
        writer.write_all(&entries_bytes)?;
        writer.write_all(&bitmap_bytes)?;
        writer.flush()?;
        std::fs::rename(&tmp_path, sidecar_path)?;
        Ok(())
    })();

    if write_res.is_err() {
        let _ = std::fs::remove_file(&tmp_path);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_stamp(pvault_num_seqs: u64, p3d_num_chains: u64) -> P3dJoinParentStamp {
        P3dJoinParentStamp {
            pvault_header_crc32c: 0x1111_2222,
            pvault_metadata_crc32c: 0x3333_4444,
            p3d_header_crc32c: 0x5555_6666,
            p3d_metadata_crc32c: 0x7777_8888,
            pvault_num_seqs,
            p3d_num_chains,
        }
    }

    #[test]
    fn test_p3djoin_sidecar_fast_open_large_roundtrip_and_multi_chain_flag() {
        let dir = tempfile::tempdir().expect("tempdir");
        let sidecar = dir.path().join("test_large.p3djoin");
        let num_entries =
            u32::try_from(MAX_FULL_VALIDATE_P3DJOIN_ENTRIES + 16).expect("fits in u32");
        let stamp = dummy_stamp(u64::from(num_entries) + 100, u64::from(num_entries) + 100);

        let mut acc_matches = RoaringBitmap::new();
        let mut seq_to_chain = Vec::with_capacity(num_entries as usize + 1);
        for i in 0..num_entries {
            acc_matches.insert(i);
            seq_to_chain.push(P3dJoinEntry::anchored(
                i,
                P3dChainId::new(i).expect("valid non-max"),
                0,
                120,
            ));
        }

        let idx_1to1 = super::super::P3dJoinIndex {
            acc_matches: acc_matches.clone(),
            chain_lengths: RoaringBitmap::new(),
            seq_to_chain: P3dJoinEntries::from_boxed(seq_to_chain.clone().into_boxed_slice()),
            has_multi_chain_seqs: false,
        };
        try_save_p3djoin_sidecar(&sidecar, &stamp, &idx_1to1);

        let loaded_1to1 =
            try_load_p3djoin_sidecar(&sidecar, &stamp, &RoaringBitmap::new()).expect("load 1:1");
        assert!(!loaded_1to1.has_multi_chain_seqs);
        assert_eq!(loaded_1to1.seq_to_chain.len(), seq_to_chain.len());
        assert!(matches!(
            loaded_1to1.seq_to_chain.view(),
            P3dJoinEntriesView::RawChunks(_)
        ));
        assert_eq!(
            loaded_1to1.seq_to_chain.gallop_find_seq_id_from(0, 500),
            500
        );
        assert_eq!(
            loaded_1to1.seq_to_chain.entry_at(500),
            Some(seq_to_chain[500])
        );
        assert!(matches!(
            loaded_1to1.seq_to_chain.view(),
            P3dJoinEntriesView::RawChunks(_)
        ));
        assert_eq!(&loaded_1to1.seq_to_chain[..], &seq_to_chain[..]);
        assert!(matches!(
            loaded_1to1.seq_to_chain.view(),
            P3dJoinEntriesView::Decoded(_)
        ));

        // Add a second chain for the last sequence (`1:N` homodimer/multi-chain)
        seq_to_chain.push(P3dJoinEntry::anchored(
            num_entries - 1,
            P3dChainId::new(num_entries).expect("valid non-max"),
            0,
            120,
        ));
        let idx_multi = super::super::P3dJoinIndex {
            acc_matches,
            chain_lengths: RoaringBitmap::new(),
            seq_to_chain: P3dJoinEntries::from_boxed(seq_to_chain.into_boxed_slice()),
            has_multi_chain_seqs: true,
        };
        try_save_p3djoin_sidecar(&sidecar, &stamp, &idx_multi);

        let loaded_multi =
            try_load_p3djoin_sidecar(&sidecar, &stamp, &RoaringBitmap::new()).expect("load 1:N");
        assert!(loaded_multi.has_multi_chain_seqs);
    }

    #[test]
    fn test_p3djoin_sidecar_fast_open_rejects_boundary_violations() {
        let num_entries =
            u32::try_from(MAX_FULL_VALIDATE_P3DJOIN_ENTRIES + 8).expect("fits in u32");
        let stamp = dummy_stamp(u64::from(num_entries), u64::from(num_entries));

        let mut entries = Vec::with_capacity(num_entries as usize);
        for i in 0..num_entries {
            entries.push(P3dJoinEntry::anchored(
                i,
                P3dChainId::new(i).expect("valid"),
                0,
                100,
            ));
        }
        // Corrupt the last entry so first_key >= last_key
        entries[num_entries as usize - 1] =
            P3dJoinEntry::anchored(0, P3dChainId::new(0).expect("valid"), 0, 100);

        let mut raw = Vec::with_capacity(entries.len() * 12);
        for e in &entries {
            raw.extend_from_slice(&e.to_le_bytes());
        }
        let crc = crc32c::crc32c(&raw);
        assert!(validate_p3djoin_entries(&raw, crc, &stamp).is_none());
    }
}
