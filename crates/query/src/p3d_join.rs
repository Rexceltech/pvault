//! Persistent Self-Validating `.p3djoin` Sidecar Cache (`pvault_query::p3d_join`).
//!
//! Architecture & Invariants:
//! - Stores `P3dJoinEntry` (`16 bytes` aligned to `16 bytes`, `4` per `64 B` cache line) records sorted
//!   by `(pvault_seq_id, chain_id)` with deduplicated `(pvault_seq_id, chain_id)` pairs (`INV-P1-ORDER`,
//!   `INV-P3DJOIN-BIJECTIVE-WINDOW-8`).
//! - Separates certified 3D homology windows (`chain_atom_len > 0` for all entries) from strict 1D
//!   fast-path equivalence (`flags.is_exact_1d_equiv()`, `INV-P1-EQUIV`).
//! - Persists crash-safely via `<vault>.p3djoin.tmp.<pid>.<nonce>` + `BufWriter::flush()` +
//!   `File::sync_all()` + `std::fs::rename` + `sync_parent_dir` (`INV-PVAULT-DEPLOY-3`, `INV-P1-SIDECAR-BIND`).

use crate::reader::VaultReader;
use memmap2::Mmap;
use pvault_core::types::{P3dChainId, P3dSectionKind, SectionKind, SeqId};
use pvault_storage::backend::VaultStorage;
pub use pvault_storage::p3d::{CertifiedChainJoinWindow, P3dJoinFlags};
use pvault_storage::p3d::{LocalP3dMmapStorage, StructureVaultReader};
use roaring::RoaringBitmap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

/// Magic bytes for the persistent bidirectional `.p3djoin` sidecar header (`"P3DJOIN2"`, `INV-P3DJOIN-BIDIRECTIONAL`).
pub const P3D_JOIN_MAGIC: [u8; 8] = *b"P3DJOIN2";

/// Format version for bidirectional 16-byte `.p3djoin` sidecars (`8`, `INV-P3DJOIN-BIJECTIVE-WINDOW-8`).
pub const P3D_JOIN_VERSION: u32 = 8;

/// Controls how [`crate::service::VaultService`] initializes its `.p3djoin` cross-vault join index (`INV-P3DJOIN-SERVER-FAILFAST-3`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum P3dJoinLoadPolicy {
    /// Loads `<vault>.p3djoin` when valid, or builds in-memory and best-effort saves on miss/mismatch.
    #[default]
    AllowBuildAndSave = 0,
    /// Strictly loads a prebuilt `<vault>.p3djoin` sidecar; never executes `build_p3d_join_index` on runtime threads.
    PrebuiltSidecarOnly = 1,
}

const _: () = assert!(core::mem::size_of::<Option<P3dJoinLoadPolicy>>() == 1);

/// Telemetry receipt emitted when offline CLI refreshes a `<vault>.p3djoin` sidecar (`INV-P3DJOIN-SERVER-FAILFAST-3`).
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct P3dJoinSidecarRefreshStats {
    pub sidecar_path: String,
    pub pvault_num_seqs: u64,
    pub p3d_num_chains: u64,
    pub entries_count: u64,
    pub matched_seqs: u64,
    pub clusters_with_3d: u64,
    pub bytes_written: u64,
}

static TEMP_FILE_NONCE: AtomicU64 = AtomicU64::new(1);

/// 16-byte cache-line-aligned (`4` per `64 B`) certified cross-vault join entry mapping a `.pvault`
/// sequence (`pvault_seq_id`) to a `.p3d` chain (`chain_id`) and its verified homologous coordinate
/// window (`seq_start_0based`, `[chain_start_0based .. chain_start_0based + chain_atom_len)`, `flags`,
/// `INV-P3DJOIN-BIJECTIVE-WINDOW-8`).
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct P3dJoinEntry {
    pub pvault_seq_id: u32,
    pub chain_id: P3dChainId,
    pub seq_start_0based: u16,
    pub chain_start_0based: u16,
    pub chain_atom_len: u16,
    pub flags: P3dJoinFlags,
}

const _: () = assert!(core::mem::size_of::<P3dJoinEntry>() == 16);
const _: () = assert!(core::mem::align_of::<P3dJoinEntry>() == 16);

impl P3dJoinEntry {
    /// Creates an exact 1D-equivalent `P3dJoinEntry` (`seq_start_0based = 0`, `EXACT_1D_EQUIV`, `INV-P1-EQUIV`).
    #[inline]
    #[must_use]
    pub const fn exact_1d_equiv(
        pvault_seq_id: u32,
        chain_id: P3dChainId,
        chain_start_0based: u16,
        chain_atom_len: u16,
    ) -> Self {
        Self {
            pvault_seq_id,
            chain_id,
            seq_start_0based: 0,
            chain_start_0based,
            chain_atom_len,
            flags: P3dJoinFlags::EXACT_1D_EQUIV,
        }
    }

    /// Constructs a `P3dJoinEntry` from a [`CertifiedChainJoinWindow`].
    #[inline]
    #[must_use]
    pub const fn from_certified(
        pvault_seq_id: u32,
        chain_id: P3dChainId,
        win: CertifiedChainJoinWindow,
    ) -> Self {
        Self {
            pvault_seq_id,
            chain_id,
            seq_start_0based: win.seq_start_0based,
            chain_start_0based: win.chain_start_0based,
            chain_atom_len: win.chain_atom_len,
            flags: win.flags,
        }
    }

    /// Alias for [`Self::exact_1d_equiv`] used by exact full/domain constructors.
    #[inline]
    #[must_use]
    pub const fn anchored(
        pvault_seq_id: u32,
        chain_id: P3dChainId,
        chain_start_0based: u16,
        chain_atom_len: u16,
    ) -> Self {
        Self::exact_1d_equiv(pvault_seq_id, chain_id, chain_start_0based, chain_atom_len)
    }

    /// Returns `true` iff this entry is certified `100%` 1D-equivalent (`EXACT_1D_EQUIV`, `seq_start_0based == 0`,
    /// zero gaps, zero point mutations, `chain_atom_len == seq_len`, `INV-P1-EQUIV`).
    #[inline]
    #[must_use]
    pub const fn is_exact_1d_equiv(&self) -> bool {
        self.flags.is_exact_1d_equiv()
    }

    /// Computes the tag-free canonical `0-based` origin on the parent protein (`explicit_domain_start_0based + seq_start_0based`).
    #[inline]
    #[must_use]
    pub const fn canonical_origin_0based(&self, explicit_domain_start_0based: u16) -> u16 {
        explicit_domain_start_0based.saturating_add(self.seq_start_0based)
    }

    #[inline]
    #[must_use]
    pub const fn to_le_bytes(self) -> [u8; 16] {
        let s = self.pvault_seq_id.to_le_bytes();
        let c = self.chain_id.get().to_le_bytes();
        let sq = self.seq_start_0based.to_le_bytes();
        let cs = self.chain_start_0based.to_le_bytes();
        let ln = self.chain_atom_len.to_le_bytes();
        let fl = self.flags.raw().to_le_bytes();
        [
            s[0], s[1], s[2], s[3], c[0], c[1], c[2], c[3], sq[0], sq[1], cs[0], cs[1], ln[0],
            ln[1], fl[0], fl[1],
        ]
    }

    #[inline]
    #[must_use]
    pub const fn seq_id_from_le_chunk(b: [u8; 16]) -> u32 {
        u32::from_le_bytes([b[0], b[1], b[2], b[3]])
    }

    #[inline]
    #[must_use]
    pub const fn from_le_bytes(b: [u8; 16]) -> Option<Self> {
        let pvault_seq_id = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        let raw_cid = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
        let Some(chain_id) = P3dChainId::new(raw_cid) else {
            return None;
        };
        let seq_start_0based = u16::from_le_bytes([b[8], b[9]]);
        let chain_start_0based = u16::from_le_bytes([b[10], b[11]]);
        let chain_atom_len = u16::from_le_bytes([b[12], b[13]]);
        if chain_atom_len == 0
            || (chain_start_0based as u32) + (chain_atom_len as u32) > (u16::MAX as u32) + 1
            || (seq_start_0based as u32) + (chain_atom_len as u32) > (u16::MAX as u32) + 1
        {
            return None;
        }
        let raw_flags = u16::from_le_bytes([b[14], b[15]]);
        let Some(flags) = P3dJoinFlags::from_raw_checked(raw_flags, seq_start_0based) else {
            return None;
        };
        Some(Self {
            pvault_seq_id,
            chain_id,
            seq_start_0based,
            chain_start_0based,
            chain_atom_len,
            flags,
        })
    }
}

/// Borrowed view over a [`P3dJoinEntries`] table (`INV-P3DJOIN-MMAP-ZEROCOPY-ENTRIES`).
#[derive(Copy, Clone, Debug)]
pub enum P3dJoinEntriesView<'a> {
    /// Eagerly decoded `P3dJoinEntry` slice (in-memory build or small sidecar).
    Decoded(&'a [P3dJoinEntry]),
    /// Zero-copy 16-byte little-endian records directly inside the `.p3djoin` `Mmap` at offset `64`.
    RawChunks(&'a [[u8; 16]]),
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
                let end = 64 + entries_count * 16;
                let chunks = mmap[64..end].as_chunks::<16>().0;
                P3dJoinEntriesView::RawChunks(chunks)
            }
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

    /// Locates the first index whose `pvault_seq_id >= raw_id` via $O(\log K)$ binary search (`~20 ns`),
    /// operating directly on the `Mmap` chunks when unmaterialized (`INV-P3DJOIN-POINT-RESOLVE`).
    #[inline]
    #[must_use]
    pub fn partition_point_seq_id(&self, raw_id: u32) -> usize {
        match self.view() {
            P3dJoinEntriesView::Decoded(s) => s.partition_point(|e| e.pvault_seq_id < raw_id),
            P3dJoinEntriesView::RawChunks(c) => {
                c.partition_point(|&ch| P3dJoinEntry::seq_id_from_le_chunk(ch) < raw_id)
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

    /// Advances within a non-empty raw 16-byte little-endian `.p3djoin` chunk sub-slice via $O(1)$
    /// amortized exponential gallop + binary search to the relative offset of the first entry with `pvault_seq_id >= raw_id`.
    #[inline]
    #[must_use]
    pub fn gallop_find_raw_chunks(rem: &[[u8; 16]], raw_id: u32) -> usize {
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
                let end = 64 + entries_count * 16;
                let chunks = mmap[64..end].as_chunks::<16>().0;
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

/// Zero-copy / owned reverse mapping `chain_to_seq_id: [u32; p3d_num_chains]` (`4 B/chain`, `u32::MAX` if unmapped)
/// enabling `~2 ns` $O(1)$ `P3dChainId -> SeqId` resolution (`INV-P3DJOIN-BIDIRECTIONAL`).
pub struct P3dChainToSeqMap {
    inner: P3dChainToSeqRepr,
}

enum P3dChainToSeqRepr {
    Owned(Box<[u32]>),
    Mmap {
        mmap: Arc<Mmap>,
        offset: usize,
        len: usize,
    },
}

impl P3dChainToSeqMap {
    /// Wraps an owned `Box<[u32]>` reverse map (`u32::MAX` for unmapped chains).
    #[inline]
    #[must_use]
    pub const fn from_boxed(slice: Box<[u32]>) -> Self {
        Self {
            inner: P3dChainToSeqRepr::Owned(slice),
        }
    }

    /// Wraps a 64-byte-aligned `[u32; len]` slice inside a `.p3djoin` `Arc<Mmap>` at `offset`
    /// with zero heap allocation on open.
    #[inline]
    #[must_use]
    pub const fn from_mmap(mmap: Arc<Mmap>, offset: usize, len: usize) -> Self {
        Self {
            inner: P3dChainToSeqRepr::Mmap { mmap, offset, len },
        }
    }

    /// Returns the number of `.p3d` chains covered by this reverse map.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        match &self.inner {
            P3dChainToSeqRepr::Owned(b) => b.len(),
            P3dChainToSeqRepr::Mmap { len, .. } => *len,
        }
    }

    /// Returns `true` if the reverse map is empty.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the underlying `&[u32]` slice (`u32::MAX` for unmapped chains) in $O(1)$ zero-copy time.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[u32] {
        match &self.inner {
            P3dChainToSeqRepr::Owned(b) => b,
            P3dChainToSeqRepr::Mmap { mmap, offset, len } => {
                let end = offset.saturating_add(len.saturating_mul(4));
                bytemuck::cast_slice(&mmap[*offset..end])
            }
        }
    }

    /// Resolves `chain_id` to its primary `.pvault` [`SeqId`] in $O(1)$ (`~2 ns`) via direct L1/mmap array read,
    /// returning `None` if `chain_id` is out of bounds or unmapped (`u32::MAX`).
    #[inline]
    #[must_use]
    pub fn seq_id_for_chain(&self, chain_id: P3dChainId) -> Option<SeqId> {
        let raw = *self.as_slice().get(chain_id.get() as usize)?;
        SeqId::new(raw)
    }
}

impl Deref for P3dChainToSeqMap {
    type Target = [u32];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl From<Box<[u32]>> for P3dChainToSeqMap {
    #[inline]
    fn from(slice: Box<[u32]>) -> Self {
        Self::from_boxed(slice)
    }
}

impl From<Vec<u32>> for P3dChainToSeqMap {
    #[inline]
    fn from(vec: Vec<u32>) -> Self {
        Self::from_boxed(vec.into_boxed_slice())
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
        && entry.chain_atom_len > 0
        && P3dJoinFlags::from_raw_checked(entry.flags.raw(), entry.seq_start_0based).is_some()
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
    let (chunks, rem) = entries_bytes.as_chunks::<16>();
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

#[inline]
fn align_up_64(offset: usize) -> Option<usize> {
    offset.checked_add(63).map(|v| v & !63)
}

fn validate_chain_to_seq_slice(slice: &[u32], pvault_num_seqs: u64) -> bool {
    if slice.is_empty() {
        return true;
    }
    let valid_id = |raw: u32| raw == u32::MAX || u64::from(raw) < pvault_num_seqs;
    if slice.len() <= MAX_FULL_VALIDATE_P3DJOIN_ENTRIES {
        slice.iter().copied().all(valid_id)
    } else {
        valid_id(slice[0]) && valid_id(slice[slice.len() - 1])
    }
}

fn deserialize_dual_p3djoin_bitmaps(bitmap_bytes: &[u8]) -> Option<(RoaringBitmap, RoaringBitmap)> {
    let len_bytes: [u8; 8] = bitmap_bytes.get(..8)?.try_into().ok()?;
    let acc_byte_len = usize::try_from(u64::from_le_bytes(len_bytes)).ok()?;
    let acc_end = 8usize.checked_add(acc_byte_len)?;
    let acc_slice = bitmap_bytes.get(8..acc_end)?;
    let clusters_slice = bitmap_bytes.get(acc_end..)?;
    let mut acc_matches = RoaringBitmap::deserialize_unchecked_from(acc_slice).ok()?;
    acc_matches.remove_run_compression();
    let mut clusters_with_3d = RoaringBitmap::deserialize_unchecked_from(clusters_slice).ok()?;
    clusters_with_3d.remove_run_compression();
    Some((acc_matches, clusters_with_3d))
}

fn serialize_dual_p3djoin_bitmaps(
    acc_matches: &RoaringBitmap,
    clusters_with_3d: &RoaringBitmap,
) -> std::io::Result<Vec<u8>> {
    let acc_size = acc_matches.serialized_size();
    let clusters_size = clusters_with_3d.serialized_size();
    let mut out = Vec::with_capacity(8 + acc_size + clusters_size);
    out.extend_from_slice(&(acc_size as u64).to_le_bytes());
    acc_matches.serialize_into(&mut out)?;
    clusters_with_3d.serialize_into(&mut out)?;
    Ok(out)
}

/// Precomputed cross-vault join index between a `.pvault` sequence vault and its companion `.p3d` structure vault.
pub struct P3dJoinIndex {
    /// Bitmap of `.pvault` `SeqId`s that have a certified homologous `.p3d` structure chain.
    pub acc_matches: RoaringBitmap,
    /// Precomputed bitmap of `.pvault` `ClusterId`s that contain $\ge 1$ member with a certified `.p3d` chain (`INV-P3DJOIN-BIDIRECTIONAL`).
    pub clusters_with_3d: RoaringBitmap,
    /// Sorted 16-byte `P3dJoinEntry` records (`(pvault_seq_id, chain_id)`) enabling $O(1)$ / L1-gallop `.p3d`
    /// chain and certified 1D coordinate window resolution (`INV-P3DJOIN-BIJECTIVE-WINDOW-8`).
    pub seq_to_chain: P3dJoinEntries,
    /// Reverse mapping `chain_to_seq_id: [u32; p3d_num_chains]` (`u32::MAX` if unmapped) for `~2 ns` $O(1)$
    /// `P3dChainId -> SeqId` resolution (`INV-P3DJOIN-BIDIRECTIONAL`).
    pub chain_to_seq_id: P3dChainToSeqMap,
    /// True if any `pvault_seq_id` in `seq_to_chain` maps to two or more `.p3d` chains (`run_len > 1`).
    pub has_multi_chain_seqs: bool,
}

impl P3dJoinIndex {
    /// Resolves `chain_id` to its primary `.pvault` [`SeqId`] in $O(1)$ (`~2 ns`) via direct L1/mmap array read.
    #[inline]
    #[must_use]
    pub fn seq_id_for_chain(&self, chain_id: P3dChainId) -> Option<SeqId> {
        self.chain_to_seq_id.seq_id_for_chain(chain_id)
    }

    /// Looks up the certified [`P3dJoinEntry`] for `(seq_id, chain_id)` in $O(\log K)$ (`~20 ns`) with zero heap allocation.
    #[inline]
    #[must_use]
    pub fn entry_for_seq_and_chain(
        &self,
        seq_id: SeqId,
        chain_id: P3dChainId,
    ) -> Option<P3dJoinEntry> {
        let raw_id = seq_id.get();
        let mut idx = self.seq_to_chain.partition_point_seq_id(raw_id);
        while let Some(entry) = self.seq_to_chain.entry_at(idx) {
            if entry.pvault_seq_id != raw_id {
                break;
            }
            if entry.chain_id == chain_id {
                return Some(entry);
            }
            idx += 1;
        }
        None
    }

    /// Resolves `chain_id` to its primary [`P3dJoinEntry`] in $O(\log K)$ (`~20 ns`) via `chain_to_seq_id` + binary search.
    #[inline]
    #[must_use]
    pub fn primary_entry_for_chain(&self, chain_id: P3dChainId) -> Option<P3dJoinEntry> {
        let sid = self.seq_id_for_chain(chain_id)?;
        self.entry_for_seq_and_chain(sid, chain_id)
    }

    /// Projects a `.pvault` `SeqId` `RoaringBitmap` (intersected with `universe_mask` if present)
    /// across all many-to-many runs in `seq_to_chain` into a `RoaringBitmap` of `P3dChainId`s.
    #[must_use]
    pub fn project_seq_bitmap_to_chains(
        &self,
        seq_bm: &RoaringBitmap,
        universe_mask: Option<&RoaringBitmap>,
    ) -> RoaringBitmap {
        let mut out = RoaringBitmap::new();
        if seq_bm.is_empty() || self.acc_matches.is_empty() || self.seq_to_chain.is_empty() {
            return out;
        }
        let mut active = seq_bm & &self.acc_matches;
        if let Some(umask) = universe_mask {
            active &= umask;
        }
        if active.is_empty() {
            return out;
        }
        let mut cursor = 0usize;
        match self.seq_to_chain.view() {
            P3dJoinEntriesView::Decoded(entries) => {
                for raw_id in active {
                    let rem = &entries[cursor..];
                    if rem.is_empty() {
                        break;
                    }
                    cursor += P3dJoinEntries::gallop_find_decoded_slice(rem, raw_id);
                    while cursor < entries.len() && entries[cursor].pvault_seq_id == raw_id {
                        out.insert(entries[cursor].chain_id.get());
                        cursor += 1;
                    }
                }
            }
            P3dJoinEntriesView::RawChunks(chunks) => {
                for raw_id in active {
                    let rem = &chunks[cursor..];
                    if rem.is_empty() {
                        break;
                    }
                    cursor += P3dJoinEntries::gallop_find_raw_chunks(rem, raw_id);
                    while cursor < chunks.len()
                        && P3dJoinEntry::seq_id_from_le_chunk(chunks[cursor]) == raw_id
                    {
                        if let Some(entry) = P3dJoinEntry::from_le_bytes(chunks[cursor]) {
                            out.insert(entry.chain_id.get());
                        }
                        cursor += 1;
                    }
                }
            }
        }
        out
    }

    /// Maps a `RoaringBitmap` of `.p3d` `P3dChainId`s back to **all** joined `.pvault` `SeqId`s
    /// (including `1:N` multi-domain `pfam_a` sibling rows on a single full-length chain!) surviving
    /// `universe_mask` and optional `scope_bm`.
    #[must_use]
    pub fn collect_seq_ids_for_chains(
        &self,
        chain_bm: &RoaringBitmap,
        scope_bm: Option<&RoaringBitmap>,
        universe_mask: Option<&RoaringBitmap>,
    ) -> RoaringBitmap {
        if chain_bm.is_empty() || self.seq_to_chain.is_empty() {
            return RoaringBitmap::new();
        }
        let mut out = pvault_storage::metadata::MonotonicRunBitmap::new();
        let mut last_pushed: Option<u32> = None;
        match self.seq_to_chain.view() {
            P3dJoinEntriesView::Decoded(entries) => {
                for entry in entries {
                    let raw_id = entry.pvault_seq_id;
                    if last_pushed != Some(raw_id)
                        && chain_bm.contains(entry.chain_id.get())
                        && universe_mask.is_none_or(|u| u.contains(raw_id))
                        && scope_bm.is_none_or(|s| s.contains(raw_id))
                    {
                        last_pushed = Some(raw_id);
                        out.push_monotonic(raw_id);
                    }
                }
            }
            P3dJoinEntriesView::RawChunks(chunks) => {
                for &chunk in chunks {
                    let raw_id = P3dJoinEntry::seq_id_from_le_chunk(chunk);
                    if last_pushed != Some(raw_id)
                        && universe_mask.is_none_or(|u| u.contains(raw_id))
                        && scope_bm.is_none_or(|s| s.contains(raw_id))
                        && let Some(entry) = P3dJoinEntry::from_le_bytes(chunk)
                        && chain_bm.contains(entry.chain_id.get())
                    {
                        last_pushed = Some(raw_id);
                        out.push_monotonic(raw_id);
                    }
                }
            }
        }
        out.into_bitmap()
    }

    /// Collects all [`P3dJoinEntry`] records in the contiguous run for `seq_id` via $O(\log K)$
    /// binary search (`~20 ns`), without allocating or materializing the full `Mmap` entry array (`INV-P3DJOIN-POINT-RESOLVE`).
    #[inline]
    pub fn collect_entries_for_seq(&self, seq_id: SeqId, out: &mut Vec<P3dJoinEntry>) {
        out.clear();
        let raw_id = seq_id.get();
        let start = self.seq_to_chain.partition_point_seq_id(raw_id);
        match self.seq_to_chain.view() {
            P3dJoinEntriesView::Decoded(entries) => {
                for &entry in &entries[start..] {
                    if entry.pvault_seq_id != raw_id {
                        break;
                    }
                    out.push(entry);
                }
            }
            P3dJoinEntriesView::RawChunks(chunks) => {
                for &chunk in &chunks[start..] {
                    if P3dJoinEntry::seq_id_from_le_chunk(chunk) != raw_id {
                        break;
                    }
                    if let Some(entry) = P3dJoinEntry::from_le_bytes(chunk) {
                        out.push(entry);
                    }
                }
            }
        }
    }

    /// Advances `cursor` monotonically (`$O(1)$` amortized exponential gallop + binary search)
    /// to the contiguous run for `seq_id` and returns the first strict `EXACT_1D_EQUIV` [`P3dJoinEntry`],
    /// or `None` if `seq_id` is absent or only has gapped/mutant/partial matches (`INV-P1-ORDER`, `INV-P1-EQUIV`).
    #[inline]
    pub fn lookup_anchored_seq_entry_from(
        &self,
        seq_id: SeqId,
        cursor: &mut usize,
    ) -> Option<P3dJoinEntry> {
        let raw_id = seq_id.get();
        match self.seq_to_chain.view() {
            P3dJoinEntriesView::Decoded(entries) => {
                if *cursor >= entries.len() {
                    return None;
                }
                *cursor = self.seq_to_chain.gallop_find_seq_id_from(*cursor, raw_id);
                let mut scan = *cursor;
                while scan < entries.len() && entries[scan].pvault_seq_id == raw_id {
                    let entry = entries[scan];
                    if entry.is_exact_1d_equiv() {
                        return Some(entry);
                    }
                    scan += 1;
                }
                None
            }
            P3dJoinEntriesView::RawChunks(chunks) => {
                if *cursor >= chunks.len() {
                    return None;
                }
                *cursor = self.seq_to_chain.gallop_find_seq_id_from(*cursor, raw_id);
                let mut scan = *cursor;
                while scan < chunks.len()
                    && P3dJoinEntry::seq_id_from_le_chunk(chunks[scan]) == raw_id
                {
                    if let Some(entry) = P3dJoinEntry::from_le_bytes(chunks[scan])
                        && entry.is_exact_1d_equiv()
                    {
                        return Some(entry);
                    }
                    scan += 1;
                }
                None
            }
        }
    }
}

/// Attempts to load and validate a cached [`P3dJoinIndex`] from `<vault>.p3djoin`
/// (`INV-P3DJOIN-MMAP-AND-UNCHECKED-ROARING`, `INV-P3DJOIN-MMAP-ZEROCOPY-ENTRIES`, `INV-P3DJOIN-BIDIRECTIONAL`).
/// Returns `None` if the sidecar does not exist, fails CRC32C validation, or does not match `stamp`.
#[must_use]
pub fn try_load_p3djoin_sidecar(
    sidecar_path: &Path,
    stamp: &P3dJoinParentStamp,
) -> Option<P3dJoinIndex> {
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
    if hdr.header_crc32c != crc32c::crc32c(&buf[..60]) {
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
    let p3d_num_chains = usize::try_from(hdr.p3d_num_chains).ok()?;
    let entries_end = 64usize.checked_add(entries_count.checked_mul(16)?)?;
    let chain_to_seq_offset = align_up_64(entries_end)?;
    let chain_to_seq_byte_len = p3d_num_chains.checked_mul(4)?;
    let bitmaps_offset = chain_to_seq_offset.checked_add(chain_to_seq_byte_len)?;
    if buf.len() < bitmaps_offset {
        return None;
    }

    let entries_bytes = &buf[64..entries_end];
    let chain_to_seq_bytes = &buf[chain_to_seq_offset..bitmaps_offset];
    let bitmap_bytes = &buf[bitmaps_offset..];
    if crc32c::crc32c(bitmap_bytes) != hdr.bitmap_crc32c {
        return None;
    }
    let chain_to_seq_slice: &[u32] = bytemuck::try_cast_slice(chain_to_seq_bytes).ok()?;
    if !validate_chain_to_seq_slice(chain_to_seq_slice, stamp.pvault_num_seqs) {
        return None;
    }

    let (acc_matches, clusters_with_3d) = deserialize_dual_p3djoin_bitmaps(bitmap_bytes)?;
    let validated = validate_p3djoin_entries(entries_bytes, hdr.entries_crc32c, stamp)?;
    let mmap = Arc::new(buf);
    pvault_storage::backend::advise_hugepage_mmap_span(&mmap, 0, bitmaps_offset);
    let seq_to_chain = match validated {
        ValidatedP3dJoinEntries::SmallDecoded(boxed) => P3dJoinEntries::from_boxed(boxed),
        ValidatedP3dJoinEntries::LargeMmapBoundsVerified => {
            P3dJoinEntries::from_mmap(Arc::clone(&mmap), entries_count)
        }
    };
    let chain_to_seq_id = P3dChainToSeqMap::from_mmap(mmap, chain_to_seq_offset, p3d_num_chains);
    let has_multi_chain_seqs = (seq_to_chain.len() as u64) > acc_matches.len();
    Some(P3dJoinIndex {
        acc_matches,
        clusters_with_3d,
        seq_to_chain,
        chain_to_seq_id,
        has_multi_chain_seqs,
    })
}

/// Atomically persists a [`P3dJoinIndex`] to `<vault>.p3djoin` via `<vault>.p3djoin.tmp.<pid>.<nonce>`,
/// `BufWriter::flush()`, `File::sync_all()`, `std::fs::rename`, and `sync_parent_dir`
/// (`INV-PVAULT-DEPLOY-3`, `INV-P3DJOIN-SERVER-FAILFAST-3`).
pub fn save_p3djoin_sidecar(
    sidecar_path: &Path,
    stamp: &P3dJoinParentStamp,
    join_idx: &P3dJoinIndex,
) -> anyhow::Result<u64> {
    let parent_dir = sidecar_path.parent().ok_or_else(|| {
        anyhow::anyhow!(
            "Sidecar path '{}' has no parent directory",
            sidecar_path.display()
        )
    })?;
    let file_name = sidecar_path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| anyhow::anyhow!("Invalid sidecar filename '{}'", sidecar_path.display()))?;
    let pid = std::process::id();
    let nonce = TEMP_FILE_NONCE.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent_dir.join(format!(".{file_name}.tmp.{pid}.{nonce}"));

    let write_res = (|| -> std::io::Result<u64> {
        let bitmap_bytes =
            serialize_dual_p3djoin_bitmaps(&join_idx.acc_matches, &join_idx.clusters_with_3d)?;
        let bitmap_crc32c = crc32c::crc32c(&bitmap_bytes);

        let mut entries_bytes = Vec::with_capacity(join_idx.seq_to_chain.len().saturating_mul(16));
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
        let entries_end = 64usize.saturating_add(entries_bytes.len());
        let chain_to_seq_offset = align_up_64(entries_end).unwrap_or(entries_end);
        let pad_len = chain_to_seq_offset.saturating_sub(entries_end);
        let chain_to_seq_bytes: &[u8] = bytemuck::cast_slice(join_idx.chain_to_seq_id.as_slice());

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
        if pad_len > 0 {
            let zeros = [0u8; 64];
            writer.write_all(&zeros[..pad_len])?;
        }
        writer.write_all(chain_to_seq_bytes)?;
        writer.write_all(&bitmap_bytes)?;
        writer.flush()?;
        let flushed_file = writer
            .into_inner()
            .map_err(std::io::IntoInnerError::into_error)?;
        flushed_file.sync_all()?;
        drop(flushed_file);
        let total_bytes =
            (chain_to_seq_offset + chain_to_seq_bytes.len() + bitmap_bytes.len()) as u64;
        std::fs::rename(&tmp_path, sidecar_path)?;
        pvault_storage::spool::sync_parent_dir(sidecar_path);
        Ok(total_bytes)
    })();

    match write_res {
        Ok(bytes) => Ok(bytes),
        Err(err) => {
            let _ = std::fs::remove_file(&tmp_path);
            Err(anyhow::anyhow!(
                "Failed to write .p3djoin sidecar '{}': {err}",
                sidecar_path.display()
            ))
        }
    }
}

/// Atomically persists a [`P3dJoinIndex`] to `<vault>.p3djoin` via `<vault>.p3djoin.tmp.<pid>.<nonce>`.
/// Silently ignores write errors on read-only volumes (`EROFS` / `EACCES` / `ENOSPC`).
pub fn try_save_p3djoin_sidecar(
    sidecar_path: &Path,
    stamp: &P3dJoinParentStamp,
    join_idx: &P3dJoinIndex,
) {
    let _ = save_p3djoin_sidecar(sidecar_path, stamp, join_idx);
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
        let num_chains = num_entries + 100;
        let stamp = dummy_stamp(u64::from(num_entries) + 100, u64::from(num_chains));

        let mut acc_matches = RoaringBitmap::new();
        let mut clusters_with_3d = RoaringBitmap::new();
        let mut seq_to_chain = Vec::with_capacity(num_entries as usize + 1);
        let mut chain_to_seq = vec![u32::MAX; num_chains as usize];
        for i in 0..num_entries {
            acc_matches.insert(i);
            clusters_with_3d.insert(i / 2);
            seq_to_chain.push(P3dJoinEntry::anchored(
                i,
                P3dChainId::new(i).expect("valid non-max"),
                0,
                120,
            ));
            chain_to_seq[i as usize] = i;
        }

        let idx_1to1 = P3dJoinIndex {
            acc_matches: acc_matches.clone(),
            clusters_with_3d: clusters_with_3d.clone(),
            seq_to_chain: P3dJoinEntries::from_boxed(seq_to_chain.clone().into_boxed_slice()),
            chain_to_seq_id: P3dChainToSeqMap::from_boxed(chain_to_seq.clone().into_boxed_slice()),
            has_multi_chain_seqs: false,
        };
        try_save_p3djoin_sidecar(&sidecar, &stamp, &idx_1to1);

        let loaded_1to1 = try_load_p3djoin_sidecar(&sidecar, &stamp).expect("load 1:1");
        assert!(!loaded_1to1.has_multi_chain_seqs);
        assert_eq!(loaded_1to1.clusters_with_3d, clusters_with_3d);
        assert_eq!(loaded_1to1.seq_to_chain.len(), seq_to_chain.len());
        assert_eq!(
            loaded_1to1
                .chain_to_seq_id
                .seq_id_for_chain(P3dChainId::new(500).expect("valid")),
            SeqId::new(500)
        );
        assert_eq!(
            loaded_1to1
                .chain_to_seq_id
                .seq_id_for_chain(P3dChainId::new(num_entries + 5).expect("valid")),
            None
        );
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
        chain_to_seq[num_entries as usize] = num_entries - 1;
        let idx_multi = P3dJoinIndex {
            acc_matches,
            clusters_with_3d,
            seq_to_chain: P3dJoinEntries::from_boxed(seq_to_chain.into_boxed_slice()),
            chain_to_seq_id: P3dChainToSeqMap::from_boxed(chain_to_seq.into_boxed_slice()),
            has_multi_chain_seqs: true,
        };
        try_save_p3djoin_sidecar(&sidecar, &stamp, &idx_multi);

        let loaded_multi = try_load_p3djoin_sidecar(&sidecar, &stamp).expect("load 1:N");
        assert!(loaded_multi.has_multi_chain_seqs);
        assert_eq!(
            loaded_multi
                .chain_to_seq_id
                .seq_id_for_chain(P3dChainId::new(num_entries).expect("valid")),
            SeqId::new(num_entries - 1)
        );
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

        let mut raw = Vec::with_capacity(entries.len() * 16);
        for e in &entries {
            raw.extend_from_slice(&e.to_le_bytes());
        }
        let crc = crc32c::crc32c(&raw);
        assert!(validate_p3djoin_entries(&raw, crc, &stamp).is_none());

        // Rejects zero-length `chain_atom_len == 0`
        let zero_len = P3dJoinEntry::anchored(0, P3dChainId::new(0).expect("valid"), 17, 0);
        let small_raw = zero_len.to_le_bytes();
        assert!(
            validate_p3djoin_entries(&small_raw, crc32c::crc32c(&small_raw), &dummy_stamp(10, 10))
                .is_none()
        );

        // Rejects `EXACT_1D_EQUIV` combined with non-zero `seq_start_0based` or reserved flag bits
        let mut bad_exact =
            P3dJoinEntry::anchored(0, P3dChainId::new(0).expect("valid"), 0, 50).to_le_bytes();
        bad_exact[8] = 3; // seq_start_0based = 3 with EXACT_1D_EQUIV!
        assert!(P3dJoinEntry::from_le_bytes(bad_exact).is_none());
        let mut bad_reserved =
            P3dJoinEntry::anchored(0, P3dChainId::new(0).expect("valid"), 0, 50).to_le_bytes();
        bad_reserved[14] = 0x80; // reserved bit 7
        assert!(P3dJoinEntry::from_le_bytes(bad_reserved).is_none());
    }
}
