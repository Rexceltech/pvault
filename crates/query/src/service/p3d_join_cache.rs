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
use pvault_core::types::{P3dChainId, P3dSectionKind, SectionKind};
use roaring::RoaringBitmap;
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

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

/// Attempts to load and validate a cached [`super::P3dJoinIndex`] from `<vault>.p3djoin`.
/// Returns `None` if the sidecar does not exist, fails CRC32C validation, or does not match `stamp`.
#[must_use]
pub fn try_load_p3djoin_sidecar(
    sidecar_path: &Path,
    stamp: &P3dJoinParentStamp,
    chain_lengths: &RoaringBitmap,
) -> Option<super::P3dJoinIndex> {
    let mut file = File::open(sidecar_path).ok()?;
    let file_len = file.metadata().ok()?.len();
    if !(64..=MAX_SIDECAR_FILE_BYTES).contains(&file_len) {
        return None;
    }
    let mut buf = Vec::with_capacity(usize::try_from(file_len).ok()?);
    file.read_to_end(&mut buf).ok()?;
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
    if crc32c::crc32c(entries_bytes) != hdr.entries_crc32c
        || crc32c::crc32c(bitmap_bytes) != hdr.bitmap_crc32c
    {
        return None;
    }

    let acc_matches = RoaringBitmap::deserialize_from(bitmap_bytes).ok()?;
    let mut entries = Vec::with_capacity(entries_count);
    let (chunks, rem) = entries_bytes.as_chunks::<12>();
    if !rem.is_empty() {
        return None;
    }
    let mut prev_key: Option<(u32, u32)> = None;
    for &chunk in chunks {
        let entry = P3dJoinEntry::from_le_bytes(chunk)?;
        let key = (entry.pvault_seq_id, entry.chain_id.get());
        if let Some(prev) = prev_key
            && key <= prev
        {
            return None;
        }
        prev_key = Some(key);
        entries.push(entry);
    }

    let has_multi_chain_seqs = entries
        .windows(2)
        .any(|w| w[0].pvault_seq_id == w[1].pvault_seq_id);
    Some(super::P3dJoinIndex {
        acc_matches,
        chain_lengths: chain_lengths.clone(),
        seq_to_chain: entries.into_boxed_slice(),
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
        for entry in &join_idx.seq_to_chain {
            entries_bytes.extend_from_slice(&entry.to_le_bytes());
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
