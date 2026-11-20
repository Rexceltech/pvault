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

/// Format version for bidirectional 16-byte `.p3djoin` sidecars (`9`, `INV-P3DJOIN-V9-SLICE-SUMMARY-1`).
pub const P3D_JOIN_VERSION: u32 = 9;

/// Legacy `.p3djoin` format version (`8`) accepted read-only for Wave 1–3 pre-reingest benchmark continuity.
pub const P3D_JOIN_LEGACY_V8_VERSION: u32 = 8;

/// Maximum `.pvault` sequence count for persisting the dense `[u32; pvault_num_seqs + 1]`
/// `seq_to_chain_offsets` slab (`4 MiB` ceiling, `INV-P3DJOIN-V9-FAST-OPEN-AND-BOUNDED-2`).
pub const MAX_DENSE_SEQ_OFFSET_SEQS: usize = 1_048_576;

/// `RawSlice3dSummary::flags` bit indicating valid slice-local DSSP secondary-structure percentages (`0..=200`).
pub const SLICE_FLAG_HAS_DSSP: u8 = 1 << 0;

/// `RawSlice3dSummary::flags` bit indicating valid modality-pure slice-local quality statistics
/// (predicted `pLDDT` `0..=100` OR experimental `B-factor` `1..=255` half-steps).
pub const SLICE_FLAG_HAS_QUALITY: u8 = 1 << 1;

/// Bitmask of all defined `RawSlice3dSummary::flags` bits (`bits 2..=7` reserved, must be `0`).
pub const SLICE_FLAG_VALID_MASK: u8 = SLICE_FLAG_HAS_DSSP | SLICE_FLAG_HAS_QUALITY;

/// Sentinel value for unavailable secondary-structure percentage in `RawSlice3dSummary` (`0..=200` valid).
pub const SLICE_SS_UNAVAILABLE: u8 = 255;

/// Sentinel value for unavailable predicted `pLDDT` in `RawSlice3dSummary` (`0..=100` valid).
pub const SLICE_PLDDT_UNAVAILABLE: u8 = 255;

/// 8-byte compact slice-local 3D summary persisted per `P3dJoinEntry` for `VaultEntityKind::DomainSlice`
/// vaults in `.p3djoin` v9 (`INV-P3DJOIN-V9-SLICE-SUMMARY-1`, `INV-P3DJOIN-V9-MODALITY-PURITY-3`).
///
/// Secondary-structure fields (`helix_pct_q`, `sheet_pct_q`, `coil_pct_q`) use the canonical `0..=200`
/// (`0.5%` step) scale matching `SoaStructure3dView` and `CompiledStructure3dPredicate` (`255` = unavailable).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawSlice3dSummary {
    /// Slice-local $\alpha$-helix percentage quantized in `0.5%` steps (`0..=200`, `255` = unavailable).
    pub helix_pct_q: u8,
    /// Slice-local $\beta$-sheet percentage quantized in `0.5%` steps (`0..=200`, `255` = unavailable).
    pub sheet_pct_q: u8,
    /// Slice-local coil/loop/turn percentage quantized in `0.5%` steps (`0..=200`, `255` = unavailable).
    pub coil_pct_q: u8,
    /// Slice-local mean predicted `pLDDT` (`0..=100`, `255` = non-predicted/unannotated).
    pub mean_plddt_u8: u8,
    /// Slice-local minimum predicted `pLDDT` (`0..=100`, `255` = non-predicted/unannotated).
    pub min_plddt_u8: u8,
    /// Slice-local mean experimental Debye-Waller $B$-factor in `0.5 Å²` steps (`1..=255`, `0` = non-experimental/unannotated).
    pub mean_bfactor_half_u8: u8,
    /// Slice-local maximum experimental Debye-Waller $B$-factor in `0.5 Å²` steps (`1..=255`, `0` = non-experimental/unannotated).
    pub max_bfactor_half_u8: u8,
    /// Validity bitflags (`SLICE_FLAG_HAS_DSSP`, `SLICE_FLAG_HAS_QUALITY`; bits `2..=7` reserved `0`).
    pub flags: u8,
}

const _: () = assert!(core::mem::size_of::<RawSlice3dSummary>() == 8);
const _: () = assert!(core::mem::align_of::<RawSlice3dSummary>() == 1);

impl RawSlice3dSummary {
    /// Sentinel summary when neither slice-local DSSP nor quality annotations are available.
    pub const UNAVAILABLE: Self = Self {
        helix_pct_q: SLICE_SS_UNAVAILABLE,
        sheet_pct_q: SLICE_SS_UNAVAILABLE,
        coil_pct_q: SLICE_SS_UNAVAILABLE,
        mean_plddt_u8: SLICE_PLDDT_UNAVAILABLE,
        min_plddt_u8: SLICE_PLDDT_UNAVAILABLE,
        mean_bfactor_half_u8: 0,
        max_bfactor_half_u8: 0,
        flags: 0,
    };

    /// Returns `true` iff this record satisfies all range, flag, and modality-purity invariants
    /// (`INV-P3DJOIN-V9-MODALITY-PURITY-3`).
    #[inline]
    #[must_use]
    pub const fn is_valid(self) -> bool {
        if (self.flags & !SLICE_FLAG_VALID_MASK) != 0 {
            return false;
        }
        let dssp_ok = if (self.flags & SLICE_FLAG_HAS_DSSP) != 0 {
            self.helix_pct_q <= 200 && self.sheet_pct_q <= 200 && self.coil_pct_q <= 200
        } else {
            self.helix_pct_q == SLICE_SS_UNAVAILABLE
                && self.sheet_pct_q == SLICE_SS_UNAVAILABLE
                && self.coil_pct_q == SLICE_SS_UNAVAILABLE
        };
        if !dssp_ok {
            return false;
        }
        let has_pred = self.mean_plddt_u8 <= 100 && self.min_plddt_u8 <= 100;
        let pred_absent = self.mean_plddt_u8 == SLICE_PLDDT_UNAVAILABLE
            && self.min_plddt_u8 == SLICE_PLDDT_UNAVAILABLE;
        let has_exp = self.mean_bfactor_half_u8 > 0 && self.max_bfactor_half_u8 > 0;
        let exp_absent = self.mean_bfactor_half_u8 == 0 && self.max_bfactor_half_u8 == 0;
        if (self.flags & SLICE_FLAG_HAS_QUALITY) != 0 {
            (has_pred && exp_absent) || (has_exp && pred_absent)
        } else {
            pred_absent && exp_absent
        }
    }

    /// Returns `true` when slice-local DSSP secondary-structure percentages are populated.
    #[inline]
    #[must_use]
    pub const fn has_dssp(self) -> bool {
        (self.flags & SLICE_FLAG_HAS_DSSP) != 0
    }

    /// Returns `true` when slice-local quality statistics (`pLDDT` or `B-factor`) are populated.
    #[inline]
    #[must_use]
    pub const fn has_quality(self) -> bool {
        (self.flags & SLICE_FLAG_HAS_QUALITY) != 0
    }

    /// Dequantized slice-local $\alpha$-helix percentage in `[0.0, 100.0]`.
    #[inline]
    #[must_use]
    pub fn helix_pct(self) -> Option<f32> {
        (self.has_dssp() && self.helix_pct_q <= 200).then(|| f32::from(self.helix_pct_q) * 0.5)
    }

    /// Dequantized slice-local $\beta$-sheet percentage in `[0.0, 100.0]`.
    #[inline]
    #[must_use]
    pub fn sheet_pct(self) -> Option<f32> {
        (self.has_dssp() && self.sheet_pct_q <= 200).then(|| f32::from(self.sheet_pct_q) * 0.5)
    }

    /// Dequantized slice-local coil/loop/turn percentage in `[0.0, 100.0]`.
    #[inline]
    #[must_use]
    pub fn coil_pct(self) -> Option<f32> {
        (self.has_dssp() && self.coil_pct_q <= 200).then(|| f32::from(self.coil_pct_q) * 0.5)
    }

    /// Slice-local mean predicted `pLDDT` (`0..=100`), or `None` on experimental/unannotated slices.
    #[inline]
    #[must_use]
    pub const fn mean_plddt(self) -> Option<u8> {
        if self.has_quality() && self.mean_plddt_u8 <= 100 {
            Some(self.mean_plddt_u8)
        } else {
            None
        }
    }

    /// Slice-local minimum predicted `pLDDT` (`0..=100`), or `None` on experimental/unannotated slices.
    #[inline]
    #[must_use]
    pub const fn min_plddt(self) -> Option<u8> {
        if self.has_quality() && self.min_plddt_u8 <= 100 {
            Some(self.min_plddt_u8)
        } else {
            None
        }
    }

    /// Slice-local mean experimental $B$-factor in `Å²` (`0.5..=127.5`), or `None` on predicted/NMR slices.
    #[inline]
    #[must_use]
    pub fn mean_bfactor(self) -> Option<f32> {
        (self.has_quality() && self.mean_bfactor_half_u8 > 0)
            .then(|| f32::from(self.mean_bfactor_half_u8) * 0.5)
    }

    /// Slice-local maximum experimental $B$-factor in `Å²` (`0.5..=127.5`), or `None` on predicted/NMR slices.
    #[inline]
    #[must_use]
    pub fn max_bfactor(self) -> Option<f32> {
        (self.has_quality() && self.max_bfactor_half_u8 > 0)
            .then(|| f32::from(self.max_bfactor_half_u8) * 0.5)
    }
}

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
        entries_offset: usize,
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

    /// Wraps a validated `.p3djoin` `Arc<Mmap>` containing `entries_count` 16-byte entries at
    /// `entries_offset` (`64` for v8, `128` for v9) without allocating or decoding the entry array
    /// on open (`INV-P3DJOIN-MMAP-ZEROCOPY-ENTRIES`).
    #[inline]
    #[must_use]
    pub const fn from_mmap(mmap: Arc<Mmap>, entries_offset: usize, entries_count: usize) -> Self {
        Self {
            inner: P3dJoinEntriesRepr::Mmap {
                mmap,
                entries_offset,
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
    /// or the raw 16-byte little-endian chunks in the `.p3djoin` `Mmap`.
    #[inline]
    #[must_use]
    pub fn view(&self) -> P3dJoinEntriesView<'_> {
        match &self.inner {
            P3dJoinEntriesRepr::Owned(b) => P3dJoinEntriesView::Decoded(b),
            P3dJoinEntriesRepr::Mmap {
                mmap,
                entries_offset,
                entries_count,
                decoded,
            } => {
                if let Some(b) = decoded.get() {
                    return P3dJoinEntriesView::Decoded(b);
                }
                let end = entries_offset + entries_count * 16;
                let chunks = mmap[*entries_offset..end].as_chunks::<16>().0;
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
                entries_offset,
                entries_count,
                decoded,
            } => decoded.get_or_init(|| {
                let end = entries_offset + entries_count * 16;
                let chunks = mmap[*entries_offset..end].as_chunks::<16>().0;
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

/// Zero-copy / owned CSR prefix-sum array `seq_to_chain_offsets: [u32; pvault_num_seqs + 1]`
/// (`4 B/seq`, persisted when `pvault_num_seqs <= MAX_DENSE_SEQ_OFFSET_SEQS`) enabling `~1 ns`
/// $O(1)$ `chain_count(seq_id)` lookup (`INV-P3DJOIN-V9-FAST-OPEN-AND-BOUNDED-2`).
pub struct P3dSeqToChainOffsets {
    inner: P3dChainToSeqRepr,
}

impl P3dSeqToChainOffsets {
    #[inline]
    #[must_use]
    pub const fn from_boxed(slice: Box<[u32]>) -> Self {
        Self {
            inner: P3dChainToSeqRepr::Owned(slice),
        }
    }

    #[inline]
    #[must_use]
    pub const fn from_mmap(mmap: Arc<Mmap>, offset: usize, len: usize) -> Self {
        Self {
            inner: P3dChainToSeqRepr::Mmap { mmap, offset, len },
        }
    }

    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        match &self.inner {
            P3dChainToSeqRepr::Owned(b) => b.len(),
            P3dChainToSeqRepr::Mmap { len, .. } => *len,
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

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
}

impl Deref for P3dSeqToChainOffsets {
    type Target = [u32];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

/// Zero-copy / owned compact sparse multi-chain table (`seq_ids: [u32; M]`, `counts: [u32; M]`)
/// storing strictly ascending `seq_id`s with `chain_count >= 2` (`INV-P3DJOIN-V9-FAST-OPEN-AND-BOUNDED-2`).
pub struct P3dMultiChainCounts {
    inner: P3dMultiChainRepr,
}

enum P3dMultiChainRepr {
    Owned {
        seq_ids: Box<[u32]>,
        counts: Box<[u32]>,
    },
    Mmap {
        mmap: Arc<Mmap>,
        seq_ids_offset: usize,
        counts_offset: usize,
        len: usize,
    },
}

impl P3dMultiChainCounts {
    #[inline]
    #[must_use]
    pub fn from_boxed(seq_ids: Box<[u32]>, counts: Box<[u32]>) -> Option<Self> {
        if seq_ids.len() != counts.len() || seq_ids.is_empty() {
            return None;
        }
        Some(Self {
            inner: P3dMultiChainRepr::Owned { seq_ids, counts },
        })
    }

    #[inline]
    #[must_use]
    pub const fn from_mmap(
        mmap: Arc<Mmap>,
        seq_ids_offset: usize,
        counts_offset: usize,
        len: usize,
    ) -> Self {
        Self {
            inner: P3dMultiChainRepr::Mmap {
                mmap,
                seq_ids_offset,
                counts_offset,
                len,
            },
        }
    }

    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        match &self.inner {
            P3dMultiChainRepr::Owned { seq_ids, .. } => seq_ids.len(),
            P3dMultiChainRepr::Mmap { len, .. } => *len,
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    #[must_use]
    pub fn entries(&self) -> (&[u32], &[u32]) {
        match &self.inner {
            P3dMultiChainRepr::Owned { seq_ids, counts } => (seq_ids, counts),
            P3dMultiChainRepr::Mmap {
                mmap,
                seq_ids_offset,
                counts_offset,
                len,
            } => {
                let bytes = len.saturating_mul(4);
                let seq_ids = bytemuck::cast_slice(&mmap[*seq_ids_offset..*seq_ids_offset + bytes]);
                let counts = bytemuck::cast_slice(&mmap[*counts_offset..*counts_offset + bytes]);
                (seq_ids, counts)
            }
        }
    }

    /// Binary-searches the L2-resident `seq_ids` slab for `raw_seq_id`, returning `Some(chain_count >= 2)`.
    #[inline]
    #[must_use]
    pub fn lookup_count(&self, raw_seq_id: u32) -> Option<u32> {
        let (seq_ids, counts) = self.entries();
        seq_ids
            .binary_search(&raw_seq_id)
            .ok()
            .map(|idx| counts[idx])
    }
}

/// Zero-copy / owned slice-local 3D summary slab `[RawSlice3dSummary; entries_count]` (`8 B/entry`)
/// persisted for `VaultEntityKind::DomainSlice` vaults (`INV-P3DJOIN-V9-SLICE-SUMMARY-1`).
pub struct P3dSliceSummaries {
    inner: P3dSliceSummariesRepr,
}

enum P3dSliceSummariesRepr {
    Owned(Box<[RawSlice3dSummary]>),
    Mmap {
        mmap: Arc<Mmap>,
        offset: usize,
        len: usize,
    },
}

impl P3dSliceSummaries {
    #[inline]
    #[must_use]
    pub const fn from_boxed(slice: Box<[RawSlice3dSummary]>) -> Self {
        Self {
            inner: P3dSliceSummariesRepr::Owned(slice),
        }
    }

    #[inline]
    #[must_use]
    pub const fn from_mmap(mmap: Arc<Mmap>, offset: usize, len: usize) -> Self {
        Self {
            inner: P3dSliceSummariesRepr::Mmap { mmap, offset, len },
        }
    }

    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        match &self.inner {
            P3dSliceSummariesRepr::Owned(b) => b.len(),
            P3dSliceSummariesRepr::Mmap { len, .. } => *len,
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[RawSlice3dSummary] {
        match &self.inner {
            P3dSliceSummariesRepr::Owned(b) => b,
            P3dSliceSummariesRepr::Mmap { mmap, offset, len } => {
                let end = offset.saturating_add(len.saturating_mul(8));
                bytemuck::cast_slice(&mmap[*offset..end])
            }
        }
    }

    #[inline]
    #[must_use]
    pub fn get(&self, index: usize) -> Option<RawSlice3dSummary> {
        self.as_slice().get(index).copied()
    }
}

impl Deref for P3dSliceSummaries {
    type Target = [RawSlice3dSummary];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

/// Builds the dense CSR offset slab `[u32; num_seqs + 1]` for sorted `entries` when
/// `num_seqs <= MAX_DENSE_SEQ_OFFSET_SEQS && entries.len() <= u32::MAX as usize`.
#[must_use]
pub fn build_seq_to_chain_offsets(
    num_seqs: usize,
    entries: &[P3dJoinEntry],
) -> Option<P3dSeqToChainOffsets> {
    if num_seqs > MAX_DENSE_SEQ_OFFSET_SEQS || entries.len() > u32::MAX as usize {
        return None;
    }
    let mut offsets = vec![0u32; num_seqs + 1];
    for e in entries {
        let idx = e.pvault_seq_id as usize;
        if let Some(slot) = offsets.get_mut(idx + 1) {
            *slot = slot.saturating_add(1);
        }
    }
    let mut acc = 0u32;
    for slot in &mut offsets {
        acc = acc.saturating_add(*slot);
        *slot = acc;
    }
    Some(P3dSeqToChainOffsets::from_boxed(offsets.into_boxed_slice()))
}

/// Builds the compact sparse multi-chain table (`seq_ids`, `counts` for all `seq_id`s with `chain_count >= 2`)
/// from sorted `entries` (returns `None` when every matched `seq_id` maps to at most one chain).
#[must_use]
pub fn build_multi_chain_counts(entries: &P3dJoinEntries) -> Option<P3dMultiChainCounts> {
    let mut seq_ids = Vec::new();
    let mut counts = Vec::new();
    let mut run_sid: Option<u32> = None;
    let mut run_len = 0u32;
    let mut flush = |sid: Option<u32>, len: u32| {
        if let Some(s) = sid
            && len >= 2
        {
            seq_ids.push(s);
            counts.push(len);
        }
    };
    match entries.view() {
        P3dJoinEntriesView::Decoded(slice) => {
            for e in slice {
                if run_sid == Some(e.pvault_seq_id) {
                    run_len = run_len.saturating_add(1);
                } else {
                    flush(run_sid, run_len);
                    run_sid = Some(e.pvault_seq_id);
                    run_len = 1;
                }
            }
        }
        P3dJoinEntriesView::RawChunks(chunks) => {
            for &ch in chunks {
                let sid = P3dJoinEntry::seq_id_from_le_chunk(ch);
                if run_sid == Some(sid) {
                    run_len = run_len.saturating_add(1);
                } else {
                    flush(run_sid, run_len);
                    run_sid = Some(sid);
                    run_len = 1;
                }
            }
        }
    }
    flush(run_sid, run_len);
    P3dMultiChainCounts::from_boxed(seq_ids.into_boxed_slice(), counts.into_boxed_slice())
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

/// 64-byte `.p3djoin` v9 extension header immediately following [`RawP3dJoinHeader`] at byte range `[64..128)`
/// (`INV-P3DJOIN-V9-SLICE-SUMMARY-1`, `INV-P3DJOIN-V9-FAST-OPEN-AND-BOUNDED-2`).
#[repr(C, align(64))]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawP3dJoinV9ExtHeader {
    /// 64B-aligned byte offset to `[RawSlice3dSummary; entries_count]`, or `0` when absent.
    pub slice_summary_offset: u64,
    /// CRC32C of `[RawSlice3dSummary; entries_count]` payload (`0` when `slice_summary_offset == 0`).
    pub slice_summary_crc32c: u32,
    /// Count `M` of distinct `seq_id`s mapping to `>= 2` `.p3d` chains.
    pub multi_chain_count: u32,
    /// 64B-aligned byte offset to `multi_chain_seq_ids` + `multi_chain_counts`, or `0` when `M == 0`.
    pub multi_chain_offset: u64,
    /// CRC32C of the padded multi-chain slab (`0` when `M == 0`).
    pub multi_chain_crc32c: u32,
    /// Exact byte length of the trailing dual `RoaringBitmap` payload (`EOF == bitmaps_offset + bitmaps_byte_len`).
    pub bitmaps_byte_len: u32,
    /// 64B-aligned byte offset to dense `[u32; pvault_num_seqs + 1]` CSR offsets, or `0` when elided.
    pub seq_offsets_offset: u64,
    /// CRC32C of dense `seq_to_chain_offsets` payload (`0` when `seq_offsets_offset == 0`).
    pub seq_offsets_crc32c: u32,
    /// Reserved zero bytes (must be all `0`).
    pub reserved: [u8; 16],
    /// CRC32C of `RawP3dJoinV9ExtHeader` bytes `0..60`.
    pub ext_header_crc32c: u32,
}

const _: () = assert!(core::mem::size_of::<RawP3dJoinV9ExtHeader>() == 64);
const _: () = assert!(core::mem::align_of::<RawP3dJoinV9ExtHeader>() == 64);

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

#[inline]
fn is_all_zero(bytes: &[u8]) -> bool {
    bytes.iter().all(|&b| b == 0)
}

fn parse_v9_seq_offsets(
    buf: &[u8],
    ext: &RawP3dJoinV9ExtHeader,
    cur: usize,
    pvault_num_seqs: usize,
    entries_count: u64,
) -> Option<(Option<(usize, usize)>, usize)> {
    if ext.seq_offsets_offset == 0 {
        return (ext.seq_offsets_crc32c == 0).then_some((None, cur));
    }
    let expected_end_u32 = u32::try_from(entries_count).ok()?;
    if usize::try_from(ext.seq_offsets_offset).ok()? != cur {
        return None;
    }
    let len = pvault_num_seqs.checked_add(1)?;
    let byte_len = len.checked_mul(4)?;
    let end = cur.checked_add(byte_len)?;
    let next_cur = align_up_64(end)?;
    let payload = buf.get(cur..end)?;
    let pad = buf.get(end..next_cur)?;
    if !is_all_zero(pad) {
        return None;
    }
    let slice: &[u32] = bytemuck::try_cast_slice(payload).ok()?;
    if slice.first().copied() != Some(0) || slice.last().copied() != Some(expected_end_u32) {
        return None;
    }
    if pvault_num_seqs <= MAX_FULL_VALIDATE_P3DJOIN_ENTRIES
        && (crc32c::crc32c(payload) != ext.seq_offsets_crc32c
            || !slice.windows(2).all(|w| w[0] <= w[1]))
    {
        return None;
    }
    Some((Some((cur, len)), next_cur))
}

#[derive(Copy, Clone)]
struct MultiChainSlabSpan {
    seq_ids_offset: usize,
    counts_offset: usize,
    len: usize,
}

fn parse_v9_multi_chain(
    buf: &[u8],
    ext: &RawP3dJoinV9ExtHeader,
    cur: usize,
    pvault_num_seqs: u64,
    entries_count: u64,
) -> Option<(Option<MultiChainSlabSpan>, usize)> {
    let mc_count = ext.multi_chain_count as usize;
    if (ext.multi_chain_offset != 0) != (mc_count > 0) {
        return None;
    }
    if mc_count == 0 {
        return (ext.multi_chain_crc32c == 0).then_some((None, cur));
    }
    if u64::from(ext.multi_chain_count) > entries_count / 2
        || usize::try_from(ext.multi_chain_offset).ok()? != cur
    {
        return None;
    }
    let arr_bytes = mc_count.checked_mul(4)?;
    let arr_aligned = align_up_64(arr_bytes)?;
    let seq_ids_start = cur;
    let seq_ids_end = seq_ids_start.checked_add(arr_bytes)?;
    let counts_start = seq_ids_start.checked_add(arr_aligned)?;
    let counts_end = counts_start.checked_add(arr_bytes)?;
    let next_cur = counts_start.checked_add(arr_aligned)?;
    let full_slab = buf.get(seq_ids_start..next_cur)?;
    if !is_all_zero(buf.get(seq_ids_end..counts_start)?)
        || !is_all_zero(buf.get(counts_end..next_cur)?)
    {
        return None;
    }
    let seq_ids: &[u32] = bytemuck::try_cast_slice(buf.get(seq_ids_start..seq_ids_end)?).ok()?;
    let counts: &[u32] = bytemuck::try_cast_slice(buf.get(counts_start..counts_end)?).ok()?;
    if mc_count <= MAX_FULL_VALIDATE_P3DJOIN_ENTRIES {
        if crc32c::crc32c(full_slab) != ext.multi_chain_crc32c {
            return None;
        }
        let mut prev_sid: Option<u32> = None;
        let mut sum_counts = 0u64;
        for (&sid, &cnt) in seq_ids.iter().zip(counts.iter()) {
            if u64::from(sid) >= pvault_num_seqs || cnt < 2 {
                return None;
            }
            if let Some(prev) = prev_sid
                && sid <= prev
            {
                return None;
            }
            prev_sid = Some(sid);
            sum_counts = sum_counts.checked_add(u64::from(cnt))?;
        }
        if sum_counts > entries_count {
            return None;
        }
    } else {
        let last = mc_count - 1;
        if seq_ids[0] >= seq_ids[last]
            || u64::from(seq_ids[last]) >= pvault_num_seqs
            || counts[0] < 2
            || counts[last] < 2
            || u64::from(counts[0]) > entries_count
            || u64::from(counts[last]) > entries_count
        {
            return None;
        }
    }
    Some((
        Some(MultiChainSlabSpan {
            seq_ids_offset: seq_ids_start,
            counts_offset: counts_start,
            len: mc_count,
        }),
        next_cur,
    ))
}

fn parse_v9_slice_summaries(
    buf: &[u8],
    ext: &RawP3dJoinV9ExtHeader,
    cur: usize,
    entries_count: usize,
) -> Option<(Option<(usize, usize)>, usize)> {
    if ext.slice_summary_offset == 0 {
        return (ext.slice_summary_crc32c == 0).then_some((None, cur));
    }
    if entries_count == 0 || usize::try_from(ext.slice_summary_offset).ok()? != cur {
        return None;
    }
    let byte_len = entries_count.checked_mul(core::mem::size_of::<RawSlice3dSummary>())?;
    let end = cur.checked_add(byte_len)?;
    let next_cur = align_up_64(end)?;
    let payload = buf.get(cur..end)?;
    let pad = buf.get(end..next_cur)?;
    if !is_all_zero(pad) {
        return None;
    }
    let summaries: &[RawSlice3dSummary] = bytemuck::try_cast_slice(payload).ok()?;
    if summaries.len() <= MAX_FULL_VALIDATE_P3DJOIN_ENTRIES {
        if crc32c::crc32c(payload) != ext.slice_summary_crc32c
            || !summaries.iter().all(|s| s.is_valid())
        {
            return None;
        }
    } else if !summaries[0].is_valid() || !summaries[summaries.len() - 1].is_valid() {
        return None;
    }
    Some((Some((cur, entries_count)), next_cur))
}

fn write_padded_64(writer: &mut impl Write, bytes: &[u8]) -> std::io::Result<usize> {
    writer.write_all(bytes)?;
    let aligned = align_up_64(bytes.len()).unwrap_or(bytes.len());
    let pad = aligned.saturating_sub(bytes.len());
    if pad > 0 {
        let zeros = [0u8; 64];
        writer.write_all(&zeros[..pad])?;
    }
    Ok(aligned)
}

fn multi_chain_slab_crc32c(seq_ids: &[u32], counts: &[u32]) -> u32 {
    let seq_bytes: &[u8] = bytemuck::cast_slice(seq_ids);
    let cnt_bytes: &[u8] = bytemuck::cast_slice(counts);
    let aligned = align_up_64(seq_bytes.len()).unwrap_or(seq_bytes.len());
    let pad = aligned.saturating_sub(seq_bytes.len());
    let zeros = [0u8; 64];
    let mut crc = crc32c::crc32c(seq_bytes);
    if pad > 0 {
        crc = crc32c::crc32c_append(crc, &zeros[..pad]);
    }
    crc = crc32c::crc32c_append(crc, cnt_bytes);
    if pad > 0 {
        crc = crc32c::crc32c_append(crc, &zeros[..pad]);
    }
    crc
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
    /// Optional dense CSR offset table `[u32; pvault_num_seqs + 1]` (persisted in v9 when
    /// `pvault_num_seqs <= MAX_DENSE_SEQ_OFFSET_SEQS`) for `~1 ns` $O(1)$ `chain_count(seq_id)`.
    pub seq_to_chain_offsets: Option<P3dSeqToChainOffsets>,
    /// Optional compact sparse multi-chain table (`seq_ids`, `counts` for all `seq_id`s with `chain_count >= 2`).
    pub multi_chain_counts: Option<P3dMultiChainCounts>,
    /// Optional slice-local 3D summaries `[RawSlice3dSummary; entries_count]` (populated exclusively on
    /// `VaultEntityKind::DomainSlice` vaults in `.p3djoin` v9; `None` on `FullLengthProtein` and legacy `v8`).
    pub slice_summaries: Option<P3dSliceSummaries>,
}

impl P3dJoinIndex {
    /// Returns the number of certified `.p3d` chains joined to `seq_id` in $O(1)$ (dense CSR offsets
    /// or single-chain fast path) or $O(\log M)$ L2-resident binary search on `multi_chain_counts`
    /// (`INV-P3DJOIN-V9-FAST-OPEN-AND-BOUNDED-2`). Returns `0` if unmapped or out of bounds.
    #[inline]
    #[must_use]
    pub fn chain_count(&self, seq_id: SeqId) -> u32 {
        let raw_id = seq_id.get();
        if let Some(offsets) = self.seq_to_chain_offsets.as_deref() {
            let idx = raw_id as usize;
            return match (offsets.get(idx), offsets.get(idx.wrapping_add(1))) {
                (Some(&start), Some(&end)) => end.saturating_sub(start),
                _ => 0,
            };
        }
        if !self.acc_matches.contains(raw_id) {
            return 0;
        }
        if !self.has_multi_chain_seqs {
            return 1;
        }
        if let Some(ref mc) = self.multi_chain_counts {
            return mc.lookup_count(raw_id).unwrap_or(1);
        }
        let start = self.seq_to_chain.partition_point_seq_id(raw_id);
        let mut count = 0u32;
        match self.seq_to_chain.view() {
            P3dJoinEntriesView::Decoded(entries) => {
                for entry in &entries[start..] {
                    if entry.pvault_seq_id != raw_id {
                        break;
                    }
                    count = count.saturating_add(1);
                }
            }
            P3dJoinEntriesView::RawChunks(chunks) => {
                for &chunk in &chunks[start..] {
                    if P3dJoinEntry::seq_id_from_le_chunk(chunk) != raw_id {
                        break;
                    }
                    count = count.saturating_add(1);
                }
            }
        }
        count
    }

    /// Returns the zero-copy dense `seq_to_chain_offsets` slice (`[u32; pvault_num_seqs + 1]`), if present.
    #[inline]
    #[must_use]
    pub fn seq_to_chain_offsets(&self) -> Option<&[u32]> {
        self.seq_to_chain_offsets
            .as_ref()
            .map(P3dSeqToChainOffsets::as_slice)
    }

    /// Returns the zero-copy sparse multi-chain `(seq_ids, counts)` slices (`chain_count >= 2`), if present.
    #[inline]
    #[must_use]
    pub fn multi_chain_entries(&self) -> Option<(&[u32], &[u32])> {
        self.multi_chain_counts
            .as_ref()
            .map(P3dMultiChainCounts::entries)
    }

    /// Returns the zero-copy `[RawSlice3dSummary; entries_count]` slice (`DomainSlice` v9 sidecars only).
    #[inline]
    #[must_use]
    pub fn slice_summaries(&self) -> Option<&[RawSlice3dSummary]> {
        self.slice_summaries
            .as_ref()
            .map(P3dSliceSummaries::as_slice)
    }

    /// Returns the slice-local [`RawSlice3dSummary`] for entry `entry_idx` in $O(1)$ (`DomainSlice` v9 sidecars only).
    #[inline]
    #[must_use]
    pub fn slice_summary_at(&self, entry_idx: usize) -> Option<RawSlice3dSummary> {
        self.slice_summaries.as_ref().and_then(|s| s.get(entry_idx))
    }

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

fn try_load_p3djoin_v8(
    buf: Mmap,
    hdr: &RawP3dJoinHeader,
    stamp: &P3dJoinParentStamp,
) -> Option<P3dJoinIndex> {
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
            P3dJoinEntries::from_mmap(Arc::clone(&mmap), 64, entries_count)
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
        seq_to_chain_offsets: None,
        multi_chain_counts: None,
        slice_summaries: None,
    })
}

fn try_load_p3djoin_v9(
    buf: Mmap,
    hdr: &RawP3dJoinHeader,
    stamp: &P3dJoinParentStamp,
) -> Option<P3dJoinIndex> {
    if buf.len() < 128 {
        return None;
    }
    let ext: RawP3dJoinV9ExtHeader = bytemuck::pod_read_unaligned(&buf[64..128]);
    if ext.reserved != [0u8; 16] || ext.ext_header_crc32c != crc32c::crc32c(&buf[64..124]) {
        return None;
    }

    let entries_count = usize::try_from(hdr.entries_count).ok()?;
    let p3d_num_chains = usize::try_from(hdr.p3d_num_chains).ok()?;
    let pvault_num_seqs = usize::try_from(hdr.pvault_num_seqs).ok()?;
    let entries_end = 128usize.checked_add(entries_count.checked_mul(16)?)?;
    let chain_to_seq_offset = align_up_64(entries_end)?;
    if !is_all_zero(buf.get(entries_end..chain_to_seq_offset)?) {
        return None;
    }
    let chain_to_seq_end = chain_to_seq_offset.checked_add(p3d_num_chains.checked_mul(4)?)?;
    let cur_after_c2s = align_up_64(chain_to_seq_end)?;
    if !is_all_zero(buf.get(chain_to_seq_end..cur_after_c2s)?) {
        return None;
    }
    let chain_to_seq_slice: &[u32] =
        bytemuck::try_cast_slice(buf.get(chain_to_seq_offset..chain_to_seq_end)?).ok()?;
    if !validate_chain_to_seq_slice(chain_to_seq_slice, stamp.pvault_num_seqs) {
        return None;
    }

    let (seq_off_span, cur) = parse_v9_seq_offsets(
        &buf,
        &ext,
        cur_after_c2s,
        pvault_num_seqs,
        hdr.entries_count,
    )?;
    let (mc_span, cur) =
        parse_v9_multi_chain(&buf, &ext, cur, stamp.pvault_num_seqs, hdr.entries_count)?;
    let (slice_span, bitmaps_offset) = parse_v9_slice_summaries(&buf, &ext, cur, entries_count)?;

    let bitmaps_byte_len = ext.bitmaps_byte_len as usize;
    if bitmaps_offset.checked_add(bitmaps_byte_len)? != buf.len() {
        return None;
    }
    let bitmap_bytes = &buf[bitmaps_offset..];
    if crc32c::crc32c(bitmap_bytes) != hdr.bitmap_crc32c {
        return None;
    }
    let (acc_matches, clusters_with_3d) = deserialize_dual_p3djoin_bitmaps(bitmap_bytes)?;
    let has_multi_chain_seqs = hdr.entries_count > acc_matches.len();
    if (ext.multi_chain_count > 0) != has_multi_chain_seqs {
        return None;
    }
    let validated = validate_p3djoin_entries(&buf[128..entries_end], hdr.entries_crc32c, stamp)?;

    let mmap = Arc::new(buf);
    pvault_storage::backend::advise_hugepage_mmap_span(&mmap, 0, bitmaps_offset);
    let seq_to_chain = match validated {
        ValidatedP3dJoinEntries::SmallDecoded(boxed) => P3dJoinEntries::from_boxed(boxed),
        ValidatedP3dJoinEntries::LargeMmapBoundsVerified => {
            P3dJoinEntries::from_mmap(Arc::clone(&mmap), 128, entries_count)
        }
    };
    let chain_to_seq_id =
        P3dChainToSeqMap::from_mmap(Arc::clone(&mmap), chain_to_seq_offset, p3d_num_chains);
    let seq_to_chain_offsets =
        seq_off_span.map(|(off, len)| P3dSeqToChainOffsets::from_mmap(Arc::clone(&mmap), off, len));
    let multi_chain_counts = mc_span.map(|mc| {
        P3dMultiChainCounts::from_mmap(
            Arc::clone(&mmap),
            mc.seq_ids_offset,
            mc.counts_offset,
            mc.len,
        )
    });
    let slice_summaries =
        slice_span.map(|(off, len)| P3dSliceSummaries::from_mmap(Arc::clone(&mmap), off, len));
    Some(P3dJoinIndex {
        acc_matches,
        clusters_with_3d,
        seq_to_chain,
        chain_to_seq_id,
        has_multi_chain_seqs,
        seq_to_chain_offsets,
        multi_chain_counts,
        slice_summaries,
    })
}

/// Attempts to load and validate a cached [`P3dJoinIndex`] from `<vault>.p3djoin`
/// (`INV-P3DJOIN-MMAP-AND-UNCHECKED-ROARING`, `INV-P3DJOIN-MMAP-ZEROCOPY-ENTRIES`, `INV-P3DJOIN-BIDIRECTIONAL`).
/// Accepts both `v9` (`P3D_JOIN_VERSION`) and legacy `v8` (`P3D_JOIN_LEGACY_V8_VERSION`, read-only
/// with `slice_summaries() == None`). Returns `None` if the sidecar does not exist, fails CRC32C
/// validation, or does not match `stamp`.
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
    if hdr.magic != P3D_JOIN_MAGIC
        || (hdr.version != P3D_JOIN_VERSION && hdr.version != P3D_JOIN_LEGACY_V8_VERSION)
    {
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

    if hdr.version == P3D_JOIN_LEGACY_V8_VERSION {
        try_load_p3djoin_v8(buf, &hdr, stamp)
    } else {
        try_load_p3djoin_v9(buf, &hdr, stamp)
    }
}

fn serialize_join_entries_bytes(seq_to_chain: &P3dJoinEntries) -> Vec<u8> {
    let mut entries_bytes = Vec::with_capacity(seq_to_chain.len().saturating_mul(16));
    match seq_to_chain.view() {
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
    entries_bytes
}

struct V9PreparedSlices<'a> {
    entries_bytes: &'a [u8],
    chain_to_seq_bytes: &'a [u8],
    seq_offsets: Option<&'a [u32]>,
    multi_chain: Option<(&'a [u32], &'a [u32])>,
    slice_summaries: Option<&'a [RawSlice3dSummary]>,
    bitmap_bytes: &'a [u8],
    entries_count: usize,
}

fn build_v9_headers(
    stamp: &P3dJoinParentStamp,
    slices: &V9PreparedSlices<'_>,
) -> std::io::Result<(RawP3dJoinHeader, RawP3dJoinV9ExtHeader, u64)> {
    let bitmaps_byte_len = u32::try_from(slices.bitmap_bytes.len()).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "Dual RoaringBitmap payload exceeds u32::MAX bytes",
        )
    })?;
    let mut cur = 128usize;
    cur = cur.saturating_add(
        align_up_64(slices.entries_bytes.len()).unwrap_or(slices.entries_bytes.len()),
    );
    cur = cur.saturating_add(
        align_up_64(slices.chain_to_seq_bytes.len()).unwrap_or(slices.chain_to_seq_bytes.len()),
    );

    let (seq_offsets_offset, seq_offsets_crc32c) = if let Some(s) = slices.seq_offsets {
        let off = cur as u64;
        let bytes: &[u8] = bytemuck::cast_slice(s);
        let crc = crc32c::crc32c(bytes);
        cur = cur.saturating_add(align_up_64(bytes.len()).unwrap_or(bytes.len()));
        (off, crc)
    } else {
        (0, 0)
    };

    let (multi_chain_offset, multi_chain_count, multi_chain_crc32c) =
        if let Some((sids, cnts)) = slices.multi_chain {
            let count_u32 = u32::try_from(sids.len()).map_err(|_| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "multi_chain_count exceeds u32::MAX",
                )
            })?;
            let off = cur as u64;
            let crc = multi_chain_slab_crc32c(sids, cnts);
            let arr_aligned = align_up_64(sids.len() * 4).unwrap_or(sids.len() * 4);
            cur = cur.saturating_add(arr_aligned.saturating_mul(2));
            (off, count_u32, crc)
        } else {
            (0, 0, 0)
        };

    let (slice_summary_offset, slice_summary_crc32c) = if let Some(s) = slices.slice_summaries {
        let off = cur as u64;
        let bytes: &[u8] = bytemuck::cast_slice(s);
        let crc = crc32c::crc32c(bytes);
        cur = cur.saturating_add(align_up_64(bytes.len()).unwrap_or(bytes.len()));
        (off, crc)
    } else {
        (0, 0)
    };
    let total_bytes = (cur.saturating_add(slices.bitmap_bytes.len())) as u64;

    let mut hdr = RawP3dJoinHeader {
        magic: P3D_JOIN_MAGIC,
        version: P3D_JOIN_VERSION,
        pvault_header_crc32c: stamp.pvault_header_crc32c,
        pvault_metadata_crc32c: stamp.pvault_metadata_crc32c,
        p3d_header_crc32c: stamp.p3d_header_crc32c,
        p3d_metadata_crc32c: stamp.p3d_metadata_crc32c,
        entries_crc32c: crc32c::crc32c(slices.entries_bytes),
        pvault_num_seqs: stamp.pvault_num_seqs,
        p3d_num_chains: stamp.p3d_num_chains,
        entries_count: slices.entries_count as u64,
        bitmap_crc32c: crc32c::crc32c(slices.bitmap_bytes),
        header_crc32c: 0,
    };
    hdr.header_crc32c = crc32c::crc32c(&bytemuck::bytes_of(&hdr)[..60]);

    let mut ext = RawP3dJoinV9ExtHeader {
        slice_summary_offset,
        slice_summary_crc32c,
        multi_chain_count,
        multi_chain_offset,
        multi_chain_crc32c,
        bitmaps_byte_len,
        seq_offsets_offset,
        seq_offsets_crc32c,
        reserved: [0u8; 16],
        ext_header_crc32c: 0,
    };
    ext.ext_header_crc32c = crc32c::crc32c(&bytemuck::bytes_of(&ext)[..60]);
    Ok((hdr, ext, total_bytes))
}

fn write_v9_sidecar_payload(
    tmp_path: &Path,
    stamp: &P3dJoinParentStamp,
    join_idx: &P3dJoinIndex,
) -> std::io::Result<u64> {
    let bitmap_bytes =
        serialize_dual_p3djoin_bitmaps(&join_idx.acc_matches, &join_idx.clusters_with_3d)?;
    let entries_bytes = serialize_join_entries_bytes(&join_idx.seq_to_chain);
    let entries_count = join_idx.seq_to_chain.len();
    let chain_to_seq_bytes: &[u8] = bytemuck::cast_slice(join_idx.chain_to_seq_id.as_slice());

    let computed_mc = if join_idx.multi_chain_counts.is_none()
        && (entries_count as u64) > join_idx.acc_matches.len()
    {
        build_multi_chain_counts(&join_idx.seq_to_chain)
    } else {
        None
    };
    let effective_mc = join_idx
        .multi_chain_counts
        .as_ref()
        .or(computed_mc.as_ref());

    let slices = V9PreparedSlices {
        entries_bytes: &entries_bytes,
        chain_to_seq_bytes,
        seq_offsets: join_idx.seq_to_chain_offsets().filter(|s| {
            usize::try_from(stamp.pvault_num_seqs)
                .ok()
                .and_then(|n| n.checked_add(1))
                == Some(s.len())
                && u32::try_from(entries_count).is_ok()
        }),
        multi_chain: effective_mc.map(P3dMultiChainCounts::entries),
        slice_summaries: join_idx
            .slice_summaries()
            .filter(|s| !s.is_empty() && s.len() == entries_count),
        bitmap_bytes: &bitmap_bytes,
        entries_count,
    };
    let (hdr, ext, total_bytes) = build_v9_headers(stamp, &slices)?;

    let tmp_file = File::create(tmp_path)?;
    let mut writer = BufWriter::with_capacity(256 * 1024, tmp_file);
    writer.write_all(bytemuck::bytes_of(&hdr))?;
    writer.write_all(bytemuck::bytes_of(&ext))?;
    write_padded_64(&mut writer, slices.entries_bytes)?;
    write_padded_64(&mut writer, slices.chain_to_seq_bytes)?;
    if let Some(s) = slices.seq_offsets {
        write_padded_64(&mut writer, bytemuck::cast_slice(s))?;
    }
    if let Some((sids, cnts)) = slices.multi_chain {
        write_padded_64(&mut writer, bytemuck::cast_slice(sids))?;
        write_padded_64(&mut writer, bytemuck::cast_slice(cnts))?;
    }
    if let Some(s) = slices.slice_summaries {
        write_padded_64(&mut writer, bytemuck::cast_slice(s))?;
    }
    writer.write_all(slices.bitmap_bytes)?;
    writer.flush()?;
    let flushed_file = writer
        .into_inner()
        .map_err(std::io::IntoInnerError::into_error)?;
    flushed_file.sync_all()?;
    Ok(total_bytes)
}

/// Atomically persists a [`P3dJoinIndex`] (`P3D_JOIN_VERSION == 9`) to `<vault>.p3djoin` via
/// `<vault>.p3djoin.tmp.<pid>.<nonce>`, `BufWriter::flush()`, `File::sync_all()`,
/// `std::fs::rename`, and `sync_parent_dir` (`INV-PVAULT-DEPLOY-3`, `INV-P3DJOIN-SERVER-FAILFAST-3`).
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

    let write_res = write_v9_sidecar_payload(&tmp_path, stamp, join_idx).and_then(|total_bytes| {
        std::fs::rename(&tmp_path, sidecar_path)?;
        pvault_storage::spool::sync_parent_dir(sidecar_path);
        Ok(total_bytes)
    });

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

    fn make_test_join_index(
        acc_matches: RoaringBitmap,
        clusters_with_3d: RoaringBitmap,
        seq_to_chain_vec: Vec<P3dJoinEntry>,
        chain_to_seq_vec: Vec<u32>,
        pvault_num_seqs: usize,
        has_multi_chain_seqs: bool,
    ) -> P3dJoinIndex {
        let seq_to_chain_offsets = build_seq_to_chain_offsets(pvault_num_seqs, &seq_to_chain_vec);
        let seq_to_chain = P3dJoinEntries::from_boxed(seq_to_chain_vec.into_boxed_slice());
        let multi_chain_counts = if has_multi_chain_seqs {
            build_multi_chain_counts(&seq_to_chain)
        } else {
            None
        };
        P3dJoinIndex {
            acc_matches,
            clusters_with_3d,
            seq_to_chain,
            chain_to_seq_id: P3dChainToSeqMap::from_boxed(chain_to_seq_vec.into_boxed_slice()),
            has_multi_chain_seqs,
            seq_to_chain_offsets,
            multi_chain_counts,
            slice_summaries: None,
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

        let idx_1to1 = make_test_join_index(
            acc_matches.clone(),
            clusters_with_3d.clone(),
            seq_to_chain.clone(),
            chain_to_seq.clone(),
            usize::try_from(stamp.pvault_num_seqs).expect("fits"),
            false,
        );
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
        let idx_multi = make_test_join_index(
            acc_matches,
            clusters_with_3d,
            seq_to_chain,
            chain_to_seq,
            usize::try_from(stamp.pvault_num_seqs).expect("fits"),
            true,
        );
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

    fn write_synthetic_legacy_v8(
        path: &Path,
        stamp: &P3dJoinParentStamp,
        entries: &[P3dJoinEntry],
        chain_to_seq: &[u32],
        acc_matches: &RoaringBitmap,
        clusters_with_3d: &RoaringBitmap,
    ) {
        let bitmap_bytes = serialize_dual_p3djoin_bitmaps(acc_matches, clusters_with_3d).unwrap();
        let mut entries_bytes = Vec::with_capacity(entries.len() * 16);
        for e in entries {
            entries_bytes.extend_from_slice(&e.to_le_bytes());
        }
        let entries_end = 64 + entries_bytes.len();
        let c2s_off = align_up_64(entries_end).unwrap();
        let pad_len = c2s_off - entries_end;
        let mut hdr = RawP3dJoinHeader {
            magic: P3D_JOIN_MAGIC,
            version: P3D_JOIN_LEGACY_V8_VERSION,
            pvault_header_crc32c: stamp.pvault_header_crc32c,
            pvault_metadata_crc32c: stamp.pvault_metadata_crc32c,
            p3d_header_crc32c: stamp.p3d_header_crc32c,
            p3d_metadata_crc32c: stamp.p3d_metadata_crc32c,
            entries_crc32c: crc32c::crc32c(&entries_bytes),
            pvault_num_seqs: stamp.pvault_num_seqs,
            p3d_num_chains: stamp.p3d_num_chains,
            entries_count: entries.len() as u64,
            bitmap_crc32c: crc32c::crc32c(&bitmap_bytes),
            header_crc32c: 0,
        };
        hdr.header_crc32c = crc32c::crc32c(&bytemuck::bytes_of(&hdr)[..60]);
        let mut out = Vec::new();
        out.extend_from_slice(bytemuck::bytes_of(&hdr));
        out.extend_from_slice(&entries_bytes);
        out.resize(out.len() + pad_len, 0);
        out.extend_from_slice(bytemuck::cast_slice(chain_to_seq));
        out.extend_from_slice(&bitmap_bytes);
        std::fs::write(path, out).unwrap();
    }

    #[test]
    fn test_p3djoin_v9_chain_count_dense_sparse_and_v8_compat() {
        let dir = tempfile::tempdir().unwrap();
        let stamp = dummy_stamp(6, 10);
        // seq 0 -> 0 chains, seq 1 -> 1 chain, seq 2 -> 3 chains, seq 3 -> 0, seq 4 -> 2 chains, seq 5 -> 0
        let entries = vec![
            P3dJoinEntry::anchored(1, P3dChainId::new(0).unwrap(), 0, 50),
            P3dJoinEntry::anchored(2, P3dChainId::new(1).unwrap(), 0, 50),
            P3dJoinEntry::anchored(2, P3dChainId::new(2).unwrap(), 0, 50),
            P3dJoinEntry::anchored(2, P3dChainId::new(3).unwrap(), 0, 50),
            P3dJoinEntry::anchored(4, P3dChainId::new(4).unwrap(), 0, 50),
            P3dJoinEntry::anchored(4, P3dChainId::new(5).unwrap(), 0, 50),
        ];
        let mut acc_matches = RoaringBitmap::new();
        for s in [1u32, 2, 4] {
            acc_matches.insert(s);
        }
        let mut clusters_with_3d = RoaringBitmap::new();
        clusters_with_3d.insert(0);
        let mut chain_to_seq = vec![u32::MAX; 10];
        chain_to_seq[0] = 1;
        chain_to_seq[1] = 2;
        chain_to_seq[2] = 2;
        chain_to_seq[3] = 2;
        chain_to_seq[4] = 4;
        chain_to_seq[5] = 4;

        let check_counts = |idx: &P3dJoinIndex| {
            let expected = [
                (0u32, 0u32),
                (1, 1),
                (2, 3),
                (3, 0),
                (4, 2),
                (5, 0),
                (999, 0),
            ];
            for (sid, exp) in expected {
                assert_eq!(idx.chain_count(SeqId::new(sid).unwrap()), exp, "sid={sid}");
            }
        };

        // 1. v9 with dense seq_to_chain_offsets + sparse multi_chain_counts
        let idx_dense = make_test_join_index(
            acc_matches.clone(),
            clusters_with_3d.clone(),
            entries.clone(),
            chain_to_seq.clone(),
            6,
            true,
        );
        let p_dense = dir.path().join("dense.p3djoin");
        save_p3djoin_sidecar(&p_dense, &stamp, &idx_dense).unwrap();
        let loaded_dense = try_load_p3djoin_sidecar(&p_dense, &stamp).expect("load dense v9");
        assert_eq!(
            loaded_dense.seq_to_chain_offsets(),
            Some(&[0, 0, 1, 4, 4, 6, 6][..])
        );
        assert_eq!(
            loaded_dense.multi_chain_entries(),
            Some((&[2u32, 4][..], &[3u32, 2][..]))
        );
        assert!(loaded_dense.slice_summaries().is_none());
        check_counts(&loaded_dense);

        // 2. v9 with elided dense seq_to_chain_offsets (models uniref30/pfam_a) -> sparse multi_chain path
        let mut idx_sparse = make_test_join_index(
            acc_matches.clone(),
            clusters_with_3d.clone(),
            entries.clone(),
            chain_to_seq.clone(),
            6,
            true,
        );
        idx_sparse.seq_to_chain_offsets = None;
        let p_sparse = dir.path().join("sparse.p3djoin");
        save_p3djoin_sidecar(&p_sparse, &stamp, &idx_sparse).unwrap();
        let loaded_sparse = try_load_p3djoin_sidecar(&p_sparse, &stamp).expect("load sparse v9");
        assert!(loaded_sparse.seq_to_chain_offsets().is_none());
        assert_eq!(
            loaded_sparse.multi_chain_entries(),
            Some((&[2u32, 4][..], &[3u32, 2][..]))
        );
        check_counts(&loaded_sparse);

        // 3. Synthetic legacy v8 file -> read-only compat with slice_summaries() == None and accurate chain_count
        let p_v8 = dir.path().join("legacy_v8.p3djoin");
        write_synthetic_legacy_v8(
            &p_v8,
            &stamp,
            &entries,
            &chain_to_seq,
            &acc_matches,
            &clusters_with_3d,
        );
        let loaded_v8 = try_load_p3djoin_sidecar(&p_v8, &stamp).expect("load legacy v8");
        assert!(loaded_v8.slice_summaries().is_none());
        assert!(loaded_v8.seq_to_chain_offsets().is_none());
        assert!(loaded_v8.multi_chain_entries().is_none());
        check_counts(&loaded_v8);
    }

    #[test]
    fn test_raw_slice_3d_summary_validity_and_dequantizers() {
        let pred = RawSlice3dSummary {
            helix_pct_q: 20,
            sheet_pct_q: 150,
            coil_pct_q: 30,
            mean_plddt_u8: 88,
            min_plddt_u8: 64,
            mean_bfactor_half_u8: 0,
            max_bfactor_half_u8: 0,
            flags: SLICE_FLAG_HAS_DSSP | SLICE_FLAG_HAS_QUALITY,
        };
        assert!(pred.is_valid());
        assert_eq!(pred.helix_pct(), Some(10.0));
        assert_eq!(pred.sheet_pct(), Some(75.0));
        assert_eq!(pred.coil_pct(), Some(15.0));
        assert_eq!(pred.mean_plddt(), Some(88));
        assert_eq!(pred.min_plddt(), Some(64));
        assert_eq!(pred.mean_bfactor(), None);
        assert_eq!(pred.max_bfactor(), None);

        let exp = RawSlice3dSummary {
            helix_pct_q: 0,
            sheet_pct_q: 180,
            coil_pct_q: 20,
            mean_plddt_u8: SLICE_PLDDT_UNAVAILABLE,
            min_plddt_u8: SLICE_PLDDT_UNAVAILABLE,
            mean_bfactor_half_u8: 96,
            max_bfactor_half_u8: 140,
            flags: SLICE_FLAG_HAS_DSSP | SLICE_FLAG_HAS_QUALITY,
        };
        assert!(exp.is_valid());
        assert_eq!(exp.mean_bfactor(), Some(48.0));
        assert_eq!(exp.max_bfactor(), Some(70.0));
        assert_eq!(exp.mean_plddt(), None);
        assert!(RawSlice3dSummary::UNAVAILABLE.is_valid());

        // Invalid summaries: mixed modality, out-of-range SS, out-of-range pLDDT, reserved flag bit
        let mut mixed = pred;
        mixed.mean_bfactor_half_u8 = 40;
        mixed.max_bfactor_half_u8 = 60;
        assert!(!mixed.is_valid());
        let mut bad_ss = pred;
        bad_ss.helix_pct_q = 201;
        assert!(!bad_ss.is_valid());
        let mut bad_plddt = pred;
        bad_plddt.mean_plddt_u8 = 101;
        assert!(!bad_plddt.is_valid());
        let mut bad_flag = pred;
        bad_flag.flags |= 0x04;
        assert!(!bad_flag.is_valid());
    }

    #[test]
    fn test_p3djoin_v9_slice_summary_roundtrip_and_corrupt_rejection() {
        let pred = RawSlice3dSummary {
            helix_pct_q: 20,
            sheet_pct_q: 150,
            coil_pct_q: 30,
            mean_plddt_u8: 88,
            min_plddt_u8: 64,
            mean_bfactor_half_u8: 0,
            max_bfactor_half_u8: 0,
            flags: SLICE_FLAG_HAS_DSSP | SLICE_FLAG_HAS_QUALITY,
        };
        let exp = RawSlice3dSummary {
            helix_pct_q: 0,
            sheet_pct_q: 180,
            coil_pct_q: 20,
            mean_plddt_u8: SLICE_PLDDT_UNAVAILABLE,
            min_plddt_u8: SLICE_PLDDT_UNAVAILABLE,
            mean_bfactor_half_u8: 96,
            max_bfactor_half_u8: 140,
            flags: SLICE_FLAG_HAS_DSSP | SLICE_FLAG_HAS_QUALITY,
        };
        let mut mixed = pred;
        mixed.mean_bfactor_half_u8 = 40;
        mixed.max_bfactor_half_u8 = 60;

        // Save valid v9 with slice summaries, then verify corruption rejections fail closed
        let dir = tempfile::tempdir().unwrap();
        let stamp = dummy_stamp(2, 2);
        let entries = vec![
            P3dJoinEntry::anchored(0, P3dChainId::new(0).unwrap(), 0, 46),
            P3dJoinEntry::anchored(1, P3dChainId::new(1).unwrap(), 0, 46),
        ];
        let mut acc_matches = RoaringBitmap::new();
        acc_matches.insert(0);
        acc_matches.insert(1);
        let mut clusters = RoaringBitmap::new();
        clusters.insert(0);
        let mut idx = make_test_join_index(acc_matches, clusters, entries, vec![0, 1], 2, false);
        idx.slice_summaries = Some(P3dSliceSummaries::from_boxed(
            vec![pred, exp].into_boxed_slice(),
        ));
        let p = dir.path().join("slices.p3djoin");
        save_p3djoin_sidecar(&p, &stamp, &idx).unwrap();
        let loaded = try_load_p3djoin_sidecar(&p, &stamp).expect("valid v9 with slice summaries");
        assert_eq!(loaded.slice_summary_at(0), Some(pred));
        assert_eq!(loaded.slice_summary_at(1), Some(exp));
        assert_eq!(loaded.slice_summary_at(2), None);

        let orig = std::fs::read(&p).unwrap();
        // (a) Bad ext_header_crc32c
        let mut bad_ext_crc = orig.clone();
        bad_ext_crc[124] ^= 0xFF;
        let p_bad = dir.path().join("bad.p3djoin");
        std::fs::write(&p_bad, &bad_ext_crc).unwrap();
        assert!(try_load_p3djoin_sidecar(&p_bad, &stamp).is_none());

        // (b) Non-zero reserved byte in ext header (re-CRC'd)
        let mut bad_res = orig.clone();
        bad_res[64 + 44] = 1;
        let crc = crc32c::crc32c(&bad_res[64..124]);
        bad_res[124..128].copy_from_slice(&crc.to_le_bytes());
        std::fs::write(&p_bad, &bad_res).unwrap();
        assert!(try_load_p3djoin_sidecar(&p_bad, &stamp).is_none());

        // (c) Trailing extra byte past bitmaps_offset + bitmaps_byte_len
        let mut trailing = orig.clone();
        trailing.push(0);
        std::fs::write(&p_bad, &trailing).unwrap();
        assert!(try_load_p3djoin_sidecar(&p_bad, &stamp).is_none());

        // (d) Invalid RawSlice3dSummary (mixed modality, valid CRCs)
        let mut bad_slice = orig;
        let mut ext: RawP3dJoinV9ExtHeader = bytemuck::pod_read_unaligned(&bad_slice[64..128]);
        let s_off = usize::try_from(ext.slice_summary_offset).unwrap();
        bad_slice[s_off..s_off + 8].copy_from_slice(bytemuck::bytes_of(&mixed));
        ext.slice_summary_crc32c = crc32c::crc32c(&bad_slice[s_off..s_off + 16]);
        ext.ext_header_crc32c = crc32c::crc32c(&bytemuck::bytes_of(&ext)[..60]);
        bad_slice[64..128].copy_from_slice(bytemuck::bytes_of(&ext));
        std::fs::write(&p_bad, &bad_slice).unwrap();
        assert!(try_load_p3djoin_sidecar(&p_bad, &stamp).is_none());
    }
}
