//! Zero-Copy Section Views (`ClusterDirView`, `SeqDirView`, `BiophysIndexView`, `PinnedIndexView`)
//! & Sequential Member Cursor (`pvault_storage::format::views`).

use super::envelope::{
    BiophysSchemaPolicy, CACHE_LINE_ALIGN, ENT_CHECKPOINT_STRIDE,
    HEADER_FLAG_HAS_LARGE_MEMBER_DELTAS, HEADER_PAGE_BYTES, IntegrityPolicy, LargeDeltaEscapeEntry,
    RawHeader, RawLargeDeltaEscapeHeader, align_up, compute_header_crc32c, slice_validated_section,
    validate_section0_provenance_block,
};
use crate::syncmer_index::SyncmerIndexView;
use pvault_core::biophysics::SoaBiophysView;
use pvault_core::types::{
    CANONICAL_SEQ_CHECKPOINT_STRIDE, CURRENT_BIOPHYS_ALGO_FINGERPRINT, ClusterBiophysZone,
    ClusterDeltaOffset, ClusterId, ClusterMemberRole, DELTA_CHECKPOINT_STRIDE,
    LARGE_MEMBER_DELTA_ESCAPE_SENTINEL, PVAULT_MAGIC, PVAULT30_LEGACY_MAGIC, ProvenanceView,
    RawClusterDecodeMeta, RawClusterMeta, RawSeqBiophys, RawSeqEntry, SEQ_CHECKPOINT_STRIDE,
    SectionKind, SeqId, VaultEntityKind, aligned_cluster_centroid_lens_byte_len,
    aligned_cluster_decode_meta_byte_len, aligned_cluster_seq_offsets_byte_len,
    aligned_member_delta_lens_byte_len, aligned_member_u8_col_byte_len,
    aligned_seq_checkpoints_byte_len, aligned_seq_lens_byte_len, expected_cluster_dir_byte_len,
    expected_seq_dir_v2_byte_len, expected_seq_dir_v2_byte_len_with_escapes,
    expected_soa_biophys_index_byte_len,
};

/// Zero-copy planar view over Section 1 (`ClusterDir`, `INV-CLUSTER-DIR-HOT-CSR`):
/// - `seq_offsets: [u32; C + 1]` (`member_count(c) = seq_offsets[c+1] - seq_offsets[c]`),
/// - `centroid_lens: [u16; C]`,
/// - `decode_meta: [RawClusterDecodeMeta; C]`,
/// - `delta_checkpoints: [u64; C.div_ceil(64)]`,
/// - `canonical_seq_checkpoints: [u64; num_clusters.div_ceil(64)]` (borrowed from Section 3).
#[derive(Copy, Clone, Debug, Default)]
pub struct ClusterDirView<'a> {
    seq_offsets: &'a [u32],
    centroid_lens: &'a [u16],
    decode_meta: &'a [RawClusterDecodeMeta],
    delta_checkpoints: &'a [u64],
    canonical_seq_checkpoints: &'a [u64],
    base_c: usize,
}

impl<'a> ClusterDirView<'a> {
    /// Constructs a `ClusterDirView` from validated planar sub-slices.
    #[inline]
    #[must_use]
    pub const fn new(
        seq_offsets: &'a [u32],
        centroid_lens: &'a [u16],
        decode_meta: &'a [RawClusterDecodeMeta],
        delta_checkpoints: &'a [u64],
        canonical_seq_checkpoints: &'a [u64],
    ) -> Self {
        Self {
            seq_offsets,
            centroid_lens,
            decode_meta,
            delta_checkpoints,
            canonical_seq_checkpoints,
            base_c: 0,
        }
    }

    #[inline]
    #[must_use]
    pub const fn len(self) -> usize {
        self.centroid_lens.len()
    }

    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.centroid_lens.is_empty()
    }

    /// Monotonic `C + 1` CSR sequence offset array (`&[]` when `self.is_empty()`).
    #[inline]
    #[must_use]
    pub const fn seq_offsets(self) -> &'a [u32] {
        self.seq_offsets
    }

    /// Planar centroid length array (`[u16; C]`).
    #[inline]
    #[must_use]
    pub const fn centroid_lens(self) -> &'a [u16] {
        self.centroid_lens
    }

    /// Cold cluster decode metadata array (`[RawClusterDecodeMeta; num_multi_clusters]`).
    #[inline]
    #[must_use]
    pub const fn decode_meta(self) -> &'a [RawClusterDecodeMeta] {
        self.decode_meta
    }

    /// 64-cluster stride `DeltaArena` base byte offset checkpoints.
    #[inline]
    #[must_use]
    pub const fn delta_checkpoints(self) -> &'a [u64] {
        self.delta_checkpoints
    }

    /// 64-cluster stride `CentroidArena` 5-bit AA base byte offset checkpoints.
    #[inline]
    #[must_use]
    pub const fn canonical_seq_checkpoints(self) -> &'a [u64] {
        self.canonical_seq_checkpoints
    }

    /// Returns a sub-view over `range` (`start..end` within `0..self.len()`) in $O(1)$ time.
    #[inline]
    #[must_use]
    pub fn subslice(self, range: core::ops::Range<usize>) -> Self {
        let end = range.end.min(self.centroid_lens.len());
        let start = range.start.min(end);
        if start == end {
            return Self {
                seq_offsets: &[],
                centroid_lens: &[],
                decode_meta: self.decode_meta,
                delta_checkpoints: self.delta_checkpoints,
                canonical_seq_checkpoints: self.canonical_seq_checkpoints,
                base_c: self.base_c + start,
            };
        }
        Self {
            seq_offsets: &self.seq_offsets[start..=end],
            centroid_lens: &self.centroid_lens[start..end],
            decode_meta: self.decode_meta,
            delta_checkpoints: self.delta_checkpoints,
            canonical_seq_checkpoints: self.canonical_seq_checkpoints,
            base_c: self.base_c + start,
        }
    }

    #[inline]
    #[must_use]
    pub fn first_seq_id(self, rel_c: usize) -> Option<u32> {
        if rel_c >= self.centroid_lens.len() {
            return None;
        }
        Some(self.seq_offsets[rel_c])
    }

    #[inline]
    #[must_use]
    pub fn member_count(self, rel_c: usize) -> Option<u32> {
        if rel_c >= self.centroid_lens.len() {
            return None;
        }
        Some(self.seq_offsets[rel_c + 1] - self.seq_offsets[rel_c])
    }

    #[inline]
    #[must_use]
    pub fn seq_id_range(self, rel_c: usize) -> Option<core::ops::Range<u32>> {
        if rel_c >= self.centroid_lens.len() {
            return None;
        }
        Some(self.seq_offsets[rel_c]..self.seq_offsets[rel_c + 1])
    }

    #[inline]
    #[must_use]
    pub fn centroid_len(self, rel_c: usize) -> Option<u16> {
        self.centroid_lens.get(rel_c).copied()
    }

    /// Reconstructs the hot scan fields (`first_seq_id`, `member_count`, `centroid_len`) of
    /// [`RawClusterMeta`] for `rel_c` touching only `seq_offsets` and `centroid_lens` (`6 B/cluster`).
    #[inline]
    #[must_use]
    pub fn hot_meta_at(self, rel_c: usize) -> RawClusterMeta {
        if rel_c >= self.centroid_lens.len() || rel_c + 1 >= self.seq_offsets.len() {
            return RawClusterMeta {
                first_seq_id: 0,
                member_count: 0,
                centroid_len: 0,
                delta_shard_id: 0,
                delta_block_len: 0,
                delta_block_offset: 0,
                centroid_data_offset: 0,
            };
        }
        let first_seq_id = self.seq_offsets[rel_c];
        let member_count = self.seq_offsets[rel_c + 1] - first_seq_id;
        let centroid_len = self.centroid_lens[rel_c];
        RawClusterMeta {
            first_seq_id,
            member_count,
            centroid_len,
            delta_shard_id: 0,
            delta_block_len: 0,
            delta_block_offset: 0,
            centroid_data_offset: 0,
        }
    }

    /// Reconstructs the complete [`RawClusterMeta`] (including cold `DeltaArena` and `CentroidArena`
    /// byte offsets) for `rel_c` in $O(1)$ (`2` checkpoint array loads, zero loop).
    #[inline]
    #[must_use]
    pub fn get(self, rel_c: usize) -> Option<RawClusterMeta> {
        if rel_c >= self.centroid_lens.len() {
            return None;
        }
        let first_seq_id = self.seq_offsets[rel_c];
        let member_count = self.seq_offsets[rel_c + 1] - first_seq_id;
        let centroid_len = self.centroid_lens[rel_c];
        let abs_c = self.base_c + rel_c;
        let dm = *self.decode_meta.get(abs_c)?;
        let cp_idx = abs_c / DELTA_CHECKPOINT_STRIDE;
        let delta_base = *self.delta_checkpoints.get(cp_idx)?;
        let centroid_base = self
            .canonical_seq_checkpoints
            .get(abs_c / CANONICAL_SEQ_CHECKPOINT_STRIDE)
            .copied()
            .unwrap_or(0);
        Some(RawClusterMeta {
            first_seq_id,
            member_count,
            centroid_len,
            delta_shard_id: dm.delta_shard_id,
            delta_block_len: dm.delta_block_len,
            delta_block_offset: delta_base + u64::from(dm.delta_rel_offset),
            centroid_data_offset: centroid_base + u64::from(dm.centroid_rel_offset),
        })
    }

    #[inline]
    #[must_use]
    pub fn first(self) -> Option<RawClusterMeta> {
        self.get(0)
    }

    #[inline]
    #[must_use]
    pub fn last(self) -> Option<RawClusterMeta> {
        self.len().checked_sub(1).and_then(|idx| self.get(idx))
    }

    /// Iterates over reconstructed [`RawClusterMeta`] records in `0..self.len()`.
    #[inline]
    pub fn iter(self) -> impl ExactSizeIterator<Item = RawClusterMeta> + DoubleEndedIterator + 'a {
        (0..self.len()).map(move |i| {
            self.get(i).unwrap_or(RawClusterMeta {
                first_seq_id: 0,
                member_count: 0,
                centroid_len: 0,
                delta_shard_id: 0,
                delta_block_len: 0,
                delta_block_offset: 0,
                centroid_data_offset: 0,
            })
        })
    }
}

/// Zero-copy planar domain view over Section 2 (`SeqDir`, `INV-SEQ-DIR-PLANAR-MEMBERS`):
/// `pad64([u16; num_seqs])` + `pad64([u16; M])` + `pad64([u8; M])` + `pad64([u8; M])` +
/// `pad64([ClusterDeltaOffset; ceil(M / 16)])` (+ optional sparse `LargeDeltaEscapeEntry` table).
#[derive(Copy, Clone, Debug, Default)]
pub struct SeqDirView<'a> {
    seq_lens: &'a [u16],
    member_delta_lens: &'a [u16],
    member_pct_id: &'a [u8],
    member_cov: &'a [u8],
    checkpoints: &'a [ClusterDeltaOffset],
    escape_entries: &'a [LargeDeltaEscapeEntry],
}

impl<'a> SeqDirView<'a> {
    /// Constructs a [`SeqDirView`] from pre-validated planar slices (with no escape entries).
    #[inline]
    #[must_use]
    pub const fn new(
        seq_lens: &'a [u16],
        member_delta_lens: &'a [u16],
        member_pct_id: &'a [u8],
        member_cov: &'a [u8],
        checkpoints: &'a [ClusterDeltaOffset],
    ) -> Self {
        Self {
            seq_lens,
            member_delta_lens,
            member_pct_id,
            member_cov,
            checkpoints,
            escape_entries: &[],
        }
    }

    /// Constructs a [`SeqDirView`] including sparse large-delta escape entries.
    #[inline]
    #[must_use]
    pub const fn with_escapes(
        seq_lens: &'a [u16],
        member_delta_lens: &'a [u16],
        member_pct_id: &'a [u8],
        member_cov: &'a [u8],
        checkpoints: &'a [ClusterDeltaOffset],
        escape_entries: &'a [LargeDeltaEscapeEntry],
    ) -> Self {
        Self {
            seq_lens,
            member_delta_lens,
            member_pct_id,
            member_cov,
            checkpoints,
            escape_entries,
        }
    }

    #[inline]
    #[must_use]
    pub const fn seq_lens(self) -> &'a [u16] {
        self.seq_lens
    }

    #[inline]
    #[must_use]
    pub const fn member_delta_lens(self) -> &'a [u16] {
        self.member_delta_lens
    }

    #[inline]
    #[must_use]
    pub const fn member_pct_id(self) -> &'a [u8] {
        self.member_pct_id
    }

    #[inline]
    #[must_use]
    pub const fn member_cov(self) -> &'a [u8] {
        self.member_cov
    }

    #[inline]
    #[must_use]
    pub const fn checkpoints(self) -> &'a [ClusterDeltaOffset] {
        self.checkpoints
    }

    #[inline]
    #[must_use]
    pub const fn escape_entries(self) -> &'a [LargeDeltaEscapeEntry] {
        self.escape_entries
    }

    #[inline]
    #[must_use]
    pub fn seq_len(self, seq_id: SeqId) -> Option<u16> {
        self.seq_lens.get(seq_id.get() as usize).copied()
    }

    /// Resolves the exact `u32` byte length for non-centroid `nc_idx` given its `u16` slot `raw_dlen`,
    /// binary-searching `escape_entries` only when `raw_dlen == 0xFFFF` (`INV-SEQ-DIR-LARGE-RECORD-ESCAPE`).
    #[inline]
    #[must_use]
    pub fn resolve_member_exact_delta_len(self, nc_idx: usize, raw_dlen: u16) -> Option<u32> {
        if raw_dlen != LARGE_MEMBER_DELTA_ESCAPE_SENTINEL {
            return Some(u32::from(raw_dlen));
        }
        let nc_u32 = u32::try_from(nc_idx).ok()?;
        let pos = self
            .escape_entries
            .binary_search_by_key(&nc_u32, |e| e.non_centroid_idx)
            .ok()?;
        Some(self.escape_entries[pos].exact_byte_len)
    }

    /// Resolves `(exact_delta_len, pct_id_to_centroid, cov_to_centroid)` for a non-centroid member
    /// `seq_id` belonging to `cluster_id` (`first_seq_id < seq_id < multi_member_seq_end`) via
    /// `nc_idx = seq_id - cluster_id - 1`.
    #[inline]
    #[must_use]
    pub fn member_delta_attrs(
        self,
        seq_id: SeqId,
        cluster_id: ClusterId,
        first_seq_id: u32,
    ) -> Option<(u32, u8, u8)> {
        let raw_id = seq_id.get();
        if raw_id <= first_seq_id {
            return None;
        }
        let nc_idx = raw_id.checked_sub(cluster_id.get().checked_add(1)?)? as usize;
        let &raw_delta_len = self.member_delta_lens.get(nc_idx)?;
        let exact_delta_len = self.resolve_member_exact_delta_len(nc_idx, raw_delta_len)?;
        let &pct_id = self.member_pct_id.get(nc_idx)?;
        let &cov = self.member_cov.get(nc_idx)?;
        Some((exact_delta_len, pct_id, cov))
    }

    /// Resolves the intra-cluster byte offset for `seq_id` (belonging to multi-member `cluster_id`
    /// starting at `first_seq_id`) in **at most 15 contiguous `u16` additions (`< 3 ns`)** when
    /// `escape_entries` is empty, and exact `u32` escape-aware arithmetic otherwise.
    #[inline]
    #[must_use]
    pub fn delta_offset(
        self,
        seq_id: SeqId,
        cluster_id: ClusterId,
        first_seq_id: u32,
    ) -> Option<ClusterDeltaOffset> {
        let raw_id = seq_id.get();
        if raw_id < first_seq_id || (raw_id as usize) >= self.seq_lens.len() {
            return None;
        }
        if raw_id == first_seq_id {
            return Some(ClusterDeltaOffset(0));
        }
        let c_raw = cluster_id.get();
        let nc_idx = raw_id.checked_sub(c_raw.checked_add(1)?)? as usize;
        let first_nc_idx = first_seq_id.checked_sub(c_raw)? as usize;
        if nc_idx >= self.member_delta_lens.len() || first_nc_idx > nc_idx {
            return None;
        }
        let cp_mask = !(SEQ_CHECKPOINT_STRIDE - 1);
        let cp_nc_idx = nc_idx & cp_mask;
        let (mut offset, scan_start) = if cp_nc_idx >= first_nc_idx {
            let cp_idx = nc_idx / SEQ_CHECKPOINT_STRIDE;
            let base = self.checkpoints.get(cp_idx)?.as_u32();
            (base, cp_nc_idx)
        } else {
            (0u32, first_nc_idx)
        };

        if self.escape_entries.is_empty() {
            for &dlen in &self.member_delta_lens[scan_start..nc_idx] {
                if dlen == LARGE_MEMBER_DELTA_ESCAPE_SENTINEL {
                    return None;
                }
                offset = offset.checked_add(u32::from(dlen))?;
            }
        } else {
            for (step, &dlen) in self.member_delta_lens[scan_start..nc_idx]
                .iter()
                .enumerate()
            {
                let exact = self.resolve_member_exact_delta_len(scan_start + step, dlen)?;
                offset = offset.checked_add(exact)?;
            }
        }
        Some(ClusterDeltaOffset(offset))
    }
}

/// Zero-copy domain view over Section 6 (`SoaBiophysView` planar layout + planar cluster zone arrays).
#[derive(Copy, Clone, Debug)]
pub struct BiophysIndexView<'a> {
    soa: Option<SoaBiophysView<'a>>,
}

impl<'a> BiophysIndexView<'a> {
    #[inline]
    #[must_use]
    pub const fn soa(self) -> Option<SoaBiophysView<'a>> {
        self.soa
    }

    #[inline]
    #[must_use]
    pub fn raw_seq_biophys(self, seq_idx: usize) -> Option<RawSeqBiophys> {
        Some(self.soa?.raw_seq_biophys(seq_idx))
    }

    #[inline]
    #[must_use]
    pub fn cluster_zone(self, c_idx: usize) -> Option<ClusterBiophysZone> {
        self.soa?.cluster_zone(c_idx)
    }
}

/// Zero-copy, bounds-and-CRC32C-verified view over the pinned index region (`Sections 0..=6`).
#[derive(Clone, Copy)]
pub struct PinnedIndexView<'a> {
    raw: &'a [u8],
    header: &'a RawHeader,
    cluster_dir: ClusterDirView<'a>,
    seq_dir: SeqDirView<'a>,
    centroid_arena: &'a [u8],
    metadata_arena: &'a [u8],
    syncmer_arena: &'a [u8],
    biophys_index: BiophysIndexView<'a>,
}

/// Exponential galloping search over a monotonic `u32` `seq_offsets` slice (`len = K + 1`)
/// returning the largest cluster index `rel < K` such that `seq_offsets[rel] <= raw_id`
/// (`INV-SORT-CLUSTER-GALLOP-11`, `INV-CLUSTER-DIR-HOT-CSR`).
#[inline]
#[must_use]
pub fn gallop_cluster_seq_offset(seq_offsets: &[u32], raw_id: u32) -> usize {
    let num_c = seq_offsets.len().saturating_sub(1);
    debug_assert!(num_c > 0 && seq_offsets[0] <= raw_id);
    let starts = &seq_offsets[..num_c];
    let mut lo = 0usize;
    let mut step = 1usize;
    while step < starts.len() && starts[step] <= raw_id {
        lo = step;
        step <<= 1;
    }
    let hi = step.min(starts.len());
    lo + starts[lo + 1..hi].partition_point(|&first_seq_id| first_seq_id <= raw_id)
}

/// Exact searched centroid database space `(total_residues, num_clusters)` for Karlin–Altschul
/// E-value statistics (`INV-W1C-KA-CENTROID-SSOT-1`, `INV-KA-DB-TARGET-INVARIANCE-1`).
///
/// Using a named 16-byte `Copy` struct prevents accidental swaps between residue counts and
/// cluster/sequence counts across single-vault, federated, and Tier-2 `hhsearch_db` callers.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct CentroidSearchSpace {
    /// Total searched centroid residues derived from the 5-bit packed centroid arena.
    pub total_residues: u64,
    /// Total searched centroid sequences (`num_clusters`).
    pub num_clusters: u64,
}

impl CentroidSearchSpace {
    /// Accumulates two vault search spaces with saturating `u64` arithmetic (for federated merges).
    #[inline]
    #[must_use]
    pub const fn saturating_add(self, other: Self) -> Self {
        Self {
            total_residues: self.total_residues.saturating_add(other.total_residues),
            num_clusters: self.num_clusters.saturating_add(other.num_clusters),
        }
    }

    /// Clamps a possibly empty search space to legal Karlin–Altschul bounds
    /// (`num_clusters >= 1`, `total_residues >= num_clusters`).
    #[inline]
    #[must_use]
    pub const fn clamped_for_ka(self) -> Self {
        let num_clusters = if self.num_clusters == 0 {
            1
        } else {
            self.num_clusters
        };
        let total_residues = if self.total_residues < num_clusters {
            num_clusters
        } else {
            self.total_residues
        };
        Self {
            total_residues,
            num_clusters,
        }
    }
}

/// Relative byte spans inside Section 2 (`SeqDir`) (`INV-SEQ-DIR-PLANAR-MEMBERS`,
/// `INV-MADVISE-2TIER-WHOLE-FILE-THP-1`).
///
/// The entire `.pvault` mapping stays permanently on `MADV_NORMAL` + `MADV_HUGEPAGE`, while
/// `seq_lens` receives budget-bounded startup `MADV_WILLNEED` (`INV-MADVISE-STARTUP-BUDGET-3`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SeqDirRelativeSpans {
    /// Hot `seq_lens: [u16; num_seqs]` column (startup `MADV_WILLNEED` within budget).
    pub seq_lens: core::ops::Range<usize>,
    /// Planar `member_delta_lens: [u16; M]` table (permanent `MADV_NORMAL` + `MADV_HUGEPAGE`).
    pub member_delta_lens: core::ops::Range<usize>,
    /// Hot contiguous `member_pct_id: [u8; M]` + `member_cov: [u8; M]` planar scan/sort columns.
    pub member_similarity_cols: core::ops::Range<usize>,
    /// 32-member stride `checkpoints: [ClusterDeltaOffset; ceil(M / 32)]` table (permanent `MADV_NORMAL` + `MADV_HUGEPAGE`).
    pub checkpoints: core::ops::Range<usize>,
}

/// Stateful $O(1)$ sequential cursor over members of a single cluster
/// (`INV-CLUSTER-MEMBER-O1-RESOLVE-11`, `INV-STORAGE-CLUSTER-CURSOR-SLICE-16`).
///
/// Pre-slices the cluster's `seq_lens`, `member_delta_lens`, `member_pct_id`, and `member_cov`
/// sub-slices once at construction time and advances `running_delta_offset` in a single `u32`
/// addition (`prev_offset + prev_delta_len`) whenever `seq_id` is consecutive
/// (`raw_id == expected_next_raw_id`), falling back to [`SeqDirView::delta_offset`] only when
/// non-consecutive `seq_id` gaps occur.
#[derive(Copy, Clone, Debug)]
pub struct SequentialClusterMemberCursor<'a> {
    seq_dir: SeqDirView<'a>,
    cluster_seq_lens: &'a [u16],
    cluster_delta_lens: &'a [u16],
    cluster_pct_id: &'a [u8],
    cluster_cov: &'a [u8],
    cluster_id: ClusterId,
    first_seq_id: u32,
    first_nc_idx: usize,
    expected_next_raw_id: u32,
    running_delta_offset: u32,
}

impl SequentialClusterMemberCursor<'_> {
    /// Resolves `(pct_id_to_centroid, ClusterMemberRole)` for `raw_id` within this cluster in $O(1)$
    /// without reading `seq_lens` or constructing [`SeqId`] (`INV-STORAGE-CLUSTER-CURSOR-SLICE-16`).
    #[inline]
    #[must_use]
    pub fn resolve_role_and_pct_id(&mut self, raw_id: u32) -> Option<(u8, ClusterMemberRole)> {
        let rel_idx = raw_id.checked_sub(self.first_seq_id)? as usize;
        if rel_idx >= self.cluster_seq_lens.len() {
            return None;
        }
        if rel_idx == 0 || self.cluster_delta_lens.is_empty() {
            return Some((100, ClusterMemberRole::Centroid));
        }
        let d_idx = rel_idx - 1;
        let &delta_len = self.cluster_delta_lens.get(d_idx)?;
        let exact_len = self
            .seq_dir
            .resolve_member_exact_delta_len(self.first_nc_idx + d_idx, delta_len)?;
        let &pct_id = self.cluster_pct_id.get(d_idx)?;
        let offset = if raw_id == self.expected_next_raw_id {
            ClusterDeltaOffset(self.running_delta_offset)
        } else {
            let seq_id = SeqId::new(raw_id)?;
            self.seq_dir
                .delta_offset(seq_id, self.cluster_id, self.first_seq_id)?
        };
        self.expected_next_raw_id = raw_id.saturating_add(1);
        self.running_delta_offset = offset.as_u32().saturating_add(exact_len);
        Some((
            pct_id,
            ClusterMemberRole::DeltaRecord {
                offset,
                byte_len: exact_len,
            },
        ))
    }

    /// Resolves `(RawSeqEntry, ClusterMemberRole)` for `seq_id` within this cluster in $O(1)$ time.
    #[inline]
    #[must_use]
    pub fn resolve(&mut self, seq_id: SeqId) -> Option<(RawSeqEntry, ClusterMemberRole)> {
        let raw_id = seq_id.get();
        let rel_idx = raw_id.checked_sub(self.first_seq_id)? as usize;
        let &seq_len = self.cluster_seq_lens.get(rel_idx)?;
        if rel_idx == 0 || self.cluster_delta_lens.is_empty() {
            return Some((
                RawSeqEntry {
                    seq_len,
                    local_delta_len: 0,
                    pct_id_to_centroid: 100,
                    cov_to_centroid: 100,
                },
                ClusterMemberRole::Centroid,
            ));
        }
        let d_idx = rel_idx - 1;
        let &delta_len = self.cluster_delta_lens.get(d_idx)?;
        let exact_len = self
            .seq_dir
            .resolve_member_exact_delta_len(self.first_nc_idx + d_idx, delta_len)?;
        let &pct_id = self.cluster_pct_id.get(d_idx)?;
        let &cov = self.cluster_cov.get(d_idx)?;
        let offset = if raw_id == self.expected_next_raw_id {
            ClusterDeltaOffset(self.running_delta_offset)
        } else {
            self.seq_dir
                .delta_offset(seq_id, self.cluster_id, self.first_seq_id)?
        };
        self.expected_next_raw_id = raw_id.saturating_add(1);
        self.running_delta_offset = offset.as_u32().saturating_add(exact_len);
        Some((
            RawSeqEntry {
                seq_len,
                local_delta_len: delta_len,
                pct_id_to_centroid: pct_id,
                cov_to_centroid: cov,
            },
            ClusterMemberRole::DeltaRecord {
                offset,
                byte_len: exact_len,
            },
        ))
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "64-bit .pvault section offsets and ClusterId indices map into 64-bit host slice indices and u32 ClusterId"
)]
impl<'a> PinnedIndexView<'a> {
    /// Validates magic, section bounds, alignment, and CRC32C checksums (per `policy`) before casting
    /// the pinned index slices via `bytemuck`.
    pub fn parse_and_validate(raw: &'a [u8], policy: IntegrityPolicy) -> anyhow::Result<Self> {
        Self::parse_and_validate_with_biophys_policy(raw, policy, BiophysSchemaPolicy::Strict)
    }

    /// Validates `raw` under `policy` and explicit `biophys_policy` (`BiophysSchemaPolicy::IgnoreMismatchForMerge`
    /// is restricted to `merge-3d` input `.p1d` migration).
    pub fn parse_and_validate_with_biophys_policy(
        raw: &'a [u8],
        policy: IntegrityPolicy,
        biophys_policy: BiophysSchemaPolicy,
    ) -> anyhow::Result<Self> {
        let header_size = core::mem::size_of::<RawHeader>();
        if raw.len() < HEADER_PAGE_BYTES {
            anyhow::bail!(
                "Index buffer too small ({} bytes < {} bytes)",
                raw.len(),
                HEADER_PAGE_BYTES
            );
        }

        let header: &'a RawHeader = bytemuck::try_from_bytes(&raw[..header_size])
            .map_err(|e| anyhow::anyhow!("Unaligned or invalid RawHeader: {e}"))?;

        if header.magic != PVAULT_MAGIC {
            if header.magic == PVAULT30_LEGACY_MAGIC
                && matches!(biophys_policy, BiophysSchemaPolicy::IgnoreMismatchForMerge)
            {
                if header.num_multi_clusters != 0 || header.multi_member_seq_end != 0 {
                    anyhow::bail!(
                        "Legacy PVAULT30 migration is restricted to singleton .p3d.p1d companions (got num_multi_clusters={}, multi_member_seq_end={})",
                        header.num_multi_clusters,
                        header.multi_member_seq_end
                    );
                }
            } else {
                anyhow::bail!("Invalid .pvault magic: {:?}", header.magic);
            }
        }
        if VaultEntityKind::from_u8(header.entity_kind).is_none() {
            anyhow::bail!("Invalid RawHeader.entity_kind: {}", header.entity_kind);
        }

        // Always verify Section 0 Header CRC32C (< 2 us for 18 KB header)
        let sec0 = header.descriptor(SectionKind::Header);
        if sec0.byte_len > 0 {
            let actual_crc = compute_header_crc32c(header);
            if actual_crc != sec0.crc32c {
                anyhow::bail!(
                    "Section 0 Header CRC32C mismatch: expected 0x{:08x}, got 0x{actual_crc:08x}",
                    sec0.crc32c
                );
            }
        }
        let _ = validate_section0_provenance_block(raw)?;

        if header.num_multi_clusters > header.num_clusters {
            anyhow::bail!(
                "Invalid RawHeader: num_multi_clusters ({}) > num_clusters ({})",
                header.num_multi_clusters,
                header.num_clusters
            );
        }
        if header.multi_member_seq_end > header.num_seqs
            || header.multi_member_seq_end < header.num_multi_clusters
        {
            anyhow::bail!(
                "Invalid RawHeader: multi_member_seq_end ({}) out of bounds for num_multi_clusters ({}) and num_seqs ({})",
                header.multi_member_seq_end,
                header.num_multi_clusters,
                header.num_seqs
            );
        }
        let expected_singletons = header.num_clusters - header.num_multi_clusters;
        let actual_singletons = header.num_seqs - header.multi_member_seq_end;
        if expected_singletons != actual_singletons {
            anyhow::bail!(
                "Invalid RawHeader singleton partition: num_clusters - num_multi_clusters ({expected_singletons}) != num_seqs - multi_member_seq_end ({actual_singletons})"
            );
        }

        let centroid_arena = Self::slice_section(raw, header, SectionKind::CentroidArena, policy)?;
        let canonical_seq_checkpoints =
            Self::parse_canonical_seq_checkpoints(centroid_arena, header)?;
        let cluster_dir =
            Self::parse_cluster_dir_section(raw, header, canonical_seq_checkpoints, policy)?;
        let seq_dir = Self::parse_seq_dir_section(raw, header, policy)?;
        let metadata_arena = Self::slice_section(raw, header, SectionKind::MetadataArena, policy)?;
        let syncmer_arena = Self::slice_section(raw, header, SectionKind::SyncmerIndex, policy)?;
        let _ = SyncmerIndexView::parse_and_validate(syncmer_arena, header.num_clusters)?;
        let biophys_index = Self::parse_biophys_index_section(raw, header, policy, biophys_policy)?;

        Ok(Self {
            raw,
            header,
            cluster_dir,
            seq_dir,
            centroid_arena,
            metadata_arena,
            syncmer_arena,
            biophys_index,
        })
    }

    /// Reconstructs a `PinnedIndexView` in $O(1)$ without re-hashing CRC32C from `raw` bytes that
    /// were already validated by `parse_and_validate` during `VaultReader::open`.
    #[must_use]
    pub fn from_validated(raw: &'a [u8]) -> Self {
        let header_size = core::mem::size_of::<RawHeader>();
        let header: &'a RawHeader = bytemuck::from_bytes(&raw[..header_size]);
        let slice_fast = |kind: SectionKind| -> &'a [u8] {
            let desc = header.descriptor(kind);
            let start = desc.offset as usize;
            let len = desc.byte_len as usize;
            if len == 0 {
                &[]
            } else {
                &raw[start..start + len]
            }
        };

        let centroid_arena = slice_fast(SectionKind::CentroidArena);
        let canonical_seq_checkpoints = if centroid_arena.is_empty() || header.num_clusters == 0 {
            &[]
        } else {
            let cp_start = align_up(header.centroid_aa_bytes as usize, CACHE_LINE_ALIGN);
            let num_seq_cps =
                (header.num_clusters as usize).div_ceil(CANONICAL_SEQ_CHECKPOINT_STRIDE);
            let cp_len = num_seq_cps * core::mem::size_of::<u64>();
            bytemuck::cast_slice(&centroid_arena[cp_start..cp_start + cp_len])
        };

        let cluster_bytes = slice_fast(SectionKind::ClusterDir);
        let num_multi = header.num_multi_clusters as usize;
        let cluster_dir =
            Self::build_validated_cluster_dir(cluster_bytes, num_multi, canonical_seq_checkpoints);

        let seq_bytes = slice_fast(SectionKind::SeqDir);
        let num_seqs = header.num_seqs as usize;
        let num_non_centroids = (header.multi_member_seq_end - header.num_multi_clusters) as usize;
        let has_large_deltas = (header.flags & HEADER_FLAG_HAS_LARGE_MEMBER_DELTAS) != 0;
        let seq_dir =
            Self::build_validated_seq_dir(seq_bytes, num_seqs, num_non_centroids, has_large_deltas);

        let metadata_arena = slice_fast(SectionKind::MetadataArena);
        let syncmer_arena = slice_fast(SectionKind::SyncmerIndex);

        let biophys_bytes = slice_fast(SectionKind::BiophysIndex);
        let expected_biophys_bytes = expected_soa_biophys_index_byte_len(
            num_seqs,
            num_multi,
            header.multi_member_seq_end as usize,
        );
        let biophys_index =
            if biophys_bytes.is_empty() || biophys_bytes.len() < expected_biophys_bytes {
                BiophysIndexView { soa: None }
            } else {
                BiophysIndexView {
                    soa: SoaBiophysView::from_validated_bytes(biophys_bytes, num_seqs, num_multi),
                }
            };

        Self {
            raw,
            header,
            cluster_dir,
            seq_dir,
            centroid_arena,
            metadata_arena,
            syncmer_arena,
            biophys_index,
        }
    }

    fn build_validated_cluster_dir(
        cluster_bytes: &'a [u8],
        num_multi: usize,
        canonical_seq_checkpoints: &'a [u64],
    ) -> ClusterDirView<'a> {
        if cluster_bytes.is_empty() || num_multi == 0 {
            return ClusterDirView::new(&[], &[], &[], &[], canonical_seq_checkpoints);
        }
        let off_raw_len = (num_multi + 1) * core::mem::size_of::<u32>();
        let lens_start = aligned_cluster_seq_offsets_byte_len(num_multi);
        let lens_raw_len = num_multi * core::mem::size_of::<u16>();
        let meta_start = lens_start + aligned_cluster_centroid_lens_byte_len(num_multi);
        let meta_raw_len = num_multi * core::mem::size_of::<RawClusterDecodeMeta>();
        let cp_start = meta_start + aligned_cluster_decode_meta_byte_len(num_multi);
        let num_cps = num_multi.div_ceil(DELTA_CHECKPOINT_STRIDE);
        let cp_raw_len = num_cps * core::mem::size_of::<u64>();
        ClusterDirView::new(
            bytemuck::cast_slice(&cluster_bytes[..off_raw_len]),
            bytemuck::cast_slice(&cluster_bytes[lens_start..lens_start + lens_raw_len]),
            bytemuck::cast_slice(&cluster_bytes[meta_start..meta_start + meta_raw_len]),
            bytemuck::cast_slice(&cluster_bytes[cp_start..cp_start + cp_raw_len]),
            canonical_seq_checkpoints,
        )
    }

    fn build_validated_seq_dir(
        seq_bytes: &'a [u8],
        num_seqs: usize,
        num_non_centroids: usize,
        has_large_deltas: bool,
    ) -> SeqDirView<'a> {
        if seq_bytes.is_empty() {
            return SeqDirView::default();
        }
        let base_bytes = expected_seq_dir_v2_byte_len(num_seqs, num_non_centroids);
        let lens_byte_len = num_seqs * core::mem::size_of::<u16>();
        let dlens_start = aligned_seq_lens_byte_len(num_seqs);
        let dlens_byte_len = num_non_centroids * core::mem::size_of::<u16>();
        let pct_start = dlens_start + aligned_member_delta_lens_byte_len(num_non_centroids);
        let u8_aligned = aligned_member_u8_col_byte_len(num_non_centroids);
        let cov_start = pct_start + u8_aligned;
        let cp_start = cov_start + u8_aligned;
        let num_cps = num_non_centroids.div_ceil(SEQ_CHECKPOINT_STRIDE);
        let cp_byte_len = num_cps * core::mem::size_of::<ClusterDeltaOffset>();
        let lens_bytes = &seq_bytes[..lens_byte_len];
        let dlens_bytes = &seq_bytes[dlens_start..dlens_start + dlens_byte_len];
        let pct_bytes = &seq_bytes[pct_start..pct_start + num_non_centroids];
        let cov_bytes = &seq_bytes[cov_start..cov_start + num_non_centroids];
        let cp_bytes = &seq_bytes[cp_start..cp_start + cp_byte_len];
        let escape_entries: &'a [LargeDeltaEscapeEntry] = if has_large_deltas
            && seq_bytes.len() >= base_bytes + 64
        {
            let hdr: &'a RawLargeDeltaEscapeHeader =
                bytemuck::from_bytes(&seq_bytes[base_bytes..base_bytes + 64]);
            let entries_start = base_bytes + 64;
            let entries_byte_len =
                (hdr.count as usize) * core::mem::size_of::<LargeDeltaEscapeEntry>();
            if entries_byte_len == 0 {
                &[]
            } else {
                bytemuck::cast_slice(&seq_bytes[entries_start..entries_start + entries_byte_len])
            }
        } else {
            &[]
        };
        SeqDirView {
            seq_lens: if lens_bytes.is_empty() {
                &[]
            } else {
                bytemuck::cast_slice(lens_bytes)
            },
            member_delta_lens: if dlens_bytes.is_empty() {
                &[]
            } else {
                bytemuck::cast_slice(dlens_bytes)
            },
            member_pct_id: pct_bytes,
            member_cov: cov_bytes,
            checkpoints: if cp_bytes.is_empty() {
                &[]
            } else {
                bytemuck::cast_slice(cp_bytes)
            },
            escape_entries,
        }
    }

    fn parse_canonical_seq_checkpoints(
        centroid_arena: &'a [u8],
        header: &RawHeader,
    ) -> anyhow::Result<&'a [u64]> {
        if centroid_arena.is_empty() || header.num_clusters == 0 {
            return Ok(&[]);
        }
        let cp_table_start = align_up(header.centroid_aa_bytes as usize, CACHE_LINE_ALIGN);
        let num_seq_cps = (header.num_clusters as usize).div_ceil(CANONICAL_SEQ_CHECKPOINT_STRIDE);
        let cp_table_end = cp_table_start
            .checked_add(num_seq_cps * core::mem::size_of::<u64>())
            .ok_or_else(|| anyhow::anyhow!("CentroidArena canonical_seq_checkpoints overflow"))?;
        let cp_bytes = centroid_arena
            .get(cp_table_start..cp_table_end)
            .ok_or_else(|| {
                anyhow::anyhow!("CentroidArena canonical_seq_checkpoints out of bounds")
            })?;
        bytemuck::try_cast_slice(cp_bytes)
            .map_err(|e| anyhow::anyhow!("CentroidArena canonical_seq_checkpoints cast error: {e}"))
    }

    fn parse_cluster_dir_section(
        raw: &'a [u8],
        header: &RawHeader,
        canonical_seq_checkpoints: &'a [u64],
        policy: IntegrityPolicy,
    ) -> anyhow::Result<ClusterDirView<'a>> {
        let bytes = Self::slice_section(raw, header, SectionKind::ClusterDir, policy)?;
        let num_multi = header.num_multi_clusters as usize;
        let expected_bytes = expected_cluster_dir_byte_len(num_multi);
        if bytes.len() != expected_bytes {
            anyhow::bail!(
                "Section 1 (ClusterDir) byte length {} != expected {} for {num_multi} multi-member clusters",
                bytes.len(),
                expected_bytes
            );
        }
        if bytes.is_empty() || num_multi == 0 {
            return Ok(ClusterDirView::new(
                &[],
                &[],
                &[],
                &[],
                canonical_seq_checkpoints,
            ));
        }
        let off_raw_len = (num_multi + 1) * core::mem::size_of::<u32>();
        let lens_start = aligned_cluster_seq_offsets_byte_len(num_multi);
        let lens_raw_len = num_multi * core::mem::size_of::<u16>();
        let meta_start = lens_start + aligned_cluster_centroid_lens_byte_len(num_multi);
        let meta_raw_len = num_multi * core::mem::size_of::<RawClusterDecodeMeta>();
        let cp_start = meta_start + aligned_cluster_decode_meta_byte_len(num_multi);
        let num_cps = num_multi.div_ceil(DELTA_CHECKPOINT_STRIDE);
        let cp_raw_len = num_cps * core::mem::size_of::<u64>();

        let seq_offsets: &'a [u32] = bytemuck::try_cast_slice(&bytes[..off_raw_len])
            .map_err(|e| anyhow::anyhow!("ClusterDir seq_offsets cast error: {e}"))?;
        if seq_offsets[0] != 0 || u64::from(seq_offsets[num_multi]) != header.multi_member_seq_end {
            anyhow::bail!(
                "ClusterDir seq_offsets boundary mismatch: start={}, end={}, expected multi_member_seq_end={}",
                seq_offsets[0],
                seq_offsets[num_multi],
                header.multi_member_seq_end
            );
        }
        let centroid_lens: &'a [u16] =
            bytemuck::try_cast_slice(&bytes[lens_start..lens_start + lens_raw_len])
                .map_err(|e| anyhow::anyhow!("ClusterDir centroid_lens cast error: {e}"))?;
        let decode_meta: &'a [RawClusterDecodeMeta] =
            bytemuck::try_cast_slice(&bytes[meta_start..meta_start + meta_raw_len])
                .map_err(|e| anyhow::anyhow!("ClusterDir decode_meta cast error: {e}"))?;
        let delta_checkpoints: &'a [u64] =
            bytemuck::try_cast_slice(&bytes[cp_start..cp_start + cp_raw_len])
                .map_err(|e| anyhow::anyhow!("ClusterDir delta_checkpoints cast error: {e}"))?;

        Ok(ClusterDirView::new(
            seq_offsets,
            centroid_lens,
            decode_meta,
            delta_checkpoints,
            canonical_seq_checkpoints,
        ))
    }

    fn parse_seq_dir_escape_table(
        bytes: &'a [u8],
        base_bytes: usize,
        num_seqs: usize,
        num_non_centroids: usize,
        member_delta_lens: &[u16],
        has_escape_flag: bool,
        verify_full_bijection: bool,
    ) -> anyhow::Result<&'a [LargeDeltaEscapeEntry]> {
        if !has_escape_flag {
            if bytes.len() != base_bytes {
                anyhow::bail!(
                    "Section 2 (Sequence Directory) byte length {} != expected {} for {num_seqs} sequences and {num_non_centroids} non-centroids",
                    bytes.len(),
                    base_bytes
                );
            }
            if verify_full_bijection
                && member_delta_lens.contains(&LARGE_MEMBER_DELTA_ESCAPE_SENTINEL)
            {
                anyhow::bail!(
                    "Section 2 contains 0xFFFF large-delta sentinel without HEADER_FLAG_HAS_LARGE_MEMBER_DELTAS"
                );
            }
            return Ok(&[]);
        }

        let hdr_end = base_bytes
            .checked_add(core::mem::size_of::<RawLargeDeltaEscapeHeader>())
            .ok_or_else(|| anyhow::anyhow!("Section 2 escape header offset overflow"))?;
        let hdr_slice = bytes.get(base_bytes..hdr_end).ok_or_else(|| {
            anyhow::anyhow!("Section 2 truncated before RawLargeDeltaEscapeHeader")
        })?;
        let esc_hdr: &'a RawLargeDeltaEscapeHeader = bytemuck::try_from_bytes(hdr_slice)
            .map_err(|e| anyhow::anyhow!("Section 2 RawLargeDeltaEscapeHeader cast error: {e}"))?;
        if esc_hdr.count == 0 {
            anyhow::bail!(
                "Section 2 sets HEADER_FLAG_HAS_LARGE_MEMBER_DELTAS with escape count == 0"
            );
        }
        if esc_hdr.reserved != [0u8; 60] {
            anyhow::bail!("Section 2 RawLargeDeltaEscapeHeader has non-zero reserved bytes");
        }
        let escape_count = esc_hdr.count as usize;
        let expected_total =
            expected_seq_dir_v2_byte_len_with_escapes(num_seqs, num_non_centroids, escape_count);
        if bytes.len() != expected_total {
            anyhow::bail!(
                "Section 2 (Sequence Directory) byte length {} != expected {} for {escape_count} escape entries",
                bytes.len(),
                expected_total
            );
        }
        let entries_byte_len = escape_count
            .checked_mul(core::mem::size_of::<LargeDeltaEscapeEntry>())
            .ok_or_else(|| anyhow::anyhow!("Section 2 escape entries byte_len overflow"))?;
        let entries_end = hdr_end
            .checked_add(entries_byte_len)
            .ok_or_else(|| anyhow::anyhow!("Section 2 escape entries end overflow"))?;
        let entries: &'a [LargeDeltaEscapeEntry] =
            bytemuck::try_cast_slice(&bytes[hdr_end..entries_end])
                .map_err(|e| anyhow::anyhow!("Section 2 escape_entries slice cast error: {e}"))?;
        if bytes[entries_end..].iter().any(|&b| b != 0) {
            anyhow::bail!("Section 2 escape_entries trailing padding must be zeroed");
        }
        let mut prev_idx: Option<u32> = None;
        for entry in entries {
            if let Some(prev) = prev_idx
                && entry.non_centroid_idx <= prev
            {
                anyhow::bail!(
                    "Section 2 escape_entries not strictly ascending ({prev} >= {})",
                    entry.non_centroid_idx
                );
            }
            prev_idx = Some(entry.non_centroid_idx);
            let nc_idx = entry.non_centroid_idx as usize;
            if nc_idx >= num_non_centroids {
                anyhow::bail!(
                    "Section 2 escape non_centroid_idx {nc_idx} >= num_non_centroids {num_non_centroids}"
                );
            }
            if entry.exact_byte_len < u32::from(LARGE_MEMBER_DELTA_ESCAPE_SENTINEL) {
                anyhow::bail!(
                    "Section 2 escape exact_byte_len {} < 65535",
                    entry.exact_byte_len
                );
            }
            if member_delta_lens[nc_idx] != LARGE_MEMBER_DELTA_ESCAPE_SENTINEL {
                anyhow::bail!(
                    "Section 2 escape entry at {nc_idx} missing 0xFFFF sentinel in member_delta_lens (got {})",
                    member_delta_lens[nc_idx]
                );
            }
        }
        if verify_full_bijection {
            let sentinel_count = member_delta_lens
                .iter()
                .filter(|&&d| d == LARGE_MEMBER_DELTA_ESCAPE_SENTINEL)
                .count();
            if sentinel_count != escape_count {
                anyhow::bail!(
                    "Section 2 0xFFFF sentinel count {sentinel_count} != escape_count {escape_count}"
                );
            }
        }
        Ok(entries)
    }

    fn parse_seq_dir_section(
        raw: &'a [u8],
        header: &RawHeader,
        policy: IntegrityPolicy,
    ) -> anyhow::Result<SeqDirView<'a>> {
        let bytes = Self::slice_section(raw, header, SectionKind::SeqDir, policy)?;
        let num_seqs = header.num_seqs as usize;
        let num_non_centroids = (header.multi_member_seq_end - header.num_multi_clusters) as usize;
        let base_bytes = expected_seq_dir_v2_byte_len(num_seqs, num_non_centroids);
        let has_escape_flag = (header.flags & HEADER_FLAG_HAS_LARGE_MEMBER_DELTAS) != 0;
        if bytes.len() < base_bytes {
            anyhow::bail!(
                "Section 2 (Sequence Directory) byte length {} < minimum {} for {num_seqs} sequences and {num_non_centroids} non-centroids",
                bytes.len(),
                base_bytes
            );
        }
        if bytes.is_empty() {
            if has_escape_flag {
                anyhow::bail!("Empty Section 2 cannot set HEADER_FLAG_HAS_LARGE_MEMBER_DELTAS");
            }
            return Ok(SeqDirView::default());
        }
        let lens_byte_len = num_seqs * core::mem::size_of::<u16>();
        let dlens_start = aligned_seq_lens_byte_len(num_seqs);
        let dlens_byte_len = num_non_centroids * core::mem::size_of::<u16>();
        let pct_start = dlens_start + aligned_member_delta_lens_byte_len(num_non_centroids);
        let u8_aligned = aligned_member_u8_col_byte_len(num_non_centroids);
        let cov_start = pct_start + u8_aligned;
        let cp_start = cov_start + u8_aligned;
        let num_cps = num_non_centroids.div_ceil(SEQ_CHECKPOINT_STRIDE);
        let cp_byte_len = num_cps * core::mem::size_of::<ClusterDeltaOffset>();

        let lens_bytes = &bytes[..lens_byte_len];
        let dlens_bytes = &bytes[dlens_start..dlens_start + dlens_byte_len];
        let pct_bytes = &bytes[pct_start..pct_start + num_non_centroids];
        let cov_bytes = &bytes[cov_start..cov_start + num_non_centroids];
        let cp_bytes = &bytes[cp_start..cp_start + cp_byte_len];

        let seq_lens: &'a [u16] = if lens_bytes.is_empty() {
            &[]
        } else {
            bytemuck::try_cast_slice(lens_bytes)
                .map_err(|e| anyhow::anyhow!("SeqDir seq_lens slice cast error: {e}"))?
        };
        let member_delta_lens: &'a [u16] = if dlens_bytes.is_empty() {
            &[]
        } else {
            bytemuck::try_cast_slice(dlens_bytes)
                .map_err(|e| anyhow::anyhow!("SeqDir member_delta_lens slice cast error: {e}"))?
        };
        let checkpoints: &'a [ClusterDeltaOffset] = if cp_bytes.is_empty() {
            &[]
        } else {
            bytemuck::try_cast_slice(cp_bytes)
                .map_err(|e| anyhow::anyhow!("SeqDir checkpoints slice cast error: {e}"))?
        };
        let verify_full_bijection = policy.should_verify_all() || num_non_centroids <= 65_536;
        let escape_entries = Self::parse_seq_dir_escape_table(
            bytes,
            base_bytes,
            num_seqs,
            num_non_centroids,
            member_delta_lens,
            has_escape_flag,
            verify_full_bijection,
        )?;
        Ok(SeqDirView {
            seq_lens,
            member_delta_lens,
            member_pct_id: pct_bytes,
            member_cov: cov_bytes,
            checkpoints,
            escape_entries,
        })
    }

    fn parse_biophys_index_section(
        raw: &'a [u8],
        header: &RawHeader,
        policy: IntegrityPolicy,
        biophys_policy: BiophysSchemaPolicy,
    ) -> anyhow::Result<BiophysIndexView<'a>> {
        let bytes = Self::slice_section(raw, header, SectionKind::BiophysIndex, policy)?;
        let num_seqs = header.num_seqs as usize;
        let num_multi_clusters = header.num_multi_clusters as usize;
        let multi_member_seq_end = header.multi_member_seq_end as usize;
        let base_bytes =
            expected_soa_biophys_index_byte_len(num_seqs, num_multi_clusters, multi_member_seq_end);
        if bytes.len() < base_bytes {
            if matches!(biophys_policy, BiophysSchemaPolicy::IgnoreMismatchForMerge) {
                return Ok(BiophysIndexView { soa: None });
            }
            anyhow::bail!(
                "Section 6 (SoaBiophysIndex) byte length {} < expected base {} for {num_seqs} sequences and {num_multi_clusters} multi-member clusters",
                bytes.len(),
                base_bytes
            );
        }
        if bytes.is_empty() {
            return Ok(BiophysIndexView { soa: None });
        }
        if let Some(stored_fp) = SoaBiophysView::read_header_fingerprint(bytes)
            && stored_fp != CURRENT_BIOPHYS_ALGO_FINGERPRINT
        {
            if matches!(biophys_policy, BiophysSchemaPolicy::IgnoreMismatchForMerge) {
                return Ok(BiophysIndexView { soa: None });
            }
            if stored_fp == 0 {
                anyhow::bail!(
                    "Section 6 (SoaBiophysIndex) biophys_algo_fingerprint is legacy unstamped (0x0000000000000000), expected 0x{CURRENT_BIOPHYS_ALGO_FINGERPRINT:016x}; re-ingest this dataset with `pvault ingest` (or `pvault merge-3d` for .p3d/.p3d.p1d)"
                );
            }
            anyhow::bail!(
                "Section 6 (SoaBiophysIndex) biophys_algo_fingerprint mismatch: stored 0x{stored_fp:016x}, expected 0x{CURRENT_BIOPHYS_ALGO_FINGERPRINT:016x}; re-ingest this dataset with `pvault ingest` (or `pvault merge-3d` for .p3d/.p3d.p1d)"
            );
        }
        let Some(soa) = SoaBiophysView::from_bytes(bytes, num_seqs, num_multi_clusters) else {
            if matches!(biophys_policy, BiophysSchemaPolicy::IgnoreMismatchForMerge) {
                return Ok(BiophysIndexView { soa: None });
            }
            anyhow::bail!(
                "Invalid Section 6 (SoaBiophysView) header, column descriptors, or PVOVF1 overflow sub-arena"
            );
        };
        Ok(BiophysIndexView { soa: Some(soa) })
    }

    fn slice_section(
        raw: &'a [u8],
        header: &RawHeader,
        kind: SectionKind,
        policy: IntegrityPolicy,
    ) -> anyhow::Result<&'a [u8]> {
        slice_validated_section(
            raw,
            header.descriptor(kind),
            kind.as_usize(),
            kind.name(),
            policy,
        )
    }

    #[inline]
    #[must_use]
    pub const fn raw_bytes(&self) -> &'a [u8] {
        self.raw
    }

    #[inline]
    #[must_use]
    pub const fn header(&self) -> &'a RawHeader {
        self.header
    }

    /// Biological entity granularity (`FullLengthProtein` vs `DomainSlice`) stored in Section 0 `RawHeader`.
    #[inline]
    #[must_use]
    pub const fn entity_kind(&self) -> VaultEntityKind {
        match VaultEntityKind::from_u8(self.header.entity_kind) {
            Some(kind) => kind,
            None => VaultEntityKind::FullLengthProtein,
        }
    }

    /// Zero-copy planar view of multi-member cluster records (`0..num_multi_clusters`) in Section 1 (`ClusterDir`).
    #[inline]
    #[must_use]
    pub const fn clusters(&self) -> ClusterDirView<'a> {
        self.cluster_dir
    }

    /// Alias for [`Self::clusters`] returning the planar [`ClusterDirView`].
    #[inline]
    #[must_use]
    pub const fn cluster_dir(&self) -> ClusterDirView<'a> {
        self.cluster_dir
    }

    #[inline]
    #[must_use]
    pub const fn seq_dir(&self) -> SeqDirView<'a> {
        self.seq_dir
    }

    #[inline]
    #[must_use]
    pub const fn seq_lens(&self) -> &'a [u16] {
        self.seq_dir.seq_lens()
    }

    #[inline]
    #[must_use]
    pub const fn centroid_arena(&self) -> &'a [u8] {
        self.centroid_arena
    }

    #[inline]
    #[must_use]
    pub const fn metadata_arena(&self) -> &'a [u8] {
        self.metadata_arena
    }

    #[inline]
    #[must_use]
    pub const fn syncmer_arena(&self) -> &'a [u8] {
        self.syncmer_arena
    }

    #[inline]
    #[must_use]
    pub fn syncmer_index(&self) -> Option<SyncmerIndexView<'a>> {
        SyncmerIndexView::from_validated(self.syncmer_arena)
    }

    /// Returns the zero-copy [`ProvenanceView`] decoded from Section 0 (`31,744..32,768`),
    /// or `None` if the vault is unstamped (`magic == [0u8; 8]`).
    #[inline]
    #[must_use]
    pub fn provenance_view(&self) -> Option<ProvenanceView<'a>> {
        validate_section0_provenance_block(self.raw).ok().flatten()
    }

    /// O(1) zero-allocation point lookup `SeqId -> RawSeqEntry` when `(cluster_id, first_seq_id)` are known.
    #[inline]
    #[must_use]
    pub fn seq_entry_in_cluster(
        &self,
        cluster_id: ClusterId,
        first_seq_id: u32,
        seq_id: SeqId,
    ) -> Option<RawSeqEntry> {
        let raw_id = seq_id.get();
        let seq_len = self.seq_dir.seq_len(seq_id)?;
        if raw_id == first_seq_id || u64::from(raw_id) >= self.header.multi_member_seq_end {
            Some(RawSeqEntry {
                seq_len,
                local_delta_len: 0,
                pct_id_to_centroid: 100,
                cov_to_centroid: 100,
            })
        } else {
            let (exact_delta_len, pct_id_to_centroid, cov_to_centroid) = self
                .seq_dir
                .member_delta_attrs(seq_id, cluster_id, first_seq_id)?;
            Some(RawSeqEntry {
                seq_len,
                local_delta_len: u16::try_from(exact_delta_len)
                    .unwrap_or(LARGE_MEMBER_DELTA_ESCAPE_SENTINEL),
                pct_id_to_centroid,
                cov_to_centroid,
            })
        }
    }

    /// Point lookup `SeqId -> RawSeqEntry` synthesizing centroid/singleton attributes seamlessly.
    #[inline]
    #[must_use]
    pub fn seq_entry(&self, seq_id: SeqId) -> Option<RawSeqEntry> {
        let raw_id = seq_id.get();
        let seq_len = self.seq_dir.seq_len(seq_id)?;
        if u64::from(raw_id) >= self.header.multi_member_seq_end {
            return Some(RawSeqEntry {
                seq_len,
                local_delta_len: 0,
                pct_id_to_centroid: 100,
                cov_to_centroid: 100,
            });
        }
        let cid = self.cluster_id_for_seq(seq_id)?;
        let first_seq_id = self.cluster_dir.first_seq_id(cid.get() as usize)?;
        self.seq_entry_in_cluster(cid, first_seq_id, seq_id)
    }

    /// Resolves the owning `ClusterId` for `seq_id` ($O(1)$ for Range B singletons, $O(\log C_{\text{multi}})$ over `u32` `seq_offsets` for Range A).
    #[inline]
    #[must_use]
    pub fn cluster_id_for_seq(&self, seq_id: SeqId) -> Option<ClusterId> {
        let raw_id = seq_id.get();
        if u64::from(raw_id) >= self.header.num_seqs {
            return None;
        }
        if u64::from(raw_id) >= self.header.multi_member_seq_end {
            let singleton_rank = u64::from(raw_id) - self.header.multi_member_seq_end;
            let cid = (self.header.num_multi_clusters + singleton_rank) as u32;
            return ClusterId::new(cid);
        }
        let offsets = self.cluster_dir.seq_offsets();
        let num_multi = self.cluster_dir.len();
        if num_multi == 0 {
            return None;
        }
        let idx = offsets[..num_multi]
            .partition_point(|&first_seq_id| first_seq_id <= raw_id)
            .checked_sub(1)?;
        if raw_id < offsets[idx + 1] {
            ClusterId::new(idx as u32)
        } else {
            None
        }
    }

    /// Resolves `(ClusterId, RawClusterMeta)` for `seq_id` starting from `start_cluster_idx`,
    /// checking the current and immediately adjacent cluster in $O(1)$ over `seq_offsets` before
    /// galloping/binary searching the remaining prefix or suffix (or resolving Range B singletons in $O(1)$).
    #[inline]
    #[must_use]
    pub fn cluster_id_for_seq_from(
        &self,
        seq_id: SeqId,
        start_cluster_idx: usize,
    ) -> Option<(ClusterId, RawClusterMeta)> {
        let raw_id = seq_id.get();
        if u64::from(raw_id) >= self.header.num_seqs {
            return None;
        }
        if u64::from(raw_id) >= self.header.multi_member_seq_end {
            let singleton_rank = u64::from(raw_id) - self.header.multi_member_seq_end;
            let cid = ClusterId::new((self.header.num_multi_clusters + singleton_rank) as u32)?;
            let meta = self.cluster_meta(cid)?;
            return Some((cid, meta));
        }
        let num_multi = self.cluster_dir.len();
        if num_multi == 0 {
            return None;
        }
        let offsets = self.cluster_dir.seq_offsets();
        let cur_idx = start_cluster_idx.min(num_multi - 1);
        let cur_start = offsets[cur_idx];
        let cur_end = offsets[cur_idx + 1];
        if (cur_start..cur_end).contains(&raw_id) {
            let cid = ClusterId::new(cur_idx as u32)?;
            return Some((cid, self.cluster_dir.get(cur_idx)?));
        }
        let idx = if raw_id >= cur_end {
            let next_idx = cur_idx + 1;
            if next_idx >= num_multi {
                return None;
            }
            let next_start = offsets[next_idx];
            let next_end = offsets[next_idx + 1];
            if (next_start..next_end).contains(&raw_id) {
                let cid = ClusterId::new(next_idx as u32)?;
                return Some((cid, self.cluster_dir.get(next_idx)?));
            }
            if raw_id < next_start {
                return None;
            }
            next_idx + gallop_cluster_seq_offset(&offsets[next_idx..], raw_id)
        } else {
            offsets[..cur_idx]
                .partition_point(|&first_seq_id| first_seq_id <= raw_id)
                .checked_sub(1)?
        };
        if (offsets[idx]..offsets[idx + 1]).contains(&raw_id) {
            let cid = ClusterId::new(idx as u32)?;
            Some((cid, self.cluster_dir.get(idx)?))
        } else {
            None
        }
    }

    /// Resolves a cluster member's `RawSeqEntry` and its `ClusterMemberRole` (`Centroid` vs
    /// `DeltaRecord { offset, byte_len }`) directly in $O(1)$ (**at most 15 `u16` additions, `< 4 ns`**)
    /// without binary-searching `cluster_id_for_seq` (`INV-ZERO-REDUNDANT-CLUSTER-LOOKUP`, `INV-CLUSTER-MEMBER-O1-RESOLVE-11`).
    #[inline]
    #[must_use]
    pub fn resolve_cluster_member(
        &self,
        cluster_id: ClusterId,
        cluster_meta: &RawClusterMeta,
        seq_id: SeqId,
    ) -> Option<(RawSeqEntry, ClusterMemberRole)> {
        let raw_id = seq_id.get();
        if !cluster_meta.seq_id_range().contains(&raw_id) {
            return None;
        }
        if raw_id == cluster_meta.first_seq_id || cluster_meta.member_count <= 1 {
            let seq_len = self.seq_dir.seq_len(seq_id)?;
            return Some((
                RawSeqEntry {
                    seq_len,
                    local_delta_len: 0,
                    pct_id_to_centroid: 100,
                    cov_to_centroid: 100,
                },
                ClusterMemberRole::Centroid,
            ));
        }
        let seq_len = self.seq_dir.seq_len(seq_id)?;
        let (exact_delta_len, pct_id_to_centroid, cov_to_centroid) = self
            .seq_dir
            .member_delta_attrs(seq_id, cluster_id, cluster_meta.first_seq_id)?;
        let offset = self
            .seq_dir
            .delta_offset(seq_id, cluster_id, cluster_meta.first_seq_id)?;
        let entry = RawSeqEntry {
            seq_len,
            local_delta_len: u16::try_from(exact_delta_len)
                .unwrap_or(LARGE_MEMBER_DELTA_ESCAPE_SENTINEL),
            pct_id_to_centroid,
            cov_to_centroid,
        };
        let role = ClusterMemberRole::DeltaRecord {
            offset,
            byte_len: exact_delta_len,
        };
        Some((entry, role))
    }

    /// Creates a stateful [`SequentialClusterMemberCursor`] for `cluster_id` and `cluster_meta`
    /// (`INV-CLUSTER-MEMBER-O1-RESOLVE-11`, `INV-STORAGE-CLUSTER-CURSOR-SLICE-16`).
    #[inline]
    #[must_use]
    pub fn sequential_cluster_member_cursor(
        &self,
        cluster_id: ClusterId,
        cluster_meta: &RawClusterMeta,
    ) -> SequentialClusterMemberCursor<'a> {
        let first_seq_id = cluster_meta.first_seq_id;
        let range_end = first_seq_id.saturating_add(cluster_meta.member_count);
        let lens = self.seq_dir.seq_lens;
        let start_idx = (first_seq_id as usize).min(lens.len());
        let end_idx = (range_end as usize).min(lens.len());
        let cluster_seq_lens = &lens[start_idx..end_idx];

        let (first_nc_idx, cluster_delta_lens, cluster_pct_id, cluster_cov) =
            if cluster_meta.member_count > 1
                && u64::from(first_seq_id) < self.header.multi_member_seq_end
                && let Some(first_nc) = first_seq_id.checked_sub(cluster_id.get())
            {
                let dlens = self.seq_dir.member_delta_lens;
                let nc_start = (first_nc as usize).min(dlens.len());
                let nc_end = nc_start
                    .saturating_add((cluster_meta.member_count - 1) as usize)
                    .min(dlens.len());
                (
                    nc_start,
                    &dlens[nc_start..nc_end],
                    &self.seq_dir.member_pct_id[nc_start..nc_end],
                    &self.seq_dir.member_cov[nc_start..nc_end],
                )
            } else {
                (0usize, &[][..], &[][..], &[][..])
            };

        SequentialClusterMemberCursor {
            seq_dir: self.seq_dir,
            cluster_seq_lens,
            cluster_delta_lens,
            cluster_pct_id,
            cluster_cov,
            cluster_id,
            first_seq_id,
            first_nc_idx,
            expected_next_raw_id: first_seq_id.saturating_add(1),
            running_delta_offset: 0,
        }
    }

    /// Total number of clusters (`num_multi_clusters` + singletons) in the vault.
    #[inline]
    #[must_use]
    pub const fn num_clusters(&self) -> usize {
        self.header.num_clusters as usize
    }

    /// Single-source-of-truth searched centroid space `(total_residues, num_clusters)` for
    /// Karlin–Altschul statistics (`INV-W1C-KA-CENTROID-SSOT-1`).
    ///
    /// Returns `(0, 0)` on an empty vault (`num_clusters == 0`) so empty vaults contribute zero
    /// phantom residues or sequences during federated summation; callers pass `.clamped_for_ka()`
    /// before invoking Altschul (2001) effective search-space correction.
    #[inline]
    #[must_use]
    pub const fn centroid_search_space(&self) -> CentroidSearchSpace {
        let num_clusters = self.header.num_clusters;
        if num_clusters == 0 {
            return CentroidSearchSpace {
                total_residues: 0,
                num_clusters: 0,
            };
        }
        let actual_residues = (self.centroid_arena.len() as u64).saturating_mul(8) / 5;
        let total_residues = if actual_residues < num_clusters {
            num_clusters
        } else {
            actual_residues
        };
        CentroidSearchSpace {
            total_residues,
            num_clusters,
        }
    }

    /// Number of multi-member clusters (`member_count >= 2`) in `ClusterDir`.
    #[inline]
    #[must_use]
    pub const fn num_multi_clusters(&self) -> usize {
        self.header.num_multi_clusters as usize
    }

    /// Resolves `cluster_id`'s `SeqId` range (`first_seq_id..first_seq_id + member_count`) in $O(1)$
    /// without scanning checkpoints.
    #[inline]
    #[must_use]
    pub fn cluster_seq_id_range(&self, cluster_id: ClusterId) -> core::ops::Range<u32> {
        let c_idx = cluster_id.get() as usize;
        if let Some(rng) = self.cluster_dir.seq_id_range(c_idx) {
            rng
        } else if (c_idx as u64) < self.header.num_clusters {
            let singleton_rank = (c_idx as u64) - self.header.num_multi_clusters;
            let seq_id_raw = (self.header.multi_member_seq_end + singleton_rank) as u32;
            seq_id_raw..seq_id_raw.saturating_add(1)
        } else {
            0..0
        }
    }

    /// Resolves `cluster_id`'s canonical sequence length in $O(1)$ without constructing full `RawClusterMeta`.
    #[inline]
    #[must_use]
    pub fn cluster_centroid_len(&self, cluster_id: ClusterId) -> Option<u16> {
        let c_idx = cluster_id.get() as usize;
        if let Some(len) = self.cluster_dir.centroid_len(c_idx) {
            Some(len)
        } else if (c_idx as u64) < self.header.num_clusters {
            let singleton_rank = (c_idx as u64) - self.header.num_multi_clusters;
            let seq_idx = (self.header.multi_member_seq_end + singleton_rank) as usize;
            self.seq_dir.seq_lens().get(seq_idx).copied()
        } else {
            None
        }
    }

    /// Resolves `cluster_id`'s 5-bit packed AA byte offset in Sub-arena 3A in $O(1)$ via
    /// `canonical_seq_checkpoints` (`64`-cluster stride, 2 loads for Range A, `< 64`-step scan for Range B).
    #[inline]
    #[must_use]
    pub fn canonical_seq_offset(&self, cluster_id: ClusterId) -> Option<u64> {
        let c_idx = cluster_id.get() as usize;
        let cp_slice = self.cluster_dir.canonical_seq_checkpoints();
        if let Some(dm) = self.cluster_dir.decode_meta().get(c_idx) {
            let base = *cp_slice.get(c_idx / CANONICAL_SEQ_CHECKPOINT_STRIDE)?;
            return Some(base + u64::from(dm.centroid_rel_offset));
        }
        if (c_idx as u64) >= self.header.num_clusters {
            return None;
        }
        let cp_idx = c_idx / CANONICAL_SEQ_CHECKPOINT_STRIDE;
        let mut offset = *cp_slice.get(cp_idx)?;
        let scan_start = cp_idx * CANONICAL_SEQ_CHECKPOINT_STRIDE;
        let centroid_lens = self.cluster_dir.centroid_lens();
        let seq_lens = self.seq_dir.seq_lens();
        for k in scan_start..c_idx {
            let len = if let Some(&c_len) = centroid_lens.get(k) {
                c_len as usize
            } else {
                let rank = (k as u64) - self.header.num_multi_clusters;
                let s_idx = (self.header.multi_member_seq_end + rank) as usize;
                (*seq_lens.get(s_idx)?) as usize
            };
            offset = offset.saturating_add(pvault_core::packed::packed_5bit_byte_len(len) as u64);
        }
        Some(offset)
    }

    /// Resolves `(seq_len, centroid_data_offset)` for a Range B singleton (`raw_seq_id >= multi_member_seq_end`),
    /// reusing a monotonic `(next_c_idx, next_offset)` cursor within the same 64-cluster checkpoint block.
    #[inline]
    #[must_use]
    pub fn resolve_singleton_len_and_offset_from(
        &self,
        seq_id: SeqId,
        cursor: &mut Option<(usize, u64)>,
    ) -> Option<(u16, u64)> {
        let raw_id = seq_id.get();
        if u64::from(raw_id) < self.header.multi_member_seq_end
            || u64::from(raw_id) >= self.header.num_seqs
        {
            return None;
        }
        let seq_lens = self.seq_dir.seq_lens();
        let seq_len = *seq_lens.get(raw_id as usize)?;
        let singleton_rank = u64::from(raw_id) - self.header.multi_member_seq_end;
        let c_idx = (self.header.num_multi_clusters + singleton_rank) as usize;
        let cp_idx = c_idx / CANONICAL_SEQ_CHECKPOINT_STRIDE;

        let (scan_start, mut offset) = match *cursor {
            Some((prev_c_idx, prev_off))
                if prev_c_idx <= c_idx
                    && prev_c_idx / CANONICAL_SEQ_CHECKPOINT_STRIDE == cp_idx =>
            {
                (prev_c_idx, prev_off)
            }
            _ => {
                let cp_slice = self.cluster_dir.canonical_seq_checkpoints();
                (
                    cp_idx * CANONICAL_SEQ_CHECKPOINT_STRIDE,
                    *cp_slice.get(cp_idx)?,
                )
            }
        };

        let centroid_lens = self.cluster_dir.centroid_lens();
        for k in scan_start..c_idx {
            let len = if let Some(&c_len) = centroid_lens.get(k) {
                c_len as usize
            } else {
                let rank = (k as u64) - self.header.num_multi_clusters;
                let s_idx = (self.header.multi_member_seq_end + rank) as usize;
                (*seq_lens.get(s_idx)?) as usize
            };
            offset = offset.saturating_add(pvault_core::packed::packed_5bit_byte_len(len) as u64);
        }
        let next_off = offset
            .saturating_add(pvault_core::packed::packed_5bit_byte_len(seq_len as usize) as u64);
        *cursor = Some((c_idx + 1, next_off));
        Some((seq_len, offset))
    }

    /// O(1) zero-allocation cluster lookup `ClusterId -> RawClusterMeta` (synthesizing Range A and Range B records on the fly).
    #[inline]
    #[must_use]
    pub fn cluster_meta(&self, cluster_id: ClusterId) -> Option<RawClusterMeta> {
        let c_idx = cluster_id.get() as usize;
        if let Some(meta) = self.cluster_dir.get(c_idx) {
            return Some(meta);
        }
        if (c_idx as u64) >= self.header.num_clusters {
            return None;
        }
        let singleton_rank = (c_idx as u64) - self.header.num_multi_clusters;
        let seq_id_raw = (self.header.multi_member_seq_end + singleton_rank) as u32;
        let centroid_len = *self.seq_dir.seq_lens().get(seq_id_raw as usize)?;
        let centroid_data_offset = self.canonical_seq_offset(cluster_id)?;
        Some(RawClusterMeta {
            first_seq_id: seq_id_raw,
            member_count: 1,
            centroid_len,
            delta_shard_id: pvault_core::types::ShardId::MONOLITHIC.get(),
            delta_block_len: 0,
            delta_block_offset: 0,
            centroid_data_offset,
        })
    }

    /// Returns the contiguous 5-bit AA sub-arena prefix `[0..aa_arena_aligned_bytes)` of Section 3
    /// (`CentroidArena`).
    #[inline]
    #[must_use]
    pub fn centroid_aa_arena(&self) -> &'a [u8] {
        let aa_raw_end = self.header.centroid_aa_bytes as usize;
        if aa_raw_end == 0 {
            return &[];
        }
        let aligned_end = align_up(aa_raw_end, CACHE_LINE_ALIGN).min(self.centroid_arena.len());
        &self.centroid_arena[..aligned_end]
    }

    /// Returns the relative byte spans inside Section 2 (`SeqDir`) (`INV-SEQ-DIR-PLANAR-MEMBERS`,
    /// `INV-MADVISE-STARTUP-BUDGET-3`).
    #[inline]
    #[must_use]
    pub fn seq_dir_relative_spans(&self) -> SeqDirRelativeSpans {
        let sec_len = self.header.descriptor(SectionKind::SeqDir).byte_len as usize;
        if sec_len == 0 {
            return SeqDirRelativeSpans {
                seq_lens: 0..0,
                member_delta_lens: 0..0,
                member_similarity_cols: 0..0,
                checkpoints: 0..0,
            };
        }
        let num_seqs = self.header.num_seqs as usize;
        let num_non_centroids =
            (self.header.multi_member_seq_end - self.header.num_multi_clusters) as usize;
        let deltas_start = aligned_seq_lens_byte_len(num_seqs).min(sec_len);
        let sim_cols_start = deltas_start
            .saturating_add(aligned_member_delta_lens_byte_len(num_non_centroids))
            .min(sec_len);
        let sim_cols_bytes = aligned_member_u8_col_byte_len(num_non_centroids).saturating_mul(2);
        let cp_start = sim_cols_start.saturating_add(sim_cols_bytes).min(sec_len);
        let cp_end = cp_start
            .saturating_add(aligned_seq_checkpoints_byte_len(num_non_centroids))
            .min(sec_len);
        SeqDirRelativeSpans {
            seq_lens: 0..deltas_start,
            member_delta_lens: deltas_start..sim_cols_start,
            member_similarity_cols: sim_cols_start..cp_start,
            checkpoints: cp_start..cp_end,
        }
    }

    /// Returns the relative byte spans (`aa_arena_span`, `checkpoints_span`, `entropy_arena_span`)
    /// inside Section 3 (`CentroidArena`, `INV-MADVISE-STARTUP-BUDGET-3`).
    #[inline]
    #[must_use]
    pub fn centroid_arena_relative_spans(
        &self,
    ) -> (
        core::ops::Range<usize>,
        core::ops::Range<usize>,
        core::ops::Range<usize>,
    ) {
        let sec_len = self.centroid_arena.len();
        if sec_len == 0 {
            return (0..0, 0..0, 0..0);
        }
        let seq_cp_start =
            align_up(self.header.centroid_aa_bytes as usize, CACHE_LINE_ALIGN).min(sec_len);
        let num_seq_cps =
            (self.header.num_clusters as usize).div_ceil(CANONICAL_SEQ_CHECKPOINT_STRIDE);
        let ent_cp_start = seq_cp_start
            .saturating_add(num_seq_cps.saturating_mul(core::mem::size_of::<u64>()))
            .min(sec_len);
        let num_ent_cps = self.cluster_dir.len().div_ceil(ENT_CHECKPOINT_STRIDE);
        let ent_cp_end = ent_cp_start
            .saturating_add(num_ent_cps.saturating_mul(core::mem::size_of::<u64>()))
            .min(sec_len);
        let ent_arena_start = align_up(ent_cp_end, CACHE_LINE_ALIGN).min(sec_len);
        (
            0..seq_cp_start,
            seq_cp_start..ent_arena_start,
            ent_arena_start..sec_len,
        )
    }

    /// Resolves cluster `cluster_id`'s 2-bit packed Shannon entropy bin slice from the
    /// de-interleaved `ent_sub_arena` in Section 3 (`CentroidArena`)
    /// in $O(1)$ time via the 32-cluster stride checkpoint table.
    ///
    /// Singleton clusters (`member_count <= 1` or Range B `c_idx >= num_multi_clusters`) store `0`
    /// entropy bytes on disk and return `Some(&[])`.
    #[inline]
    #[must_use]
    pub fn centroid_entropy_slice(&self, cluster_id: ClusterId) -> Option<&'a [u8]> {
        let c_idx = cluster_id.get() as usize;
        if (c_idx as u64) >= self.header.num_clusters {
            return None;
        }
        let centroid_lens = self.cluster_dir.centroid_lens();
        let Some(&centroid_len) = centroid_lens.get(c_idx) else {
            // Range B singleton
            return Some(&[]);
        };
        let seq_cp_start = align_up(self.header.centroid_aa_bytes as usize, CACHE_LINE_ALIGN);
        let num_seq_cps =
            (self.header.num_clusters as usize).div_ceil(CANONICAL_SEQ_CHECKPOINT_STRIDE);
        let ent_cp_start = seq_cp_start.checked_add(num_seq_cps * core::mem::size_of::<u64>())?;
        let num_ent_cps = centroid_lens.len().div_ceil(ENT_CHECKPOINT_STRIDE);
        let ent_cp_bytes_len = num_ent_cps.checked_mul(core::mem::size_of::<u64>())?;
        let ent_cp_end = ent_cp_start.checked_add(ent_cp_bytes_len)?;
        let ent_arena_start = align_up(ent_cp_end, CACHE_LINE_ALIGN);
        let cp_bytes = self.centroid_arena.get(ent_cp_start..ent_cp_end)?;
        let cp_slice: &[u64] = bytemuck::try_cast_slice(cp_bytes).ok()?;
        let cp_idx = c_idx / ENT_CHECKPOINT_STRIDE;
        let mut ent_off = (*cp_slice.get(cp_idx)?) as usize;
        let scan_start = cp_idx * ENT_CHECKPOINT_STRIDE;
        for &c_len in &centroid_lens[scan_start..c_idx] {
            ent_off =
                ent_off.checked_add(pvault_core::packed::packed_2bit_byte_len(c_len as usize))?;
        }
        let ent_len = pvault_core::packed::packed_2bit_byte_len(centroid_len as usize);
        let abs_start = ent_arena_start.checked_add(ent_off)?;
        self.centroid_arena
            .get(abs_start..abs_start.checked_add(ent_len)?)
    }

    /// Unpacks the 2-bit Shannon entropy bins for `cluster_id` into a reusable `Vec<EntropyBin>` buffer.
    #[inline]
    pub fn unpack_centroid_entropy_into(
        &self,
        cluster_id: ClusterId,
        out: &mut Vec<pvault_core::types::EntropyBin>,
    ) -> bool {
        let Some(len_u16) = self.cluster_centroid_len(cluster_id) else {
            return false;
        };
        let len = len_u16 as usize;
        let c_idx = cluster_id.get() as usize;
        let is_singleton = c_idx >= self.cluster_dir.len();
        if is_singleton {
            out.clear();
            out.resize(len, pvault_core::types::EntropyBin::Conserved);
            return true;
        }
        let Some(slice) = self.centroid_entropy_slice(cluster_id) else {
            return false;
        };
        pvault_core::packed::unpack_entropy_2bit_into(slice, len, out);
        true
    }

    /// Unpacks the 2-bit Shannon entropy bins for `cluster_id` from the de-interleaved `ent_sub_arena`.
    #[inline]
    #[must_use]
    pub fn unpack_centroid_entropy(
        &self,
        cluster_id: ClusterId,
    ) -> Option<Vec<pvault_core::types::EntropyBin>> {
        let len = self.cluster_centroid_len(cluster_id)? as usize;
        let mut out = Vec::with_capacity(len);
        self.unpack_centroid_entropy_into(cluster_id, &mut out)
            .then_some(out)
    }

    /// Computes the percentage (`0.0..=100.0`) of centroid columns in `cluster_id` with
    /// `EntropyBin::Conserved` ($H < 0.25\text{ bits}$) in $O(L / 32)$ time via SWAR `POPCNT`
    /// without allocating a `Vec<EntropyBin>`.
    #[inline]
    #[must_use]
    pub fn cluster_conserved_pct(&self, cluster_id: ClusterId) -> Option<f32> {
        let centroid_len = self.cluster_centroid_len(cluster_id)?;
        if centroid_len == 0 {
            return Some(0.0);
        }
        let c_idx = cluster_id.get() as usize;
        if c_idx >= self.cluster_dir.len() {
            return Some(100.0);
        }
        let slice = self.centroid_entropy_slice(cluster_id)?;
        let conserved =
            pvault_core::packed::count_conserved_entropy_2bit(slice, centroid_len as usize);
        Some((100.0 * (conserved as f32)) / f32::from(centroid_len))
    }

    #[inline]
    #[must_use]
    pub const fn biophys_index(&self) -> BiophysIndexView<'a> {
        self.biophys_index
    }

    /// Returns the zero-copy planar [`SoaBiophysView`] in Section 6 (`BiophysIndex`).
    #[inline]
    #[must_use]
    pub const fn soa_biophys(&self) -> Option<SoaBiophysView<'a>> {
        self.biophys_index.soa()
    }

    /// Reconstructs a `RawSeqBiophys` record for `seq_idx` from the planar `SoaBiophysView`.
    #[inline]
    #[must_use]
    pub fn seq_biophys_at(&self, seq_idx: usize) -> Option<RawSeqBiophys> {
        self.biophys_index.raw_seq_biophys(seq_idx)
    }

    /// Reconstructs a `RawSeqBiophys` record for `seq_id` from the planar `SoaBiophysView`.
    #[inline]
    #[must_use]
    pub fn seq_biophys(&self, seq_id: SeqId) -> Option<RawSeqBiophys> {
        self.biophys_index.raw_seq_biophys(seq_id.get() as usize)
    }

    /// Resolves or synthesizes the [`ClusterBiophysZone`] for `cluster_id` (Range A multi-member or Range B singleton).
    #[inline]
    #[must_use]
    pub fn cluster_biophys_zone(&self, cluster_id: ClusterId) -> Option<ClusterBiophysZone> {
        let c_idx = cluster_id.get() as usize;
        if let Some(zone) = self.biophys_index.cluster_zone(c_idx) {
            return Some(zone);
        }
        if (c_idx as u64) >= self.header.num_clusters {
            return None;
        }
        let singleton_rank = (c_idx as u64) - self.header.num_multi_clusters;
        let seq_idx = (self.header.multi_member_seq_end + singleton_rank) as usize;
        let seq_len = *self.seq_dir.seq_lens().get(seq_idx)?;
        let soa = self.soa_biophys()?;
        let raw = soa.raw_seq_biophys(seq_idx);
        Some(soa.singleton_zone(seq_idx, seq_len, raw))
    }
}
