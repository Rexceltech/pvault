//! Two-Level Planar [`SoaBiophysView`] + Cluster Zone-Map + `SeqDir` Scan Kernels (`pvault_storage::reader::scan_kernels`).

use super::cluster_ops::{
    PARALLEL_CANDIDATE_GALLOP_MIN_SEQS, RangeAClusterScanStrategy, advance_cluster_gallop,
    advance_iter_past_cluster, advance_iter_past_cluster_from, chunk_has_candidates,
    range_a_cardinality,
};
use super::{CLUSTER_STRIDE_STEP, VaultReader};
use crate::backend::VaultStorage;
use crate::format::{ClusterDirView, PinnedIndexView};
use crate::metadata::MonotonicRunBitmap;
use pvault_core::biophysics::{
    CompiledBiophysPredicate, SoaBiophysView, eval_u16_range_mask64, eval_u16_range_mask64_exact,
};
use pvault_core::simd::eval_u32_adj_diff_range_mask64;
use pvault_core::types::{
    ClusterId, RawClusterMeta, RawSeqEntry, SeqId, SeqLenInterval, ZoneMatch,
};
use rayon::prelude::*;
use roaring::{MultiOps, RoaringBitmap};

/// Packed 6-bit planner flags configuring a fused two-level [`SoaBiophysView`] + `SeqDir` scan.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct SoaScanFlags(u8);

impl SoaScanFlags {
    /// `cluster_pred` must be evaluated on Range A multi-member clusters.
    pub const HAS_CLUSTER_PRED: Self = Self(1 << 0);
    /// `seq_pred` must be evaluated on sequences.
    pub const HAS_SEQ_PRED: Self = Self(1 << 1);
    /// `seq_pred` requires reading `member_deltas` (`pct_id`, `cov`, or `is_centroid`).
    pub const NEEDS_MEMBER_DELTAS: Self = Self(1 << 2);
    /// The conjunction restricts strictly to cluster centroids (`is_centroid = true`).
    pub const ONLY_CENTROIDS: Self = Self(1 << 3);
    /// Range B singletons (`multi_member_seq_end..num_seqs`) can possibly satisfy the query.
    pub const INCLUDE_SINGLETONS: Self = Self(1 << 4);
    /// Range B singletons require per-sequence `cluster_pred` / `seq_pred` evaluation (`centroid_len` / `seq_len`).
    pub const SINGLETON_NEEDS_PRED: Self = Self(1 << 5);

    #[inline]
    #[must_use]
    pub const fn empty() -> Self {
        Self(0)
    }

    #[inline]
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    #[must_use]
    pub const fn with_flag_if(self, flag: Self, cond: bool) -> Self {
        if cond { Self(self.0 | flag.0) } else { self }
    }

    #[inline]
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }
}

/// Superblock step (`1,024` clusters = `24 KiB` of `RawClusterMeta` and `32 KiB` of `RawClusterBiophysZone`).
pub const CLUSTER_SUPERBLOCK_STEP: usize = 1_024;

/// 8-byte L2-resident summary over a 1,024-cluster superblock of `ClusterDir` (`INV-CLUSTER-SUPERBLOCK-1024`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ClusterSuperblockSummary {
    pub max_member_count: u32,
    pub min_centroid_len: u16,
    pub max_centroid_len: u16,
}

impl ClusterSuperblockSummary {
    #[inline]
    #[must_use]
    pub fn from_cluster_chunk(chunk: &[RawClusterMeta]) -> Self {
        let mut max_member_count = 0u32;
        let mut min_centroid_len = u16::MAX;
        let mut max_centroid_len = 0u16;
        for c in chunk {
            if c.member_count > max_member_count {
                max_member_count = c.member_count;
            }
            if c.centroid_len < min_centroid_len {
                min_centroid_len = c.centroid_len;
            }
            if c.centroid_len > max_centroid_len {
                max_centroid_len = c.centroid_len;
            }
        }
        Self {
            max_member_count,
            min_centroid_len,
            max_centroid_len,
        }
    }

    #[inline]
    #[must_use]
    pub fn from_cluster_view(chunk: ClusterDirView<'_>) -> Self {
        let seq_offsets = chunk.seq_offsets();
        let centroid_lens = chunk.centroid_lens();
        let mut max_member_count = 0u32;
        let mut min_centroid_len = u16::MAX;
        let mut max_centroid_len = 0u16;
        for i in 0..chunk.len() {
            let member_count = seq_offsets[i + 1] - seq_offsets[i];
            let centroid_len = centroid_lens[i];
            if member_count > max_member_count {
                max_member_count = member_count;
            }
            if centroid_len < min_centroid_len {
                min_centroid_len = centroid_len;
            }
            if centroid_len > max_centroid_len {
                max_centroid_len = centroid_len;
            }
        }
        Self {
            max_member_count,
            min_centroid_len,
            max_centroid_len,
        }
    }
}

/// Register-resident (`12 bytes`) inclusive bounds on `RawClusterMeta` (`INV-FUSED-CLUSTER-BOUNDS-HOIST`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ClusterMetaBounds {
    pub min_members: u32,
    pub max_members: u32,
    pub min_centroid_len: u16,
    pub max_centroid_len: u16,
}

impl Default for ClusterMetaBounds {
    #[inline]
    fn default() -> Self {
        Self::FULL
    }
}

impl ClusterMetaBounds {
    pub const FULL: Self = Self {
        min_members: 0,
        max_members: u32::MAX,
        min_centroid_len: 0,
        max_centroid_len: u16::MAX,
    };

    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.min_members > self.max_members || self.min_centroid_len > self.max_centroid_len
    }

    #[inline]
    #[must_use]
    pub const fn is_selective_for_range_a(self) -> bool {
        self.min_members >= 256 || self.min_centroid_len >= 1_500 || self.max_centroid_len <= 40
    }

    #[inline]
    #[must_use]
    pub const fn matches_superblock(self, sb: ClusterSuperblockSummary) -> bool {
        sb.max_member_count >= self.min_members
            && sb.max_centroid_len >= self.min_centroid_len
            && sb.min_centroid_len <= self.max_centroid_len
    }

    #[inline]
    #[must_use]
    pub const fn matches(self, cmeta: &RawClusterMeta) -> bool {
        cmeta.member_count >= self.min_members
            && cmeta.member_count <= self.max_members
            && cmeta.centroid_len >= self.min_centroid_len
            && cmeta.centroid_len <= self.max_centroid_len
    }

    #[inline]
    #[must_use]
    pub const fn matches_centroid_len(self, centroid_len: u16) -> bool {
        centroid_len >= self.min_centroid_len && centroid_len <= self.max_centroid_len
    }

    #[inline]
    #[must_use]
    pub const fn centroid_len_interval(self) -> Option<SeqLenInterval> {
        SeqLenInterval::try_new(self.min_centroid_len, self.max_centroid_len)
    }

    #[inline]
    #[must_use]
    pub const fn matches_singleton_bounds(self, seq_len_bounds: Option<SeqLenInterval>) -> bool {
        if self.min_members > 1 || self.max_members < 1 {
            return false;
        }
        let Some(c_iv) = self.centroid_len_interval() else {
            return false;
        };
        match seq_len_bounds {
            Some(s_iv) => c_iv.intersect(s_iv).is_some(),
            None => true,
        }
    }
}

/// Configuration for a Pass 1 cluster-level filter scan (`INV-FUSED-CLUSTER-BOUNDS-HOIST`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ClusterPass1ScanConfig {
    pub cluster_bounds: ClusterMetaBounds,
    pub has_residual_pred: bool,
    pub singleton_policy: SingletonScanPolicy,
}

/// Pre-fused inclusive bounds on planar `SeqDir` member similarity columns (`member_pct_id`,
/// `member_cov`) and centroid role (`INV-SEQ-DIR-PLANAR-MEMBERS`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct MemberSimilarityBounds {
    pub min_pct_id: u8,
    pub max_pct_id: u8,
    pub min_cov: u8,
    pub max_cov: u8,
    pub exclude_centroids: bool,
}

impl Default for MemberSimilarityBounds {
    #[inline]
    fn default() -> Self {
        Self::FULL
    }
}

impl MemberSimilarityBounds {
    pub const FULL: Self = Self {
        min_pct_id: 0,
        max_pct_id: 100,
        min_cov: 0,
        max_cov: 100,
        exclude_centroids: false,
    };

    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.min_pct_id > self.max_pct_id || self.min_cov > self.max_cov
    }

    #[inline]
    #[must_use]
    pub const fn has_pct_id_bounds(self) -> bool {
        self.min_pct_id > 0 || self.max_pct_id < 100
    }

    #[inline]
    #[must_use]
    pub const fn has_cov_bounds(self) -> bool {
        self.min_cov > 0 || self.max_cov < 100
    }

    #[inline]
    #[must_use]
    pub const fn is_active(self) -> bool {
        self.has_pct_id_bounds() || self.has_cov_bounds() || self.exclude_centroids
    }

    #[inline]
    #[must_use]
    pub const fn matches_centroid(self) -> bool {
        !self.exclude_centroids
            && self.min_pct_id <= 100
            && self.max_pct_id >= 100
            && self.min_cov <= 100
            && self.max_cov >= 100
    }

    /// Evaluates a 64-sequence chunk `cur..cur + n` inside multi-member cluster `cluster_idx`
    /// (`cluster_start_seq = cmeta.first_seq_id as usize`) via 64-wide SIMD over planar
    /// `member_pct_id` and `member_cov` (`INV-SEQ-DIR-PLANAR-MEMBERS`).
    #[inline]
    #[must_use]
    pub fn evaluate_cluster_chunk64(
        self,
        seq_dir: crate::format::SeqDirView<'_>,
        cluster_idx: usize,
        cluster_start_seq: usize,
        cur: usize,
        n: usize,
    ) -> u64 {
        if n == 0 {
            return 0;
        }
        if cur == cluster_start_seq {
            let bit0 = u64::from(self.matches_centroid());
            let nc_len = n - 1;
            if nc_len == 0 {
                return bit0;
            }
            let nc_start = cluster_start_seq - cluster_idx;
            let mut nc_mask = (1u64 << nc_len) - 1;
            if self.has_pct_id_bounds() {
                if let Some(s) = seq_dir.member_pct_id().get(nc_start..nc_start + nc_len) {
                    nc_mask &= pvault_core::simd::eval_u8_range_mask64(
                        s,
                        self.min_pct_id,
                        self.max_pct_id,
                    );
                } else {
                    return bit0;
                }
            }
            if nc_mask != 0 && self.has_cov_bounds() {
                if let Some(s) = seq_dir.member_cov().get(nc_start..nc_start + nc_len) {
                    nc_mask &=
                        pvault_core::simd::eval_u8_range_mask64(s, self.min_cov, self.max_cov);
                } else {
                    return bit0;
                }
            }
            bit0 | (nc_mask << 1)
        } else {
            let nc_start = cur - cluster_idx - 1;
            let mut mask = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
            if self.has_pct_id_bounds() {
                if let Some(s) = seq_dir.member_pct_id().get(nc_start..nc_start + n) {
                    mask &= pvault_core::simd::eval_u8_range_mask64(
                        s,
                        self.min_pct_id,
                        self.max_pct_id,
                    );
                } else {
                    return 0;
                }
            }
            if mask != 0 && self.has_cov_bounds() {
                if let Some(s) = seq_dir.member_cov().get(nc_start..nc_start + n) {
                    mask &= pvault_core::simd::eval_u8_range_mask64(s, self.min_cov, self.max_cov);
                } else {
                    return 0;
                }
            }
            mask
        }
    }

    #[inline]
    #[must_use]
    pub fn matches_member_at(
        self,
        seq_dir: crate::format::SeqDirView<'_>,
        cluster_idx: u32,
        first_seq_id: u32,
        raw_seq_id: u32,
    ) -> bool {
        if raw_seq_id == first_seq_id {
            return self.matches_centroid();
        }
        if !self.has_pct_id_bounds() && !self.has_cov_bounds() {
            return true;
        }
        let nc_idx = (raw_seq_id - cluster_idx - 1) as usize;
        if self.has_pct_id_bounds() {
            let Some(&pct) = seq_dir.member_pct_id().get(nc_idx) else {
                return false;
            };
            if pct < self.min_pct_id || pct > self.max_pct_id {
                return false;
            }
        }
        if self.has_cov_bounds() {
            let Some(&cov) = seq_dir.member_cov().get(nc_idx) else {
                return false;
            };
            if cov < self.min_cov || cov > self.max_cov {
                return false;
            }
        }
        true
    }
}

/// Configuration for two-level [`SoaBiophysView`] + cluster zone-map + `SeqDir` scans (`INV-P2-SOA-SIMD`).
#[derive(Copy, Clone, Debug)]
pub struct SoaBiophysScanConfig<'a> {
    /// Compiled quantized biophysical predicates evaluated via planar `SoaBiophysView`.
    pub compiled_biophys: &'a [CompiledBiophysPredicate],
    /// Pre-fused inclusive `RawClusterMeta` bounds (`member_count` and `centroid_len`).
    pub cluster_bounds: ClusterMetaBounds,
    /// Optional fused positive `[min_len, max_len]` sequence length bounds (`INV-SOA-LEN-FUSION`).
    pub seq_len_bounds: Option<SeqLenInterval>,
    /// Pre-fused inclusive planar `SeqDir` member similarity bounds (`member_pct_id`, `member_cov`, `exclude_centroids`).
    pub member_bounds: MemberSimilarityBounds,
    /// Packed planner flags (`SoaScanFlags`, 1 byte).
    pub flags: SoaScanFlags,
}

impl SoaBiophysScanConfig<'_> {
    #[inline]
    #[must_use]
    pub const fn has_cluster_pred(&self) -> bool {
        self.flags.contains(SoaScanFlags::HAS_CLUSTER_PRED)
    }

    #[inline]
    #[must_use]
    pub const fn has_seq_pred(&self) -> bool {
        self.flags.contains(SoaScanFlags::HAS_SEQ_PRED)
    }

    #[inline]
    #[must_use]
    pub const fn needs_member_deltas(&self) -> bool {
        self.flags.contains(SoaScanFlags::NEEDS_MEMBER_DELTAS)
    }

    #[inline]
    #[must_use]
    pub const fn only_centroids(&self) -> bool {
        self.flags.contains(SoaScanFlags::ONLY_CENTROIDS)
    }

    #[inline]
    #[must_use]
    pub const fn include_singletons(&self) -> bool {
        self.flags.contains(SoaScanFlags::INCLUDE_SINGLETONS)
    }

    #[inline]
    #[must_use]
    pub const fn singleton_needs_pred(&self) -> bool {
        self.flags.contains(SoaScanFlags::SINGLETON_NEEDS_PRED)
    }

    #[inline]
    #[must_use]
    pub const fn matches_seq_len(&self, seq_len: u16) -> bool {
        match self.seq_len_bounds {
            Some(iv) => iv.contains(seq_len),
            None => true,
        }
    }

    /// Intersects `cluster_bounds` (`centroid_len == seq_len` and `member_count == 1` on Range B singletons)
    /// into `seq_len_bounds`, returning `None` if no singleton can satisfy the combined bounds.
    #[inline]
    #[must_use]
    pub const fn with_singleton_seq_len_bounds(mut self) -> Option<Self> {
        if self.cluster_bounds.min_members > 1 || self.cluster_bounds.max_members < 1 {
            return None;
        }
        let Some(c_iv) = self.cluster_bounds.centroid_len_interval() else {
            return None;
        };
        let merged = if c_iv.min() == 0 && c_iv.max() == u16::MAX {
            self.seq_len_bounds
        } else {
            match self.seq_len_bounds {
                Some(s_iv) => match s_iv.intersect(c_iv) {
                    Some(iv) => Some(iv),
                    None => return None,
                },
                None => Some(c_iv),
            }
        };
        self.seq_len_bounds = merged;
        Some(self)
    }
}

/// Policy governing whether Range B singleton sequences (`multi_member_seq_end..num_seqs`)
/// are visited during cluster-level or pipelined cluster+`SeqDir` scans (`INV-SINGLETON-PRUNE-PARITY-1`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum SingletonScanPolicy {
    /// Evaluate the predicate across Range B singleton sequences.
    #[default]
    IncludeSingletons,
    /// Skip Range B singleton sequences completely because no singleton can satisfy the query
    /// (e.g., `cluster_size >= 5`, `is_centroid = false`, `pct_id < 100`, `cov < 100`, `conserved_pct < 100`).
    SkipSingletons,
}

impl SingletonScanPolicy {
    #[inline]
    #[must_use]
    pub const fn from_can_match(can_match_any_singleton: bool) -> Self {
        if can_match_any_singleton {
            Self::IncludeSingletons
        } else {
            Self::SkipSingletons
        }
    }

    #[inline]
    #[must_use]
    pub const fn includes_singletons(self) -> bool {
        matches!(self, Self::IncludeSingletons)
    }
}

/// Cohesive outcome of a cluster-level filter scan (`INV-CLUSTER-COUNT-GALLOP-2`).
#[derive(Clone, Debug, Default)]
pub struct ClusterFilterOutcome {
    /// Matching sequence IDs (`[first_seq_id .. first_seq_id + member_count)` for each matched cluster).
    pub bitmap: RoaringBitmap,
    /// Number of unique clusters represented in `bitmap`.
    pub matched_cluster_count: u64,
}

impl ClusterFilterOutcome {
    #[inline]
    fn merge_disjoint(lhs: Self, rhs: Self) -> Self {
        Self {
            bitmap: merge_disjoint_roaring_pair(lhs.bitmap, rhs.bitmap),
            matched_cluster_count: lhs.matched_cluster_count + rhs.matched_cluster_count,
        }
    }
}

/// Candidate universe classification for two-level cluster and `SeqDir` scans.
#[derive(Copy, Clone, Debug)]
enum ScanUniverse<'a> {
    FullVault,
    Candidates {
        base: &'a RoaringBitmap,
        range_a_len: u64,
    },
}

impl<'a> ScanUniverse<'a> {
    #[inline]
    fn from_optional(base: Option<&'a RoaringBitmap>, num_seqs: u64, multi_end: u64) -> Self {
        match base.filter(|b| b.len() < num_seqs) {
            Some(bm) => Self::Candidates {
                base: bm,
                range_a_len: range_a_cardinality(bm, multi_end),
            },
            None => Self::FullVault,
        }
    }
}

/// Borrowed L1-resident `first_seq_id` stride table for galloping cluster scans.
#[derive(Copy, Clone, Debug)]
struct ClusterStrideTable<'a>(&'a [u32]);

impl<'a> ClusterStrideTable<'a> {
    #[inline]
    fn chunk_slice(self, base_c: usize, chunk_cluster_count: usize) -> &'a [u32] {
        let stride_start = base_c / CLUSTER_STRIDE_STEP;
        let stride_end =
            (stride_start + chunk_cluster_count.div_ceil(CLUSTER_STRIDE_STEP)).min(self.0.len());
        self.0.get(stride_start..stride_end).unwrap_or(&[])
    }
}

/// Validated non-empty Range B singleton domain (`multi_end < num_seqs`).
#[derive(Copy, Clone, Debug)]
struct SingletonDomainSpan {
    multi_end: usize,
    num_seqs: usize,
    num_multi_clusters: usize,
}

impl SingletonDomainSpan {
    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "64-bit host usize can represent all sequence and cluster indices"
    )]
    fn from_view(view: &PinnedIndexView<'_>, num_seqs: u64) -> Option<Self> {
        let multi_end = view.header().multi_member_seq_end;
        (multi_end < num_seqs).then_some(Self {
            multi_end: multi_end as usize,
            num_seqs: num_seqs as usize,
            num_multi_clusters: view.header().num_multi_clusters as usize,
        })
    }

    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "ClusterDir count is bounded by u32::MAX"
    )]
    fn cluster_id_for_abs_idx(self, abs_idx: usize) -> Option<ClusterId> {
        let rank = abs_idx - self.multi_end;
        ClusterId::new((self.num_multi_clusters + rank) as u32)
    }

    #[inline]
    fn scan_full_aligned_shards<F>(self, eval_shard: F) -> RoaringBitmap
    where
        F: Fn(usize, usize) -> RoaringBitmap + Sync,
    {
        let num_singletons = self.num_seqs.saturating_sub(self.multi_end);
        if num_singletons >= 65_536 {
            let target_chunks = (rayon::current_num_threads() * 4).clamp(8, 64);
            let base_aligned = self.multi_end & !0xFFFF;
            let total_span = self.num_seqs - base_aligned;
            let chunk_len = total_span
                .div_ceil(target_chunks)
                .max(65_536)
                .next_multiple_of(65_536);
            (0..total_span.div_ceil(chunk_len))
                .into_par_iter()
                .map(|c_idx| {
                    let s = (base_aligned + c_idx * chunk_len).max(self.multi_end);
                    let e = (base_aligned + (c_idx + 1) * chunk_len).min(self.num_seqs);
                    eval_shard(s, e)
                })
                .reduce(RoaringBitmap::new, merge_disjoint_roaring_pair)
        } else {
            eval_shard(self.multi_end, self.num_seqs)
        }
    }
}

#[inline]
fn dispatch_cluster_chunks_full<'a, T, M, R>(
    clusters: ClusterDirView<'a>,
    superblocks: &[ClusterSuperblockSummary],
    empty: fn() -> T,
    merge: R,
    eval_chunk: M,
) -> T
where
    T: Send,
    M: Fn(usize, ClusterDirView<'a>, &[ClusterSuperblockSummary]) -> T + Sync,
    R: Fn(T, T) -> T + Sync + Send,
{
    if clusters.len() >= 4_096 {
        let target_chunks = (rayon::current_num_threads() * 4).clamp(8, 64);
        let chunk_len = clusters
            .len()
            .div_ceil(target_chunks)
            .max(1_024)
            .next_multiple_of(CLUSTER_SUPERBLOCK_STEP);
        let num_chunks = clusters.len().div_ceil(chunk_len);
        (0..num_chunks)
            .into_par_iter()
            .map(|chunk_idx| {
                let base_c = chunk_idx * chunk_len;
                let end_c = (base_c + chunk_len).min(clusters.len());
                let cluster_chunk = clusters.subslice(base_c..end_c);
                let sb_start = base_c / CLUSTER_SUPERBLOCK_STEP;
                let sb_end = (sb_start + cluster_chunk.len().div_ceil(CLUSTER_SUPERBLOCK_STEP))
                    .min(superblocks.len());
                let chunk_sb = superblocks.get(sb_start..sb_end).unwrap_or(&[]);
                eval_chunk(base_c, cluster_chunk, chunk_sb)
            })
            .reduce(empty, merge)
    } else {
        eval_chunk(0, clusters, superblocks)
    }
}

#[inline]
fn dispatch_cluster_chunks_gallop<'a, T, M, R>(
    view: &'a PinnedIndexView<'a>,
    base_bm: &'a RoaringBitmap,
    range_a_len: u64,
    stride: ClusterStrideTable<'a>,
    empty: fn() -> T,
    merge: R,
    eval_chunk: M,
) -> T
where
    T: Send,
    M: Fn(ClusterOnlyGallopSlice<'a>) -> T + Sync,
    R: Fn(T, T) -> T + Sync + Send,
{
    let clusters = view.clusters();
    let multi_end = view.header().multi_member_seq_end;
    if range_a_len >= PARALLEL_CANDIDATE_GALLOP_MIN_SEQS && clusters.len() >= 4_096 {
        let target_chunks = (rayon::current_num_threads() * 4).clamp(8, 64);
        let chunk_len = clusters
            .len()
            .div_ceil(target_chunks)
            .max(1_024)
            .next_multiple_of(CLUSTER_STRIDE_STEP);
        let num_chunks = clusters.len().div_ceil(chunk_len);
        (0..num_chunks)
            .into_par_iter()
            .map(|chunk_idx| {
                let base_c = chunk_idx * chunk_len;
                let end_c = (base_c + chunk_len).min(clusters.len());
                let cluster_chunk = clusters.subslice(base_c..end_c);
                if cluster_chunk.is_empty() {
                    return empty();
                }
                let seq_offsets = cluster_chunk.seq_offsets();
                let chunk_start_seq = seq_offsets[0];
                let chunk_end_seq = u64::from(seq_offsets[cluster_chunk.len()]);
                if !chunk_has_candidates(base_bm, chunk_start_seq, chunk_end_seq) {
                    return empty();
                }
                eval_chunk(ClusterOnlyGallopSlice {
                    cluster_slice: cluster_chunk,
                    base_c,
                    stride: stride.chunk_slice(base_c, cluster_chunk.len()),
                    chunk_start_seq,
                    chunk_end_seq,
                })
            })
            .reduce(empty, merge)
    } else {
        eval_chunk(ClusterOnlyGallopSlice {
            cluster_slice: clusters,
            base_c: 0,
            stride: stride.0,
            chunk_start_seq: 0,
            chunk_end_seq: multi_end,
        })
    }
}

impl<S: VaultStorage> VaultReader<S> {
    /// Filters `base` by a cluster-level predicate `pred(cluster_id, cluster_meta)` in a single
    /// monotonic pass using `RoaringBitmap::iter().advance_to(...)` and an L1-cache galloping cursor
    /// (`O(K_active_clusters log(Δc))`).
    ///
    /// When `base` spans the full vault universe (`base.len() == num_seqs`), walks `ClusterDir`
    /// linearly with zero bitmap iteration or binary search, parallelizing across `rayon` shards
    /// when `clusters.len() >= 4_096`.
    pub fn filter_by_cluster_predicate<F>(&self, base: &RoaringBitmap, pred: F) -> RoaringBitmap
    where
        F: Fn(ClusterId, &RawClusterMeta) -> bool + Sync,
    {
        self.filter_by_cluster_predicate_opt(Some(base), pred)
    }

    /// Filters an optional candidate bitmap `base` (`None` = full vault universe) by a cluster-level
    /// predicate `pred(cluster_id, cluster_meta)`, coalescing contiguous `[run_start..run_end)`
    /// intervals across adjacent matching clusters (`INV-CLUSTER-RUN-COALESCE`) and merging parallel
    /// shards via balanced binary tree reduction (`INV-SHARD-TREE-REDUCE`).
    pub fn filter_by_cluster_predicate_opt<F>(
        &self,
        base: Option<&RoaringBitmap>,
        pred: F,
    ) -> RoaringBitmap
    where
        F: Fn(ClusterId, &RawClusterMeta) -> bool + Sync,
    {
        self.filter_by_cluster_predicate_with_policy_opt(
            base,
            SingletonScanPolicy::IncludeSingletons,
            pred,
        )
        .bitmap
    }

    /// Filters an optional candidate bitmap `base` (`None` = full vault universe) by a cluster-level
    /// predicate `pred(cluster_id, cluster_meta)` under `singleton_policy`, returning both the
    /// matching sequence [`RoaringBitmap`] and the matched cluster count (`INV-SINGLETON-PRUNE-PARITY-1`,
    /// `INV-CLUSTER-COUNT-GALLOP-2`).
    pub fn filter_by_cluster_predicate_with_policy_opt<F>(
        &self,
        base: Option<&RoaringBitmap>,
        singleton_policy: SingletonScanPolicy,
        pred: F,
    ) -> ClusterFilterOutcome
    where
        F: Fn(ClusterId, &RawClusterMeta) -> bool + Sync,
    {
        self.filter_by_cluster_bounds_and_predicate_with_policy_opt(
            base,
            ClusterPass1ScanConfig {
                cluster_bounds: ClusterMetaBounds::FULL,
                has_residual_pred: true,
                singleton_policy,
            },
            pred,
        )
    }

    /// Filters an optional candidate bitmap `base` (`None` = full vault universe) by pre-fused
    /// register `ClusterMetaBounds` and an optional residual `pred(cluster_id, cluster_meta)`
    /// (`INV-FUSED-CLUSTER-BOUNDS-HOIST`).
    pub fn filter_by_cluster_bounds_and_predicate_with_policy_opt<F>(
        &self,
        base: Option<&RoaringBitmap>,
        cfg: ClusterPass1ScanConfig,
        pred: F,
    ) -> ClusterFilterOutcome
    where
        F: Fn(ClusterId, &RawClusterMeta) -> bool + Sync,
    {
        if cfg.cluster_bounds.is_empty() || base.is_some_and(RoaringBitmap::is_empty) {
            return ClusterFilterOutcome::default();
        }
        let view = self.index_view();
        let num_seqs = u64::from(self.metadata.num_seqs());
        if num_seqs == 0 {
            return ClusterFilterOutcome::default();
        }
        let multi_end = view.header().multi_member_seq_end;
        match ScanUniverse::from_optional(base, num_seqs, multi_end) {
            ScanUniverse::FullVault => self.filter_cluster_full_vault(&view, num_seqs, cfg, &pred),
            ScanUniverse::Candidates {
                base: base_bm,
                range_a_len,
            } => self.filter_cluster_candidates_vault(
                &view,
                num_seqs,
                base_bm,
                range_a_len,
                cfg,
                &pred,
            ),
        }
    }

    fn filter_cluster_full_vault<F>(
        &self,
        view: &PinnedIndexView<'_>,
        num_seqs: u64,
        cfg: ClusterPass1ScanConfig,
        pred: &F,
    ) -> ClusterFilterOutcome
    where
        F: Fn(ClusterId, &RawClusterMeta) -> bool + Sync,
    {
        let clusters = view.clusters();
        let superblocks = if cfg.cluster_bounds.is_selective_for_range_a() {
            self.cluster_superblocks(clusters)
        } else {
            &[]
        };
        let seq_lens = view.seq_dir().seq_lens();
        let mut outcome = dispatch_cluster_chunks_full(
            clusters,
            superblocks,
            ClusterFilterOutcome::default,
            ClusterFilterOutcome::merge_disjoint,
            |base_c, cluster_chunk, chunk_sb| {
                filter_cluster_slice_full(cluster_chunk, chunk_sb, base_c, cfg, pred)
            },
        );
        if cfg.singleton_policy.includes_singletons()
            && cfg.cluster_bounds.matches_singleton_bounds(None)
            && let Some(span) = SingletonDomainSpan::from_view(view, num_seqs)
        {
            let singletons_bm = span.scan_full_aligned_shards(|s, e| {
                filter_singletons_cluster_shard(seq_lens, s, e, span, cfg, pred)
            });
            let singletons_cnt = singletons_bm.len();
            outcome = ClusterFilterOutcome::merge_disjoint(
                outcome,
                ClusterFilterOutcome {
                    bitmap: singletons_bm,
                    matched_cluster_count: singletons_cnt,
                },
            );
        }
        outcome
    }

    fn filter_cluster_candidates_vault<F>(
        &self,
        view: &PinnedIndexView<'_>,
        num_seqs: u64,
        base_bm: &RoaringBitmap,
        range_a_len: u64,
        cfg: ClusterPass1ScanConfig,
        pred: &F,
    ) -> ClusterFilterOutcome
    where
        F: Fn(ClusterId, &RawClusterMeta) -> bool + Sync,
    {
        let clusters = view.clusters();
        let seq_lens = view.seq_dir().seq_lens();
        let strategy = RangeAClusterScanStrategy::from_density(range_a_len, clusters.len());
        let stride = ClusterStrideTable(self.cluster_stride_for_strategy(clusters, strategy));
        let mut outcome = dispatch_cluster_chunks_gallop(
            view,
            base_bm,
            range_a_len,
            stride,
            ClusterFilterOutcome::default,
            ClusterFilterOutcome::merge_disjoint,
            |slice| filter_cluster_slice_gallop(slice, base_bm, cfg, pred),
        );
        if cfg.singleton_policy.includes_singletons()
            && cfg.cluster_bounds.matches_singleton_bounds(None)
            && let Some(span) = SingletonDomainSpan::from_view(view, num_seqs)
        {
            let singletons_bm =
                filter_singletons_cluster_candidates(seq_lens, base_bm, span, cfg, pred);
            let singletons_cnt = singletons_bm.len();
            outcome = ClusterFilterOutcome::merge_disjoint(
                outcome,
                ClusterFilterOutcome {
                    bitmap: singletons_bm,
                    matched_cluster_count: singletons_cnt,
                },
            );
        }
        outcome.bitmap = base_bm & &outcome.bitmap;
        outcome
    }

    /// Pipelined operator fusion (`INV-FUSED-CLUSTER-SEQ-SCAN`) combining a cluster-level Pass 1B
    /// predicate `cluster_pred(cluster_id, cluster_meta)` with a sequence-level Pass 2 `SeqDir`
    /// predicate `seq_pred(seq_id, raw_seq_entry)` in a single streaming pass without materializing
    /// an intermediate Pass 1B `RoaringBitmap`.
    pub fn filter_by_cluster_and_seq_predicate_opt<FC, FS>(
        &self,
        base: Option<&RoaringBitmap>,
        cluster_pred: FC,
        seq_pred: FS,
    ) -> RoaringBitmap
    where
        FC: Fn(ClusterId, &RawClusterMeta) -> bool + Sync,
        FS: Fn(SeqId, &RawSeqEntry) -> bool + Sync,
    {
        self.filter_by_cluster_and_seq_predicate_with_policy_opt(
            base,
            SingletonScanPolicy::IncludeSingletons,
            cluster_pred,
            seq_pred,
        )
        .bitmap
    }

    /// Pipelined operator fusion (`INV-FUSED-CLUSTER-SEQ-SCAN` & `INV-SINGLETON-PRUNE-PARITY-1`)
    /// combining a cluster-level Pass 1B predicate `cluster_pred` with a sequence-level Pass 2
    /// `SeqDir` predicate `seq_pred` under `singleton_policy` (`INV-FUSED-PIPELINED-CLUSTER-COUNT-1`).
    pub fn filter_by_cluster_and_seq_predicate_with_policy_opt<FC, FS>(
        &self,
        base: Option<&RoaringBitmap>,
        singleton_policy: SingletonScanPolicy,
        cluster_pred: FC,
        seq_pred: FS,
    ) -> ClusterFilterOutcome
    where
        FC: Fn(ClusterId, &RawClusterMeta) -> bool + Sync,
        FS: Fn(SeqId, &RawSeqEntry) -> bool + Sync,
    {
        if base.is_some_and(RoaringBitmap::is_empty) {
            return ClusterFilterOutcome::default();
        }
        let view = self.index_view();
        let seq_lens = view.seq_dir().seq_lens();
        if seq_lens.is_empty() {
            return ClusterFilterOutcome::default();
        }
        let num_seqs = seq_lens.len() as u64;
        let multi_end = view.header().multi_member_seq_end;
        match ScanUniverse::from_optional(base, num_seqs, multi_end) {
            ScanUniverse::FullVault => self.filter_cluster_and_seq_full_vault(
                &view,
                singleton_policy,
                &cluster_pred,
                &seq_pred,
            ),
            ScanUniverse::Candidates {
                base: base_bm,
                range_a_len,
            } => self.filter_cluster_and_seq_candidates_vault(
                &view,
                base_bm,
                range_a_len,
                singleton_policy,
                &cluster_pred,
                &seq_pred,
            ),
        }
    }

    fn filter_cluster_and_seq_full_vault<FC, FS>(
        &self,
        view: &PinnedIndexView<'_>,
        singleton_policy: SingletonScanPolicy,
        cluster_pred: &FC,
        seq_pred: &FS,
    ) -> ClusterFilterOutcome
    where
        FC: Fn(ClusterId, &RawClusterMeta) -> bool + Sync,
        FS: Fn(SeqId, &RawSeqEntry) -> bool + Sync,
    {
        let _deltas_guard = self.scoped_sequential_member_deltas();
        let clusters = view.clusters();
        let seq_lens = view.seq_dir().seq_lens();
        let num_seqs = seq_lens.len() as u64;
        let mut outcome = dispatch_cluster_chunks_full(
            clusters,
            &[],
            ClusterFilterOutcome::default,
            ClusterFilterOutcome::merge_disjoint,
            |base_c, cluster_chunk, _chunk_sb| {
                filter_cluster_and_seq_slice_full(
                    cluster_chunk,
                    base_c,
                    view,
                    cluster_pred,
                    seq_pred,
                )
            },
        );
        if singleton_policy.includes_singletons()
            && let Some(span) = SingletonDomainSpan::from_view(view, num_seqs)
        {
            let singletons_bm = span.scan_full_aligned_shards(|s, e| {
                filter_singletons_cluster_and_seq_shard(
                    seq_lens,
                    s,
                    e,
                    span,
                    cluster_pred,
                    seq_pred,
                )
            });
            let singletons_cnt = singletons_bm.len();
            outcome = ClusterFilterOutcome::merge_disjoint(
                outcome,
                ClusterFilterOutcome {
                    bitmap: singletons_bm,
                    matched_cluster_count: singletons_cnt,
                },
            );
        }
        outcome
    }

    fn filter_cluster_and_seq_candidates_vault<FC, FS>(
        &self,
        view: &PinnedIndexView<'_>,
        base_bm: &RoaringBitmap,
        range_a_len: u64,
        singleton_policy: SingletonScanPolicy,
        cluster_pred: &FC,
        seq_pred: &FS,
    ) -> ClusterFilterOutcome
    where
        FC: Fn(ClusterId, &RawClusterMeta) -> bool + Sync,
        FS: Fn(SeqId, &RawSeqEntry) -> bool + Sync,
    {
        let clusters = view.clusters();
        let seq_lens = view.seq_dir().seq_lens();
        let num_seqs = seq_lens.len() as u64;
        let strategy = RangeAClusterScanStrategy::from_density(range_a_len, clusters.len());
        let stride = ClusterStrideTable(self.cluster_stride_for_strategy(clusters, strategy));
        let mut outcome = dispatch_cluster_chunks_gallop(
            view,
            base_bm,
            range_a_len,
            stride,
            ClusterFilterOutcome::default,
            ClusterFilterOutcome::merge_disjoint,
            |slice| {
                filter_cluster_and_seq_slice_gallop(slice, view, base_bm, cluster_pred, seq_pred)
            },
        );
        if singleton_policy.includes_singletons()
            && let Some(span) = SingletonDomainSpan::from_view(view, num_seqs)
        {
            let singletons_bm = filter_singletons_cluster_and_seq_candidates(
                seq_lens,
                base_bm,
                span,
                cluster_pred,
                seq_pred,
            );
            let singletons_cnt = singletons_bm.len();
            outcome = ClusterFilterOutcome::merge_disjoint(
                outcome,
                ClusterFilterOutcome {
                    bitmap: singletons_bm,
                    matched_cluster_count: singletons_cnt,
                },
            );
        }
        outcome
    }

    /// Two-level cluster zone-map + planar [`SoaBiophysView`] AVX2 + `SeqDir` scan
    /// (`INV-BIOPHYS-ZONE-PRUNING`, `INV-FUSED-CLUSTER-SEQ-SCAN`, & `INV-P2-SOA-SIMD`).
    pub fn filter_by_cluster_zone_and_seq_predicate_opt<FC, FS>(
        &self,
        base: Option<&RoaringBitmap>,
        cfg: SoaBiophysScanConfig<'_>,
        cluster_pred: FC,
        seq_pred: FS,
    ) -> ClusterFilterOutcome
    where
        FC: Fn(ClusterId, &RawClusterMeta) -> bool + Sync,
        FS: Fn(SeqId, &RawSeqEntry) -> bool + Sync,
    {
        if cfg.cluster_bounds.is_empty() || base.is_some_and(RoaringBitmap::is_empty) {
            return ClusterFilterOutcome::default();
        }
        let view = self.index_view();
        let Some(soa) = view.soa_biophys() else {
            return ClusterFilterOutcome::default();
        };
        let seq_lens = view.seq_dir().seq_lens();
        if seq_lens.is_empty() {
            return ClusterFilterOutcome::default();
        }
        let num_seqs = seq_lens.len() as u64;
        let multi_end = view.header().multi_member_seq_end;
        let active_zone_pred_mask = CompiledBiophysPredicate::active_zone_predicate_mask(
            cfg.compiled_biophys,
            Some(self.column_stats()),
        );
        let ctx = ClusterZoneScanCtx {
            view: &view,
            soa: &soa,
            seq_lens,
            cfg,
            active_zone_pred_mask,
        };
        match ScanUniverse::from_optional(base, num_seqs, multi_end) {
            ScanUniverse::FullVault => {
                self.filter_cluster_zone_full_vault(ctx, &cluster_pred, &seq_pred)
            }
            ScanUniverse::Candidates {
                base: base_bm,
                range_a_len,
            } => self.filter_cluster_zone_candidates_vault(
                ctx,
                base_bm,
                range_a_len,
                &cluster_pred,
                &seq_pred,
            ),
        }
    }

    fn filter_cluster_zone_full_vault<FC, FS>(
        &self,
        ctx: ClusterZoneScanCtx<'_>,
        cluster_pred: &FC,
        seq_pred: &FS,
    ) -> ClusterFilterOutcome
    where
        FC: Fn(ClusterId, &RawClusterMeta) -> bool + Sync,
        FS: Fn(SeqId, &RawSeqEntry) -> bool + Sync,
    {
        let cfg = ctx.cfg;
        let _deltas_guard = (!cfg.only_centroids() && cfg.needs_member_deltas())
            .then(|| self.scoped_sequential_member_deltas());
        let clusters = ctx.view.clusters();
        let superblocks = if cfg.cluster_bounds.is_selective_for_range_a() {
            self.cluster_superblocks(clusters)
        } else {
            &[]
        };
        let num_seqs = ctx.seq_lens.len() as u64;
        let mut outcome = dispatch_cluster_chunks_full(
            clusters,
            superblocks,
            ClusterFilterOutcome::default,
            ClusterFilterOutcome::merge_disjoint,
            |base_c, cluster_chunk, chunk_sb| {
                filter_cluster_zone_and_seq_slice_full(
                    cluster_chunk,
                    chunk_sb,
                    base_c,
                    ctx,
                    cluster_pred,
                    seq_pred,
                )
            },
        );
        if cfg.include_singletons()
            && let Some(span) = SingletonDomainSpan::from_view(ctx.view, num_seqs)
        {
            let singletons_bm =
                filter_singletons_zone_and_seq_full(ctx, span, cluster_pred, seq_pred);
            let singletons_cnt = singletons_bm.len();
            outcome = ClusterFilterOutcome::merge_disjoint(
                outcome,
                ClusterFilterOutcome {
                    bitmap: singletons_bm,
                    matched_cluster_count: singletons_cnt,
                },
            );
        }
        outcome
    }

    fn filter_cluster_zone_candidates_vault<FC, FS>(
        &self,
        ctx: ClusterZoneScanCtx<'_>,
        base_bm: &RoaringBitmap,
        range_a_len: u64,
        cluster_pred: &FC,
        seq_pred: &FS,
    ) -> ClusterFilterOutcome
    where
        FC: Fn(ClusterId, &RawClusterMeta) -> bool + Sync,
        FS: Fn(SeqId, &RawSeqEntry) -> bool + Sync,
    {
        let cfg = ctx.cfg;
        let num_seqs = ctx.seq_lens.len() as u64;
        let clusters = ctx.view.clusters();
        let strategy = RangeAClusterScanStrategy::from_density(range_a_len, clusters.len());
        let stride = ClusterStrideTable(self.cluster_stride_for_strategy(clusters, strategy));
        let mut outcome = dispatch_cluster_chunks_gallop(
            ctx.view,
            base_bm,
            range_a_len,
            stride,
            ClusterFilterOutcome::default,
            ClusterFilterOutcome::merge_disjoint,
            |slice| {
                filter_cluster_zone_and_seq_slice_gallop(
                    slice,
                    ctx,
                    base_bm,
                    cluster_pred,
                    seq_pred,
                )
            },
        );
        if cfg.include_singletons()
            && let Some(span) = SingletonDomainSpan::from_view(ctx.view, num_seqs)
        {
            let singletons_bm = filter_singletons_zone_and_seq_candidates(
                ctx,
                base_bm,
                span,
                cluster_pred,
                seq_pred,
            );
            let singletons_cnt = singletons_bm.len();
            outcome = ClusterFilterOutcome::merge_disjoint(
                outcome,
                ClusterFilterOutcome {
                    bitmap: singletons_bm,
                    matched_cluster_count: singletons_cnt,
                },
            );
        }
        outcome
    }

    /// Filters an optional candidate bitmap `base` (`None` = full vault universe) by a sequence-level
    /// `SeqDir` predicate `pred(seq_id, raw_seq_entry)`.
    pub fn filter_by_seq_entry_predicate<F>(
        &self,
        base: Option<&RoaringBitmap>,
        pred: F,
    ) -> RoaringBitmap
    where
        F: Fn(SeqId, &RawSeqEntry) -> bool + Sync,
    {
        self.filter_by_cluster_and_seq_predicate_opt(base, |_, _| true, pred)
    }
}

#[inline]
const fn singleton_cluster_meta(raw_seq_id: u32, seq_len: u16) -> RawClusterMeta {
    RawClusterMeta {
        first_seq_id: raw_seq_id,
        member_count: 1,
        centroid_len: seq_len,
        delta_shard_id: pvault_core::types::ShardId::MONOLITHIC.get(),
        delta_block_len: 0,
        delta_block_offset: 0,
        centroid_data_offset: 0,
    }
}

#[inline]
const fn singleton_seq_entry(seq_len: u16) -> RawSeqEntry {
    RawSeqEntry {
        local_delta_len: 0,
        seq_len,
        pct_id_to_centroid: 100,
        cov_to_centroid: 100,
    }
}

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "SeqDir and ClusterDir counts are bounded by u32::MAX"
)]
fn filter_singletons_cluster_shard<F>(
    seq_lens: &[u16],
    shard_start: usize,
    shard_end: usize,
    span: SingletonDomainSpan,
    cfg: ClusterPass1ScanConfig,
    pred: &F,
) -> RoaringBitmap
where
    F: Fn(ClusterId, &RawClusterMeta) -> bool,
{
    let bounds = cfg.cluster_bounds;
    if !bounds.matches_singleton_bounds(None) {
        return RoaringBitmap::new();
    }
    let mut acc = RoaringRunAccumulator::new();
    if !cfg.has_residual_pred {
        if bounds.min_centroid_len == 0 && bounds.max_centroid_len == u16::MAX {
            acc.push_range(shard_start as u32, shard_end as u32);
        } else if let Some(iv) = bounds.centroid_len_interval() {
            acc.flush_seq_len_bounds_span(seq_lens, iv, shard_start, shard_end);
        }
        return acc.finish();
    }
    for (rel, &seq_len) in seq_lens[shard_start..shard_end].iter().enumerate() {
        if !bounds.matches_centroid_len(seq_len) {
            continue;
        }
        let abs_idx = shard_start + rel;
        let raw_seq_id = abs_idx as u32;
        let Some(cluster_id) = span.cluster_id_for_abs_idx(abs_idx) else {
            continue;
        };
        let cmeta = singleton_cluster_meta(raw_seq_id, seq_len);
        if pred(cluster_id, &cmeta) {
            acc.push_id(raw_seq_id);
        }
    }
    acc.finish()
}

#[inline]
fn filter_singletons_cluster_candidates<F>(
    seq_lens: &[u16],
    base: &RoaringBitmap,
    span: SingletonDomainSpan,
    cfg: ClusterPass1ScanConfig,
    pred: &F,
) -> RoaringBitmap
where
    F: Fn(ClusterId, &RawClusterMeta) -> bool,
{
    let bounds = cfg.cluster_bounds;
    if !bounds.matches_singleton_bounds(None) {
        return RoaringBitmap::new();
    }
    let Ok(start_u32) = u32::try_from(span.multi_end) else {
        return RoaringBitmap::new();
    };
    let mut local_runs = MonotonicRunBitmap::default();
    let mut iter = base.iter();
    iter.advance_to(start_u32);
    for raw_seq_id in iter {
        let abs_idx = raw_seq_id as usize;
        if abs_idx >= span.num_seqs {
            break;
        }
        let Some(&seq_len) = seq_lens.get(abs_idx) else {
            continue;
        };
        if !bounds.matches_centroid_len(seq_len) {
            continue;
        }
        if cfg.has_residual_pred {
            let Some(cluster_id) = span.cluster_id_for_abs_idx(abs_idx) else {
                continue;
            };
            let cmeta = singleton_cluster_meta(raw_seq_id, seq_len);
            if !pred(cluster_id, &cmeta) {
                continue;
            }
        }
        local_runs.push_monotonic(raw_seq_id);
    }
    local_runs.into_bitmap()
}

#[inline]
fn filter_singletons_cluster_and_seq_shard<FC, FS>(
    seq_lens: &[u16],
    shard_start: usize,
    shard_end: usize,
    span: SingletonDomainSpan,
    cluster_pred: &FC,
    seq_pred: &FS,
) -> RoaringBitmap
where
    FC: Fn(ClusterId, &RawClusterMeta) -> bool,
    FS: Fn(SeqId, &RawSeqEntry) -> bool,
{
    let mut acc = RoaringRunAccumulator::new();
    for (rel, &seq_len) in seq_lens[shard_start..shard_end].iter().enumerate() {
        let abs_idx = shard_start + rel;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "SeqDir and ClusterDir counts are bounded by u32::MAX"
        )]
        let raw_seq_id = abs_idx as u32;
        let (Some(cluster_id), Some(seq_id)) =
            (span.cluster_id_for_abs_idx(abs_idx), SeqId::new(raw_seq_id))
        else {
            continue;
        };
        let cmeta = singleton_cluster_meta(raw_seq_id, seq_len);
        if !cluster_pred(cluster_id, &cmeta) {
            continue;
        }
        let entry = singleton_seq_entry(seq_len);
        if seq_pred(seq_id, &entry) {
            acc.push_id(raw_seq_id);
        }
    }
    acc.finish()
}

#[inline]
fn filter_singletons_cluster_and_seq_candidates<FC, FS>(
    seq_lens: &[u16],
    base: &RoaringBitmap,
    span: SingletonDomainSpan,
    cluster_pred: &FC,
    seq_pred: &FS,
) -> RoaringBitmap
where
    FC: Fn(ClusterId, &RawClusterMeta) -> bool,
    FS: Fn(SeqId, &RawSeqEntry) -> bool,
{
    let Ok(start_u32) = u32::try_from(span.multi_end) else {
        return RoaringBitmap::new();
    };
    let mut local_runs = MonotonicRunBitmap::default();
    let mut iter = base.iter();
    iter.advance_to(start_u32);
    for raw_seq_id in iter {
        let abs_idx = raw_seq_id as usize;
        if abs_idx >= span.num_seqs {
            break;
        }
        let Some(&seq_len) = seq_lens.get(abs_idx) else {
            continue;
        };
        let (Some(cluster_id), Some(seq_id)) =
            (span.cluster_id_for_abs_idx(abs_idx), SeqId::new(raw_seq_id))
        else {
            continue;
        };
        let cmeta = singleton_cluster_meta(raw_seq_id, seq_len);
        if !cluster_pred(cluster_id, &cmeta) {
            continue;
        }
        let entry = singleton_seq_entry(seq_len);
        if seq_pred(seq_id, &entry) {
            local_runs.push_monotonic(raw_seq_id);
        }
    }
    local_runs.into_bitmap()
}

/// Reduces a vector of pairwise-disjoint `RoaringBitmap` shards ordered by ascending `SeqId`
/// into a single `RoaringBitmap` via `roaring::MultiOps::symmetric_difference` (`INV-MONOTONIC-SHARD-REDUCE`).
///
/// Because the shards cover mutually disjoint sequence ID intervals (`S_i \cap S_j = \emptyset`),
/// their symmetric difference is mathematically identical to their union while preserving iterator
/// order and appending containers at the tail in amortized $O(1)$ without $O(C)$ cardinality scans
/// or $O(K \cdot M)$ front-insertion container shifts.
#[cfg(test)]
#[inline]
fn reduce_disjoint_roaring_shards(shards: Vec<RoaringBitmap>) -> RoaringBitmap {
    shards
        .into_iter()
        .fold(RoaringBitmap::new(), merge_disjoint_roaring_pair)
}

/// Merges two disjoint `RoaringBitmap` shards (`lhs` and `rhs` with strictly non-overlapping
/// value ranges or disjoint sets) while avoiding quadratic `Vec::insert` shifts on non-overlapping
/// container keys (`INV-DISJOINT-SHARD-MERGE-2`).
#[inline]
#[must_use]
pub fn merge_disjoint_roaring_pair(mut lhs: RoaringBitmap, rhs: RoaringBitmap) -> RoaringBitmap {
    if lhs.is_empty() {
        return rhs;
    }
    if rhs.is_empty() {
        return lhs;
    }
    let has_boundary_overlap = lhs
        .max()
        .zip(rhs.min())
        .is_some_and(|(max_a, min_b)| (max_a >> 16) == (min_b >> 16));
    let lhs_containers = lhs
        .max()
        .zip(lhs.min())
        .map_or(1, |(hi, lo)| u64::from((hi >> 16) - (lo >> 16)) + 1);
    if !has_boundary_overlap || lhs.len() > lhs_containers * 4_096 {
        [lhs, rhs].symmetric_difference()
    } else if lhs.len() >= rhs.len() {
        lhs |= rhs;
        lhs
    } else {
        lhs |= &rhs;
        lhs
    }
}

/// Coalesces contiguous `SeqId` intervals (`[run_start..run_end)`) and 64-sequence SIMD bitmasks
/// into an L1-resident `65,536`-bit (`[u64; 1024]` = `8 KiB`) 16-bit Roaring container buffer
/// flushed via `RoaringBitmap::from_lsb0_bytes` (`INV-ROARING-LSB0-BLOCK-FLUSH`,
/// `INV-ROARING-INTRA-BLOCK-COALESCE`, & `INV-ROARING-DIRTY-WORD-BOUNDS`).
///
/// Guarantees that each `65,536`-sequence container key `(seq_id >> 16) as u16` is flushed at most
/// once in strictly ascending container-key order, scanning and zeroing only the active dirty word
/// slice `block_words[dirty_word_min..=dirty_word_max]`.
/// Maximum number of disjoint monotonic runs buffered per 65,536-sequence container before
/// spilling to `block_words` (`INV-SCAN-SPARSE-ACCUM-1`).
const MAX_SPARSE_CONTAINER_RUNS: usize = 64;

/// Maximum total elements across `>= 2` disjoint sparse runs in a container before spilling to
/// `block_words`, keeping multi-run `try_push` flushes strictly bounded (`INV-SCAN-SPARSE-ACCUM-1`).
const MAX_SPARSE_MULTI_RUN_ELEMS: usize = 256;

struct RoaringRunAccumulator {
    fragments: Vec<RoaringBitmap>,
    run_bm: RoaringBitmap,
    active_key: u16,
    sparse_len: usize,
    sparse_elems: usize,
    sparse_runs: [(u32, u32); MAX_SPARSE_CONTAINER_RUNS],
    block_dirty: bool,
    dirty_word_min: usize,
    dirty_word_max: usize,
    block_words: [u64; 1024],
}

impl RoaringRunAccumulator {
    #[inline]
    fn new() -> Self {
        Self {
            fragments: Vec::new(),
            run_bm: RoaringBitmap::new(),
            active_key: 0,
            sparse_len: 0,
            sparse_elems: 0,
            sparse_runs: [(0, 0); MAX_SPARSE_CONTAINER_RUNS],
            block_dirty: false,
            dirty_word_min: 1024,
            dirty_word_max: 0,
            block_words: [0u64; 1024],
        }
    }

    #[inline]
    fn mark_dirty_range(&mut self, first_word: usize, last_word: usize) {
        if self.block_dirty {
            self.dirty_word_min = self.dirty_word_min.min(first_word);
            self.dirty_word_max = self.dirty_word_max.max(last_word);
        } else {
            self.dirty_word_min = first_word;
            self.dirty_word_max = last_word;
            self.block_dirty = true;
        }
    }

    #[inline]
    fn or_block_word(&mut self, word_idx: usize, bits: u64) {
        self.block_words[word_idx] |= bits;
        self.mark_dirty_range(word_idx, word_idx);
    }

    #[inline]
    fn set_block_bit_range(&mut self, bit_start: usize, bit_end: usize) {
        if bit_start >= bit_end || bit_end > 65_536 {
            return;
        }
        let first_word = bit_start >> 6;
        let last_word = (bit_end - 1) >> 6;
        self.mark_dirty_range(first_word, last_word);
        let start_bit = bit_start & 63;
        let end_bit = bit_end & 63;
        let first_mask = u64::MAX << start_bit;
        let last_mask = if end_bit == 0 {
            u64::MAX
        } else {
            (1u64 << end_bit) - 1
        };
        if first_word == last_word {
            self.block_words[first_word] |= first_mask & last_mask;
        } else {
            self.block_words[first_word] |= first_mask;
            self.block_words[first_word + 1..last_word].fill(u64::MAX);
            self.block_words[last_word] |= last_mask;
        }
    }

    #[inline]
    fn flush_sparse_runs(&mut self) {
        if self.sparse_len == 0 {
            return;
        }
        if self.sparse_len == 1 {
            let (s, e) = self.sparse_runs[0];
            flush_monotonic_run(&mut self.run_bm, s, e);
        } else {
            for idx in 0..self.sparse_len {
                let (s, e) = self.sparse_runs[idx];
                for seq_id in s..e {
                    if self.run_bm.try_push(seq_id).is_err() {
                        self.run_bm.insert(seq_id);
                    }
                }
            }
        }
        self.sparse_len = 0;
        self.sparse_elems = 0;
    }

    #[inline]
    fn flush_active_block(&mut self) {
        if !self.block_dirty {
            return;
        }
        let min_w = self.dirty_word_min;
        let max_w = self.dirty_word_max;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "min_w < 1024 fits in u32 without truncation"
        )]
        let base_seq = (u32::from(self.active_key) << 16) + (min_w as u32) * 64;
        let dirty_words = &mut self.block_words[min_w..=max_w];
        let bytes: &[u8] = bytemuck::cast_slice(dirty_words);
        let block_bm = RoaringBitmap::from_lsb0_bytes(base_seq, bytes);
        if !block_bm.is_empty() {
            self.fragments.push(block_bm);
        }
        dirty_words.fill(0);
        self.block_dirty = false;
        self.dirty_word_min = 1024;
        self.dirty_word_max = 0;
    }

    #[inline]
    fn flush_active_container(&mut self) {
        if self.sparse_len > 0 {
            self.flush_sparse_runs();
        }
        if self.block_dirty {
            self.flush_active_block();
        }
    }

    #[inline(never)]
    fn spill_sparse_to_block(&mut self) {
        let base_seq = u32::from(self.active_key) << 16;
        let count = self.sparse_len;
        self.sparse_len = 0;
        self.sparse_elems = 0;
        for idx in 0..count {
            let (s, e) = self.sparse_runs[idx];
            self.set_block_bit_range((s - base_seq) as usize, (e - base_seq) as usize);
        }
    }

    #[inline]
    fn push_in_container_range(&mut self, key: u16, start: u32, end: u32) {
        if self.active_key != key {
            self.flush_active_container();
            self.active_key = key;
        }
        if self.block_dirty {
            let base_seq = u32::from(key) << 16;
            self.set_block_bit_range((start - base_seq) as usize, (end - base_seq) as usize);
            return;
        }
        let span_len = (end - start) as usize;
        if self.sparse_len == 0 {
            self.sparse_runs[0] = (start, end);
            self.sparse_len = 1;
            self.sparse_elems = span_len;
            return;
        }
        let last_idx = self.sparse_len - 1;
        let (prev_start, prev_end) = self.sparse_runs[last_idx];
        if start < prev_start {
            self.spill_sparse_to_block();
            let base_seq = u32::from(key) << 16;
            self.set_block_bit_range((start - base_seq) as usize, (end - base_seq) as usize);
            return;
        }
        if start <= prev_end {
            if end > prev_end {
                self.sparse_elems += (end - prev_end) as usize;
                self.sparse_runs[last_idx].1 = end;
            }
            if self.sparse_len > 1 && self.sparse_elems > MAX_SPARSE_MULTI_RUN_ELEMS {
                self.spill_sparse_to_block();
            }
            return;
        }
        let next_elems = self.sparse_elems + span_len;
        if self.sparse_len < MAX_SPARSE_CONTAINER_RUNS && next_elems <= MAX_SPARSE_MULTI_RUN_ELEMS {
            self.sparse_runs[self.sparse_len] = (start, end);
            self.sparse_len += 1;
            self.sparse_elems = next_elems;
        } else {
            self.spill_sparse_to_block();
            let base_seq = u32::from(key) << 16;
            self.set_block_bit_range((start - base_seq) as usize, (end - base_seq) as usize);
        }
    }

    #[inline]
    fn push_id(&mut self, raw_id: u32) {
        let key = (raw_id >> 16) as u16;
        if self.active_key == key && self.block_dirty {
            let bit = (raw_id & 0xFFFF) as usize;
            self.or_block_word(bit >> 6, 1u64 << (bit & 63));
        } else {
            self.push_in_container_range(key, raw_id, raw_id + 1);
        }
    }

    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "cur and chunk_end_u64 are bounded by end <= u32::MAX"
    )]
    fn push_range(&mut self, start: u32, end: u32) {
        if start >= end {
            return;
        }
        let start_key = (start >> 16) as u16;
        let last_key = ((end - 1) >> 16) as u16;
        if start_key == last_key {
            self.push_in_container_range(start_key, start, end);
            return;
        }
        let mut cur = u64::from(start);
        let end_u64 = u64::from(end);
        while cur < end_u64 {
            let key = (cur >> 16) as u16;
            let next_boundary = ((cur >> 16) + 1) << 16;
            let chunk_end_u64 = end_u64.min(next_boundary);
            self.push_in_container_range(key, cur as u32, chunk_end_u64 as u32);
            cur = chunk_end_u64;
        }
    }

    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "SeqDir count is bounded by u32::MAX, so cur fits in u32 and (cur >> 16) fits in u16"
    )]
    fn push_chunk64_mask(&mut self, cur: usize, mask: u64) {
        if mask == 0 {
            return;
        }
        let key = (cur >> 16) as u16;
        if self.active_key != key {
            self.flush_active_container();
            self.active_key = key;
        }
        let bit_in_container = cur & 0xFFFF;
        if !self.block_dirty && bit_in_container + 64 <= 65_536 {
            let ones = mask.count_ones() as usize;
            let base_id = cur as u32;
            let first_seq_id = base_id + mask.trailing_zeros();
            let is_monotonic =
                self.sparse_len == 0 || first_seq_id >= self.sparse_runs[self.sparse_len - 1].1;
            if is_monotonic
                && self.sparse_len + ones <= MAX_SPARSE_CONTAINER_RUNS
                && self.sparse_elems + ones <= MAX_SPARSE_MULTI_RUN_ELEMS
            {
                let mut m = mask;
                while m != 0 {
                    let bit = m.trailing_zeros();
                    let seq_id = base_id + bit;
                    m &= m - 1;
                    if self.sparse_len > 0 && self.sparse_runs[self.sparse_len - 1].1 == seq_id {
                        self.sparse_runs[self.sparse_len - 1].1 = seq_id + 1;
                    } else {
                        self.sparse_runs[self.sparse_len] = (seq_id, seq_id + 1);
                        self.sparse_len += 1;
                    }
                    self.sparse_elems += 1;
                }
                return;
            }
            if self.sparse_len > 0 {
                self.spill_sparse_to_block();
            }
        } else if self.sparse_len > 0 {
            self.spill_sparse_to_block();
        }

        let word_idx = bit_in_container >> 6;
        let bit_shift = bit_in_container & 63;

        if bit_shift == 0 {
            self.or_block_word(word_idx, mask);
        } else {
            self.or_block_word(word_idx, mask << bit_shift);
            let hi_bits = mask >> (64 - bit_shift);
            if hi_bits != 0 {
                if word_idx + 1 < 1024 {
                    self.or_block_word(word_idx + 1, hi_bits);
                } else {
                    self.flush_active_block();
                    self.active_key = key.wrapping_add(1);
                    self.or_block_word(0, hi_bits);
                }
            }
        }
    }

    #[inline]
    fn flush_seq_len_bounds_span(
        &mut self,
        seq_lens: &[u16],
        iv: SeqLenInterval,
        span_start: usize,
        span_end: usize,
    ) -> bool {
        let lo = iv.min();
        let hi = iv.max();
        let mut any_matched = false;
        let mut cur = span_start;
        while cur < span_end {
            let max_to_align = (64 - (cur & 63)) & 63;
            let step_limit = if max_to_align == 0 { 64 } else { max_to_align };
            let n = (span_end - cur).min(step_limit);
            let valid_mask = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
            let mask = if let Some(chunk) = seq_lens.get(cur..).and_then(|s| s.first_chunk::<64>())
            {
                eval_u16_range_mask64_exact(chunk, lo, hi) & valid_mask
            } else {
                eval_u16_range_mask64(&seq_lens[cur..cur + n], lo, hi)
            };
            if mask != 0 {
                any_matched = true;
                self.push_chunk64_mask(cur, mask);
            }
            cur += n;
        }
        any_matched
    }

    #[inline]
    fn flush_soa_biophys_span(
        &mut self,
        soa: &SoaBiophysView<'_>,
        seq_lens: &[u16],
        cfg: SoaBiophysScanConfig<'_>,
        span_start: usize,
        span_end: usize,
    ) {
        let preds = cfg.compiled_biophys;
        let len_bounds = cfg.seq_len_bounds;
        let mut cur = span_start;
        while cur < span_end {
            let max_to_align = (64 - (cur & 63)) & 63;
            let step_limit = if max_to_align == 0 { 64 } else { max_to_align };
            let n = (span_end - cur).min(step_limit);
            let active_mask = if let Some(iv) = len_bounds {
                let valid_mask = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
                let lo = iv.min();
                let hi = iv.max();
                if let Some(chunk) = seq_lens.get(cur..).and_then(|s| s.first_chunk::<64>()) {
                    eval_u16_range_mask64_exact(chunk, lo, hi) & valid_mask
                } else {
                    eval_u16_range_mask64(&seq_lens[cur..cur + n], lo, hi)
                }
            } else if n == 64 {
                u64::MAX
            } else {
                (1u64 << n) - 1
            };
            if active_mask != 0 {
                let mask = soa.evaluate_chunk64_masked(preds, seq_lens, cur, n, active_mask);
                if mask != 0 {
                    self.push_chunk64_mask(cur, mask);
                }
            }
            cur += n;
        }
    }

    #[inline]
    fn finish(mut self) -> RoaringBitmap {
        self.flush_active_container();
        if self.fragments.is_empty() {
            return self.run_bm;
        }
        let mut bm = match self.fragments.len() {
            1 => self.fragments.pop().unwrap_or_default(),
            _ => self.fragments.symmetric_difference(),
        };
        if !self.run_bm.is_empty() {
            bm |= self.run_bm;
        }
        bm
    }
}

#[inline]
fn flush_monotonic_run(bm: &mut RoaringBitmap, start: u32, end: u32) {
    crate::metadata::insert_range_non_run(bm, start, end);
}

/// Shared read-only index and planar [`SoaBiophysView`] context for two-level cluster zone + `SeqDir` scans.
#[derive(Copy, Clone)]
struct ClusterZoneScanCtx<'a> {
    view: &'a PinnedIndexView<'a>,
    soa: &'a SoaBiophysView<'a>,
    seq_lens: &'a [u16],
    cfg: SoaBiophysScanConfig<'a>,
    active_zone_pred_mask: u64,
}

/// Cluster slice and stride parameters for candidate-restricted galloping scans.
#[derive(Copy, Clone)]
struct ClusterOnlyGallopSlice<'a> {
    cluster_slice: ClusterDirView<'a>,
    base_c: usize,
    stride: &'a [u32],
    chunk_start_seq: u32,
    chunk_end_seq: u64,
}

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "SeqDir and ClusterDir counts are bounded by u32::MAX on 64-bit host"
)]
fn filter_singletons_zone_and_seq_shard<FC, FS>(
    ctx: ClusterZoneScanCtx<'_>,
    shard_start: usize,
    shard_end: usize,
    span: SingletonDomainSpan,
    cluster_pred: &FC,
    seq_pred: &FS,
) -> RoaringBitmap
where
    FC: Fn(ClusterId, &RawClusterMeta) -> bool,
    FS: Fn(SeqId, &RawSeqEntry) -> bool,
{
    let seq_lens = ctx.seq_lens;
    let soa = ctx.soa;
    let cfg = ctx.cfg;
    let mut acc = RoaringRunAccumulator::new();
    if cfg.singleton_needs_pred() {
        let mut cur = shard_start;
        while cur < shard_end {
            let n = (shard_end - cur).min(64);
            let mut mask = soa.evaluate_chunk64(cfg.compiled_biophys, seq_lens, cur, n);
            if mask != 0
                && let Some(iv) = cfg.seq_len_bounds
            {
                mask &= eval_u16_range_mask64(&seq_lens[cur..cur + n], iv.min(), iv.max());
            }
            while mask != 0 {
                let bit = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let abs_idx = cur + bit;
                let seq_len = seq_lens[abs_idx];
                let raw_seq_id = abs_idx as u32;
                if cfg.has_cluster_pred() {
                    let Some(cluster_id) = span.cluster_id_for_abs_idx(abs_idx) else {
                        continue;
                    };
                    if !cluster_pred(cluster_id, &singleton_cluster_meta(raw_seq_id, seq_len)) {
                        continue;
                    }
                }
                if cfg.has_seq_pred() {
                    let Some(seq_id) = SeqId::new(raw_seq_id) else {
                        continue;
                    };
                    if !seq_pred(seq_id, &singleton_seq_entry(seq_len)) {
                        continue;
                    }
                }
                acc.push_id(raw_seq_id);
            }
            cur += n;
        }
    } else {
        acc.flush_soa_biophys_span(soa, seq_lens, cfg, shard_start, shard_end);
    }
    acc.finish()
}

#[inline]
fn filter_singletons_zone_and_seq_full<FC, FS>(
    mut ctx: ClusterZoneScanCtx<'_>,
    span: SingletonDomainSpan,
    cluster_pred: &FC,
    seq_pred: &FS,
) -> RoaringBitmap
where
    FC: Fn(ClusterId, &RawClusterMeta) -> bool + Sync,
    FS: Fn(SeqId, &RawSeqEntry) -> bool + Sync,
{
    let Some(singleton_cfg) = ctx.cfg.with_singleton_seq_len_bounds() else {
        return RoaringBitmap::new();
    };
    ctx.cfg = singleton_cfg;
    span.scan_full_aligned_shards(|s, e| {
        filter_singletons_zone_and_seq_shard(ctx, s, e, span, cluster_pred, seq_pred)
    })
}

#[inline]
fn filter_singletons_zone_and_seq_candidates<FC, FS>(
    ctx: ClusterZoneScanCtx<'_>,
    base: &RoaringBitmap,
    span: SingletonDomainSpan,
    cluster_pred: &FC,
    seq_pred: &FS,
) -> RoaringBitmap
where
    FC: Fn(ClusterId, &RawClusterMeta) -> bool,
    FS: Fn(SeqId, &RawSeqEntry) -> bool,
{
    let Some(cfg) = ctx.cfg.with_singleton_seq_len_bounds() else {
        return RoaringBitmap::new();
    };
    let seq_lens = ctx.seq_lens;
    let soa = ctx.soa;
    let Ok(start_u32) = u32::try_from(span.multi_end) else {
        return RoaringBitmap::new();
    };
    let mut local_runs = MonotonicRunBitmap::default();
    let mut iter = base.iter();
    iter.advance_to(start_u32);
    for raw_seq_id in iter {
        let abs_idx = raw_seq_id as usize;
        if abs_idx >= span.num_seqs {
            break;
        }
        let Some(&seq_len) = seq_lens.get(abs_idx) else {
            continue;
        };
        if !cfg.matches_seq_len(seq_len) {
            continue;
        }
        if cfg.singleton_needs_pred() {
            if cfg.has_cluster_pred() {
                let Some(cluster_id) = span.cluster_id_for_abs_idx(abs_idx) else {
                    continue;
                };
                if !cluster_pred(cluster_id, &singleton_cluster_meta(raw_seq_id, seq_len)) {
                    continue;
                }
            }
            if cfg.has_seq_pred() {
                let Some(seq_id) = SeqId::new(raw_seq_id) else {
                    continue;
                };
                if !seq_pred(seq_id, &singleton_seq_entry(seq_len)) {
                    continue;
                }
            }
        }
        if soa.evaluate_member(cfg.compiled_biophys, abs_idx, seq_len) {
            local_runs.push_monotonic(raw_seq_id);
        }
    }
    local_runs.into_bitmap()
}

#[inline]
fn extend_or_flush_cluster_run(
    run_start_seq: &mut u32,
    run_end_seq: &mut u32,
    first_seq_id: u32,
    end_seq_id: u32,
    acc: &mut RoaringRunAccumulator,
) {
    if *run_start_seq == *run_end_seq {
        *run_start_seq = first_seq_id;
        *run_end_seq = end_seq_id;
    } else if *run_end_seq == first_seq_id {
        *run_end_seq = end_seq_id;
    } else {
        acc.push_range(*run_start_seq, *run_end_seq);
        *run_start_seq = first_seq_id;
        *run_end_seq = end_seq_id;
    }
}

#[inline]
fn scan_cluster_block_bounds_simd(
    block: ClusterDirView<'_>,
    bounds: ClusterMetaBounds,
    acc: &mut RoaringRunAccumulator,
    matched_cluster_count: &mut u64,
) {
    let seq_offsets = block.seq_offsets();
    let centroid_lens = block.centroid_lens();
    let full_len = bounds.min_centroid_len == 0 && bounds.max_centroid_len == u16::MAX;
    let mut run_start_seq = 0u32;
    let mut run_end_seq = 0u32;
    let mut rel_base = 0usize;
    while rel_base < block.len() {
        let n = (block.len() - rel_base).min(64);
        let len_mask = if full_len {
            if n == 64 { u64::MAX } else { (1u64 << n) - 1 }
        } else {
            eval_u16_range_mask64(
                &centroid_lens[rel_base..rel_base + n],
                bounds.min_centroid_len,
                bounds.max_centroid_len,
            )
        };
        let mut mask = eval_u32_adj_diff_range_mask64(
            &seq_offsets[rel_base..=rel_base + n],
            bounds.min_members,
            bounds.max_members,
            len_mask,
        );
        *matched_cluster_count += u64::from(mask.count_ones());
        while mask != 0 {
            let bit_start = mask.trailing_zeros() as usize;
            let run_len = (mask >> bit_start).trailing_ones() as usize;
            let first_seq_id = seq_offsets[rel_base + bit_start];
            let end_seq_id = seq_offsets[rel_base + bit_start + run_len];
            extend_or_flush_cluster_run(
                &mut run_start_seq,
                &mut run_end_seq,
                first_seq_id,
                end_seq_id,
                acc,
            );
            mask &= mask.wrapping_add(1u64 << bit_start);
        }
        rel_base += n;
    }
    if run_start_seq < run_end_seq {
        acc.push_range(run_start_seq, run_end_seq);
    }
}

#[inline]
fn filter_cluster_slice_full<F>(
    cluster_slice: ClusterDirView<'_>,
    superblocks: &[ClusterSuperblockSummary],
    base_c: usize,
    cfg: ClusterPass1ScanConfig,
    pred: &F,
) -> ClusterFilterOutcome
where
    F: Fn(ClusterId, &RawClusterMeta) -> bool,
{
    let mut acc = RoaringRunAccumulator::new();
    let mut matched_cluster_count = 0u64;
    let bounds = cfg.cluster_bounds;
    let eval_block = |block: ClusterDirView<'_>,
                      block_base_c: usize,
                      acc: &mut RoaringRunAccumulator,
                      matched_cluster_count: &mut u64| {
        if cfg.has_residual_pred {
            for rel_idx in 0..block.len() {
                let hot_meta = block.hot_meta_at(rel_idx);
                if !bounds.matches(&hot_meta) {
                    continue;
                }
                let cmeta = block.get(rel_idx).unwrap_or(hot_meta);
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "ClusterDir count is bounded by u32::MAX"
                )]
                if let Some(cluster_id) = ClusterId::new((block_base_c + rel_idx) as u32)
                    && pred(cluster_id, &cmeta)
                {
                    let range = cmeta.seq_id_range();
                    acc.push_range(range.start, range.end);
                    *matched_cluster_count += 1;
                }
            }
        } else {
            scan_cluster_block_bounds_simd(block, bounds, acc, matched_cluster_count);
        }
    };

    if !superblocks.is_empty() && bounds.is_selective_for_range_a() {
        for (sb_idx, &sb) in superblocks.iter().enumerate() {
            if !bounds.matches_superblock(sb) {
                continue;
            }
            let start = sb_idx * CLUSTER_SUPERBLOCK_STEP;
            let end = (start + CLUSTER_SUPERBLOCK_STEP).min(cluster_slice.len());
            eval_block(
                cluster_slice.subslice(start..end),
                base_c + start,
                &mut acc,
                &mut matched_cluster_count,
            );
        }
    } else {
        eval_block(cluster_slice, base_c, &mut acc, &mut matched_cluster_count);
    }
    ClusterFilterOutcome {
        bitmap: acc.finish(),
        matched_cluster_count,
    }
}

#[inline]
fn filter_cluster_and_seq_slice_full<FC, FS>(
    cluster_slice: ClusterDirView<'_>,
    base_c: usize,
    view: &PinnedIndexView<'_>,
    cluster_pred: &FC,
    seq_pred: &FS,
) -> ClusterFilterOutcome
where
    FC: Fn(ClusterId, &RawClusterMeta) -> bool,
    FS: Fn(SeqId, &RawSeqEntry) -> bool,
{
    let mut acc = RoaringRunAccumulator::new();
    let mut matched_cluster_count = 0u64;
    for rel_idx in 0..cluster_slice.len() {
        let cmeta = cluster_slice
            .get(rel_idx)
            .unwrap_or_else(|| cluster_slice.hot_meta_at(rel_idx));
        #[expect(
            clippy::cast_possible_truncation,
            reason = "ClusterDir count is bounded by u32::MAX"
        )]
        if let Some(cluster_id) = ClusterId::new((base_c + rel_idx) as u32)
            && cluster_pred(cluster_id, &cmeta)
        {
            let range = cmeta.seq_id_range();
            let mut cluster_matched = false;
            for raw_id in range {
                if let Some(seq_id) = SeqId::new(raw_id)
                    && let Some(entry) =
                        view.seq_entry_in_cluster(cluster_id, cmeta.first_seq_id, seq_id)
                    && seq_pred(seq_id, &entry)
                {
                    acc.push_id(raw_id);
                    cluster_matched = true;
                }
            }
            if cluster_matched {
                matched_cluster_count += 1;
            }
        }
    }
    ClusterFilterOutcome {
        bitmap: acc.finish(),
        matched_cluster_count,
    }
}

#[inline]
fn filter_cluster_and_seq_slice_gallop<FC, FS>(
    slice: ClusterOnlyGallopSlice<'_>,
    view: &PinnedIndexView<'_>,
    base: &RoaringBitmap,
    cluster_pred: &FC,
    seq_pred: &FS,
) -> ClusterFilterOutcome
where
    FC: Fn(ClusterId, &RawClusterMeta) -> bool,
    FS: Fn(SeqId, &RawSeqEntry) -> bool,
{
    let cluster_slice = slice.cluster_slice;
    let base_c = slice.base_c;
    let stride = slice.stride;
    let chunk_start_seq = slice.chunk_start_seq;
    let chunk_end_seq = slice.chunk_end_seq;
    let mut acc = RoaringRunAccumulator::new();
    let mut matched_cluster_count = 0u64;
    let mut cur_rel_c = 0usize;
    let mut iter = base.iter();
    if chunk_start_seq > 0 {
        iter.advance_to(chunk_start_seq);
    }
    let mut pending_seq = iter.next();
    while let Some(raw_seq_id) = pending_seq {
        if u64::from(raw_seq_id) >= chunk_end_seq {
            break;
        }
        let Some((rel_c, hot_meta)) =
            advance_cluster_gallop(cluster_slice, stride, &mut cur_rel_c, raw_seq_id)
        else {
            break;
        };
        let cmeta = cluster_slice.get(rel_c).unwrap_or(hot_meta);
        let next_seq = u64::from(cmeta.first_seq_id) + u64::from(cmeta.member_count);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "ClusterDir count is bounded by u32::MAX"
        )]
        let Some(cluster_id) = ClusterId::new((base_c + rel_c) as u32) else {
            break;
        };
        let cluster_matches = cluster_pred(cluster_id, &cmeta);

        if cluster_matches {
            let member_limit = next_seq.min(chunk_end_seq);
            let mut cur_seq = raw_seq_id;
            let mut cluster_matched = false;
            loop {
                if let Some(seq_id) = SeqId::new(cur_seq)
                    && let Some(entry) =
                        view.seq_entry_in_cluster(cluster_id, cmeta.first_seq_id, seq_id)
                    && seq_pred(seq_id, &entry)
                {
                    acc.push_id(cur_seq);
                    cluster_matched = true;
                }
                match iter.next() {
                    Some(next_cand) if u64::from(next_cand) < member_limit => {
                        cur_seq = next_cand;
                    }
                    other => {
                        pending_seq = other;
                        break;
                    }
                }
            }
            if cluster_matched {
                matched_cluster_count += 1;
            }
        } else {
            pending_seq = advance_iter_past_cluster(&mut iter, next_seq);
        }
    }
    ClusterFilterOutcome {
        bitmap: acc.finish(),
        matched_cluster_count,
    }
}

const DUMMY_SEQ_ENTRY: RawSeqEntry = RawSeqEntry {
    local_delta_len: 0,
    seq_len: 0,
    pct_id_to_centroid: 100,
    cov_to_centroid: 100,
};

#[inline]
fn scan_centroid_block_no_residual_pred(
    block: ClusterDirView<'_>,
    block_base_c: usize,
    bounds: ClusterMetaBounds,
    ctx: ClusterZoneScanCtx<'_>,
    biophys_eval: &pvault_core::biophysics::CentroidBiophysEvaluator<'_>,
    acc: &mut RoaringRunAccumulator,
    matched_cluster_count: &mut u64,
) {
    let seq_offsets = block.seq_offsets();
    let noop_cluster_pred = |_: ClusterId, _: &RawClusterMeta| true;
    if biophys_eval.is_empty() {
        let mut rel_base = 0usize;
        while rel_base < block.len() {
            let n = (block.len() - rel_base).min(64);
            let mut rem = eval_active_cluster_mask64(
                block,
                block_base_c,
                rel_base,
                n,
                bounds,
                false,
                &noop_cluster_pred,
            );
            while rem != 0 {
                let bit = rem.trailing_zeros() as usize;
                rem &= rem - 1;
                acc.push_id(seq_offsets[rel_base + bit]);
                *matched_cluster_count += 1;
            }
            rel_base += n;
        }
        return;
    }
    let centroid_lens = block.centroid_lens();
    let mut rel_base = 0usize;
    while rel_base < block.len() {
        let n = (block.len() - rel_base).min(64);
        let active_mask = eval_active_cluster_mask64(
            block,
            block_base_c,
            rel_base,
            n,
            bounds,
            false,
            &noop_cluster_pred,
        );
        if active_mask != 0 {
            let (alive_mask, all_match_mask) = ctx.soa.evaluate_zone_chunk64(
                ctx.cfg.compiled_biophys,
                block_base_c + rel_base,
                n,
                active_mask,
                u64::MAX,
            );
            let mut rem = alive_mask;
            while rem != 0 {
                let bit = rem.trailing_zeros() as usize;
                rem &= rem - 1;
                let rel_idx = rel_base + bit;
                let raw_id = seq_offsets[rel_idx];
                if (all_match_mask & (1u64 << bit)) != 0
                    || biophys_eval.matches_cluster_centroid(
                        block_base_c + rel_idx,
                        raw_id as usize,
                        centroid_lens[rel_idx],
                    )
                {
                    acc.push_id(raw_id);
                    *matched_cluster_count += 1;
                }
            }
        }
        rel_base += n;
    }
}

#[inline(never)]
fn scan_cluster_zone_centroids_only<FC, FS>(
    cluster_slice: ClusterDirView<'_>,
    superblocks: &[ClusterSuperblockSummary],
    base_c: usize,
    ctx: ClusterZoneScanCtx<'_>,
    cluster_pred: &FC,
    seq_pred: &FS,
) -> ClusterFilterOutcome
where
    FC: Fn(ClusterId, &RawClusterMeta) -> bool,
    FS: Fn(SeqId, &RawSeqEntry) -> bool,
{
    let cfg = ctx.cfg;
    let mut bounds = cfg.cluster_bounds;
    if let Some(iv) = cfg.seq_len_bounds {
        bounds.min_centroid_len = bounds.min_centroid_len.max(iv.min());
        bounds.max_centroid_len = bounds.max_centroid_len.min(iv.max());
    }
    if bounds.is_empty() {
        return ClusterFilterOutcome {
            bitmap: RoaringBitmap::new(),
            matched_cluster_count: 0,
        };
    }
    let mut acc = RoaringRunAccumulator::new();
    let mut matched_cluster_count = 0u64;
    let has_cluster_pred = cfg.has_cluster_pred();
    let has_seq_pred = cfg.has_seq_pred();
    let biophys_eval =
        pvault_core::biophysics::CentroidBiophysEvaluator::new(ctx.soa, cfg.compiled_biophys);
    let has_biophys = !biophys_eval.is_empty();

    let mut eval_block = |block: ClusterDirView<'_>, block_base_c: usize| {
        if !has_cluster_pred && !has_seq_pred {
            scan_centroid_block_no_residual_pred(
                block,
                block_base_c,
                bounds,
                ctx,
                &biophys_eval,
                &mut acc,
                &mut matched_cluster_count,
            );
            return;
        }
        for rel_idx in 0..block.len() {
            let hot_meta = block.hot_meta_at(rel_idx);
            if !bounds.matches(&hot_meta) {
                continue;
            }
            if has_cluster_pred {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "ClusterDir count is bounded by u32::MAX"
                )]
                let Some(cluster_id) = ClusterId::new((block_base_c + rel_idx) as u32) else {
                    continue;
                };
                let full_meta = block.get(rel_idx).unwrap_or(hot_meta);
                if !cluster_pred(cluster_id, &full_meta) {
                    continue;
                }
            }
            let raw_id = hot_meta.first_seq_id;
            if has_seq_pred {
                let Some(seq_id) = SeqId::new(raw_id) else {
                    continue;
                };
                if !seq_pred(seq_id, &singleton_seq_entry(hot_meta.centroid_len)) {
                    continue;
                }
            }
            if !has_biophys
                || biophys_eval.matches_cluster_centroid(
                    block_base_c + rel_idx,
                    raw_id as usize,
                    hot_meta.centroid_len,
                )
            {
                acc.push_id(raw_id);
                matched_cluster_count += 1;
            }
        }
    };

    if !superblocks.is_empty() && bounds.is_selective_for_range_a() {
        for (sb_idx, &sb) in superblocks.iter().enumerate() {
            if bounds.matches_superblock(sb) {
                let start = sb_idx * CLUSTER_SUPERBLOCK_STEP;
                let end = (start + CLUSTER_SUPERBLOCK_STEP).min(cluster_slice.len());
                eval_block(cluster_slice.subslice(start..end), base_c + start);
            }
        }
    } else {
        eval_block(cluster_slice, base_c);
    }
    ClusterFilterOutcome {
        bitmap: acc.finish(),
        matched_cluster_count,
    }
}

#[inline]
fn scan_cluster_zone_member_chunks64<FS>(
    cluster_id: ClusterId,
    cmeta: &RawClusterMeta,
    zone_all_match: bool,
    ctx: ClusterZoneScanCtx<'_>,
    seq_pred: &FS,
    acc: &mut RoaringRunAccumulator,
) -> bool
where
    FS: Fn(SeqId, &RawSeqEntry) -> bool,
{
    let range = cmeta.seq_id_range();
    let start_idx = range.start as usize;
    let end_idx = (range.end as usize).min(ctx.seq_lens.len());
    let has_seq_pred = ctx.cfg.has_seq_pred();
    let needs_deltas = ctx.cfg.needs_member_deltas();
    let len_bounds = ctx.cfg.seq_len_bounds;
    let member_bounds = ctx.cfg.member_bounds;
    let has_member_bounds = member_bounds.is_active();
    let seq_dir = ctx.view.seq_dir();
    let cluster_idx = cluster_id.get() as usize;
    let cluster_mass_q = ctx
        .soa
        .cluster_mean_res_mass_q()
        .get(cluster_idx)
        .copied()
        .unwrap_or(110);
    let mut cur = start_idx;
    let mut any_matched = false;
    while cur < end_idx {
        let n = (end_idx - cur).min(64);
        let mut mask = if zone_all_match {
            if n == 64 { u64::MAX } else { (1u64 << n) - 1 }
        } else {
            ctx.soa.evaluate_chunk64_in_cluster(
                ctx.cfg.compiled_biophys,
                ctx.seq_lens,
                cur,
                n,
                cluster_mass_q,
            )
        };
        if mask != 0
            && let Some(iv) = len_bounds
        {
            mask &= eval_u16_range_mask64(&ctx.seq_lens[cur..cur + n], iv.min(), iv.max());
        }
        if mask != 0 && has_member_bounds {
            mask &= member_bounds.evaluate_cluster_chunk64(seq_dir, cluster_idx, start_idx, cur, n);
        }
        if has_seq_pred {
            while mask != 0 {
                let bit = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let abs_idx = cur + bit;
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "SeqDir count is bounded by u32::MAX"
                )]
                let raw_id = abs_idx as u32;
                let Some(seq_id) = SeqId::new(raw_id) else {
                    continue;
                };
                let entry = if needs_deltas {
                    ctx.view
                        .seq_entry_in_cluster(cluster_id, cmeta.first_seq_id, seq_id)
                        .unwrap_or(DUMMY_SEQ_ENTRY)
                } else {
                    RawSeqEntry {
                        seq_len: ctx.seq_lens[abs_idx],
                        ..DUMMY_SEQ_ENTRY
                    }
                };
                if seq_pred(seq_id, &entry) {
                    acc.push_id(raw_id);
                    any_matched = true;
                }
            }
        } else if mask != 0 {
            acc.push_chunk64_mask(cur, mask);
            any_matched = true;
        }
        cur += n;
    }
    any_matched
}

#[inline(never)]
fn filter_cluster_seq_len_only_slice_full<FC>(
    cluster_slice: ClusterDirView<'_>,
    superblocks: &[ClusterSuperblockSummary],
    base_c: usize,
    ctx: ClusterZoneScanCtx<'_>,
    cluster_pred: &FC,
) -> ClusterFilterOutcome
where
    FC: Fn(ClusterId, &RawClusterMeta) -> bool,
{
    let cfg = ctx.cfg;
    let bounds = cfg.cluster_bounds;
    let has_cluster_pred = cfg.has_cluster_pred();
    let mut state = ZoneCoalesceState::new(ctx.view.clusters().seq_offsets());

    let mut eval_block = |block: ClusterDirView<'_>, block_base_c: usize| {
        for rel_idx in 0..block.len() {
            let hot_meta = block.hot_meta_at(rel_idx);
            if !bounds.matches(&hot_meta) {
                continue;
            }
            if has_cluster_pred {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "ClusterDir count is bounded by u32::MAX"
                )]
                let Some(cluster_id) = ClusterId::new((block_base_c + rel_idx) as u32) else {
                    continue;
                };
                let full_meta = block.get(rel_idx).unwrap_or(hot_meta);
                if !cluster_pred(cluster_id, &full_meta) {
                    continue;
                }
            }
            state.push_all_match(&hot_meta, ctx.soa, ctx.seq_lens, cfg);
        }
    };

    if !superblocks.is_empty() && bounds.is_selective_for_range_a() {
        for (sb_idx, &sb) in superblocks.iter().enumerate() {
            if bounds.matches_superblock(sb) {
                let start = sb_idx * CLUSTER_SUPERBLOCK_STEP;
                let end = (start + CLUSTER_SUPERBLOCK_STEP).min(cluster_slice.len());
                eval_block(cluster_slice.subslice(start..end), base_c + start);
            }
        }
    } else {
        eval_block(cluster_slice, base_c);
    }
    state.finish(ctx.soa, ctx.seq_lens, cfg)
}

#[inline]
const fn subwindow64_mask(rel_start: usize, rel_end: usize) -> u64 {
    let len = rel_end - rel_start;
    if len >= 64 {
        u64::MAX
    } else {
        ((1u64 << len) - 1) << rel_start
    }
}

struct ZoneCoalesceState<'a> {
    acc: RoaringRunAccumulator,
    cluster_seq_offsets: &'a [u32],
    window_base: usize,
    window_some_mask: u64,
    window_all_len_mask: u64,
    window_all_uncond_mask: u64,
    window_cluster_interior: u64,
    window_cluster_ends: u64,
    matched_clusters: u64,
}

impl<'a> ZoneCoalesceState<'a> {
    #[inline]
    fn new(cluster_seq_offsets: &'a [u32]) -> Self {
        Self {
            acc: RoaringRunAccumulator::new(),
            cluster_seq_offsets,
            window_base: usize::MAX,
            window_some_mask: 0,
            window_all_len_mask: 0,
            window_all_uncond_mask: 0,
            window_cluster_interior: 0,
            window_cluster_ends: 0,
            matched_clusters: 0,
        }
    }

    #[inline]
    fn record_cluster_segment(&mut self, sub_mask: u64, rel_end: usize, uncounted_mask: u64) {
        let end_bit = (1u64 << (rel_end - 1)) & uncounted_mask;
        let interior = (sub_mask & uncounted_mask) ^ end_bit;
        self.window_cluster_interior |= interior;
        self.window_cluster_ends |= end_bit;
    }

    #[inline]
    fn flush_all(
        &mut self,
        soa: &SoaBiophysView<'_>,
        seq_lens: &[u16],
        cfg: SoaBiophysScanConfig<'_>,
    ) -> bool {
        let union_mask =
            self.window_some_mask | self.window_all_len_mask | self.window_all_uncond_mask;
        if union_mask == 0 {
            self.window_base = usize::MAX;
            self.window_cluster_interior = 0;
            self.window_cluster_ends = 0;
            return false;
        }
        let base = self.window_base;
        let n = seq_lens.len().saturating_sub(base).min(64);
        let mut span_matched = false;
        if n > 0 {
            let valid_mask = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
            let some_raw_active = self.window_some_mask & valid_mask;
            let some_raw_matched = if some_raw_active != 0 {
                soa.evaluate_chunk64_masked_with_clusters(
                    cfg.compiled_biophys,
                    seq_lens,
                    base,
                    n,
                    some_raw_active,
                    self.cluster_seq_offsets,
                )
            } else {
                0
            };
            let need_len = (some_raw_matched | (self.window_all_len_mask & valid_mask)) != 0;
            let len_mask = if need_len && let Some(iv) = cfg.seq_len_bounds {
                let lo = iv.min();
                let hi = iv.max();
                if let Some(chunk) = seq_lens.get(base..).and_then(|s| s.first_chunk::<64>()) {
                    eval_u16_range_mask64_exact(chunk, lo, hi) & valid_mask
                } else {
                    eval_u16_range_mask64(&seq_lens[base..base + n], lo, hi)
                }
            } else {
                valid_mask
            };

            let some_matched = some_raw_matched & len_mask;
            let all_len_matched = self.window_all_len_mask & len_mask;
            let final_mask =
                some_matched | all_len_matched | (self.window_all_uncond_mask & valid_mask);
            if final_mask != 0 {
                self.acc.push_chunk64_mask(base, final_mask);
            }
            let interior = self.window_cluster_interior;
            let cluster_hits = (((final_mask & interior).wrapping_add(interior)) | final_mask)
                & self.window_cluster_ends;
            self.matched_clusters += u64::from(cluster_hits.count_ones());
            span_matched = (cluster_hits >> 63) != 0;
        }
        self.window_base = usize::MAX;
        self.window_some_mask = 0;
        self.window_all_len_mask = 0;
        self.window_all_uncond_mask = 0;
        self.window_cluster_interior = 0;
        self.window_cluster_ends = 0;
        span_matched
    }

    #[inline]
    fn push_all_match_len_filtered(
        &mut self,
        cmeta: &RawClusterMeta,
        soa: &SoaBiophysView<'_>,
        seq_lens: &[u16],
        cfg: SoaBiophysScanConfig<'_>,
    ) {
        let range = cmeta.seq_id_range();
        let start_idx = range.start as usize;
        let end_idx = (range.end as usize).min(seq_lens.len());
        if start_idx >= end_idx {
            return;
        }
        let first_base = start_idx & !63;
        if self.window_base != first_base {
            if self.window_base != usize::MAX {
                let _ = self.flush_all(soa, seq_lens, cfg);
            }
            self.window_base = first_base;
        }
        let first_end = end_idx.min(first_base + 64);
        let first_rel_end = first_end - first_base;
        let first_mask = subwindow64_mask(start_idx - first_base, first_rel_end);
        self.window_all_len_mask |= first_mask;
        self.record_cluster_segment(first_mask, first_rel_end, u64::MAX);

        let mut cur = first_end;
        let mut uncounted_mask = u64::MAX;
        while cur < end_idx {
            let span_matched = self.flush_all(soa, seq_lens, cfg);
            uncounted_mask &= u64::from(span_matched).wrapping_sub(1);
            self.window_base = cur;
            let rel_end = (end_idx - cur).min(64);
            let sub_mask = if rel_end == 64 {
                u64::MAX
            } else {
                (1u64 << rel_end) - 1
            };
            self.window_all_len_mask |= sub_mask;
            self.record_cluster_segment(sub_mask, rel_end, uncounted_mask);
            cur += rel_end;
        }
    }

    #[inline]
    fn push_all_match(
        &mut self,
        cmeta: &RawClusterMeta,
        soa: &SoaBiophysView<'_>,
        seq_lens: &[u16],
        cfg: SoaBiophysScanConfig<'_>,
    ) {
        if cmeta.member_count == 1 {
            if cfg.matches_seq_len(cmeta.centroid_len) {
                self.matched_clusters += 1;
                let idx = cmeta.first_seq_id as usize;
                let base = idx & !63;
                if self.window_base == base {
                    self.window_all_uncond_mask |= 1u64 << (idx & 63);
                } else {
                    let _ = self.flush_all(soa, seq_lens, cfg);
                    self.acc.push_id(cmeta.first_seq_id);
                }
            }
            return;
        }
        let range = cmeta.seq_id_range();
        if cfg.seq_len_bounds.is_some() {
            self.push_all_match_len_filtered(cmeta, soa, seq_lens, cfg);
        } else {
            let start_idx = range.start as usize;
            let end_idx = range.end as usize;
            if start_idx < end_idx {
                self.matched_clusters += 1;
                let start_base = start_idx & !63;
                if self.window_base == start_base && end_idx <= start_base + 64 {
                    self.window_all_uncond_mask |=
                        subwindow64_mask(start_idx - start_base, end_idx - start_base);
                } else {
                    let _ = self.flush_all(soa, seq_lens, cfg);
                    self.acc.push_range(range.start, range.end);
                }
            }
        }
    }

    #[inline]
    fn push_some_may_match_cluster_run(
        &mut self,
        c_block_seq_offsets: &[u32],
        rel_start: usize,
        run_len: usize,
        soa: &SoaBiophysView<'_>,
        seq_lens: &[u16],
        cfg: SoaBiophysScanConfig<'_>,
    ) {
        let start_seq = c_block_seq_offsets[rel_start] as usize;
        let end_seq = (c_block_seq_offsets[rel_start + run_len] as usize).min(seq_lens.len());
        if start_seq >= end_seq {
            return;
        }
        let first_base = start_seq & !63;
        if self.window_base != first_base {
            if self.window_base != usize::MAX {
                let _ = self.flush_all(soa, seq_lens, cfg);
            }
            self.window_base = first_base;
        }
        if end_seq - start_seq == run_len {
            let first_end = end_seq.min(first_base + 64);
            let first_mask = subwindow64_mask(start_seq - first_base, first_end - first_base);
            self.window_some_mask |= first_mask;
            self.window_cluster_ends |= first_mask;
            if first_end < end_seq {
                let _ = self.flush_all(soa, seq_lens, cfg);
                self.window_base = first_end;
                let second_len = end_seq - first_end;
                let second_mask = if second_len == 64 {
                    u64::MAX
                } else {
                    (1u64 << second_len) - 1
                };
                self.window_some_mask |= second_mask;
                self.window_cluster_ends |= second_mask;
            }
            return;
        }
        if end_seq <= first_base + 64 {
            let run_mask = subwindow64_mask(start_seq - first_base, end_seq - first_base);
            let end_bits = if run_len == 1 {
                1u64 << ((end_seq - 1) & 63)
            } else {
                let mut bits = 0u64;
                for &c_end in &c_block_seq_offsets[rel_start + 1..=rel_start + run_len] {
                    bits |= 1u64 << ((c_end as usize - 1) & 63);
                }
                bits
            };
            self.window_some_mask |= run_mask;
            self.window_cluster_ends |= end_bits;
            self.window_cluster_interior |= run_mask ^ end_bits;
            return;
        }
        for i in 0..run_len {
            let c_start = c_block_seq_offsets[rel_start + i] as usize;
            let c_end = (c_block_seq_offsets[rel_start + i + 1] as usize).min(seq_lens.len());
            if c_start >= c_end {
                continue;
            }
            let c_first_base = c_start & !63;
            if self.window_base != c_first_base {
                let _ = self.flush_all(soa, seq_lens, cfg);
                self.window_base = c_first_base;
            }
            let c_first_end = c_end.min(c_first_base + 64);
            let c_first_rel_end = c_first_end - c_first_base;
            let c_first_mask = subwindow64_mask(c_start - c_first_base, c_first_rel_end);
            self.window_some_mask |= c_first_mask;
            self.record_cluster_segment(c_first_mask, c_first_rel_end, u64::MAX);

            let mut cur = c_first_end;
            let mut uncounted_mask = u64::MAX;
            while cur < c_end {
                let span_matched = self.flush_all(soa, seq_lens, cfg);
                uncounted_mask &= u64::from(span_matched).wrapping_sub(1);
                self.window_base = cur;
                let rel_end = (c_end - cur).min(64);
                let sub_mask = if rel_end == 64 {
                    u64::MAX
                } else {
                    (1u64 << rel_end) - 1
                };
                self.window_some_mask |= sub_mask;
                self.record_cluster_segment(sub_mask, rel_end, uncounted_mask);
                cur += rel_end;
            }
        }
    }

    #[inline]
    fn push_all_match_uncond_cluster_run(
        &mut self,
        c_block_seq_offsets: &[u32],
        rel_start: usize,
        run_len: usize,
        soa: &SoaBiophysView<'_>,
        seq_lens: &[u16],
        cfg: SoaBiophysScanConfig<'_>,
    ) {
        let start_seq = c_block_seq_offsets[rel_start];
        let end_seq = c_block_seq_offsets[rel_start + run_len];
        if start_seq >= end_seq {
            return;
        }
        self.matched_clusters += run_len as u64;
        let start_idx = start_seq as usize;
        let end_idx = end_seq as usize;
        let start_base = start_idx & !63;
        if self.window_base == start_base && end_idx <= start_base + 64 {
            self.window_all_uncond_mask |=
                subwindow64_mask(start_idx - start_base, end_idx - start_base);
        } else {
            let _ = self.flush_all(soa, seq_lens, cfg);
            self.acc.push_range(start_seq, end_seq);
        }
    }

    #[inline]
    fn finish(
        mut self,
        soa: &SoaBiophysView<'_>,
        seq_lens: &[u16],
        cfg: SoaBiophysScanConfig<'_>,
    ) -> ClusterFilterOutcome {
        let _ = self.flush_all(soa, seq_lens, cfg);
        ClusterFilterOutcome {
            bitmap: self.acc.finish(),
            matched_cluster_count: self.matched_clusters,
        }
    }
}

#[inline]
fn eval_active_cluster_mask64<FC>(
    c_block: ClusterDirView<'_>,
    block_base_c: usize,
    rel_base: usize,
    n: usize,
    bounds: ClusterMetaBounds,
    has_cluster_pred: bool,
    cluster_pred: &FC,
) -> u64
where
    FC: Fn(ClusterId, &RawClusterMeta) -> bool,
{
    if !has_cluster_pred && bounds == ClusterMetaBounds::FULL {
        return if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
    }
    if !has_cluster_pred && bounds.min_members == 0 && bounds.max_members == u32::MAX {
        return eval_u16_range_mask64(
            &c_block.centroid_lens()[rel_base..rel_base + n],
            bounds.min_centroid_len,
            bounds.max_centroid_len,
        );
    }
    if !has_cluster_pred {
        let len_mask = if bounds.min_centroid_len == 0 && bounds.max_centroid_len == u16::MAX {
            if n == 64 { u64::MAX } else { (1u64 << n) - 1 }
        } else {
            eval_u16_range_mask64(
                &c_block.centroid_lens()[rel_base..rel_base + n],
                bounds.min_centroid_len,
                bounds.max_centroid_len,
            )
        };
        if len_mask == 0 {
            return 0;
        }
        return eval_u32_adj_diff_range_mask64(
            &c_block.seq_offsets()[rel_base..=rel_base + n],
            bounds.min_members,
            bounds.max_members,
            len_mask,
        );
    }
    let mut m = 0u64;
    for i in 0..n {
        let rel_idx = rel_base + i;
        let hot_meta = c_block.hot_meta_at(rel_idx);
        if !bounds.matches(&hot_meta) {
            continue;
        }
        if has_cluster_pred {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "ClusterDir count is bounded by u32::MAX"
            )]
            let cid_opt = ClusterId::new((block_base_c + rel_idx) as u32);
            let full_meta = c_block.get(rel_idx).unwrap_or(hot_meta);
            if !cid_opt.is_some_and(|cid| cluster_pred(cid, &full_meta)) {
                continue;
            }
        }
        m |= 1u64 << i;
    }
    m
}

#[inline]
fn consume_zone_chunk64_fast_runs(
    c_block: ClusterDirView<'_>,
    rel_base: usize,
    alive_mask: u64,
    all_match_mask: u64,
    ctx: ClusterZoneScanCtx<'_>,
    state: &mut ZoneCoalesceState<'_>,
) {
    let cfg = ctx.cfg;
    let c_seq_offsets = c_block.seq_offsets();
    let some_mask = alive_mask & !all_match_mask;
    let mut rem = alive_mask;
    while rem != 0 {
        let bit = rem.trailing_zeros() as usize;
        let rel_idx = rel_base + bit;
        if (all_match_mask & (1u64 << bit)) != 0 {
            if cfg.seq_len_bounds.is_none() {
                let shifted_all = all_match_mask >> bit;
                let run_len = (!shifted_all).trailing_zeros() as usize;
                state.push_all_match_uncond_cluster_run(
                    c_seq_offsets,
                    rel_idx,
                    run_len,
                    ctx.soa,
                    ctx.seq_lens,
                    cfg,
                );
                let clear_mask = if bit + run_len >= 64 {
                    0
                } else {
                    u64::MAX << (bit + run_len)
                };
                rem &= clear_mask;
            } else {
                rem &= rem - 1;
                let cmeta = c_block.hot_meta_at(rel_idx);
                state.push_all_match(&cmeta, ctx.soa, ctx.seq_lens, cfg);
            }
        } else {
            let shifted_some = some_mask >> bit;
            let run_len = (!shifted_some).trailing_zeros() as usize;
            state.push_some_may_match_cluster_run(
                c_seq_offsets,
                rel_idx,
                run_len,
                ctx.soa,
                ctx.seq_lens,
                cfg,
            );
            let clear_mask = if bit + run_len >= 64 {
                0
            } else {
                u64::MAX << (bit + run_len)
            };
            rem &= clear_mask;
        }
    }
}

#[inline]
fn filter_cluster_zone_and_seq_slice_full<FC, FS>(
    cluster_slice: ClusterDirView<'_>,
    superblocks: &[ClusterSuperblockSummary],
    base_c: usize,
    ctx: ClusterZoneScanCtx<'_>,
    cluster_pred: &FC,
    seq_pred: &FS,
) -> ClusterFilterOutcome
where
    FC: Fn(ClusterId, &RawClusterMeta) -> bool,
    FS: Fn(SeqId, &RawSeqEntry) -> bool,
{
    let cfg = ctx.cfg;
    if cfg.only_centroids() {
        return scan_cluster_zone_centroids_only(
            cluster_slice,
            superblocks,
            base_c,
            ctx,
            cluster_pred,
            seq_pred,
        );
    }
    let has_seq_pred = cfg.has_seq_pred();
    let has_member_bounds = cfg.member_bounds.is_active();
    if cfg.compiled_biophys.is_empty() && !has_seq_pred && !has_member_bounds {
        return filter_cluster_seq_len_only_slice_full(
            cluster_slice,
            superblocks,
            base_c,
            ctx,
            cluster_pred,
        );
    }

    let mut state = ZoneCoalesceState::new(ctx.view.clusters().seq_offsets());
    let bounds = cfg.cluster_bounds;
    let has_cluster_pred = cfg.has_cluster_pred();

    let mut eval_block = |c_block: ClusterDirView<'_>, block_base_c: usize| {
        let mut rel_base = 0usize;
        while rel_base < c_block.len() {
            let n = (c_block.len() - rel_base).min(64);
            let active_cluster_mask = eval_active_cluster_mask64(
                c_block,
                block_base_c,
                rel_base,
                n,
                bounds,
                has_cluster_pred,
                cluster_pred,
            );

            if active_cluster_mask != 0 {
                let (alive_mask, all_match_mask) = ctx.soa.evaluate_zone_chunk64(
                    cfg.compiled_biophys,
                    block_base_c + rel_base,
                    n,
                    active_cluster_mask,
                    ctx.active_zone_pred_mask,
                );
                if !has_seq_pred && !has_member_bounds {
                    consume_zone_chunk64_fast_runs(
                        c_block,
                        rel_base,
                        alive_mask,
                        all_match_mask,
                        ctx,
                        &mut state,
                    );
                } else {
                    let mut rem = alive_mask;
                    while rem != 0 {
                        let bit = rem.trailing_zeros() as usize;
                        rem &= rem - 1;
                        let rel_idx = rel_base + bit;
                        let cmeta = c_block.hot_meta_at(rel_idx);
                        let is_all_match = (all_match_mask & (1u64 << bit)) != 0;
                        let _ = state.flush_all(ctx.soa, ctx.seq_lens, cfg);
                        #[expect(
                            clippy::cast_possible_truncation,
                            reason = "ClusterDir count is bounded by u32::MAX"
                        )]
                        if let Some(cluster_id) = ClusterId::new((block_base_c + rel_idx) as u32)
                            && scan_cluster_zone_member_chunks64(
                                cluster_id,
                                &cmeta,
                                is_all_match,
                                ctx,
                                seq_pred,
                                &mut state.acc,
                            )
                        {
                            state.matched_clusters += 1;
                        }
                    }
                }
            }
            rel_base += n;
        }
    };

    if !superblocks.is_empty() && bounds.is_selective_for_range_a() {
        for (sb_idx, &sb) in superblocks.iter().enumerate() {
            if bounds.matches_superblock(sb) {
                let start = sb_idx * CLUSTER_SUPERBLOCK_STEP;
                let end = (start + CLUSTER_SUPERBLOCK_STEP).min(cluster_slice.len());
                eval_block(cluster_slice.subslice(start..end), base_c + start);
            }
        }
    } else {
        eval_block(cluster_slice, base_c);
    }
    state.finish(ctx.soa, ctx.seq_lens, cfg)
}

#[derive(Copy, Clone)]
struct GallopClusterMatchParams {
    cluster_id: ClusterId,
    zone_all_match: bool,
    member_limit: u64,
    first_cand: u32,
}

/// Lazily-populated 64-sequence aligned SIMD evaluation cache for [`evaluate_gallop_cluster_candidates`]
/// (`INV-GALLOP-CHUNK64-WINDOW-CACHE`).
///
/// Avoids computing a 64-sequence SIMD bitmask on sparse 64-sequence blocks (`< 8` candidates),
/// while amortizing `SoaBiophysView::evaluate_chunk64` and `eval_u16_range_mask64` across all
/// remaining candidates whenever a 64-sequence window contains a dense candidate cluster (`>= 8` hits).
#[derive(Copy, Clone)]
struct GallopChunk64Cache {
    seen_block_base: usize,
    seen_hits: u8,
    cached_mass_q: u8,
    cached_block_base: usize,
    cached_mask: u64,
}

const GALLOP_CHUNK64_MIN_HITS: u8 = 8;
const GALLOP_CHUNK64_MIN_CLUSTER_MEMBERS: u32 = 32;

impl GallopChunk64Cache {
    #[inline]
    const fn new() -> Self {
        Self {
            seen_block_base: usize::MAX,
            seen_hits: 0,
            cached_mass_q: 0,
            cached_block_base: usize::MAX,
            cached_mask: 0,
        }
    }

    #[inline]
    fn matches_biophys(
        &mut self,
        ctx: ClusterZoneScanCtx<'_>,
        abs_idx: usize,
        seq_len: u16,
        cluster_mass_q: u8,
    ) -> bool {
        let cfg = ctx.cfg;
        let block_base = abs_idx & !63;
        let bit = 1u64 << (abs_idx & 63);
        if self.cached_block_base == block_base && self.cached_mass_q == cluster_mass_q {
            return (self.cached_mask & bit) != 0;
        }
        if self.seen_block_base == block_base {
            self.seen_hits = self.seen_hits.saturating_add(1);
            if self.seen_hits >= GALLOP_CHUNK64_MIN_HITS {
                let n = ctx.seq_lens.len().saturating_sub(block_base).min(64);
                let mask = ctx.soa.evaluate_chunk64_in_cluster(
                    cfg.compiled_biophys,
                    ctx.seq_lens,
                    block_base,
                    n,
                    cluster_mass_q,
                );
                self.cached_block_base = block_base;
                self.cached_mass_q = cluster_mass_q;
                self.cached_mask = mask;
                return (mask & bit) != 0;
            }
        } else {
            self.seen_block_base = block_base;
            self.seen_hits = 1;
        }
        ctx.soa
            .evaluate_member_with_mass(cfg.compiled_biophys, abs_idx, seq_len, cluster_mass_q)
    }
}

struct GallopScanState {
    acc: RoaringRunAccumulator,
    chunk_cache: GallopChunk64Cache,
}

#[inline]
fn evaluate_gallop_cluster_candidates<FS>(
    params: GallopClusterMatchParams,
    cmeta: &RawClusterMeta,
    iter: &mut roaring::bitmap::Iter<'_>,
    ctx: ClusterZoneScanCtx<'_>,
    seq_pred: &FS,
    state: &mut GallopScanState,
) -> (Option<u32>, bool)
where
    FS: Fn(SeqId, &RawSeqEntry) -> bool,
{
    let cfg = ctx.cfg;
    let cluster_mass_q = ctx
        .soa
        .cluster_mean_res_mass_q()
        .get(params.cluster_id.get() as usize)
        .copied()
        .unwrap_or(110);
    if cfg.only_centroids() {
        let mut matched = false;
        if params.first_cand == cmeta.first_seq_id {
            let abs_idx = params.first_cand as usize;
            let pass_seq = !cfg.has_seq_pred()
                || SeqId::new(params.first_cand).is_some_and(|seq_id| {
                    seq_pred(seq_id, &singleton_seq_entry(cmeta.centroid_len))
                });
            if cfg.matches_seq_len(cmeta.centroid_len)
                && pass_seq
                && (params.zone_all_match
                    || ctx.soa.evaluate_member_with_mass(
                        cfg.compiled_biophys,
                        abs_idx,
                        cmeta.centroid_len,
                        cluster_mass_q,
                    ))
            {
                state.acc.push_id(params.first_cand);
                matched = true;
            }
        }
        return (
            advance_iter_past_cluster_from(iter, params.first_cand, params.member_limit),
            matched,
        );
    }

    let has_seq_pred = cfg.has_seq_pred();
    let needs_deltas = cfg.needs_member_deltas();
    let member_bounds = cfg.member_bounds;
    let has_member_bounds = member_bounds.is_active();
    let seq_dir = ctx.view.seq_dir();
    let raw_cid = params.cluster_id.get();
    let use_chunk64_cache =
        !params.zone_all_match && cmeta.member_count >= GALLOP_CHUNK64_MIN_CLUSTER_MEMBERS;
    let mut cur_seq = params.first_cand;
    let mut cluster_matched = false;
    loop {
        let abs_idx = cur_seq as usize;
        if let Some(&seq_len) = ctx.seq_lens.get(abs_idx)
            && cfg.matches_seq_len(seq_len)
            && (!has_member_bounds
                || member_bounds.matches_member_at(seq_dir, raw_cid, cmeta.first_seq_id, cur_seq))
            && (params.zone_all_match
                || if use_chunk64_cache {
                    state
                        .chunk_cache
                        .matches_biophys(ctx, abs_idx, seq_len, cluster_mass_q)
                } else {
                    ctx.soa.evaluate_member_with_mass(
                        cfg.compiled_biophys,
                        abs_idx,
                        seq_len,
                        cluster_mass_q,
                    )
                })
        {
            let pass_seq = if has_seq_pred {
                let Some(seq_id) = SeqId::new(cur_seq) else {
                    break;
                };
                let entry = if needs_deltas {
                    ctx.view
                        .seq_entry_in_cluster(params.cluster_id, cmeta.first_seq_id, seq_id)
                        .unwrap_or(DUMMY_SEQ_ENTRY)
                } else {
                    RawSeqEntry {
                        seq_len,
                        ..DUMMY_SEQ_ENTRY
                    }
                };
                seq_pred(seq_id, &entry)
            } else {
                true
            };
            if pass_seq {
                state.acc.push_id(cur_seq);
                cluster_matched = true;
            }
        }
        match iter.next() {
            Some(next_cand) if u64::from(next_cand) < params.member_limit => {
                cur_seq = next_cand;
            }
            other => return (other, cluster_matched),
        }
    }
    (None, cluster_matched)
}

#[inline]
fn push_all_cluster_candidates(
    acc: &mut RoaringRunAccumulator,
    iter: &mut roaring::bitmap::Iter<'_>,
    first_cand: u32,
    member_limit: u64,
) -> Option<u32> {
    let mut cur_seq = first_cand;
    loop {
        acc.push_id(cur_seq);
        match iter.next() {
            Some(next_cand) if u64::from(next_cand) < member_limit => {
                cur_seq = next_cand;
            }
            other => return other,
        }
    }
}

#[inline]
fn filter_cluster_zone_and_seq_slice_gallop<FC, FS>(
    slice: ClusterOnlyGallopSlice<'_>,
    ctx: ClusterZoneScanCtx<'_>,
    base: &RoaringBitmap,
    cluster_pred: &FC,
    seq_pred: &FS,
) -> ClusterFilterOutcome
where
    FC: Fn(ClusterId, &RawClusterMeta) -> bool,
    FS: Fn(SeqId, &RawSeqEntry) -> bool,
{
    let cfg = ctx.cfg;
    let bounds = cfg.cluster_bounds;
    let mut state = GallopScanState {
        acc: RoaringRunAccumulator::new(),
        chunk_cache: GallopChunk64Cache::new(),
    };
    let mut matched_cluster_count = 0u64;
    let mut cur_rel_c = 0usize;
    let mut iter = base.iter();
    if slice.chunk_start_seq > 0 {
        iter.advance_to(slice.chunk_start_seq);
    }
    let mut pending_seq = iter.next();
    while let Some(raw_seq_id) = pending_seq {
        if u64::from(raw_seq_id) >= slice.chunk_end_seq {
            break;
        }
        let Some((rel_c, cmeta)) = advance_cluster_gallop(
            slice.cluster_slice,
            slice.stride,
            &mut cur_rel_c,
            raw_seq_id,
        ) else {
            break;
        };
        let abs_c = slice.base_c + rel_c;
        if abs_c >= ctx.soa.num_multi_clusters() {
            break;
        }
        let next_seq = u64::from(cmeta.first_seq_id) + u64::from(cmeta.member_count);
        if !bounds.matches(&cmeta) {
            pending_seq = advance_iter_past_cluster(&mut iter, next_seq);
            continue;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "ClusterDir count is bounded by u32::MAX"
        )]
        let Some(cluster_id) = ClusterId::new(abs_c as u32) else {
            break;
        };
        let zmatch = if cfg.has_cluster_pred() {
            let full_meta = slice.cluster_slice.get(rel_c).unwrap_or(cmeta);
            if cluster_pred(cluster_id, &full_meta) {
                ctx.soa.evaluate_zone_at(cfg.compiled_biophys, abs_c)
            } else {
                ZoneMatch::NoneMatch
            }
        } else {
            ctx.soa.evaluate_zone_at(cfg.compiled_biophys, abs_c)
        };

        match zmatch {
            ZoneMatch::NoneMatch => {
                pending_seq = advance_iter_past_cluster(&mut iter, next_seq);
            }
            ZoneMatch::AllMatch
                if !cfg.has_seq_pred()
                    && !cfg.member_bounds.is_active()
                    && !cfg.only_centroids()
                    && cfg.seq_len_bounds.is_none() =>
            {
                matched_cluster_count += 1;
                pending_seq = push_all_cluster_candidates(
                    &mut state.acc,
                    &mut iter,
                    raw_seq_id,
                    next_seq.min(slice.chunk_end_seq),
                );
            }
            ZoneMatch::AllMatch | ZoneMatch::SomeMayMatch => {
                let (next_pending, cluster_matched) = evaluate_gallop_cluster_candidates(
                    GallopClusterMatchParams {
                        cluster_id,
                        zone_all_match: zmatch == ZoneMatch::AllMatch,
                        member_limit: next_seq.min(slice.chunk_end_seq),
                        first_cand: raw_seq_id,
                    },
                    &cmeta,
                    &mut iter,
                    ctx,
                    seq_pred,
                    &mut state,
                );
                if cluster_matched {
                    matched_cluster_count += 1;
                }
                pending_seq = next_pending;
            }
        }
    }
    ClusterFilterOutcome {
        bitmap: state.acc.finish(),
        matched_cluster_count,
    }
}

#[inline]
fn filter_cluster_slice_gallop<F>(
    slice: ClusterOnlyGallopSlice<'_>,
    base: &RoaringBitmap,
    cfg: ClusterPass1ScanConfig,
    pred: &F,
) -> ClusterFilterOutcome
where
    F: Fn(ClusterId, &RawClusterMeta) -> bool,
{
    let mut acc = RoaringRunAccumulator::new();
    let mut matched_cluster_count = 0u64;
    let mut cur_rel_c = 0usize;
    let mut iter = base.iter();
    if slice.chunk_start_seq > 0 {
        iter.advance_to(slice.chunk_start_seq);
    }
    let bounds = cfg.cluster_bounds;
    let has_residual_pred = cfg.has_residual_pred;
    let mut pending_seq = iter.next();
    while let Some(raw_seq_id) = pending_seq {
        if u64::from(raw_seq_id) >= slice.chunk_end_seq {
            break;
        }
        if let Some((rel_c, cmeta)) = advance_cluster_gallop(
            slice.cluster_slice,
            slice.stride,
            &mut cur_rel_c,
            raw_seq_id,
        ) {
            let matches_cluster = bounds.matches(&cmeta)
                && (!has_residual_pred || {
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "ClusterDir count is bounded by u32::MAX"
                    )]
                    let cid_opt = ClusterId::new((slice.base_c + rel_c) as u32);
                    let full_meta = slice.cluster_slice.get(rel_c).unwrap_or(cmeta);
                    cid_opt.is_some_and(|cluster_id| pred(cluster_id, &full_meta))
                });
            if matches_cluster {
                let range = cmeta.seq_id_range();
                acc.push_range(range.start, range.end);
                matched_cluster_count += 1;
            }
            let next_seq = u64::from(cmeta.first_seq_id) + u64::from(cmeta.member_count);
            pending_seq = advance_iter_past_cluster_from(&mut iter, raw_seq_id, next_seq);
        } else {
            break;
        }
    }
    ClusterFilterOutcome {
        bitmap: acc.finish(),
        matched_cluster_count,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roaring_run_accumulator_matches_scalar_insert_across_container_boundaries() {
        let mut acc = RoaringRunAccumulator::new();
        let mut expected = RoaringBitmap::new();
        let mut seq_lens = vec![0u16; 140_000];
        for (i, slot) in seq_lens.iter_mut().enumerate() {
            *slot = if i % 3 == 0 || (65_500..65_600).contains(&i) {
                120
            } else {
                20
            };
            if *slot >= 80 && *slot <= 350 {
                expected.insert(u32::try_from(i).expect("fits in u32"));
            }
        }
        let iv = SeqLenInterval::try_new(80, 350).expect("valid interval");
        // Exercise unaligned spans and container boundary crossings (0..70_000 and 70_000..140_000).
        acc.flush_seq_len_bounds_span(&seq_lens, iv, 0, 17);
        acc.flush_seq_len_bounds_span(&seq_lens, iv, 17, 65_539);
        acc.flush_seq_len_bounds_span(&seq_lens, iv, 65_539, 140_000);
        let actual = acc.finish();
        assert_eq!(actual, expected);
    }

    #[test]
    fn roaring_run_accumulator_interleaved_runs_and_blocks_preserve_bits() {
        let mut acc = RoaringRunAccumulator::new();
        let mut expected = RoaringBitmap::new();

        acc.push_range(10, 25);
        expected.insert_range(10..25);

        acc.push_chunk64_mask(64, 0xAA55_AA55_AA55_AA55);
        for bit in 0..64u32 {
            if (0xAA55_AA55_AA55_AA55u64 >> bit) & 1 != 0 {
                expected.insert(64 + bit);
            }
        }

        acc.push_id(65_535);
        expected.insert(65_535);
        acc.push_chunk64_mask(65_536, 0xF0F0_0F0F);
        for bit in 0..64u32 {
            if (0xF0F0_0F0Fu64 >> bit) & 1 != 0 {
                expected.insert(65_536 + bit);
            }
        }

        let actual = acc.finish();
        assert_eq!(actual, expected);
    }

    #[test]
    fn roaring_run_accumulator_intra_container_alternation_and_dirty_bounds_preserve_bits() {
        let mut acc = RoaringRunAccumulator::new();
        let mut expected = RoaringBitmap::new();

        // Within container 0 (0..65_536), alternate disjoint AllMatch ranges and SomeMayMatch masks.
        acc.push_range(3, 19);
        expected.insert_range(3..19);

        acc.push_range(70, 210);
        expected.insert_range(70..210);

        acc.push_chunk64_mask(256, 0x8000_0000_0000_0001);
        expected.insert(256);
        expected.insert(256 + 63);

        acc.push_range(310, 420);
        expected.insert_range(310..420);

        // Straddle container 0 -> container 1 -> container 2 with a multi-container range,
        // then follow with a chunk64 mask and another range inside container 2.
        acc.push_range(65_500, 131_100);
        expected.insert_range(65_500..131_100);

        acc.push_chunk64_mask(131_200, 0x5555_AAAA_5555_AAAA);
        for bit in 0..64u32 {
            if (0x5555_AAAA_5555_AAAAu64 >> bit) & 1 != 0 {
                expected.insert(131_200 + bit);
            }
        }

        acc.push_range(131_300, 131_900);
        expected.insert_range(131_300..131_900);

        let actual = acc.finish();
        assert_eq!(actual, expected);
    }

    #[test]
    fn reduce_disjoint_roaring_shards_matches_bitor_even_with_increasing_cardinality() {
        let mut s0 = RoaringBitmap::new();
        s0.insert(12);

        let mut s1 = RoaringBitmap::new();
        s1.insert_range(65_536..65_600);

        let mut s2 = RoaringBitmap::new();
        s2.insert_range(131_072..140_000);

        let mut s3 = RoaringBitmap::new();
        for id in (200_000..260_000).step_by(3) {
            s3.insert(id);
        }

        let mut expected = RoaringBitmap::new();
        for bm in [&s0, &s1, &s2, &s3] {
            expected |= bm;
        }

        let actual = reduce_disjoint_roaring_shards(vec![
            s0.clone(),
            RoaringBitmap::new(),
            s1.clone(),
            s2.clone(),
            s3.clone(),
        ]);
        assert_eq!(actual, expected);

        let pair_ab = merge_disjoint_roaring_pair(
            s0,
            merge_disjoint_roaring_pair(s1, merge_disjoint_roaring_pair(s2, s3)),
        );
        assert_eq!(pair_ab, expected);
    }

    #[test]
    fn roaring_run_accumulator_push_id_coalesces_consecutive_ids_via_run_range() {
        let mut acc = RoaringRunAccumulator::new();
        let mut expected = RoaringBitmap::new();
        for id in [10u32, 11, 12, 13, 65_535, 65_536, 65_537, 200_000, 200_001] {
            acc.push_id(id);
            expected.insert(id);
        }
        assert_eq!(acc.finish(), expected);
    }

    #[test]
    fn cluster_superblock_summary_bounds_pruning_preserves_matches() {
        use pvault_core::types::RawClusterDecodeMeta;

        let mut clusters = Vec::with_capacity(2_048);
        let mut seq_offsets = Vec::with_capacity(2_049);
        let mut centroid_lens = Vec::with_capacity(2_048);
        let mut decode_meta = Vec::with_capacity(2_048);
        let mut cur_seq = 0u32;
        for i in 0..2_048u32 {
            let member_count = if i < 1_024 { 2 } else { 300 };
            let centroid_len = if i < 1_024 { 100 } else { 250 };
            seq_offsets.push(cur_seq);
            centroid_lens.push(centroid_len);
            decode_meta.push(RawClusterDecodeMeta::default());
            clusters.push(RawClusterMeta {
                first_seq_id: cur_seq,
                member_count,
                centroid_len,
                delta_shard_id: 0,
                delta_block_len: 0,
                delta_block_offset: 0,
                centroid_data_offset: 0,
            });
            cur_seq += member_count;
        }
        seq_offsets.push(cur_seq);
        let delta_checkpoints = vec![0u64; 2_048usize.div_ceil(64)];
        let view = ClusterDirView::new(
            &seq_offsets,
            &centroid_lens,
            &decode_meta,
            &delta_checkpoints,
            &[],
        );

        let sbs: Vec<ClusterSuperblockSummary> = clusters
            .chunks(CLUSTER_SUPERBLOCK_STEP)
            .map(ClusterSuperblockSummary::from_cluster_chunk)
            .collect();
        assert_eq!(sbs.len(), 2);
        assert_eq!(
            sbs[0],
            ClusterSuperblockSummary {
                max_member_count: 2,
                min_centroid_len: 100,
                max_centroid_len: 100
            }
        );
        assert_eq!(
            sbs[1],
            ClusterSuperblockSummary {
                max_member_count: 300,
                min_centroid_len: 250,
                max_centroid_len: 250
            }
        );

        let bounds = ClusterMetaBounds {
            min_members: 256,
            max_members: u32::MAX,
            min_centroid_len: 200,
            max_centroid_len: 300,
        };
        assert!(bounds.is_selective_for_range_a());
        assert!(!bounds.matches_superblock(sbs[0]));
        assert!(bounds.matches_superblock(sbs[1]));

        let cfg = ClusterPass1ScanConfig {
            cluster_bounds: bounds,
            has_residual_pred: false,
            singleton_policy: SingletonScanPolicy::SkipSingletons,
        };
        let with_sb = filter_cluster_slice_full(view, &sbs, 0, cfg, &|_, _| true);
        let without_sb = filter_cluster_slice_full(view, &[], 0, cfg, &|_, _| true);
        assert_eq!(with_sb.bitmap, without_sb.bitmap);
        assert_eq!(with_sb.matched_cluster_count, 1_024);
    }

    #[test]
    fn zone_coalesce_state_64_seq_window_interleaved_clusters_parity() {
        use pvault_core::biophysics::BiophysicsMetric;
        use pvault_core::types::{
            BiophysicsColumnId, PVSOA_BIOPHYS_MAGIC, RawBiophysColumnDesc, RawSoaBiophysHeader,
        };

        let num_seqs = 128usize;
        let hdr_len = core::mem::size_of::<RawSoaBiophysHeader>();
        let total_len = hdr_len + BiophysicsColumnId::COUNT * num_seqs;
        let mut aligned: Vec<RawSoaBiophysHeader> =
            vec![bytemuck::Zeroable::zeroed(); total_len.div_ceil(hdr_len)];
        let buf: &mut [u8] = &mut bytemuck::cast_slice_mut(&mut aligned)[..total_len];
        let mut columns = [RawBiophysColumnDesc::default(); BiophysicsColumnId::COUNT];
        for (i, desc) in columns.iter_mut().enumerate() {
            desc.column_id = u8::try_from(i).expect("fits");
            desc.offset = (hdr_len + i * num_seqs) as u64;
            desc.byte_len = u32::try_from(num_seqs).expect("fits");
        }
        let hdr = RawSoaBiophysHeader {
            magic: PVSOA_BIOPHYS_MAGIC,
            num_seqs: num_seqs as u64,
            num_multi_clusters: 0,
            zones_offset: total_len as u64,
            columns,
        };
        buf[..hdr_len].copy_from_slice(bytemuck::bytes_of(&hdr));

        let mut seq_lens = vec![0u16; num_seqs];
        for k in 0..num_seqs {
            buf[hdr_len + k] = if k % 2 == 0 { 120 } else { 10 }; // IsoelectricPoint
            seq_lens[k] = if k % 3 == 0 { 150 } else { 40 };
        }
        let soa = SoaBiophysView::from_bytes(buf, num_seqs, 0).expect("valid SoaBiophysView");
        let preds = [CompiledBiophysPredicate::from_predicate(
            BiophysicsMetric::IsoelectricPoint,
            |pi| pi >= 5.0,
        )];

        // Interleave small SomeMayMatch ([0..5), [8..14), [20..30)), NoneMatch ([5..8), [14..20)),
        // and AllMatch ([30..42), [50..70)) spans across the 64-sequence window boundary.
        let some_spans = [0usize..5, 8..14, 20..30];
        let all_spans = [30usize..42, 50..70];
        let make_cmeta = |r: &core::ops::Range<usize>| RawClusterMeta {
            first_seq_id: u32::try_from(r.start).expect("fits"),
            member_count: u32::try_from(r.len()).expect("fits"),
            centroid_len: 100,
            delta_shard_id: 0,
            delta_block_len: 0,
            delta_block_offset: 0,
            centroid_data_offset: 0,
        };

        for bounds in [None, SeqLenInterval::try_new(100, 200)] {
            let cfg = SoaBiophysScanConfig {
                compiled_biophys: &preds,
                seq_len_bounds: bounds,
                cluster_bounds: ClusterMetaBounds::FULL,
                member_bounds: MemberSimilarityBounds::FULL,
                flags: SoaScanFlags::empty(),
            };
            let mut state = ZoneCoalesceState::new(&[]);
            for sp in &some_spans {
                let offsets = [
                    u32::try_from(sp.start).expect("fits"),
                    u32::try_from(sp.end).expect("fits"),
                ];
                state.push_some_may_match_cluster_run(&offsets, 0, 1, &soa, &seq_lens, cfg);
            }
            for sp in &all_spans {
                state.push_all_match(&make_cmeta(sp), &soa, &seq_lens, cfg);
            }
            let actual = state.finish(&soa, &seq_lens, cfg);

            let mut expected = RoaringBitmap::new();
            let mut expected_clusters = 0u64;
            for sp in &some_spans {
                let mut c_matched = false;
                for idx in sp.clone() {
                    if cfg.matches_seq_len(seq_lens[idx])
                        && soa.evaluate_member(&preds, idx, seq_lens[idx])
                    {
                        expected.insert(u32::try_from(idx).expect("fits"));
                        c_matched = true;
                    }
                }
                if c_matched {
                    expected_clusters += 1;
                }
            }
            for sp in &all_spans {
                let mut c_matched = false;
                for idx in sp.clone() {
                    if cfg.matches_seq_len(seq_lens[idx]) {
                        expected.insert(u32::try_from(idx).expect("fits"));
                        c_matched = true;
                    }
                }
                if c_matched {
                    expected_clusters += 1;
                }
            }
            assert_eq!(actual.bitmap, expected, "Mismatch for bounds={bounds:?}");
            assert_eq!(
                actual.matched_cluster_count, expected_clusters,
                "Cluster count mismatch for bounds={bounds:?}"
            );
        }
    }

    #[test]
    fn roaring_run_accumulator_sparse_multi_run_flushes_without_block_words_and_spills_on_overflow()
    {
        let mut acc = RoaringRunAccumulator::new();
        let mut expected = RoaringBitmap::new();

        // Push 10 disjoint sparse runs and 2 sparse chunk64 masks inside container 0 (total <= 64 runs, <= 256 elems)
        for i in 0..10u32 {
            let s = i * 20;
            let e = s + 4;
            acc.push_range(s, e);
            expected.insert_range(s..e);
        }
        acc.push_chunk64_mask(512, 0b1010_0101);
        for bit in [0u32, 2, 5, 7] {
            expected.insert(512 + bit);
        }
        assert!(
            !acc.block_dirty && acc.fragments.is_empty(),
            "Sparse container runs (<= 64 runs, <= 256 elems) must stay on stack without dirtying block_words"
        );
        let actual_sparse = acc.finish();
        assert_eq!(actual_sparse, expected);

        // Now exceed MAX_SPARSE_MULTI_RUN_ELEMS (256) in a single container and verify seamless spill to block_words
        let mut dense_acc = RoaringRunAccumulator::new();
        let mut dense_expected = RoaringBitmap::new();
        dense_acc.push_range(10, 150);
        dense_expected.insert_range(10..150);
        dense_acc.push_range(200, 360);
        dense_expected.insert_range(200..360);
        assert!(
            dense_acc.block_dirty,
            "> 256 multi-run elements in one container must spill cleanly to block_words"
        );
        assert_eq!(dense_acc.finish(), dense_expected);
    }

    fn build_test_soa_zone_buffer(
        num_seqs: usize,
        num_clusters: usize,
    ) -> (Vec<pvault_core::types::RawSoaBiophysHeader>, usize) {
        use pvault_core::types::{
            BIOPHYS_ZONE_U8_COLUMN_COUNT, BiophysicsColumnId, PVSOA_BIOPHYS_MAGIC,
            RawBiophysColumnDesc, RawSoaBiophysHeader, aligned_member_u8_col_byte_len,
            aligned_zone_mw_byte_len, soa_biophys_zones_byte_len, soa_biophys_zones_offset,
        };

        let hdr_len = core::mem::size_of::<RawSoaBiophysHeader>();
        let col_stride = aligned_member_u8_col_byte_len(num_seqs);
        let zones_offset = soa_biophys_zones_offset(num_seqs, num_seqs);
        let total_len = zones_offset + soa_biophys_zones_byte_len(num_clusters);
        let mut aligned = vec![bytemuck::Zeroable::zeroed(); total_len.div_ceil(hdr_len)];
        let buf: &mut [u8] = &mut bytemuck::cast_slice_mut(&mut aligned)[..total_len];
        let mut columns = [RawBiophysColumnDesc::default(); BiophysicsColumnId::COUNT];
        for (i, desc) in columns.iter_mut().enumerate() {
            desc.column_id = u8::try_from(i).expect("fits");
            if i == BiophysicsColumnId::MeanResidueMass.as_usize() {
                desc.offset = zones_offset as u64;
                desc.byte_len = 0;
            } else {
                desc.offset = (hdr_len + i * col_stride) as u64;
                desc.byte_len = u32::try_from(num_seqs).expect("fits");
            }
        }
        let hdr = RawSoaBiophysHeader {
            magic: PVSOA_BIOPHYS_MAGIC,
            num_seqs: num_seqs as u64,
            num_multi_clusters: num_clusters as u64,
            zones_offset: zones_offset as u64,
            columns,
        };
        buf[..hdr_len].copy_from_slice(bytemuck::bytes_of(&hdr));

        let c_stride = aligned_member_u8_col_byte_len(num_clusters);
        let mw_stride = aligned_zone_mw_byte_len(num_clusters);
        let max_cols_off = zones_offset + BIOPHYS_ZONE_U8_COLUMN_COUNT * c_stride;
        let min_mw_off = max_cols_off + BIOPHYS_ZONE_U8_COLUMN_COUNT * c_stride;
        let max_mw_off = min_mw_off + mw_stride;
        let mass_off = max_mw_off + mw_stride;

        for c in 0..num_clusters {
            let p_lo = u8::try_from((c * 19) % 200).expect("fits");
            buf[zones_offset + c] = p_lo;
            buf[max_cols_off + c] = p_lo.saturating_add(10);
            buf[zones_offset + c_stride + c] = 10;
            buf[max_cols_off + c_stride + c] = 240;
            let mw_lo = u16::try_from(1000 + (c * 37) % 5000).expect("fits");
            let mw_hi = mw_lo.saturating_add(400);
            buf[min_mw_off + c * 2..min_mw_off + c * 2 + 2].copy_from_slice(&mw_lo.to_le_bytes());
            buf[max_mw_off + c * 2..max_mw_off + c * 2 + 2].copy_from_slice(&mw_hi.to_le_bytes());
            buf[mass_off + c] = 110;
        }
        (aligned, total_len)
    }

    #[test]
    fn evaluate_zone_chunk64_and_low_selectivity_cdf_bypass_match_scalar_oracle() {
        use pvault_core::biophysics::{BiophysicsMetric, CompiledBiophysPredicate};
        use pvault_core::column_stats::{ColumnCdf256, VaultColumnStats};
        use pvault_core::types::{BIOPHYS_ZONE_U8_COLUMN_COUNT, BiophysicsColumnId, ZoneMatch};

        const NUM_CLUSTERS: usize = 150;
        const NUM_SEQS: usize = 300;
        let (aligned, total_len) = build_test_soa_zone_buffer(NUM_SEQS, NUM_CLUSTERS);
        let buf: &[u8] = &bytemuck::cast_slice(&aligned)[..total_len];
        let soa = SoaBiophysView::from_bytes(buf, NUM_SEQS, NUM_CLUSTERS).expect("valid Soa");

        let preds = [
            CompiledBiophysPredicate::from_predicate(BiophysicsMetric::IsoelectricPoint, |pi| {
                (5.0..=7.5).contains(&pi)
            }),
            CompiledBiophysPredicate::from_predicate(BiophysicsMetric::Gravy, |g| {
                (-0.5..=0.5).contains(&g)
            }),
            CompiledBiophysPredicate::from_predicate(BiophysicsMetric::MolecularWeightDa, |mw| {
                (20_000.0..=45_000.0).contains(&mw)
            }),
        ];

        // 1. Verify evaluate_zone_chunk64 matches scalar evaluate_zone_at across all 150 clusters
        let mut c_base = 0usize;
        while c_base < NUM_CLUSTERS {
            let chunk_len = (NUM_CLUSTERS - c_base).min(64);
            let (alive, all_m) =
                soa.evaluate_zone_chunk64(&preds, c_base, chunk_len, u64::MAX, u64::MAX);
            for bit in 0..chunk_len {
                let expected = soa.evaluate_zone_at(&preds, c_base + bit);
                let is_alive = (alive & (1u64 << bit)) != 0;
                let is_all = (all_m & (1u64 << bit)) != 0;
                match expected {
                    ZoneMatch::NoneMatch => {
                        assert!(!is_alive && !is_all, "cluster {} should skip", c_base + bit);
                    }
                    ZoneMatch::AllMatch => {
                        assert!(
                            is_alive && is_all,
                            "cluster {} should all-match",
                            c_base + bit
                        );
                    }
                    ZoneMatch::SomeMayMatch => {
                        assert!(
                            is_alive && !is_all,
                            "cluster {} should scan members",
                            c_base + bit
                        );
                    }
                }
            }
            c_base += 64;
        }

        // 2. Verify active_zone_predicate_mask skips Col 1 (GRAVY, < 15% decided) while keeping Col 0 & MW
        let mut stats = VaultColumnStats::default();
        for col in 0..BIOPHYS_ZONE_U8_COLUMN_COUNT {
            let col_id = BiophysicsColumnId::ALL[col];
            let mut min_hist = [0u16; 256];
            let mut max_hist = [0u16; 256];
            for &v in soa.zone_min_col(col_id) {
                min_hist[usize::from(v)] += 1;
            }
            for &v in soa.zone_max_col(col_id) {
                max_hist[usize::from(v)] += 1;
            }
            stats.zone_min_cdf[col] = ColumnCdf256::from_histogram(&min_hist);
            stats.zone_max_cdf[col] = ColumnCdf256::from_histogram(&max_hist);
        }
        let mask = CompiledBiophysPredicate::active_zone_predicate_mask(&preds, Some(&stats));
        assert_ne!(
            mask & (1u64 << 0),
            0,
            "Leading pI predicate must stay active"
        );
        assert_eq!(
            mask & (1u64 << 1),
            0,
            "Non-leading wide GRAVY zone predicate (< 15% decided) must be bypassed"
        );
        assert_ne!(mask & (1u64 << 2), 0, "MW zone predicate must stay active");
    }

    #[test]
    fn member_similarity_bounds_simd64_matches_scalar_across_multi_chunk_cluster() {
        use pvault_core::types::ClusterDeltaOffset;

        let member_count = 140usize;
        let first_seq_id = 10usize;
        let total_seqs = first_seq_id + member_count;
        let seq_lens = vec![150u16; total_seqs];
        // Suppose cluster_idx = 3, so nc_start = (first_seq_id + 1) - (3 + 1) = 7
        let cluster_idx = 3usize;
        let nc_total = (total_seqs - cluster_idx - 1) + 16;
        let delta_lens = vec![12u16; nc_total];
        let pct_id: Vec<u8> = (0..nc_total)
            .map(|i| u8::try_from((i * 29) % 101).expect("fits"))
            .collect();
        let cov: Vec<u8> = (0..nc_total)
            .map(|i| u8::try_from((i * 43) % 101).expect("fits"))
            .collect();
        let checkpoints = vec![ClusterDeltaOffset(0); nc_total.div_ceil(16)];
        let seq_dir =
            crate::format::SeqDirView::new(&seq_lens, &delta_lens, &pct_id, &cov, &checkpoints);

        for exclude_centroids in [false, true] {
            let bounds = MemberSimilarityBounds {
                min_pct_id: 40,
                max_pct_id: 92,
                min_cov: 55,
                max_cov: 98,
                exclude_centroids,
            };
            let mut offset = 0usize;
            while offset < member_count {
                let chunk_len = (member_count - offset).min(64);
                let cur = first_seq_id + offset;
                let mask = bounds.evaluate_cluster_chunk64(
                    seq_dir,
                    cluster_idx,
                    first_seq_id,
                    cur,
                    chunk_len,
                );
                for bit in 0..chunk_len {
                    let m_idx = offset + bit;
                    let expected = if m_idx == 0 {
                        bounds.matches_centroid()
                    } else {
                        let nc_idx = (first_seq_id + m_idx) - (cluster_idx + 1);
                        (bounds.min_pct_id..=bounds.max_pct_id).contains(&pct_id[nc_idx])
                            && (bounds.min_cov..=bounds.max_cov).contains(&cov[nc_idx])
                    };
                    let actual = (mask & (1u64 << bit)) != 0;
                    assert_eq!(
                        actual, expected,
                        "Mismatch at m_idx={m_idx} (exclude_centroids={exclude_centroids})"
                    );
                }
                offset += 64;
            }
        }
    }
}
