//! Two-Level Planar [`SoaBiophysView`] + Cluster Zone-Map + `SeqDir` Scan Kernels (`pvault_storage::reader::scan_kernels`).

use super::cluster_ops::{
    PARALLEL_CANDIDATE_GALLOP_MIN_SEQS, RangeAClusterScanStrategy, advance_cluster_gallop,
    advance_iter_past_cluster, advance_iter_past_cluster_from, chunk_has_candidates,
    range_a_cardinality,
};
use super::{CLUSTER_STRIDE_STEP, VaultReader};
use crate::backend::VaultStorage;
use crate::format::PinnedIndexView;
use crate::metadata::MonotonicRunBitmap;
use pvault_core::biophysics::{
    CompiledBiophysPredicate, SoaBiophysView, eval_u16_range_mask64, eval_u16_range_mask64_exact,
};
use pvault_core::types::{
    ClusterId, RawClusterBiophysZone, RawClusterMeta, RawSeqEntry, SeqId, SeqLenInterval, ZoneMatch,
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

/// Configuration for two-level [`SoaBiophysView`] + cluster zone-map + `SeqDir` scans (`INV-P2-SOA-SIMD`).
#[derive(Copy, Clone, Debug)]
pub struct SoaBiophysScanConfig<'a> {
    /// Compiled quantized biophysical predicates evaluated via planar `SoaBiophysView`.
    pub compiled_biophys: &'a [CompiledBiophysPredicate],
    /// Pre-fused inclusive `RawClusterMeta` bounds (`member_count` and `centroid_len`).
    pub cluster_bounds: ClusterMetaBounds,
    /// Optional fused positive `[min_len, max_len]` sequence length bounds (`INV-SOA-LEN-FUSION`).
    pub seq_len_bounds: Option<SeqLenInterval>,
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
        let Some(base_bm) = base.filter(|b| b.len() < num_seqs) else {
            return Self::filter_cluster_full_vault(&view, num_seqs, cfg, &pred);
        };
        self.filter_cluster_candidates_vault(&view, num_seqs, base_bm, cfg, &pred)
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "64-bit host usize can represent all sequence and cluster indices"
    )]
    fn filter_cluster_full_vault<F>(
        view: &PinnedIndexView<'_>,
        num_seqs: u64,
        cfg: ClusterPass1ScanConfig,
        pred: &F,
    ) -> ClusterFilterOutcome
    where
        F: Fn(ClusterId, &RawClusterMeta) -> bool + Sync,
    {
        let clusters = view.clusters();
        let multi_end = view.header().multi_member_seq_end;
        let num_multi = view.header().num_multi_clusters as usize;
        let seq_lens = view.seq_dir().seq_lens();
        let mut outcome = if clusters.len() >= 4_096 {
            let target_chunks = (rayon::current_num_threads() * 4).clamp(8, 64);
            let chunk_len = clusters.len().div_ceil(target_chunks).max(1_024);
            clusters
                .par_chunks(chunk_len)
                .enumerate()
                .map(|(chunk_idx, cluster_chunk)| {
                    filter_cluster_slice_full(cluster_chunk, chunk_idx * chunk_len, cfg, pred)
                })
                .reduce(
                    ClusterFilterOutcome::default,
                    ClusterFilterOutcome::merge_disjoint,
                )
        } else {
            filter_cluster_slice_full(clusters, 0, cfg, pred)
        };
        if cfg.singleton_policy.includes_singletons()
            && cfg.cluster_bounds.matches_singleton_bounds(None)
            && multi_end < num_seqs
        {
            let singletons_bm = filter_singletons_cluster_full(
                seq_lens,
                multi_end as usize,
                num_seqs as usize,
                num_multi,
                cfg,
                pred,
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

    #[expect(
        clippy::cast_possible_truncation,
        reason = "64-bit host usize can represent all sequence and cluster indices"
    )]
    fn filter_cluster_candidates_vault<F>(
        &self,
        view: &PinnedIndexView<'_>,
        num_seqs: u64,
        base_bm: &RoaringBitmap,
        cfg: ClusterPass1ScanConfig,
        pred: &F,
    ) -> ClusterFilterOutcome
    where
        F: Fn(ClusterId, &RawClusterMeta) -> bool + Sync,
    {
        let clusters = view.clusters();
        let multi_end = view.header().multi_member_seq_end;
        let num_multi = view.header().num_multi_clusters as usize;
        let seq_lens = view.seq_dir().seq_lens();
        let range_a_len = range_a_cardinality(base_bm, multi_end);
        let strategy = RangeAClusterScanStrategy::from_density(range_a_len, clusters.len());
        let stride = self.cluster_stride_for_strategy(clusters, strategy);
        let mut outcome =
            if range_a_len >= PARALLEL_CANDIDATE_GALLOP_MIN_SEQS && clusters.len() >= 4_096 {
                let target_chunks = (rayon::current_num_threads() * 4).clamp(8, 64);
                let chunk_len = clusters
                    .len()
                    .div_ceil(target_chunks)
                    .max(1_024)
                    .next_multiple_of(CLUSTER_STRIDE_STEP);
                clusters
                    .par_chunks(chunk_len)
                    .enumerate()
                    .map(|(chunk_idx, cluster_chunk)| {
                        let (Some(first_meta), Some(last_meta)) =
                            (cluster_chunk.first(), cluster_chunk.last())
                        else {
                            return ClusterFilterOutcome::default();
                        };
                        let chunk_start_seq = first_meta.first_seq_id;
                        let chunk_end_seq =
                            u64::from(last_meta.first_seq_id) + u64::from(last_meta.member_count);
                        if !chunk_has_candidates(base_bm, chunk_start_seq, chunk_end_seq) {
                            return ClusterFilterOutcome::default();
                        }
                        let base_c = chunk_idx * chunk_len;
                        let stride_start = base_c / CLUSTER_STRIDE_STEP;
                        let stride_end = (stride_start
                            + cluster_chunk.len().div_ceil(CLUSTER_STRIDE_STEP))
                        .min(stride.len());
                        let chunk_stride = stride.get(stride_start..stride_end).unwrap_or(&[]);
                        filter_cluster_slice_gallop(
                            ClusterOnlyGallopSlice {
                                cluster_slice: cluster_chunk,
                                base_c,
                                stride: chunk_stride,
                                chunk_start_seq,
                                chunk_end_seq,
                            },
                            base_bm,
                            cfg,
                            pred,
                        )
                    })
                    .reduce(
                        ClusterFilterOutcome::default,
                        ClusterFilterOutcome::merge_disjoint,
                    )
            } else {
                filter_cluster_slice_gallop(
                    ClusterOnlyGallopSlice {
                        cluster_slice: clusters,
                        base_c: 0,
                        stride,
                        chunk_start_seq: 0,
                        chunk_end_seq: multi_end,
                    },
                    base_bm,
                    cfg,
                    pred,
                )
            };
        if cfg.singleton_policy.includes_singletons()
            && cfg.cluster_bounds.matches_singleton_bounds(None)
            && multi_end < num_seqs
        {
            let singletons_bm = filter_singletons_cluster_candidates(
                seq_lens, base_bm, multi_end, num_seqs, num_multi, cfg, pred,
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
    }

    /// Pipelined operator fusion (`INV-FUSED-CLUSTER-SEQ-SCAN` & `INV-SINGLETON-PRUNE-PARITY-1`)
    /// combining a cluster-level Pass 1B predicate `cluster_pred` with a sequence-level Pass 2
    /// `SeqDir` predicate `seq_pred` under `singleton_policy`.
    pub fn filter_by_cluster_and_seq_predicate_with_policy_opt<FC, FS>(
        &self,
        base: Option<&RoaringBitmap>,
        singleton_policy: SingletonScanPolicy,
        cluster_pred: FC,
        seq_pred: FS,
    ) -> RoaringBitmap
    where
        FC: Fn(ClusterId, &RawClusterMeta) -> bool + Sync,
        FS: Fn(SeqId, &RawSeqEntry) -> bool + Sync,
    {
        if base.is_some_and(RoaringBitmap::is_empty) {
            return RoaringBitmap::new();
        }
        let view = self.index_view();
        let seq_lens = view.seq_dir().seq_lens();
        if seq_lens.is_empty() {
            return RoaringBitmap::new();
        }
        let num_seqs = seq_lens.len() as u64;
        let Some(base_bm) = base.filter(|b| b.len() < num_seqs) else {
            return self.filter_cluster_and_seq_full_vault(
                &view,
                singleton_policy,
                &cluster_pred,
                &seq_pred,
            );
        };
        self.filter_cluster_and_seq_candidates_vault(
            &view,
            base_bm,
            singleton_policy,
            &cluster_pred,
            &seq_pred,
        )
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "64-bit host usize can represent all sequence and cluster indices"
    )]
    fn filter_cluster_and_seq_full_vault<FC, FS>(
        &self,
        view: &PinnedIndexView<'_>,
        singleton_policy: SingletonScanPolicy,
        cluster_pred: &FC,
        seq_pred: &FS,
    ) -> RoaringBitmap
    where
        FC: Fn(ClusterId, &RawClusterMeta) -> bool + Sync,
        FS: Fn(SeqId, &RawSeqEntry) -> bool + Sync,
    {
        let _deltas_guard = self.scoped_sequential_member_deltas();
        let clusters = view.clusters();
        let seq_lens = view.seq_dir().seq_lens();
        let num_seqs = seq_lens.len() as u64;
        let multi_end = view.header().multi_member_seq_end;
        let num_multi = view.header().num_multi_clusters as usize;
        let mut bm = if clusters.len() >= 4_096 {
            let target_chunks = (rayon::current_num_threads() * 4).clamp(8, 64);
            let chunk_len = clusters.len().div_ceil(target_chunks).max(1_024);
            clusters
                .par_chunks(chunk_len)
                .enumerate()
                .map(|(chunk_idx, cluster_chunk)| {
                    filter_cluster_and_seq_slice_full(
                        cluster_chunk,
                        chunk_idx * chunk_len,
                        view,
                        cluster_pred,
                        seq_pred,
                    )
                })
                .reduce(RoaringBitmap::new, merge_disjoint_roaring_pair)
        } else {
            filter_cluster_and_seq_slice_full(clusters, 0, view, cluster_pred, seq_pred)
        };
        if singleton_policy.includes_singletons() && multi_end < num_seqs {
            bm = merge_disjoint_roaring_pair(
                bm,
                filter_singletons_cluster_and_seq_full(
                    seq_lens,
                    multi_end as usize,
                    num_seqs as usize,
                    num_multi,
                    cluster_pred,
                    seq_pred,
                ),
            );
        }
        bm
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "64-bit host usize can represent all sequence and cluster indices"
    )]
    fn filter_cluster_and_seq_candidates_vault<FC, FS>(
        &self,
        view: &PinnedIndexView<'_>,
        base_bm: &RoaringBitmap,
        singleton_policy: SingletonScanPolicy,
        cluster_pred: &FC,
        seq_pred: &FS,
    ) -> RoaringBitmap
    where
        FC: Fn(ClusterId, &RawClusterMeta) -> bool + Sync,
        FS: Fn(SeqId, &RawSeqEntry) -> bool + Sync,
    {
        let clusters = view.clusters();
        let seq_lens = view.seq_dir().seq_lens();
        let num_seqs = seq_lens.len() as u64;
        let multi_end = view.header().multi_member_seq_end;
        let num_multi = view.header().num_multi_clusters as usize;
        let range_a_len = range_a_cardinality(base_bm, multi_end);
        let strategy = RangeAClusterScanStrategy::from_density(range_a_len, clusters.len());
        let stride = self.cluster_stride_for_strategy(clusters, strategy);
        let mut bm = if range_a_len >= PARALLEL_CANDIDATE_GALLOP_MIN_SEQS && clusters.len() >= 4_096
        {
            let target_chunks = (rayon::current_num_threads() * 4).clamp(8, 64);
            let chunk_len = clusters
                .len()
                .div_ceil(target_chunks)
                .max(1_024)
                .next_multiple_of(CLUSTER_STRIDE_STEP);
            clusters
                .par_chunks(chunk_len)
                .enumerate()
                .map(|(chunk_idx, cluster_chunk)| {
                    let (Some(first_meta), Some(last_meta)) =
                        (cluster_chunk.first(), cluster_chunk.last())
                    else {
                        return RoaringBitmap::new();
                    };
                    let chunk_start_seq = first_meta.first_seq_id;
                    let chunk_end_seq =
                        u64::from(last_meta.first_seq_id) + u64::from(last_meta.member_count);
                    if !chunk_has_candidates(base_bm, chunk_start_seq, chunk_end_seq) {
                        return RoaringBitmap::new();
                    }
                    let base_c = chunk_idx * chunk_len;
                    let stride_start = base_c / CLUSTER_STRIDE_STEP;
                    let stride_end = (stride_start
                        + cluster_chunk.len().div_ceil(CLUSTER_STRIDE_STEP))
                    .min(stride.len());
                    let chunk_stride = stride.get(stride_start..stride_end).unwrap_or(&[]);
                    filter_cluster_and_seq_slice_gallop(
                        ClusterOnlyGallopSlice {
                            cluster_slice: cluster_chunk,
                            base_c,
                            stride: chunk_stride,
                            chunk_start_seq,
                            chunk_end_seq,
                        },
                        view,
                        base_bm,
                        cluster_pred,
                        seq_pred,
                    )
                })
                .reduce(RoaringBitmap::new, merge_disjoint_roaring_pair)
        } else {
            filter_cluster_and_seq_slice_gallop(
                ClusterOnlyGallopSlice {
                    cluster_slice: clusters,
                    base_c: 0,
                    stride,
                    chunk_start_seq: 0,
                    chunk_end_seq: multi_end,
                },
                view,
                base_bm,
                cluster_pred,
                seq_pred,
            )
        };
        if singleton_policy.includes_singletons() && multi_end < num_seqs {
            bm = merge_disjoint_roaring_pair(
                bm,
                filter_singletons_cluster_and_seq_candidates(
                    seq_lens,
                    base_bm,
                    multi_end,
                    num_seqs,
                    num_multi,
                    cluster_pred,
                    seq_pred,
                ),
            );
        }
        bm
    }

    /// Two-level cluster zone-map + planar [`SoaBiophysView`] AVX2 + `SeqDir` scan
    /// (`INV-BIOPHYS-ZONE-PRUNING`, `INV-FUSED-CLUSTER-SEQ-SCAN`, & `INV-P2-SOA-SIMD`).
    pub fn filter_by_cluster_zone_and_seq_predicate_opt<FC, FS>(
        &self,
        base: Option<&RoaringBitmap>,
        cfg: SoaBiophysScanConfig<'_>,
        cluster_pred: FC,
        seq_pred: FS,
    ) -> RoaringBitmap
    where
        FC: Fn(ClusterId, &RawClusterMeta) -> bool + Sync,
        FS: Fn(SeqId, &RawSeqEntry) -> bool + Sync,
    {
        if cfg.cluster_bounds.is_empty() || base.is_some_and(RoaringBitmap::is_empty) {
            return RoaringBitmap::new();
        }
        let view = self.index_view();
        let Some(soa) = view.soa_biophys() else {
            return RoaringBitmap::new();
        };
        let seq_lens = view.seq_dir().seq_lens();
        if seq_lens.is_empty() {
            return RoaringBitmap::new();
        }
        let num_seqs = seq_lens.len() as u64;
        let ctx = ClusterZoneScanCtx {
            view: &view,
            soa: &soa,
            seq_lens,
            cfg,
        };
        let Some(base_bm) = base.filter(|b| b.len() < num_seqs) else {
            return self.filter_cluster_zone_full_vault(ctx, &cluster_pred, &seq_pred);
        };
        self.filter_cluster_zone_candidates_vault(ctx, base_bm, &cluster_pred, &seq_pred)
    }

    fn filter_cluster_zone_full_vault<FC, FS>(
        &self,
        ctx: ClusterZoneScanCtx<'_>,
        cluster_pred: &FC,
        seq_pred: &FS,
    ) -> RoaringBitmap
    where
        FC: Fn(ClusterId, &RawClusterMeta) -> bool + Sync,
        FS: Fn(SeqId, &RawSeqEntry) -> bool + Sync,
    {
        let cfg = ctx.cfg;
        let _biophys_guard =
            (!cfg.only_centroids() && !cfg.compiled_biophys.is_empty()).then(|| {
                self.scoped_sequential_biophys_columns(CompiledBiophysPredicate::column_mask(
                    cfg.compiled_biophys,
                ))
            });
        let _deltas_guard = (!cfg.only_centroids() && cfg.needs_member_deltas())
            .then(|| self.scoped_sequential_member_deltas());
        let clusters = ctx.view.clusters();
        let zones = ctx.soa.zones();
        let num_seqs = ctx.seq_lens.len() as u64;
        let multi_end = ctx.view.header().multi_member_seq_end;
        let mut bm = if clusters.len() >= 4_096 {
            let target_chunks = (rayon::current_num_threads() * 4).clamp(8, 64);
            let chunk_len = clusters.len().div_ceil(target_chunks).max(1_024);
            clusters
                .par_chunks(chunk_len)
                .zip(zones.par_chunks(chunk_len))
                .enumerate()
                .map(|(chunk_idx, (cluster_chunk, zone_chunk))| {
                    filter_cluster_zone_and_seq_slice_full(
                        cluster_chunk,
                        zone_chunk,
                        chunk_idx * chunk_len,
                        ctx,
                        cluster_pred,
                        seq_pred,
                    )
                })
                .reduce(RoaringBitmap::new, merge_disjoint_roaring_pair)
        } else {
            filter_cluster_zone_and_seq_slice_full(clusters, zones, 0, ctx, cluster_pred, seq_pred)
        };
        if cfg.include_singletons() && multi_end < num_seqs {
            bm = merge_disjoint_roaring_pair(
                bm,
                filter_singletons_zone_and_seq_full(ctx, cluster_pred, seq_pred),
            );
        }
        bm
    }

    fn filter_cluster_zone_candidates_vault<FC, FS>(
        &self,
        ctx: ClusterZoneScanCtx<'_>,
        base_bm: &RoaringBitmap,
        cluster_pred: &FC,
        seq_pred: &FS,
    ) -> RoaringBitmap
    where
        FC: Fn(ClusterId, &RawClusterMeta) -> bool + Sync,
        FS: Fn(SeqId, &RawSeqEntry) -> bool + Sync,
    {
        let cfg = ctx.cfg;
        let num_seqs = ctx.seq_lens.len() as u64;
        let multi_end = ctx.view.header().multi_member_seq_end;
        // Promote active 1 B/seq BiophysIndex columns to MADV_SEQUENTIAL when candidate density
        // averages at least 16 candidates per 4 KB OS page (`base_bm.len() * 256 >= num_seqs`).
        let _biophys_guard = (!cfg.compiled_biophys.is_empty()
            && base_bm.len().saturating_mul(256) >= num_seqs)
            .then(|| {
                self.scoped_sequential_biophys_columns(CompiledBiophysPredicate::column_mask(
                    cfg.compiled_biophys,
                ))
            });
        let clusters = ctx.view.clusters();
        let zones = ctx.soa.zones();
        let range_a_len = range_a_cardinality(base_bm, multi_end);
        let strategy = RangeAClusterScanStrategy::from_density(range_a_len, clusters.len());
        let stride = self.cluster_stride_for_strategy(clusters, strategy);
        let mut bm = if range_a_len >= PARALLEL_CANDIDATE_GALLOP_MIN_SEQS && clusters.len() >= 4_096
        {
            let target_chunks = (rayon::current_num_threads() * 4).clamp(8, 64);
            let chunk_len = clusters
                .len()
                .div_ceil(target_chunks)
                .max(1_024)
                .next_multiple_of(CLUSTER_STRIDE_STEP);
            clusters
                .par_chunks(chunk_len)
                .zip(zones.par_chunks(chunk_len))
                .enumerate()
                .map(|(chunk_idx, (cluster_chunk, zone_chunk))| {
                    let (Some(first_meta), Some(last_meta)) =
                        (cluster_chunk.first(), cluster_chunk.last())
                    else {
                        return RoaringBitmap::new();
                    };
                    let chunk_start_seq = first_meta.first_seq_id;
                    let chunk_end_seq =
                        u64::from(last_meta.first_seq_id) + u64::from(last_meta.member_count);
                    if !chunk_has_candidates(base_bm, chunk_start_seq, chunk_end_seq) {
                        return RoaringBitmap::new();
                    }
                    let base_c = chunk_idx * chunk_len;
                    let stride_start = base_c / CLUSTER_STRIDE_STEP;
                    let stride_end = (stride_start
                        + cluster_chunk.len().div_ceil(CLUSTER_STRIDE_STEP))
                    .min(stride.len());
                    let chunk_stride = stride.get(stride_start..stride_end).unwrap_or(&[]);
                    let slice = ClusterGallopSlice {
                        cluster_slice: cluster_chunk,
                        zone_slice: zone_chunk,
                        base_c,
                        stride: chunk_stride,
                        chunk_start_seq,
                        chunk_end_seq,
                    };
                    filter_cluster_zone_and_seq_slice_gallop(
                        slice,
                        ctx,
                        base_bm,
                        cluster_pred,
                        seq_pred,
                    )
                })
                .reduce(RoaringBitmap::new, merge_disjoint_roaring_pair)
        } else {
            let slice = ClusterGallopSlice {
                cluster_slice: clusters,
                zone_slice: zones,
                base_c: 0,
                stride,
                chunk_start_seq: 0,
                chunk_end_seq: multi_end,
            };
            filter_cluster_zone_and_seq_slice_gallop(slice, ctx, base_bm, cluster_pred, seq_pred)
        };
        if cfg.include_singletons() && multi_end < num_seqs {
            bm = merge_disjoint_roaring_pair(
                bm,
                filter_singletons_zone_and_seq_candidates(ctx, base_bm, cluster_pred, seq_pred),
            );
        }
        bm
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
    multi_end: usize,
    num_multi_clusters: usize,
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
        let rank = abs_idx - multi_end;
        let raw_seq_id = abs_idx as u32;
        let Some(cluster_id) = ClusterId::new((num_multi_clusters + rank) as u32) else {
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
fn filter_singletons_cluster_full<F>(
    seq_lens: &[u16],
    multi_end: usize,
    num_seqs: usize,
    num_multi_clusters: usize,
    cfg: ClusterPass1ScanConfig,
    pred: &F,
) -> RoaringBitmap
where
    F: Fn(ClusterId, &RawClusterMeta) -> bool + Sync,
{
    let num_singletons = num_seqs.saturating_sub(multi_end);
    if num_singletons >= 65_536 {
        let target_chunks = (rayon::current_num_threads() * 4).clamp(8, 64);
        let base_aligned = multi_end & !0xFFFF;
        let total_span = num_seqs - base_aligned;
        let chunk_len = total_span
            .div_ceil(target_chunks)
            .max(65_536)
            .next_multiple_of(65_536);
        (0..total_span.div_ceil(chunk_len))
            .into_par_iter()
            .map(|c_idx| {
                let s = (base_aligned + c_idx * chunk_len).max(multi_end);
                let e = (base_aligned + (c_idx + 1) * chunk_len).min(num_seqs);
                filter_singletons_cluster_shard(
                    seq_lens,
                    s,
                    e,
                    multi_end,
                    num_multi_clusters,
                    cfg,
                    pred,
                )
            })
            .reduce(RoaringBitmap::new, merge_disjoint_roaring_pair)
    } else {
        filter_singletons_cluster_shard(
            seq_lens,
            multi_end,
            num_seqs,
            multi_end,
            num_multi_clusters,
            cfg,
            pred,
        )
    }
}

#[inline]
fn filter_singletons_cluster_candidates<F>(
    seq_lens: &[u16],
    base: &RoaringBitmap,
    multi_end: u64,
    num_seqs: u64,
    num_multi_clusters: usize,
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
    let Ok(start_u32) = u32::try_from(multi_end) else {
        return RoaringBitmap::new();
    };
    let mut local_runs = MonotonicRunBitmap::default();
    let mut iter = base.iter();
    iter.advance_to(start_u32);
    for raw_seq_id in iter {
        if u64::from(raw_seq_id) >= num_seqs {
            break;
        }
        let Some(&seq_len) = seq_lens.get(raw_seq_id as usize) else {
            continue;
        };
        if !bounds.matches_centroid_len(seq_len) {
            continue;
        }
        if cfg.has_residual_pred {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "64-bit host usize can represent all sequence ranks"
            )]
            let rank = (u64::from(raw_seq_id) - multi_end) as usize;
            #[expect(
                clippy::cast_possible_truncation,
                reason = "ClusterDir count is bounded by u32::MAX"
            )]
            let Some(cluster_id) = ClusterId::new((num_multi_clusters + rank) as u32) else {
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
    multi_end: usize,
    num_multi_clusters: usize,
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
        let rank = abs_idx - multi_end;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "SeqDir and ClusterDir counts are bounded by u32::MAX"
        )]
        let raw_seq_id = abs_idx as u32;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "ClusterDir count is bounded by u32::MAX"
        )]
        let (Some(cluster_id), Some(seq_id)) = (
            ClusterId::new((num_multi_clusters + rank) as u32),
            SeqId::new(raw_seq_id),
        ) else {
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
fn filter_singletons_cluster_and_seq_full<FC, FS>(
    seq_lens: &[u16],
    multi_end: usize,
    num_seqs: usize,
    num_multi_clusters: usize,
    cluster_pred: &FC,
    seq_pred: &FS,
) -> RoaringBitmap
where
    FC: Fn(ClusterId, &RawClusterMeta) -> bool + Sync,
    FS: Fn(SeqId, &RawSeqEntry) -> bool + Sync,
{
    let num_singletons = num_seqs.saturating_sub(multi_end);
    if num_singletons >= 65_536 {
        let target_chunks = (rayon::current_num_threads() * 4).clamp(8, 64);
        let base_aligned = multi_end & !0xFFFF;
        let total_span = num_seqs - base_aligned;
        let chunk_len = total_span
            .div_ceil(target_chunks)
            .max(65_536)
            .next_multiple_of(65_536);
        (0..total_span.div_ceil(chunk_len))
            .into_par_iter()
            .map(|c_idx| {
                let s = (base_aligned + c_idx * chunk_len).max(multi_end);
                let e = (base_aligned + (c_idx + 1) * chunk_len).min(num_seqs);
                filter_singletons_cluster_and_seq_shard(
                    seq_lens,
                    s,
                    e,
                    multi_end,
                    num_multi_clusters,
                    cluster_pred,
                    seq_pred,
                )
            })
            .reduce(RoaringBitmap::new, merge_disjoint_roaring_pair)
    } else {
        filter_singletons_cluster_and_seq_shard(
            seq_lens,
            multi_end,
            num_seqs,
            multi_end,
            num_multi_clusters,
            cluster_pred,
            seq_pred,
        )
    }
}

#[inline]
fn filter_singletons_cluster_and_seq_candidates<FC, FS>(
    seq_lens: &[u16],
    base: &RoaringBitmap,
    multi_end: u64,
    num_seqs: u64,
    num_multi_clusters: usize,
    cluster_pred: &FC,
    seq_pred: &FS,
) -> RoaringBitmap
where
    FC: Fn(ClusterId, &RawClusterMeta) -> bool,
    FS: Fn(SeqId, &RawSeqEntry) -> bool,
{
    let Ok(start_u32) = u32::try_from(multi_end) else {
        return RoaringBitmap::new();
    };
    let mut local_runs = MonotonicRunBitmap::default();
    let mut iter = base.iter();
    iter.advance_to(start_u32);
    for raw_seq_id in iter {
        if u64::from(raw_seq_id) >= num_seqs {
            break;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "64-bit host usize can represent all sequence ranks"
        )]
        let rank = (u64::from(raw_seq_id) - multi_end) as usize;
        let Some(&seq_len) = seq_lens.get(raw_seq_id as usize) else {
            continue;
        };
        #[expect(
            clippy::cast_possible_truncation,
            reason = "ClusterDir count is bounded by u32::MAX"
        )]
        let (Some(cluster_id), Some(seq_id)) = (
            ClusterId::new((num_multi_clusters + rank) as u32),
            SeqId::new(raw_seq_id),
        ) else {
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
struct RoaringRunAccumulator {
    fragments: Vec<RoaringBitmap>,
    run_bm: RoaringBitmap,
    run_start: u32,
    run_end: u32,
    block_key: u16,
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
            run_start: 0,
            run_end: 0,
            block_key: 0,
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
    fn flush_pending_run(&mut self) {
        if self.run_start < self.run_end {
            flush_monotonic_run(&mut self.run_bm, self.run_start, self.run_end);
            self.run_start = 0;
            self.run_end = 0;
        }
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
        let base_seq = (u32::from(self.block_key) << 16) + (min_w as u32) * 64;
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
    fn ensure_block_for_key(&mut self, key: u16) {
        if !self.block_dirty || self.block_key != key || self.run_start < self.run_end {
            self.prepare_block_for_key_cold(key);
        }
    }

    #[inline(never)]
    fn prepare_block_for_key_cold(&mut self, key: u16) {
        let key_base_seq = u32::from(key) << 16;
        let mut fold_range: Option<(usize, usize)> = None;
        if self.run_start < self.run_end {
            if self.run_start < key_base_seq {
                let prefix_end = self.run_end.min(key_base_seq);
                flush_monotonic_run(&mut self.run_bm, self.run_start, prefix_end);
            }
            if self.run_end > key_base_seq {
                let in_key_start = self.run_start.max(key_base_seq);
                let bit_start = (in_key_start - key_base_seq) as usize;
                let bit_end = ((self.run_end - key_base_seq) as usize).min(65_536);
                if bit_start < bit_end {
                    fold_range = Some((bit_start, bit_end));
                }
            }
            self.run_start = 0;
            self.run_end = 0;
        }
        if self.block_dirty && self.block_key != key {
            self.flush_active_block();
        }
        if !self.block_dirty {
            self.block_key = key;
        }
        if let Some((bit_start, bit_end)) = fold_range {
            self.set_block_bit_range(bit_start, bit_end);
        }
    }

    #[inline]
    fn push_id(&mut self, raw_id: u32) {
        let key = (raw_id >> 16) as u16;
        self.ensure_block_for_key(key);
        let bit = (raw_id & 0xFFFF) as usize;
        self.or_block_word(bit >> 6, 1u64 << (bit & 63));
    }

    #[inline]
    fn push_range(&mut self, mut start: u32, end: u32) {
        if start >= end {
            return;
        }
        if self.block_dirty {
            let block_start_seq = u32::from(self.block_key) << 16;
            let block_end_seq = (u32::from(self.block_key) + 1) << 16;
            if start >= block_start_seq && start < block_end_seq {
                let in_block_end = end.min(block_end_seq);
                self.set_block_bit_range(
                    (start - block_start_seq) as usize,
                    (in_block_end - block_start_seq) as usize,
                );
                if end <= block_end_seq {
                    return;
                }
                start = block_end_seq;
            }
            self.flush_active_block();
        }
        if self.run_start < self.run_end {
            if start == self.run_end {
                self.run_end = end;
                return;
            }
            let start_key = (start >> 16) as u16;
            let prev_end_key = ((self.run_end - 1) >> 16) as u16;
            if start_key == prev_end_key {
                self.prepare_block_for_key_cold(start_key);
                let block_start_seq = u32::from(start_key) << 16;
                let block_end_seq = (u32::from(start_key) + 1) << 16;
                let in_block_end = end.min(block_end_seq);
                self.set_block_bit_range(
                    (start - block_start_seq) as usize,
                    (in_block_end - block_start_seq) as usize,
                );
                if end <= block_end_seq {
                    return;
                }
                start = block_end_seq;
                self.flush_active_block();
            } else {
                flush_monotonic_run(&mut self.run_bm, self.run_start, self.run_end);
            }
        }
        self.run_start = start;
        self.run_end = end;
    }

    #[inline]
    fn push_chunk64_mask(&mut self, cur: usize, mask: u64) {
        if mask == 0 {
            return;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "SeqDir count is bounded by u32::MAX, so (cur >> 16) fits in u16"
        )]
        let key = (cur >> 16) as u16;
        self.ensure_block_for_key(key);
        let bit_in_container = cur & 0xFFFF;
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
                    self.block_key = key.wrapping_add(1);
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
    ) {
        let lo = iv.min();
        let hi = iv.max();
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
                self.push_chunk64_mask(cur, mask);
            }
            cur += n;
        }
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
            let mut mask = soa.evaluate_chunk64(preds, seq_lens, cur, n);
            if mask != 0 {
                if let Some(iv) = len_bounds {
                    let lo = iv.min();
                    let hi = iv.max();
                    mask &= if let Some(chunk) =
                        seq_lens.get(cur..).and_then(|s| s.first_chunk::<64>())
                    {
                        eval_u16_range_mask64_exact(chunk, lo, hi)
                    } else {
                        eval_u16_range_mask64(&seq_lens[cur..cur + n], lo, hi)
                    };
                }
                if mask != 0 {
                    self.push_chunk64_mask(cur, mask);
                }
            }
            cur += n;
        }
    }

    #[inline]
    fn finish(mut self) -> RoaringBitmap {
        self.flush_pending_run();
        self.flush_active_block();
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
}

/// Cluster slice and stride parameters for candidate-restricted galloping scans.
#[derive(Copy, Clone)]
struct ClusterGallopSlice<'a> {
    cluster_slice: &'a [RawClusterMeta],
    zone_slice: &'a [RawClusterBiophysZone],
    base_c: usize,
    stride: &'a [u32],
    chunk_start_seq: u32,
    chunk_end_seq: u64,
}

/// Cluster slice and stride parameters for non-zone candidate-restricted galloping scans.
#[derive(Copy, Clone)]
struct ClusterOnlyGallopSlice<'a> {
    cluster_slice: &'a [RawClusterMeta],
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
    let multi_end = ctx.view.header().multi_member_seq_end as usize;
    let num_multi_clusters = ctx.view.header().num_multi_clusters as usize;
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
                let rank = abs_idx - multi_end;
                let seq_len = seq_lens[abs_idx];
                let raw_seq_id = abs_idx as u32;
                if cfg.has_cluster_pred() {
                    let Some(cluster_id) = ClusterId::new((num_multi_clusters + rank) as u32)
                    else {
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
#[expect(
    clippy::cast_possible_truncation,
    reason = "multi_member_seq_end fits in usize on 64-bit host"
)]
fn filter_singletons_zone_and_seq_full<FC, FS>(
    mut ctx: ClusterZoneScanCtx<'_>,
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
    let multi_end = ctx.view.header().multi_member_seq_end as usize;
    let num_seqs = ctx.seq_lens.len();
    let num_singletons = num_seqs.saturating_sub(multi_end);
    if num_singletons >= 65_536 {
        let target_chunks = (rayon::current_num_threads() * 4).clamp(8, 64);
        let base_aligned = multi_end & !0xFFFF;
        let total_span = num_seqs - base_aligned;
        let chunk_len = total_span
            .div_ceil(target_chunks)
            .max(65_536)
            .next_multiple_of(65_536);
        (0..total_span.div_ceil(chunk_len))
            .into_par_iter()
            .map(|c_idx| {
                let s = (base_aligned + c_idx * chunk_len).max(multi_end);
                let e = (base_aligned + (c_idx + 1) * chunk_len).min(num_seqs);
                filter_singletons_zone_and_seq_shard(ctx, s, e, cluster_pred, seq_pred)
            })
            .reduce(RoaringBitmap::new, merge_disjoint_roaring_pair)
    } else {
        filter_singletons_zone_and_seq_shard(ctx, multi_end, num_seqs, cluster_pred, seq_pred)
    }
}

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "ClusterDir count and 64-bit host sequence ranks fit in u32/usize"
)]
fn filter_singletons_zone_and_seq_candidates<FC, FS>(
    ctx: ClusterZoneScanCtx<'_>,
    base: &RoaringBitmap,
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
    let multi_end = ctx.view.header().multi_member_seq_end;
    let num_seqs = seq_lens.len() as u64;
    let num_multi_clusters = ctx.view.header().num_multi_clusters as usize;
    let Ok(start_u32) = u32::try_from(multi_end) else {
        return RoaringBitmap::new();
    };
    let mut local_runs = MonotonicRunBitmap::default();
    let mut iter = base.iter();
    iter.advance_to(start_u32);
    for raw_seq_id in iter {
        if u64::from(raw_seq_id) >= num_seqs {
            break;
        }
        let abs_idx = raw_seq_id as usize;
        let Some(&seq_len) = seq_lens.get(abs_idx) else {
            continue;
        };
        if !cfg.matches_seq_len(seq_len) {
            continue;
        }
        if cfg.singleton_needs_pred() {
            let rank = (u64::from(raw_seq_id) - multi_end) as usize;
            if cfg.has_cluster_pred() {
                let Some(cluster_id) = ClusterId::new((num_multi_clusters + rank) as u32) else {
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
fn filter_cluster_slice_full<F>(
    cluster_slice: &[RawClusterMeta],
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
    if cfg.has_residual_pred {
        for (rel_idx, cmeta) in cluster_slice.iter().enumerate() {
            if !bounds.matches(cmeta) {
                continue;
            }
            #[expect(
                clippy::cast_possible_truncation,
                reason = "ClusterDir count is bounded by u32::MAX"
            )]
            if let Some(cluster_id) = ClusterId::new((base_c + rel_idx) as u32)
                && pred(cluster_id, cmeta)
            {
                let range = cmeta.seq_id_range();
                acc.push_range(range.start, range.end);
                matched_cluster_count += 1;
            }
        }
    } else {
        for cmeta in cluster_slice {
            if bounds.matches(cmeta) {
                let range = cmeta.seq_id_range();
                acc.push_range(range.start, range.end);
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
fn filter_cluster_and_seq_slice_full<FC, FS>(
    cluster_slice: &[RawClusterMeta],
    base_c: usize,
    view: &PinnedIndexView<'_>,
    cluster_pred: &FC,
    seq_pred: &FS,
) -> RoaringBitmap
where
    FC: Fn(ClusterId, &RawClusterMeta) -> bool,
    FS: Fn(SeqId, &RawSeqEntry) -> bool,
{
    let mut acc = RoaringRunAccumulator::new();
    for (rel_idx, cmeta) in cluster_slice.iter().enumerate() {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "ClusterDir count is bounded by u32::MAX"
        )]
        if let Some(cluster_id) = ClusterId::new((base_c + rel_idx) as u32)
            && cluster_pred(cluster_id, cmeta)
        {
            let range = cmeta.seq_id_range();
            for raw_id in range {
                if let Some(seq_id) = SeqId::new(raw_id)
                    && let Some(entry) =
                        view.seq_entry_in_cluster(cluster_id, cmeta.first_seq_id, seq_id)
                    && seq_pred(seq_id, &entry)
                {
                    acc.push_id(raw_id);
                }
            }
        }
    }
    acc.finish()
}

#[inline]
fn filter_cluster_and_seq_slice_gallop<FC, FS>(
    slice: ClusterOnlyGallopSlice<'_>,
    view: &PinnedIndexView<'_>,
    base: &RoaringBitmap,
    cluster_pred: &FC,
    seq_pred: &FS,
) -> RoaringBitmap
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
        let Some((rel_c, cmeta)) =
            advance_cluster_gallop(cluster_slice, stride, &mut cur_rel_c, raw_seq_id)
        else {
            break;
        };
        let next_seq = u64::from(cmeta.first_seq_id) + u64::from(cmeta.member_count);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "ClusterDir count is bounded by u32::MAX"
        )]
        let Some(cluster_id) = ClusterId::new((base_c + rel_c) as u32) else {
            break;
        };
        let cluster_matches = cluster_pred(cluster_id, cmeta);

        if cluster_matches {
            let member_limit = next_seq.min(chunk_end_seq);
            let mut cur_seq = raw_seq_id;
            loop {
                if let Some(seq_id) = SeqId::new(cur_seq)
                    && let Some(entry) =
                        view.seq_entry_in_cluster(cluster_id, cmeta.first_seq_id, seq_id)
                    && seq_pred(seq_id, &entry)
                {
                    acc.push_id(cur_seq);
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
        } else {
            pending_seq = advance_iter_past_cluster(&mut iter, next_seq);
        }
    }
    acc.finish()
}

const DUMMY_SEQ_ENTRY: RawSeqEntry = RawSeqEntry {
    local_delta_len: 0,
    seq_len: 0,
    pct_id_to_centroid: 100,
    cov_to_centroid: 100,
};

#[inline(never)]
fn scan_cluster_zone_centroids_only<FC, FS>(
    cluster_slice: &[RawClusterMeta],
    base_c: usize,
    ctx: ClusterZoneScanCtx<'_>,
    cluster_pred: &FC,
    seq_pred: &FS,
) -> RoaringBitmap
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
        return RoaringBitmap::new();
    }
    let mut acc = RoaringRunAccumulator::new();
    let has_cluster_pred = cfg.has_cluster_pred();
    let has_seq_pred = cfg.has_seq_pred();

    for (rel_idx, cmeta) in cluster_slice.iter().enumerate() {
        if !bounds.matches(cmeta) {
            continue;
        }
        if has_cluster_pred {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "ClusterDir count is bounded by u32::MAX"
            )]
            let Some(cluster_id) = ClusterId::new((base_c + rel_idx) as u32) else {
                continue;
            };
            if !cluster_pred(cluster_id, cmeta) {
                continue;
            }
        }
        let raw_id = cmeta.first_seq_id;
        if has_seq_pred {
            let Some(seq_id) = SeqId::new(raw_id) else {
                continue;
            };
            if !seq_pred(seq_id, &singleton_seq_entry(cmeta.centroid_len)) {
                continue;
            }
        }
        let abs_idx = raw_id as usize;
        if cfg.compiled_biophys.is_empty()
            || ctx
                .soa
                .evaluate_member(cfg.compiled_biophys, abs_idx, cmeta.centroid_len)
        {
            acc.push_id(raw_id);
        }
    }
    acc.finish()
}

#[inline]
fn scan_cluster_zone_member_chunks64<FS>(
    cluster_id: ClusterId,
    cmeta: &RawClusterMeta,
    zone_all_match: bool,
    ctx: ClusterZoneScanCtx<'_>,
    seq_pred: &FS,
    acc: &mut RoaringRunAccumulator,
) where
    FS: Fn(SeqId, &RawSeqEntry) -> bool,
{
    let range = cmeta.seq_id_range();
    let start_idx = range.start as usize;
    let end_idx = (range.end as usize).min(ctx.seq_lens.len());
    let needs_deltas = ctx.cfg.needs_member_deltas();
    let len_bounds = ctx.cfg.seq_len_bounds;
    let mut cur = start_idx;
    while cur < end_idx {
        let n = (end_idx - cur).min(64);
        let mut mask = if zone_all_match {
            if n == 64 { u64::MAX } else { (1u64 << n) - 1 }
        } else {
            ctx.soa
                .evaluate_chunk64(ctx.cfg.compiled_biophys, ctx.seq_lens, cur, n)
        };
        if mask != 0
            && let Some(iv) = len_bounds
        {
            mask &= eval_u16_range_mask64(&ctx.seq_lens[cur..cur + n], iv.min(), iv.max());
        }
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
            }
        }
        cur += n;
    }
}

#[inline(never)]
fn filter_cluster_seq_len_only_slice_full<FC>(
    cluster_slice: &[RawClusterMeta],
    base_c: usize,
    ctx: ClusterZoneScanCtx<'_>,
    cluster_pred: &FC,
) -> RoaringBitmap
where
    FC: Fn(ClusterId, &RawClusterMeta) -> bool,
{
    let cfg = ctx.cfg;
    let bounds = cfg.cluster_bounds;
    let has_cluster_pred = cfg.has_cluster_pred();
    let mut acc = RoaringRunAccumulator::new();
    let mut len_start = 0usize;
    let mut len_end = 0usize;
    let flush_pending_len = |acc: &mut RoaringRunAccumulator, s: &mut usize, e: &mut usize| {
        if *s < *e {
            if let Some(iv) = cfg.seq_len_bounds {
                acc.flush_seq_len_bounds_span(ctx.seq_lens, iv, *s, *e);
            }
            *s = 0;
            *e = 0;
        }
    };

    for (rel_idx, cmeta) in cluster_slice.iter().enumerate() {
        if !bounds.matches(cmeta) {
            continue;
        }
        if has_cluster_pred {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "ClusterDir count is bounded by u32::MAX"
            )]
            let Some(cluster_id) = ClusterId::new((base_c + rel_idx) as u32) else {
                continue;
            };
            if !cluster_pred(cluster_id, cmeta) {
                continue;
            }
        }
        if cmeta.member_count == 1 {
            flush_pending_len(&mut acc, &mut len_start, &mut len_end);
            if cfg.matches_seq_len(cmeta.centroid_len) {
                acc.push_id(cmeta.first_seq_id);
            }
            continue;
        }
        let range = cmeta.seq_id_range();
        if cfg.seq_len_bounds.is_some() {
            let start_idx = range.start as usize;
            let end_idx = (range.end as usize).min(ctx.seq_lens.len());
            if start_idx < end_idx {
                if len_start < len_end && start_idx == len_end {
                    len_end = end_idx;
                } else {
                    flush_pending_len(&mut acc, &mut len_start, &mut len_end);
                    len_start = start_idx;
                    len_end = end_idx;
                }
            }
        } else {
            acc.push_range(range.start, range.end);
        }
    }
    flush_pending_len(&mut acc, &mut len_start, &mut len_end);
    acc.finish()
}

struct ZoneCoalesceState {
    acc: RoaringRunAccumulator,
    some_start: usize,
    some_end: usize,
    all_len_start: usize,
    all_len_end: usize,
}

impl ZoneCoalesceState {
    #[inline]
    fn new() -> Self {
        Self {
            acc: RoaringRunAccumulator::new(),
            some_start: 0,
            some_end: 0,
            all_len_start: 0,
            all_len_end: 0,
        }
    }

    #[inline]
    fn flush_some(&mut self, ctx: ClusterZoneScanCtx<'_>) {
        if self.some_start < self.some_end {
            self.acc.flush_soa_biophys_span(
                ctx.soa,
                ctx.seq_lens,
                ctx.cfg,
                self.some_start,
                self.some_end,
            );
            self.some_start = 0;
            self.some_end = 0;
        }
    }

    #[inline]
    fn flush_all_len(&mut self, ctx: ClusterZoneScanCtx<'_>) {
        if self.all_len_start < self.all_len_end {
            if let Some(iv) = ctx.cfg.seq_len_bounds {
                self.acc.flush_seq_len_bounds_span(
                    ctx.seq_lens,
                    iv,
                    self.all_len_start,
                    self.all_len_end,
                );
            }
            self.all_len_start = 0;
            self.all_len_end = 0;
        }
    }

    #[inline]
    fn flush_all(&mut self, ctx: ClusterZoneScanCtx<'_>) {
        self.flush_all_len(ctx);
        self.flush_some(ctx);
    }

    #[inline]
    fn push_all_match(&mut self, cmeta: &RawClusterMeta, ctx: ClusterZoneScanCtx<'_>) {
        self.flush_some(ctx);
        if cmeta.member_count == 1 {
            self.flush_all_len(ctx);
            if ctx.cfg.matches_seq_len(cmeta.centroid_len) {
                self.acc.push_id(cmeta.first_seq_id);
            }
            return;
        }
        let range = cmeta.seq_id_range();
        if ctx.cfg.seq_len_bounds.is_some() {
            let start_idx = range.start as usize;
            let end_idx = (range.end as usize).min(ctx.seq_lens.len());
            if start_idx < end_idx {
                if self.all_len_start < self.all_len_end && start_idx == self.all_len_end {
                    self.all_len_end = end_idx;
                } else {
                    self.flush_all_len(ctx);
                    self.all_len_start = start_idx;
                    self.all_len_end = end_idx;
                }
            }
        } else {
            self.acc.push_range(range.start, range.end);
        }
    }

    #[inline]
    fn push_some_may_match(&mut self, cmeta: &RawClusterMeta, ctx: ClusterZoneScanCtx<'_>) {
        self.flush_all_len(ctx);
        let range = cmeta.seq_id_range();
        let start_idx = range.start as usize;
        let end_idx = (range.end as usize).min(ctx.seq_lens.len());
        if start_idx < end_idx {
            if self.some_start < self.some_end && start_idx == self.some_end {
                self.some_end = end_idx;
            } else {
                self.flush_some(ctx);
                self.some_start = start_idx;
                self.some_end = end_idx;
            }
        }
    }

    #[inline]
    fn finish(mut self, ctx: ClusterZoneScanCtx<'_>) -> RoaringBitmap {
        self.flush_all(ctx);
        self.acc.finish()
    }
}

#[inline]
fn filter_cluster_zone_and_seq_slice_full<FC, FS>(
    cluster_slice: &[RawClusterMeta],
    zone_slice: &[RawClusterBiophysZone],
    base_c: usize,
    ctx: ClusterZoneScanCtx<'_>,
    cluster_pred: &FC,
    seq_pred: &FS,
) -> RoaringBitmap
where
    FC: Fn(ClusterId, &RawClusterMeta) -> bool,
    FS: Fn(SeqId, &RawSeqEntry) -> bool,
{
    let cfg = ctx.cfg;
    if cfg.only_centroids() {
        return scan_cluster_zone_centroids_only(
            cluster_slice,
            base_c,
            ctx,
            cluster_pred,
            seq_pred,
        );
    }
    let has_seq_pred = cfg.has_seq_pred();
    if cfg.compiled_biophys.is_empty() && !has_seq_pred {
        return filter_cluster_seq_len_only_slice_full(cluster_slice, base_c, ctx, cluster_pred);
    }

    let mut state = ZoneCoalesceState::new();
    let bounds = cfg.cluster_bounds;
    let has_cluster_pred = cfg.has_cluster_pred();

    for (rel_idx, (cmeta, zone)) in cluster_slice.iter().zip(zone_slice.iter()).enumerate() {
        if !bounds.matches(cmeta) {
            continue;
        }
        if has_cluster_pred {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "ClusterDir count is bounded by u32::MAX"
            )]
            let Some(cluster_id) = ClusterId::new((base_c + rel_idx) as u32) else {
                continue;
            };
            if !cluster_pred(cluster_id, cmeta) {
                continue;
            }
        }
        let zmatch = SoaBiophysView::evaluate_zone_conjunction(cfg.compiled_biophys, zone);
        match zmatch {
            ZoneMatch::NoneMatch => {}
            ZoneMatch::AllMatch if !has_seq_pred => state.push_all_match(cmeta, ctx),
            ZoneMatch::SomeMayMatch if !has_seq_pred => state.push_some_may_match(cmeta, ctx),
            ZoneMatch::AllMatch | ZoneMatch::SomeMayMatch => {
                state.flush_all(ctx);
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "ClusterDir count is bounded by u32::MAX"
                )]
                let Some(cluster_id) = ClusterId::new((base_c + rel_idx) as u32) else {
                    continue;
                };
                scan_cluster_zone_member_chunks64(
                    cluster_id,
                    cmeta,
                    zmatch == ZoneMatch::AllMatch,
                    ctx,
                    seq_pred,
                    &mut state.acc,
                );
            }
        }
    }
    state.finish(ctx)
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
    ) -> bool {
        let cfg = ctx.cfg;
        let block_base = abs_idx & !63;
        let bit = 1u64 << (abs_idx & 63);
        if self.cached_block_base == block_base {
            return (self.cached_mask & bit) != 0;
        }
        if self.seen_block_base == block_base {
            self.seen_hits = self.seen_hits.saturating_add(1);
            if self.seen_hits >= GALLOP_CHUNK64_MIN_HITS {
                let n = ctx.seq_lens.len().saturating_sub(block_base).min(64);
                let mask =
                    ctx.soa
                        .evaluate_chunk64(cfg.compiled_biophys, ctx.seq_lens, block_base, n);
                self.cached_block_base = block_base;
                self.cached_mask = mask;
                return (mask & bit) != 0;
            }
        } else {
            self.seen_block_base = block_base;
            self.seen_hits = 1;
        }
        ctx.soa
            .evaluate_member(cfg.compiled_biophys, abs_idx, seq_len)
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
) -> Option<u32>
where
    FS: Fn(SeqId, &RawSeqEntry) -> bool,
{
    let cfg = ctx.cfg;
    if cfg.only_centroids() {
        if params.first_cand == cmeta.first_seq_id {
            let abs_idx = params.first_cand as usize;
            let pass_seq = !cfg.has_seq_pred()
                || SeqId::new(params.first_cand).is_some_and(|seq_id| {
                    seq_pred(seq_id, &singleton_seq_entry(cmeta.centroid_len))
                });
            if cfg.matches_seq_len(cmeta.centroid_len)
                && pass_seq
                && (params.zone_all_match
                    || ctx
                        .soa
                        .evaluate_member(cfg.compiled_biophys, abs_idx, cmeta.centroid_len))
            {
                state.acc.push_id(params.first_cand);
            }
        }
        return advance_iter_past_cluster_from(iter, params.first_cand, params.member_limit);
    }

    let has_seq_pred = cfg.has_seq_pred();
    let needs_deltas = cfg.needs_member_deltas();
    let use_chunk64_cache =
        !params.zone_all_match && cmeta.member_count >= GALLOP_CHUNK64_MIN_CLUSTER_MEMBERS;
    let mut cur_seq = params.first_cand;
    loop {
        let abs_idx = cur_seq as usize;
        if let Some(&seq_len) = ctx.seq_lens.get(abs_idx)
            && cfg.matches_seq_len(seq_len)
            && (params.zone_all_match
                || if use_chunk64_cache {
                    state.chunk_cache.matches_biophys(ctx, abs_idx, seq_len)
                } else {
                    ctx.soa
                        .evaluate_member(cfg.compiled_biophys, abs_idx, seq_len)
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
            }
        }
        match iter.next() {
            Some(next_cand) if u64::from(next_cand) < params.member_limit => {
                cur_seq = next_cand;
            }
            other => return other,
        }
    }
    None
}

#[inline]
fn filter_cluster_zone_and_seq_slice_gallop<FC, FS>(
    slice: ClusterGallopSlice<'_>,
    ctx: ClusterZoneScanCtx<'_>,
    base: &RoaringBitmap,
    cluster_pred: &FC,
    seq_pred: &FS,
) -> RoaringBitmap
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
        let Some(zone) = slice.zone_slice.get(rel_c) else {
            break;
        };
        let next_seq = u64::from(cmeta.first_seq_id) + u64::from(cmeta.member_count);
        if !bounds.matches(cmeta) {
            pending_seq = advance_iter_past_cluster(&mut iter, next_seq);
            continue;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "ClusterDir count is bounded by u32::MAX"
        )]
        let Some(cluster_id) = ClusterId::new((slice.base_c + rel_c) as u32) else {
            break;
        };
        let zmatch = if cfg.has_cluster_pred() && !cluster_pred(cluster_id, cmeta) {
            ZoneMatch::NoneMatch
        } else {
            SoaBiophysView::evaluate_zone_conjunction(cfg.compiled_biophys, zone)
        };

        match zmatch {
            ZoneMatch::NoneMatch => {
                pending_seq = advance_iter_past_cluster(&mut iter, next_seq);
            }
            ZoneMatch::AllMatch
                if !cfg.has_seq_pred() && !cfg.only_centroids() && cfg.seq_len_bounds.is_none() =>
            {
                let member_limit = next_seq.min(slice.chunk_end_seq);
                let mut cur_seq = raw_seq_id;
                loop {
                    state.acc.push_id(cur_seq);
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
            }
            ZoneMatch::AllMatch | ZoneMatch::SomeMayMatch => {
                pending_seq = evaluate_gallop_cluster_candidates(
                    GallopClusterMatchParams {
                        cluster_id,
                        zone_all_match: zmatch == ZoneMatch::AllMatch,
                        member_limit: next_seq.min(slice.chunk_end_seq),
                        first_cand: raw_seq_id,
                    },
                    cmeta,
                    &mut iter,
                    ctx,
                    seq_pred,
                    &mut state,
                );
            }
        }
    }
    state.acc.finish()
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
            let matches_cluster = bounds.matches(cmeta)
                && (!has_residual_pred || {
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "ClusterDir count is bounded by u32::MAX"
                    )]
                    let cid_opt = ClusterId::new((slice.base_c + rel_c) as u32);
                    cid_opt.is_some_and(|cluster_id| pred(cluster_id, cmeta))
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
}
