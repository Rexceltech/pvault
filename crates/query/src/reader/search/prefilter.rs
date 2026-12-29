//! Stage-0 / Stage-1 Syncmer & K-mer Prefiltering and Pass-2/3 Shortlist Construction (`pvault_query::reader::search::prefilter`).

use super::dp_refine::{NarrowedClusterScan, classify_cluster_scan_scope};
use super::{
    HomologSearchContext, MAX_PASS1_PROFILE_POOL, MAX_PASS1_PROFILE_SEEDS,
    MAX_PASS2_COHORT_BUCKETS, MAX_PASS2_COHORT_SIZE, MAX_PASS2_STAGE1_CANDIDATES,
    MAX_PASS2_SYNCMER_SEEDS, PackedClusterVote, SPARSE_PASS1_HIT_THRESHOLD, SeedCentroidEntry,
    Stage0ClusterCandidate, TransitiveClusterHit, is_pass3_profile_qualified,
    select_strided_indices,
};
use pvault_core::packed::{packed_5bit_byte_len, unpack_residues_5bit_into};
use pvault_core::search::{
    PrefilterScore, Pssm3MerDiagonalPrefilter, PssmSyncmerExpansionConfig, QueryKmerScorer,
    QueryPssmProfile, SyncmerBucketId, expand_pssm_open_syncmers, extract_open_syncmers_residues,
    homolog_centroid_len_bounds,
};
use pvault_core::simd::prefetch_read_l1;
use pvault_core::types::{ClusterId, DeltaOp, RawClusterMeta, Residue, SequenceDelta};
use pvault_storage::backend::VaultStorage;
use pvault_storage::syncmer_index::{
    SYNCMER_SHORTLIST_GATE, SyncmerBatchQuerySpec, query_syncmer_shortlist_batch,
};
use rayon::prelude::*;
use roaring::RoaringBitmap;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum TwilightAcceptancePolicy {
    StrictKmerPrefilter,
    PssmShortlistFloor,
    /// Exhaustive `CentroidArena` orphan fallback sweep (A2): strictly enforces Karlin–Altschul
    /// E-value significance without small-shortlist bypasses (`INV-A2-SCIENTIFIC-ZERO-FP-5`).
    OrphanCentroidSweep,
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum OrphanCentroidRange {
    RangeAMultiMember {
        end_cluster: usize,
    },
    RangeBSingletons {
        start_cluster: usize,
        end_cluster: usize,
        multi_member_seq_end: u64,
    },
}

#[derive(Copy, Clone, Debug)]
struct RangeBChunkBounds {
    start_c: usize,
    end_c: usize,
    range_b_start: usize,
    multi_member_seq_end: u64,
}

pub(super) struct OrphanRangeScanSpec<'a> {
    pub(super) view: &'a pvault_storage::format::PinnedIndexView<'a>,
    pub(super) pssm_prefilter: &'a Pssm3MerDiagonalPrefilter,
    pub(super) seen_clusters: &'a RoaringBitmap,
    pub(super) range: OrphanCentroidRange,
    pub(super) min_diag_floor: u16,
    pub(super) top_k: usize,
    /// Optional length split (`<= compact_upper` vs `> compact_upper`) partitioning the Range-A
    /// L1D-resident `TopK` selector into two equal-budget bands so random giant-host 3-mer peaks
    /// cannot crowd out compact/moderate orthologs (`INV-A2-LENGTH-STRATIFIED-TOPK-1`).
    pub(super) compact_upper_len: Option<u16>,
}

/// L1D-resident thread-local `TopK` accumulator for single-pass A2 `CentroidArena` streaming:
/// either a single selector (`<= 8 KiB`) or a dual-band `(compact, giant)` pair (`<= 16 KiB`)
/// preventing giant-host variance eviction (`INV-A2-LENGTH-STRATIFIED-TOPK-1`).
enum OrphanTopKAccumulator {
    Single(pvault_core::sort::TopKU64Selector),
    DualBand {
        compact_upper: u16,
        compact: pvault_core::sort::TopKU64Selector,
        giant: pvault_core::sort::TopKU64Selector,
    },
}

impl OrphanTopKAccumulator {
    fn new(top_k: usize, compact_upper_len: Option<u16>, max_centroid_len: u16) -> Self {
        match compact_upper_len {
            Some(upper) if top_k >= 2 && upper < max_centroid_len => {
                let compact_cap = top_k / 2;
                let giant_cap = top_k - compact_cap;
                Self::DualBand {
                    compact_upper: upper,
                    compact: pvault_core::sort::TopKU64Selector::with_capacity(compact_cap),
                    giant: pvault_core::sort::TopKU64Selector::with_capacity(giant_cap),
                }
            }
            _ => Self::Single(pvault_core::sort::TopKU64Selector::with_capacity(top_k)),
        }
    }

    #[inline]
    fn push(&mut self, len: u16, inv_score: u32, raw_cid: u32) {
        match self {
            Self::Single(sel) => sel.push(inv_score, raw_cid),
            Self::DualBand {
                compact_upper,
                compact,
                giant,
            } => {
                if len <= *compact_upper {
                    compact.push(inv_score, raw_cid);
                } else {
                    giant.push(inv_score, raw_cid);
                }
            }
        }
    }

    fn merge(self, other: Self) -> Self {
        match (self, other) {
            (Self::Single(a), Self::Single(b)) => {
                Self::Single(pvault_core::sort::TopKU64Selector::merge(a, b))
            }
            (
                Self::DualBand {
                    compact_upper,
                    compact: ca,
                    giant: ga,
                },
                Self::DualBand {
                    compact: cb,
                    giant: gb,
                    ..
                },
            ) => Self::DualBand {
                compact_upper,
                compact: pvault_core::sort::TopKU64Selector::merge(ca, cb),
                giant: pvault_core::sort::TopKU64Selector::merge(ga, gb),
            },
            (lhs, _) => lhs,
        }
    }

    fn into_id_sorted_usize_vec(self) -> Vec<usize> {
        match self {
            Self::Single(sel) => sel.into_id_sorted_usize_vec(),
            Self::DualBand { compact, giant, .. } => {
                let mut merged = compact.into_id_sorted_usize_vec();
                let giant_ids = giant.into_id_sorted_usize_vec();
                if !giant_ids.is_empty() {
                    merged.extend(giant_ids);
                    merged.sort_unstable();
                    merged.dedup();
                }
                merged
            }
        }
    }
}

/// Explicit caller-supplied provenance for `run_profile_pass`, separating Pass 2 from
/// `E <= 1e-3`-gated Conditional/Forced Pass 3 and Post-A2 Follow-Up (`INV-PASS3-ANTI-DRIFT-2`).
///
/// Pass role, seed E-value gating, and frontier membership are never inferred from `offset == 0`,
/// preventing `pass1_len == 0` (`envdb`) and `pre_a2_hits == 0` ultra-orphan misclassification.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum ProfilePassOrigin {
    /// Initial Pass-2 profile expansion seeded from Pass-1 hits.
    Pass2,
    /// Iterative Pass-3 expansion seeded strictly from `E <= effective_pass3_max_ev` hits,
    /// treating `hits[frontier_offset..]` as the newly discovered Pass-2 frontier.
    Pass3Frontier { frontier_offset: usize },
    /// Bounded Post-A2 follow-up expansion seeded strictly from `E <= effective_pass3_max_ev`
    /// hits, treating `hits[pre_a2_hits..]` as the newly rescued A2 frontier.
    PostA2Followup { pre_a2_hits: usize },
}

impl ProfilePassOrigin {
    #[inline]
    pub(super) const fn is_pass3_or_followup(self) -> bool {
        !matches!(self, Self::Pass2)
    }

    #[inline]
    pub(super) const fn frontier_offset(self) -> usize {
        match self {
            Self::Pass2 => 0,
            Self::Pass3Frontier { frontier_offset } => frontier_offset,
            Self::PostA2Followup { pre_a2_hits } => pre_a2_hits,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum ProfilePassTier {
    Pass2Standard,
    Pass2Sparse,
    Pass3FrontierSparse,
    Pass3FrontierStandard,
    Pass3FrontierDense,
}

impl ProfilePassTier {
    #[inline]
    pub(super) fn classify(
        hits: &[TransitiveClusterHit],
        origin: ProfilePassOrigin,
        shallow_pass3: bool,
    ) -> Self {
        let is_sparse = is_sparse_hit_set(hits);
        if !origin.is_pass3_or_followup() {
            if is_sparse {
                Self::Pass2Sparse
            } else {
                Self::Pass2Standard
            }
        } else if is_sparse || shallow_pass3 {
            Self::Pass3FrontierSparse
        } else if hits.len() >= 128 {
            Self::Pass3FrontierDense
        } else {
            Self::Pass3FrontierStandard
        }
    }

    #[inline]
    pub(super) const fn is_sparse(self) -> bool {
        matches!(self, Self::Pass2Sparse | Self::Pass3FrontierSparse)
    }

    #[inline]
    const fn is_pass3_frontier(self) -> bool {
        matches!(
            self,
            Self::Pass3FrontierSparse | Self::Pass3FrontierStandard | Self::Pass3FrontierDense
        )
    }

    #[inline]
    const fn frontier_syncmer_seed_cap(self) -> usize {
        let _ = self;
        MAX_PASS2_SYNCMER_SEEDS
    }

    /// Returns adaptive A1 consensus-anchored + query-anchored PSSM Open Syncmer expansion
    /// budgets: tight on dense/standard families to preserve Stage-0 latency, widened strictly on
    /// sparse twilight tiers (`Pass2Sparse`, `Pass3FrontierSparse`).
    #[inline]
    pub(super) const fn pssm_syncmer_expansion_config(self) -> PssmSyncmerExpansionConfig {
        match self {
            Self::Pass2Sparse | Self::Pass3FrontierSparse => PssmSyncmerExpansionConfig {
                min_alt_log_odds: 1,
                max_mutations_per_window: 6,
                max_total_buckets: 512,
            },
            Self::Pass2Standard | Self::Pass3FrontierStandard | Self::Pass3FrontierDense => {
                PssmSyncmerExpansionConfig {
                    min_alt_log_odds: 2,
                    max_mutations_per_window: 3,
                    max_total_buckets: 256,
                }
            }
        }
    }
}

pub(super) struct CollectedPass2Seeds {
    pub(super) seed_centroids: Vec<SeedCentroidEntry>,
    pub(super) frontier_seed_positions: Vec<usize>,
    pub(super) local_seed_clusters: Vec<(usize, ClusterId)>,
}

pub(super) struct ProfilePassShortlistSpec<'a> {
    pub(super) seed_centroids: &'a [SeedCentroidEntry],
    pub(super) frontier_seed_positions: &'a [usize],
    pub(super) extra_native_seeds: &'a super::dp_refine::ExtraNativeMemberSeeds,
    pub(super) pssm: &'a QueryPssmProfile,
    pub(super) tier: ProfilePassTier,
}

impl<S: VaultStorage> HomologSearchContext<'_, S> {
    pub(super) fn expand_sparse_pass1_syncmer_shortlist(
        &self,
        syncmer_view: pvault_storage::syncmer_index::SyncmerIndexView<'_>,
        view: &pvault_storage::format::PinnedIndexView<'_>,
        shortlist: &mut Vec<usize>,
    ) {
        self.expand_sparse_pass1_syncmer_shortlist_with_prior(syncmer_view, view, None, shortlist);
    }

    pub(super) fn expand_sparse_pass1_syncmer_shortlist_with_prior(
        &self,
        syncmer_view: pvault_storage::syncmer_index::SyncmerIndexView<'_>,
        view: &pvault_storage::format::PinnedIndexView<'_>,
        shared_prior_pssm: Option<&QueryPssmProfile>,
        shortlist: &mut Vec<usize>,
    ) {
        if shortlist.len() >= SPARSE_PASS1_HIT_THRESHOLD
            || self.query.len() < 8
            || self.params.min_pct_id >= 50
        {
            return;
        }
        let owned_prior;
        let prior_pssm = if let Some(p) = shared_prior_pssm {
            p
        } else {
            owned_prior = QueryPssmProfile::from_query_blosum62_prior(self.query);
            &owned_prior
        };
        let mut expanded_buckets = Vec::new();
        expand_pssm_open_syncmers(
            self.query,
            prior_pssm,
            PssmSyncmerExpansionConfig {
                min_alt_log_odds: 1,
                max_mutations_per_window: 4,
                max_total_buckets: 512,
            },
            &mut expanded_buckets,
        );
        if expanded_buckets.is_empty() {
            return;
        }
        let specs = [SyncmerBatchQuerySpec {
            buckets: &expanded_buckets,
            query_len: self.query.len(),
            centroid_len_bounds: Some((self.min_centroid_len, self.max_centroid_len)),
            excluded_clusters: None,
            shortlist_gate: SYNCMER_SHORTLIST_GATE,
        }];
        let mut batch =
            query_syncmer_shortlist_batch(syncmer_view, &specs, view, self.params.candidate_seqs);
        if let Some(Some(extra)) = batch.pop() {
            shortlist.extend(extra);
            shortlist.sort_unstable();
            shortlist.dedup();
        }
    }

    /// Scores a Pass-1 syncmer shortlist via the L1D-resident (`31.25 KiB`) BLOSUM62 3-mer
    /// diagonal prefilter (`INV-LANE7-PASS1ONLY-MMSEQS-PREFILTER-3`), pruning `diag_score == 0`
    /// expanded-only decoys while preserving exact-syncmer hits, and returning up to
    /// `shortlist_cap` cluster IDs sorted strictly in descending
    /// `(diag_score DESC, is_exact_syncmer DESC, c_idx ASC)` order.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "64-bit centroid_data_offset maps into 64-bit host slice and c_idx fits in u32"
    )]
    pub(super) fn score_pass1_shortlist_pssm3mer_ranked(
        &self,
        view: &pvault_storage::format::PinnedIndexView<'_>,
        pssm_prefilter: &Pssm3MerDiagonalPrefilter,
        shortlist: &[usize],
        exact_syncmer_sorted: &[usize],
        shortlist_cap: usize,
    ) -> Vec<u32> {
        let arena = view.centroid_arena();
        let all_exact = exact_syncmer_sorted.len() == shortlist.len();
        let merged_sel = shortlist
            .par_chunks(256)
            .fold(
                || pvault_core::sort::TopKU64Selector::with_capacity(shortlist_cap),
                |mut sel, chunk| {
                    for (idx, &c_idx) in chunk.iter().enumerate() {
                        if let Some(&pf_idx) = chunk.get(idx + 2)
                            && let Some(pf_cid) = ClusterId::new(pf_idx as u32)
                            && let Some(pf_meta) = view.cluster_meta(pf_cid)
                            && let Some(pf_slice) =
                                arena.get(pf_meta.centroid_data_offset as usize..)
                        {
                            prefetch_read_l1(pf_slice);
                        }
                        let raw_cid = c_idx as u32;
                        let Some(cid) = ClusterId::new(raw_cid) else {
                            continue;
                        };
                        let Some(meta) = view.cluster_meta(cid) else {
                            continue;
                        };
                        let len = meta.centroid_len;
                        if len < self.min_centroid_len || len > self.max_centroid_len {
                            continue;
                        }
                        let off = meta.centroid_data_offset as usize;
                        let aa_bytes = packed_5bit_byte_len(len as usize);
                        let Some(slice) = arena.get(off..off + aa_bytes) else {
                            continue;
                        };
                        let diag_score = pssm_prefilter.score_packed_5bit(slice, len);
                        let is_exact_syncmer =
                            all_exact || exact_syncmer_sorted.binary_search(&c_idx).is_ok();
                        if diag_score == 0 && !is_exact_syncmer {
                            continue;
                        }
                        let packed = (u64::from(!diag_score) << 48)
                            | (u64::from(!is_exact_syncmer) << 47)
                            | u64::from(raw_cid);
                        sel.push_raw_u64(packed);
                    }
                    sel
                },
            )
            .reduce(
                || pvault_core::sort::TopKU64Selector::with_capacity(shortlist_cap),
                pvault_core::sort::TopKU64Selector::merge,
            );
        merged_sel.into_page(0, shortlist_cap)
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "64-bit centroid_data_offset maps into 64-bit slice and c_idx fits in u32"
    )]
    pub(super) fn scan_pass1_dense_fallback(
        &self,
        view: &pvault_storage::format::PinnedIndexView<'_>,
        scorer: &QueryKmerScorer,
        shortlist_cap: usize,
    ) -> pvault_core::sort::TopKU64Selector {
        let total_clusters = view.num_clusters();
        let arena = view.centroid_arena();
        let candidate_seqs = self.params.candidate_seqs;
        let target_chunks = (rayon::current_num_threads() * 4).clamp(8, 64);
        let chunk_len = total_clusters.div_ceil(target_chunks).clamp(256, 32_768);
        let num_chunks = total_clusters.div_ceil(chunk_len);
        (0..num_chunks)
            .into_par_iter()
            .fold(
                || pvault_core::sort::TopKU64Selector::with_capacity(shortlist_cap),
                |mut sel, chunk_idx| {
                    let start_c = chunk_idx * chunk_len;
                    let end_c = (start_c + chunk_len).min(total_clusters);
                    let mut running_off = ClusterId::new(start_c as u32)
                        .and_then(|cid| view.canonical_seq_offset(cid))
                        .unwrap_or(0) as usize;
                    for c_idx in start_c..end_c {
                        let Some(cid) = ClusterId::new(c_idx as u32) else {
                            continue;
                        };
                        let Some(len) = view.cluster_centroid_len(cid) else {
                            continue;
                        };
                        let off = running_off;
                        let aa_bytes = packed_5bit_byte_len(len as usize);
                        running_off += aa_bytes;
                        if len < self.min_centroid_len || len > self.max_centroid_len {
                            continue;
                        }
                        if let Some(filter_bm) = candidate_seqs
                            && filter_bm.range_cardinality(view.cluster_seq_id_range(cid)) == 0
                        {
                            continue;
                        }
                        let Some(slice) = arena.get(off..off + aa_bytes) else {
                            continue;
                        };
                        let outcome =
                            scorer.evaluate_packed_centroid(slice, len, self.params.min_pct_id);
                        if outcome.is_candidate() {
                            sel.push_raw_u64(outcome.score().pack_desc_u64(c_idx as u32));
                        }
                    }
                    sel
                },
            )
            .reduce(
                || pvault_core::sort::TopKU64Selector::with_capacity(shortlist_cap),
                pvault_core::sort::TopKU64Selector::merge,
            )
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "64-bit centroid_data_offset maps into 64-bit slice and c_idx fits in u32"
    )]
    pub(super) fn collect_pass2_seed_centroids(
        &self,
        hits: &[TransitiveClusterHit],
        origin: ProfilePassOrigin,
        seed_cache: &mut std::collections::HashMap<ClusterId, SeedCentroidEntry>,
    ) -> CollectedPass2Seeds {
        let view = self.reader.index_view();
        let arena = view.centroid_arena();
        let effective_pass3_max_ev = self.effective_pass3_max_e_value();
        let seed_indices = select_qualified_seed_indices(hits, origin, effective_pass3_max_ev);
        if origin.is_pass3_or_followup() && seed_indices.is_empty() {
            return CollectedPass2Seeds {
                seed_centroids: Vec::new(),
                frontier_seed_positions: Vec::new(),
                local_seed_clusters: Vec::new(),
            };
        }
        let ext_len = self
            .params
            .external_seed_centroids
            .len()
            .min(MAX_PASS1_PROFILE_SEEDS);
        let mut local_seeds = Vec::with_capacity(seed_indices.len());
        for (idx, is_frontier) in seed_indices {
            let hit = &hits[idx];
            if let Some(cached) = seed_cache.get(&hit.cluster_id) {
                let mut entry = cached.clone();
                entry.query_to_centroid = hit.query_to_centroid.clone();
                entry.pct_id_aligned = hit.pct_id_aligned;
                local_seeds.push((entry, hit.cluster_id, is_frontier));
                continue;
            }
            let Some(meta) = view.cluster_meta(hit.cluster_id) else {
                continue;
            };
            let len = meta.centroid_len as usize;
            let off = meta.centroid_data_offset as usize;
            let aa_bytes = packed_5bit_byte_len(len);
            let Some(slice) = arena.get(off..off + aa_bytes) else {
                continue;
            };
            let mut centroid_aa = Vec::with_capacity(len);
            if !unpack_residues_5bit_into(slice, len, &mut centroid_aa) {
                continue;
            }
            let entry = SeedCentroidEntry {
                residues: centroid_aa,
                query_to_centroid: hit.query_to_centroid.clone(),
                pct_id_aligned: hit.pct_id_aligned,
                member_count: hit.member_count,
            };
            seed_cache.insert(hit.cluster_id, entry.clone());
            local_seeds.push((entry, hit.cluster_id, is_frontier));
        }
        interleave_local_and_external_seeds(
            local_seeds,
            &self.params.external_seed_centroids[..ext_len],
        )
    }

    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "64-bit centroid_data_offset maps into 64-bit slice"
    )]
    pub(super) fn score_pass2_candidate_packed(
        &self,
        arena: &[u8],
        pssm_prefilter: &Pssm3MerDiagonalPrefilter,
        meta: &RawClusterMeta,
        cand: (u32, u8, TwilightAcceptancePolicy),
    ) -> Option<u64> {
        let (c_idx, stage0_votes, policy) = cand;
        let len = meta.centroid_len;
        if len < self.min_centroid_len || len > self.max_centroid_len {
            return None;
        }
        let off = meta.centroid_data_offset as usize;
        let aa_bytes = packed_5bit_byte_len(len as usize);
        let slice = arena.get(off..off + aa_bytes)?;
        let best_score = if pssm_prefilter.is_empty() {
            PrefilterScore {
                best_diagonal_hits: 0,
                exact_3mer_hits: u16::from(stage0_votes.min(16)).max(1),
            }
        } else {
            let diag_score = pssm_prefilter.score_packed_5bit(slice, len);
            if diag_score > 0 {
                PrefilterScore {
                    best_diagonal_hits: diag_score,
                    exact_3mer_hits: u16::from(stage0_votes.min(16)),
                }
            } else if stage0_votes >= 2
                || matches!(policy, TwilightAcceptancePolicy::PssmShortlistFloor)
            {
                PrefilterScore {
                    best_diagonal_hits: 0,
                    exact_3mer_hits: u16::from(stage0_votes.min(16)).max(1),
                }
            } else {
                return None;
            }
        };
        Some(best_score.pack_desc_u64(c_idx))
    }

    fn collect_pass2_syncmer_candidates(
        &self,
        syncmer_view: pvault_storage::syncmer_index::SyncmerIndexView<'_>,
        view: &pvault_storage::format::PinnedIndexView<'_>,
        seen_clusters: &RoaringBitmap,
        shortlist_spec: &ProfilePassShortlistSpec<'_>,
    ) -> Vec<Stage0ClusterCandidate> {
        let seed_centroids = shortlist_spec.seed_centroids;
        let pssm = shortlist_spec.pssm;
        let candidate_seqs = self.params.candidate_seqs;
        let mut query_buckets = Vec::new();
        if !shortlist_spec.tier.is_pass3_frontier() {
            query_buckets.reserve(self.query.len());
            extract_open_syncmers_residues(self.query, &mut query_buckets);
        }

        let csrs = extract_pass2_seed_and_cohort_bucket_csrs(
            seed_centroids,
            shortlist_spec
                .tier
                .is_pass3_frontier()
                .then_some(shortlist_spec.frontier_seed_positions),
            self.native_max_centroid_len,
        );
        let syncmer_indices: Vec<usize> = if shortlist_spec.tier.is_pass3_frontier() {
            select_strided_indices(
                shortlist_spec.frontier_seed_positions.len(),
                shortlist_spec.tier.frontier_syncmer_seed_cap(),
            )
            .into_iter()
            .map(|r| shortlist_spec.frontier_seed_positions[r])
            .collect()
        } else {
            select_strided_indices(seed_centroids.len(), MAX_PASS2_SYNCMER_SEEDS)
        };

        let (extra_seed_offsets, extra_seed_data) = extract_extra_native_member_syncmer_csr(
            shortlist_spec.extra_native_seeds,
            shortlist_spec.tier,
            syncmer_indices.len(),
        );

        let mut expanded_buckets = Vec::new();
        expand_pssm_open_syncmers(
            self.query,
            pssm,
            shortlist_spec.tier.pssm_syncmer_expansion_config(),
            &mut expanded_buckets,
        );

        let (specs, weights) = assemble_pass2_syncmer_specs(&Pass2SyncmerInputs {
            query_buckets: &query_buckets,
            csrs: &csrs,
            syncmer_indices: &syncmer_indices,
            extra_seed_offsets: &extra_seed_offsets,
            extra_seed_data: &extra_seed_data,
            expanded_buckets: &expanded_buckets,
            q_len: self.query.len(),
            bounds: (self.min_centroid_len, self.max_centroid_len),
            seen_clusters,
        });

        let batch_results =
            query_syncmer_shortlist_batch(syncmer_view, &specs, view, candidate_seqs);
        let mut raw_cands: Vec<PackedClusterVote> = Vec::with_capacity(32_768);
        for (opt_cands, weight) in batch_results.into_iter().zip(weights) {
            if let Some(cands) = opt_cands {
                push_weighted_stage0_candidates(&cands, &mut raw_cands, weight);
            }
        }
        coalesce_and_cap_stage0_votes(raw_cands)
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "c_idx fits in u32 ClusterId"
    )]
    fn collect_small_vault_pass2_shortlist(
        &self,
        view: &pvault_storage::format::PinnedIndexView<'_>,
        seen_clusters: &RoaringBitmap,
    ) -> Vec<usize> {
        let total_clusters = view.num_clusters();
        let candidate_seqs = self.params.candidate_seqs;
        let mut pass2_shortlist = Vec::new();
        for c_idx in 0..total_clusters {
            if seen_clusters.contains(c_idx as u32) {
                continue;
            }
            let Some(cid) = ClusterId::new(c_idx as u32) else {
                continue;
            };
            if self.enforce_len_bounds_on_small_vault
                && let Some(len) = view.cluster_centroid_len(cid)
                && (len < self.min_centroid_len || len > self.max_centroid_len)
            {
                continue;
            }
            if let Some(filter_bm) = candidate_seqs
                && filter_bm.range_cardinality(view.cluster_seq_id_range(cid)) == 0
            {
                continue;
            }
            pass2_shortlist.push(c_idx);
        }
        pass2_shortlist
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "64-bit centroid_data_offset maps into 64-bit host slice"
    )]
    fn rank_pass2_syncmer_candidates(
        &self,
        view: &pvault_storage::format::PinnedIndexView<'_>,
        cand_votes: &[Stage0ClusterCandidate],
        pssm_prefilter: &Pssm3MerDiagonalPrefilter,
        policy: TwilightAcceptancePolicy,
        shortlist_cap: usize,
    ) -> Vec<usize> {
        let arena = view.centroid_arena();
        let merged_sel = cand_votes
            .par_chunks(256)
            .fold(
                || pvault_core::sort::TopKU64Selector::with_capacity(shortlist_cap),
                |mut sel, chunk| {
                    for (idx, cand) in chunk.iter().enumerate() {
                        if let Some(pf_cand) = chunk.get(idx + 2)
                            && let Some(pf_cid) = ClusterId::new(pf_cand.cluster_id)
                            && let Some(pf_meta) = view.cluster_meta(pf_cid)
                            && let Some(pf_slice) =
                                arena.get(pf_meta.centroid_data_offset as usize..)
                        {
                            prefetch_read_l1(pf_slice);
                        }
                        let raw_cid = cand.cluster_id;
                        let votes = cand.votes;
                        if let Some(cid) = ClusterId::new(raw_cid)
                            && let Some(meta) = view.cluster_meta(cid)
                            && let Some(key) = self.score_pass2_candidate_packed(
                                arena,
                                pssm_prefilter,
                                &meta,
                                (raw_cid, votes, policy),
                            )
                        {
                            sel.push_raw_u64(key);
                        }
                    }
                    sel
                },
            )
            .reduce(
                || pvault_core::sort::TopKU64Selector::with_capacity(shortlist_cap),
                pvault_core::sort::TopKU64Selector::merge,
            );
        merged_sel.into_id_sorted_usize_vec()
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "c_idx fits in u32 ClusterId"
    )]
    pub(super) fn build_pass2_shortlist(
        &self,
        seen_clusters: &RoaringBitmap,
        shortlist_spec: &ProfilePassShortlistSpec<'_>,
    ) -> Vec<usize> {
        let view = self.reader.index_view();
        let total_clusters = view.num_clusters();
        let candidate_seqs = self.params.candidate_seqs;
        let shortlist_cap = if shortlist_spec.tier.is_sparse() {
            self.pass2_sparse_shortlist_cap()
        } else {
            self.shortlist_cap()
        };

        if total_clusters <= shortlist_cap {
            return self.collect_small_vault_pass2_shortlist(&view, seen_clusters);
        }

        let pssm_prefilter = Pssm3MerDiagonalPrefilter::build(shortlist_spec.pssm);
        let policy = if shortlist_spec.tier.is_sparse() {
            TwilightAcceptancePolicy::PssmShortlistFloor
        } else {
            TwilightAcceptancePolicy::StrictKmerPrefilter
        };

        if let Some(syncmer_view) = view.syncmer_index() {
            let cand_votes = self.collect_pass2_syncmer_candidates(
                syncmer_view,
                &view,
                seen_clusters,
                shortlist_spec,
            );
            return self.rank_pass2_syncmer_candidates(
                &view,
                &cand_votes,
                &pssm_prefilter,
                policy,
                shortlist_cap,
            );
        }

        let arena = view.centroid_arena();

        let scan_clusters: Vec<usize> =
            match classify_cluster_scan_scope(&view, candidate_seqs, SYNCMER_SHORTLIST_GATE) {
                NarrowedClusterScan::SmallVaultFullScan => (0..total_clusters).collect(),
                NarrowedClusterScan::NarrowedSubset(cids) => cids,
                NarrowedClusterScan::UnboundedLargeVault => return Vec::new(),
            };
        let merged_sel = scan_clusters
            .into_par_iter()
            .fold(
                || pvault_core::sort::TopKU64Selector::with_capacity(shortlist_cap),
                |mut sel, c_idx| {
                    let raw_cid = c_idx as u32;
                    if seen_clusters.contains(raw_cid) {
                        return sel;
                    }
                    if let Some(cid) = ClusterId::new(raw_cid)
                        && let Some(meta) = view.cluster_meta(cid)
                    {
                        if let Some(filter_bm) = candidate_seqs
                            && filter_bm.range_cardinality(meta.seq_id_range()) == 0
                        {
                            return sel;
                        }
                        if let Some(key) = self.score_pass2_candidate_packed(
                            arena,
                            &pssm_prefilter,
                            &meta,
                            (raw_cid, 0, TwilightAcceptancePolicy::StrictKmerPrefilter),
                        ) {
                            sel.push_raw_u64(key);
                        }
                    }
                    sel
                },
            )
            .reduce(
                || pvault_core::sort::TopKU64Selector::with_capacity(shortlist_cap),
                pvault_core::sort::TopKU64Selector::merge,
            );
        merged_sel.into_id_sorted_usize_vec()
    }

    /// Streams a contiguous Range A (multi-member) or Range B (singleton) cluster interval over
    /// packed 5-bit `CentroidArena` with planar pre-skip before touching `centroid_aa_arena()`,
    /// returning top-K `Pssm3MerDiagonalPrefilter` candidate `ClusterId`s sorted ascending for
    /// cache-local AVX2 DP refinement (`INV-A2-PLANAR-PRESKIP-2`, `INV-A2-STREAMING-ZERO-ALLOC-3`).
    pub(super) fn scan_orphan_centroid_range(&self, spec: &OrphanRangeScanSpec<'_>) -> Vec<usize> {
        if spec.top_k == 0 || !spec.pssm_prefilter.has_postings() {
            return Vec::new();
        }
        let (range_start, range_end) = match spec.range {
            OrphanCentroidRange::RangeAMultiMember { end_cluster } => (0usize, end_cluster),
            OrphanCentroidRange::RangeBSingletons {
                start_cluster,
                end_cluster,
                ..
            } => (start_cluster, end_cluster),
        };
        let range_len = range_end.saturating_sub(range_start);
        if range_len == 0 {
            return Vec::new();
        }
        let target_chunks = (rayon::current_num_threads() * 4).clamp(8, 64);
        let chunk_len = range_len
            .div_ceil(target_chunks)
            .clamp(256, 65_536)
            .next_multiple_of(64);
        let num_chunks = range_len.div_ceil(chunk_len);

        let merged_sel = (0..num_chunks)
            .into_par_iter()
            .fold(
                || {
                    OrphanTopKAccumulator::new(
                        spec.top_k,
                        spec.compact_upper_len,
                        self.max_centroid_len,
                    )
                },
                |mut sel, chunk_idx| {
                    let start_c = range_start.saturating_add(chunk_idx.saturating_mul(chunk_len));
                    let end_c = start_c.saturating_add(chunk_len).min(range_end);
                    match spec.range {
                        OrphanCentroidRange::RangeAMultiMember { .. } => {
                            self.scan_orphan_range_a_chunk(spec, start_c, end_c, &mut sel);
                        }
                        OrphanCentroidRange::RangeBSingletons {
                            start_cluster,
                            multi_member_seq_end,
                            ..
                        } => {
                            self.scan_orphan_range_b_chunk(
                                spec,
                                RangeBChunkBounds {
                                    start_c,
                                    end_c,
                                    range_b_start: start_cluster,
                                    multi_member_seq_end,
                                },
                                &mut sel,
                            );
                        }
                    }
                    sel
                },
            )
            .reduce(
                || {
                    OrphanTopKAccumulator::new(
                        spec.top_k,
                        spec.compact_upper_len,
                        self.max_centroid_len,
                    )
                },
                OrphanTopKAccumulator::merge,
            );
        merged_sel.into_id_sorted_usize_vec()
    }

    fn scan_orphan_range_a_chunk(
        &self,
        spec: &OrphanRangeScanSpec<'_>,
        start_c: usize,
        end_c: usize,
        sel: &mut OrphanTopKAccumulator,
    ) {
        let Ok(start_raw) = u32::try_from(start_c) else {
            return;
        };
        let Some(start_cid) = ClusterId::new(start_raw) else {
            return;
        };
        let Some(raw_off) = spec.view.canonical_seq_offset(start_cid) else {
            return;
        };
        let Ok(mut running_off) = usize::try_from(raw_off) else {
            return;
        };

        let centroid_lens = spec.view.cluster_dir().centroid_lens();
        let seq_offsets = spec.view.cluster_dir().seq_offsets();
        let aa_arena = spec.view.centroid_aa_arena();
        let has_seen = !spec.seen_clusters.is_empty();
        let candidate_seqs = self.params.candidate_seqs;

        for c_idx in start_c..end_c {
            let Some(&len) = centroid_lens.get(c_idx) else {
                break;
            };
            let aa_bytes = packed_5bit_byte_len(usize::from(len));
            let off = running_off;
            let Some(next_off) = off.checked_add(aa_bytes) else {
                break;
            };
            running_off = next_off;

            if len < self.min_centroid_len || len > self.max_centroid_len {
                continue;
            }
            let Ok(raw_cid) = u32::try_from(c_idx) else {
                break;
            };
            if has_seen && spec.seen_clusters.contains(raw_cid) {
                continue;
            }
            if let Some(filter_bm) = candidate_seqs {
                let (Some(&s_start), Some(&s_end)) =
                    (seq_offsets.get(c_idx), seq_offsets.get(c_idx + 1))
                else {
                    break;
                };
                if filter_bm.range_cardinality(s_start..s_end) == 0 {
                    continue;
                }
            }
            let Some(slice) = aa_arena.get(off..next_off) else {
                break;
            };
            let diag_score = spec.pssm_prefilter.score_packed_5bit(slice, len);
            if diag_score >= spec.min_diag_floor {
                sel.push(len, u32::from(u16::MAX - diag_score), raw_cid);
            }
        }
    }

    fn scan_orphan_range_b_chunk(
        &self,
        spec: &OrphanRangeScanSpec<'_>,
        bounds: RangeBChunkBounds,
        sel: &mut OrphanTopKAccumulator,
    ) {
        let RangeBChunkBounds {
            start_c,
            end_c,
            range_b_start,
            multi_member_seq_end,
        } = bounds;
        let Ok(start_raw) = u32::try_from(start_c) else {
            return;
        };
        let Some(start_cid) = ClusterId::new(start_raw) else {
            return;
        };
        let Some(raw_off) = spec.view.canonical_seq_offset(start_cid) else {
            return;
        };
        let Ok(mut running_off) = usize::try_from(raw_off) else {
            return;
        };

        let seq_lens = spec.view.seq_lens();
        let aa_arena = spec.view.centroid_aa_arena();
        let has_seen = !spec.seen_clusters.is_empty();
        let candidate_seqs = self.params.candidate_seqs;

        for c_idx in start_c..end_c {
            let Some(rank) = c_idx.checked_sub(range_b_start) else {
                break;
            };
            let Some(seq_idx_u64) = multi_member_seq_end.checked_add(rank as u64) else {
                break;
            };
            let Ok(seq_idx) = usize::try_from(seq_idx_u64) else {
                break;
            };
            let Some(&len) = seq_lens.get(seq_idx) else {
                break;
            };
            let aa_bytes = packed_5bit_byte_len(usize::from(len));
            let off = running_off;
            let Some(next_off) = off.checked_add(aa_bytes) else {
                break;
            };
            running_off = next_off;

            if len < self.min_centroid_len || len > self.max_centroid_len {
                continue;
            }
            let Ok(raw_cid) = u32::try_from(c_idx) else {
                break;
            };
            if has_seen && spec.seen_clusters.contains(raw_cid) {
                continue;
            }
            if let Some(filter_bm) = candidate_seqs {
                let Ok(raw_sid) = u32::try_from(seq_idx_u64) else {
                    break;
                };
                if !filter_bm.contains(raw_sid) {
                    continue;
                }
            }
            let Some(slice) = aa_arena.get(off..next_off) else {
                break;
            };
            let diag_score = spec.pssm_prefilter.score_packed_5bit(slice, len);
            if diag_score >= spec.min_diag_floor {
                sel.push(len, u32::from(u16::MAX - diag_score), raw_cid);
            }
        }
    }
}

/// Filters `hits` strictly by [`is_pass3_profile_qualified`] *before* strided selection under
/// `Pass3Frontier` / `PostA2Followup`, marking every selected `idx >= offset` as frontier
/// regardless of whether `offset == 0` (`INV-PASS3-ANTI-DRIFT-2`).
pub(super) fn select_qualified_seed_indices(
    hits: &[TransitiveClusterHit],
    origin: ProfilePassOrigin,
    effective_pass3_max_ev: f64,
) -> Vec<(usize, bool)> {
    if !origin.is_pass3_or_followup() {
        return select_strided_indices(
            hits.len().min(MAX_PASS1_PROFILE_POOL),
            MAX_PASS1_PROFILE_SEEDS,
        )
        .into_iter()
        .map(|idx| (idx, false))
        .collect();
    }
    let offset = origin.frontier_offset().min(hits.len());
    let mut qual_frontier: Vec<usize> = Vec::with_capacity(
        hits.len()
            .saturating_sub(offset)
            .min(MAX_PASS1_PROFILE_POOL),
    );
    for (idx, hit) in hits.iter().enumerate().skip(offset) {
        if is_pass3_profile_qualified(hit, effective_pass3_max_ev) {
            qual_frontier.push(idx);
            if qual_frontier.len() >= MAX_PASS1_PROFILE_POOL {
                break;
            }
        }
    }
    if qual_frontier.is_empty() {
        return Vec::new();
    }
    let mut qual_core: Vec<usize> = Vec::with_capacity(offset.min(MAX_PASS1_PROFILE_POOL));
    for (idx, hit) in hits.iter().enumerate().take(offset) {
        if is_pass3_profile_qualified(hit, effective_pass3_max_ev) {
            qual_core.push(idx);
            if qual_core.len() >= MAX_PASS1_PROFILE_POOL {
                break;
            }
        }
    }
    let core_quota = (MAX_PASS1_PROFILE_SEEDS / 4).min(qual_core.len());
    let frontier_quota = MAX_PASS1_PROFILE_SEEDS
        .saturating_sub(core_quota)
        .min(qual_frontier.len());

    let frontier_sel = select_strided_indices(qual_frontier.len(), frontier_quota);
    let core_sel = select_strided_indices(qual_core.len(), core_quota);
    let mut out = Vec::with_capacity(frontier_sel.len() + core_sel.len());
    for rel in frontier_sel {
        out.push((qual_frontier[rel], true));
    }
    for rel in core_sel {
        out.push((qual_core[rel], false));
    }
    out
}

#[cfg(test)]
pub(super) fn select_frontier_seed_indices(hits_len: usize, frontier_offset: usize) -> Vec<usize> {
    if frontier_offset == 0 || frontier_offset >= hits_len {
        return select_strided_indices(
            hits_len.min(MAX_PASS1_PROFILE_POOL),
            MAX_PASS1_PROFILE_SEEDS,
        );
    }
    let frontier_len = (hits_len - frontier_offset).min(MAX_PASS1_PROFILE_POOL);
    let frontier_quota = ((MAX_PASS1_PROFILE_SEEDS * 3) / 4).min(frontier_len);
    let core_quota = MAX_PASS1_PROFILE_SEEDS.saturating_sub(frontier_quota);
    let core_len = frontier_offset.min(MAX_PASS1_PROFILE_POOL);

    let frontier_rel = select_strided_indices(frontier_len, frontier_quota);
    let core_idxs = select_strided_indices(core_len, core_quota);
    let mut out = Vec::with_capacity(frontier_rel.len() + core_idxs.len());
    for rel in frontier_rel {
        out.push(frontier_offset + rel);
    }
    out.extend(core_idxs);
    out
}

fn interleave_local_and_external_seeds(
    local_seeds: Vec<(SeedCentroidEntry, ClusterId, bool)>,
    ext_slice: &[SeedCentroidEntry],
) -> CollectedPass2Seeds {
    let mut seed_centroids = Vec::with_capacity(MAX_PASS1_PROFILE_SEEDS);
    let mut frontier_seed_positions = Vec::new();
    let mut local_seed_clusters = Vec::with_capacity(local_seeds.len());
    let mut local_iter = local_seeds.into_iter();
    let mut ext_iter = ext_slice.iter();
    while seed_centroids.len() < MAX_PASS1_PROFILE_SEEDS {
        let mut progressed = false;
        if let Some((loc, cid, is_frontier)) = local_iter.next() {
            let seed_idx = seed_centroids.len();
            if is_frontier {
                frontier_seed_positions.push(seed_idx);
            }
            local_seed_clusters.push((seed_idx, cid));
            seed_centroids.push(loc);
            progressed = true;
            if seed_centroids.len() >= MAX_PASS1_PROFILE_SEEDS {
                break;
            }
        }
        if let Some(ext) = ext_iter.next() {
            seed_centroids.push(ext.clone());
            progressed = true;
        }
        if !progressed {
            break;
        }
    }
    CollectedPass2Seeds {
        seed_centroids,
        frontier_seed_positions,
        local_seed_clusters,
    }
}

#[inline]
const fn mk_pass2_syncmer_spec<'a>(
    buckets: &'a [SyncmerBucketId],
    query_len: usize,
    centroid_len_bounds: (u16, u16),
    excluded_clusters: &'a RoaringBitmap,
) -> SyncmerBatchQuerySpec<'a> {
    SyncmerBatchQuerySpec {
        buckets,
        query_len,
        centroid_len_bounds: Some(centroid_len_bounds),
        excluded_clusters: Some(excluded_clusters),
        shortlist_gate: SYNCMER_SHORTLIST_GATE,
    }
}

pub(super) fn push_or_merge_pass2_syncmer_spec<'a>(
    specs: &mut Vec<SyncmerBatchQuerySpec<'a>>,
    weights: &mut Vec<u8>,
    candidate_spec: SyncmerBatchQuerySpec<'a>,
    weight: u8,
) {
    if candidate_spec.buckets.is_empty() {
        return;
    }
    let cand_bounds = candidate_spec
        .centroid_len_bounds
        .unwrap_or_else(|| homolog_centroid_len_bounds(candidate_spec.query_len));
    for (existing, existing_weight) in specs.iter().zip(weights.iter_mut()) {
        let existing_bounds = existing
            .centroid_len_bounds
            .unwrap_or_else(|| homolog_centroid_len_bounds(existing.query_len));
        if existing.buckets == candidate_spec.buckets
            && existing.shortlist_gate == candidate_spec.shortlist_gate
            && existing_bounds == cand_bounds
        {
            *existing_weight = existing_weight.saturating_add(weight);
            return;
        }
    }
    specs.push(candidate_spec);
    weights.push(weight);
}

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "c_idx fits in u32 ClusterId"
)]
fn push_weighted_stage0_candidates(
    cands: &[usize],
    raw_cands: &mut Vec<PackedClusterVote>,
    weight: u8,
) {
    raw_cands.reserve(cands.len());
    for &c_idx in cands {
        raw_cands.push(PackedClusterVote::pack(c_idx as u32, weight));
    }
}

#[inline]
fn is_sparse_hit_set(hits: &[TransitiveClusterHit]) -> bool {
    hits.len() < SPARSE_PASS1_HIT_THRESHOLD
        || (hits.len() < 256
            && hits
                .iter()
                .fold(0u32, |acc, h| acc.saturating_add(h.member_count))
                < 3_000)
}

fn extract_extra_native_member_syncmer_csr(
    extra_native_seeds: &super::dp_refine::ExtraNativeMemberSeeds,
    tier: ProfilePassTier,
    centroid_syncmer_count: usize,
) -> (Vec<usize>, Vec<SyncmerBucketId>) {
    let extra_slots = if tier.is_pass3_frontier() {
        0
    } else {
        MAX_PASS2_SYNCMER_SEEDS.saturating_sub(centroid_syncmer_count)
    };
    let indices = select_strided_indices(extra_native_seeds.count(), extra_slots);
    if indices.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let mut offsets = Vec::with_capacity(indices.len() + 1);
    let mut data = Vec::with_capacity(indices.len() * 64);
    let mut tmp_buckets = Vec::with_capacity(128);
    offsets.push(0);
    for idx in indices {
        extract_open_syncmers_residues(extra_native_seeds.slice(idx), &mut tmp_buckets);
        data.extend_from_slice(&tmp_buckets);
        offsets.push(data.len());
    }
    (offsets, data)
}

struct Pass2SyncmerInputs<'a> {
    query_buckets: &'a [SyncmerBucketId],
    csrs: &'a Pass2BucketCsrs,
    syncmer_indices: &'a [usize],
    extra_seed_offsets: &'a [usize],
    extra_seed_data: &'a [SyncmerBucketId],
    expanded_buckets: &'a [SyncmerBucketId],
    q_len: usize,
    bounds: (u16, u16),
    seen_clusters: &'a RoaringBitmap,
}

fn assemble_pass2_syncmer_specs<'a>(
    inputs: &Pass2SyncmerInputs<'a>,
) -> (Vec<SyncmerBatchQuerySpec<'a>>, Vec<u8>) {
    let num_extra_syncmers = inputs.extra_seed_offsets.len().saturating_sub(1);
    let total_specs = 1
        + inputs.syncmer_indices.len()
        + num_extra_syncmers
        + inputs.csrs.num_cohorts
        + usize::from(inputs.csrs.has_family_cohort)
        + 1;
    let mut specs: Vec<SyncmerBatchQuerySpec<'a>> = Vec::with_capacity(total_specs);
    let mut weights: Vec<u8> = Vec::with_capacity(total_specs);
    let (q_len, bounds, seen_clusters) = (inputs.q_len, inputs.bounds, inputs.seen_clusters);

    if !inputs.query_buckets.is_empty() {
        push_or_merge_pass2_syncmer_spec(
            &mut specs,
            &mut weights,
            mk_pass2_syncmer_spec(inputs.query_buckets, q_len, bounds, seen_clusters),
            3,
        );
    }
    for &idx in inputs.syncmer_indices {
        let (s, e) = (
            inputs.csrs.seed_offsets[idx],
            inputs.csrs.seed_offsets[idx + 1],
        );
        push_or_merge_pass2_syncmer_spec(
            &mut specs,
            &mut weights,
            mk_pass2_syncmer_spec(&inputs.csrs.seed_data[s..e], q_len, bounds, seen_clusters),
            2,
        );
    }
    for slot in 0..num_extra_syncmers {
        let (s, e) = (
            inputs.extra_seed_offsets[slot],
            inputs.extra_seed_offsets[slot + 1],
        );
        push_or_merge_pass2_syncmer_spec(
            &mut specs,
            &mut weights,
            mk_pass2_syncmer_spec(&inputs.extra_seed_data[s..e], q_len, bounds, seen_clusters),
            2,
        );
    }
    for c_idx in 0..inputs.csrs.num_cohorts {
        let (s, e) = (
            inputs.csrs.cohort_offsets[c_idx],
            inputs.csrs.cohort_offsets[c_idx + 1],
        );
        push_or_merge_pass2_syncmer_spec(
            &mut specs,
            &mut weights,
            mk_pass2_syncmer_spec(&inputs.csrs.cohort_data[s..e], q_len, bounds, seen_clusters),
            1,
        );
    }
    if inputs.csrs.has_family_cohort {
        let s = inputs.csrs.cohort_offsets[inputs.csrs.num_cohorts];
        let e = inputs.csrs.cohort_offsets[inputs.csrs.num_cohorts + 1];
        push_or_merge_pass2_syncmer_spec(
            &mut specs,
            &mut weights,
            mk_pass2_syncmer_spec(&inputs.csrs.cohort_data[s..e], q_len, bounds, seen_clusters),
            2,
        );
    }
    push_or_merge_pass2_syncmer_spec(
        &mut specs,
        &mut weights,
        mk_pass2_syncmer_spec(inputs.expanded_buckets, q_len, bounds, seen_clusters),
        2,
    );
    (specs, weights)
}

/// Local boundary padding (`±8 aa`) applied when slicing widened multi-domain host seeds to their
/// aligned homologous target span for Pass-2/3 Stage-0 syncmer extraction
/// (`INV-SEARCH-EXCISED-HOST-CONTAINMENT-1`).
pub(super) const EXCISED_HOST_SEED_WINDOW_MARGIN: usize = 8;

/// Computes the padded 0-based `[start, end)` target coordinate window in a host centroid aligned
/// by `delta`, clamped to `0..target_len`. Returns `None` when `delta` has no aligned target
/// match/substitution columns.
pub(super) fn aligned_target_window_from_delta(
    delta: &SequenceDelta,
    target_len: usize,
    margin: usize,
) -> Option<(usize, usize)> {
    let mut c_pos = 0usize;
    let mut first_c: Option<usize> = None;
    let mut last_c_end = 0usize;
    for op in &delta.ops {
        match op {
            DeltaOp::Match { len } => {
                let n = usize::from(len.get());
                if n > 0 {
                    if first_c.is_none() {
                        first_c = Some(c_pos);
                    }
                    c_pos = c_pos.saturating_add(n);
                    last_c_end = c_pos;
                }
            }
            DeltaOp::Substitute { ranks } => {
                let n = ranks.len();
                if n > 0 {
                    if first_c.is_none() {
                        first_c = Some(c_pos);
                    }
                    c_pos = c_pos.saturating_add(n);
                    last_c_end = c_pos;
                }
            }
            DeltaOp::Delete { .. } => {}
            DeltaOp::Insert { residues } => {
                c_pos = c_pos.saturating_add(residues.len());
            }
        }
    }
    let start_raw = first_c?;
    let start = start_raw.saturating_sub(margin).min(target_len);
    let end = last_c_end.saturating_add(margin).min(target_len);
    (end > start).then_some((start, end))
}

/// Returns the residue slice used for Pass-2/3 Stage-0 syncmer extraction.
///
/// Native-length seeds (`seed.residues.len() <= native_max_len`) return `&seed.residues`
/// unchanged; widened multi-domain host seeds (`seed.residues.len() > native_max_len`) slice
/// strictly to the aligned homologous target window (`±8 aa` margin, clamped to
/// `0..seed.residues.len()`), falling back to a clamped prefix `0..native_max_len` on degenerate
/// empty deltas (`INV-SEARCH-EXCISED-HOST-CONTAINMENT-1`).
pub(super) fn aligned_target_slice_for_syncmers(
    seed: &SeedCentroidEntry,
    native_max_len: u16,
) -> &[Residue] {
    let cap = usize::from(native_max_len);
    if seed.residues.len() <= cap {
        return &seed.residues;
    }
    if let Some((start, end)) = aligned_target_window_from_delta(
        &seed.query_to_centroid,
        seed.residues.len(),
        EXCISED_HOST_SEED_WINDOW_MARGIN,
    ) {
        &seed.residues[start..end]
    } else {
        &seed.residues[..seed.residues.len().min(cap)]
    }
}

struct Pass2BucketCsrs {
    seed_offsets: Vec<usize>,
    seed_data: Vec<SyncmerBucketId>,
    cohort_offsets: Vec<usize>,
    cohort_data: Vec<SyncmerBucketId>,
    num_cohorts: usize,
    has_family_cohort: bool,
}

fn extract_pass2_seed_and_cohort_bucket_csrs(
    seed_centroids: &[SeedCentroidEntry],
    frontier_indices: Option<&[usize]>,
    native_max_centroid_len: u16,
) -> Pass2BucketCsrs {
    let mut seed_offsets: Vec<usize> = Vec::with_capacity(seed_centroids.len() + 1);
    let mut seed_data: Vec<SyncmerBucketId> = Vec::with_capacity(seed_centroids.len() * 64);
    let mut tmp_buckets: Vec<SyncmerBucketId> = Vec::with_capacity(128);
    seed_offsets.push(0);
    for (idx, seed) in seed_centroids.iter().enumerate() {
        if frontier_indices.is_none_or(|f| f.binary_search(&idx).is_ok()) {
            let syncmer_slice = aligned_target_slice_for_syncmers(seed, native_max_centroid_len);
            extract_open_syncmers_residues(syncmer_slice, &mut tmp_buckets);
            seed_data.extend_from_slice(&tmp_buckets);
        }
        seed_offsets.push(seed_data.len());
    }

    let default_indices: Vec<usize>;
    let active_indices: &[usize] = if let Some(f) = frontier_indices {
        f
    } else {
        default_indices = (0..seed_centroids.len()).collect();
        &default_indices
    };
    let mut cohort_offsets: Vec<usize> = Vec::with_capacity(16);
    let mut cohort_data: Vec<SyncmerBucketId> = Vec::with_capacity(2048);
    cohort_offsets.push(0);
    for cohort in active_indices.chunks(MAX_PASS2_COHORT_SIZE) {
        if cohort.len() < 2 {
            continue;
        }
        build_seed_cohort_buckets_from_csr(
            &seed_offsets,
            &seed_data,
            cohort,
            MAX_PASS2_COHORT_BUCKETS,
            &mut tmp_buckets,
        );
        cohort_data.extend_from_slice(&tmp_buckets);
        cohort_offsets.push(cohort_data.len());
    }
    let num_cohorts = cohort_offsets.len() - 1;
    let has_family_cohort = active_indices.len() > MAX_PASS2_COHORT_SIZE;
    if has_family_cohort {
        build_seed_cohort_buckets_from_csr(
            &seed_offsets,
            &seed_data,
            active_indices,
            MAX_PASS2_COHORT_BUCKETS * 2,
            &mut tmp_buckets,
        );
        cohort_data.extend_from_slice(&tmp_buckets);
        cohort_offsets.push(cohort_data.len());
    }
    Pass2BucketCsrs {
        seed_offsets,
        seed_data,
        cohort_offsets,
        cohort_data,
        num_cohorts,
        has_family_cohort,
    }
}

fn build_seed_cohort_buckets_from_csr(
    seed_bucket_offsets: &[usize],
    seed_bucket_data: &[SyncmerBucketId],
    cohort: &[usize],
    max_buckets: usize,
    out_buckets: &mut Vec<SyncmerBucketId>,
) {
    out_buckets.clear();
    for &idx in cohort {
        let s = seed_bucket_offsets[idx];
        let e = seed_bucket_offsets[idx + 1];
        out_buckets.extend_from_slice(&seed_bucket_data[s..e]);
    }
    out_buckets.sort_unstable();
    out_buckets.dedup();
    if out_buckets.len() > max_buckets {
        let keep = select_strided_indices(out_buckets.len(), max_buckets);
        let mut trimmed = Vec::with_capacity(keep.len());
        for k in keep {
            trimmed.push(out_buckets[k]);
        }
        *out_buckets = trimmed;
    }
}

pub(super) fn coalesce_and_cap_stage0_votes(
    mut raw_cands: Vec<PackedClusterVote>,
) -> Vec<Stage0ClusterCandidate> {
    if raw_cands.is_empty() {
        return Vec::new();
    }
    raw_cands.sort_unstable();
    let mut coalesced: Vec<Stage0ClusterCandidate> =
        Vec::with_capacity(raw_cands.len().min(MAX_PASS2_STAGE1_CANDIDATES));
    let first = raw_cands[0];
    let mut cur_cid = first.cluster_id();
    let mut cur_votes = first.votes();
    for &packed in &raw_cands[1..] {
        let cid = packed.cluster_id();
        let w = packed.votes();
        if cid == cur_cid {
            cur_votes = cur_votes.saturating_add(w);
        } else {
            coalesced.push(Stage0ClusterCandidate {
                cluster_id: cur_cid,
                votes: cur_votes,
            });
            cur_cid = cid;
            cur_votes = w;
        }
    }
    coalesced.push(Stage0ClusterCandidate {
        cluster_id: cur_cid,
        votes: cur_votes,
    });
    if coalesced.len() > MAX_PASS2_STAGE1_CANDIDATES {
        coalesced.select_nth_unstable_by(MAX_PASS2_STAGE1_CANDIDATES, |a, b| {
            b.votes
                .cmp(&a.votes)
                .then_with(|| a.cluster_id.cmp(&b.cluster_id))
        });
        coalesced.truncate(MAX_PASS2_STAGE1_CANDIDATES);
        coalesced.sort_unstable_by_key(|cand| cand.cluster_id);
    }
    coalesced
}
