//! Stage-0 / Stage-1 Syncmer & K-mer Prefiltering and Pass-2/3 Shortlist Construction (`pvault_query::reader::search::prefilter`).

use super::dp_refine::{NarrowedClusterScan, classify_cluster_scan_scope};
use super::{
    HomologSearchContext, MAX_PASS1_PROFILE_POOL, MAX_PASS1_PROFILE_SEEDS,
    MAX_PASS2_COHORT_BUCKETS, MAX_PASS2_COHORT_SIZE, MAX_PASS2_KMER_SCORERS,
    MAX_PASS2_STAGE1_CANDIDATES, MAX_PASS2_SYNCMER_SEEDS, PackedClusterVote,
    SHORTLIST_CAP_SINGLE_PASS, SHORTLIST_CAP_SPARSE_QUERY, SPARSE_PASS1_HIT_THRESHOLD,
    SeedCentroidEntry, Stage0ClusterCandidate, TransitiveClusterHit, select_strided_indices,
};
use pvault_core::packed::{packed_5bit_byte_len, unpack_residues_5bit_into};
use pvault_core::search::{
    MultiQueryKmerScorer, PrefilterScore, PssmSyncmerExpansionConfig, QueryKmerScorer,
    QueryPssmProfile, SyncmerBucketId, expand_pssm_open_syncmers, extract_open_syncmers_residues,
    homolog_centroid_len_bounds,
};
use pvault_core::types::{ClusterId, RawClusterMeta};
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
    pub(super) fn classify(hits: &[TransitiveClusterHit], frontier_offset: usize) -> Self {
        let is_sparse = is_sparse_hit_set(hits);
        if frontier_offset == 0 {
            if is_sparse {
                Self::Pass2Sparse
            } else {
                Self::Pass2Standard
            }
        } else if is_sparse {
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
    const fn is_pass3_dense(self) -> bool {
        matches!(self, Self::Pass3FrontierDense)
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
        if shortlist.len() >= SPARSE_PASS1_HIT_THRESHOLD
            || self.query.len() < 8
            || self.params.min_pct_id >= 50
        {
            return;
        }
        let prior_pssm = QueryPssmProfile::from_query_blosum62_prior(self.query);
        let mut expanded_buckets = Vec::new();
        expand_pssm_open_syncmers(
            self.query,
            &prior_pssm,
            PssmSyncmerExpansionConfig {
                min_alt_log_odds: 2,
                max_mutations_per_window: 2,
                max_total_buckets: 256,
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
        let _seq_guard = self.reader.scoped_sequential_centroids();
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
        frontier_offset: usize,
        seed_cache: &mut std::collections::HashMap<ClusterId, SeedCentroidEntry>,
    ) -> CollectedPass2Seeds {
        let view = self.reader.index_view();
        let arena = view.centroid_arena();
        let seed_indices = select_frontier_seed_indices(hits.len(), frontier_offset);
        let ext_len = self
            .params
            .external_seed_centroids
            .len()
            .min(MAX_PASS1_PROFILE_SEEDS);
        let mut local_seeds = Vec::with_capacity(seed_indices.len());
        for idx in seed_indices {
            let is_frontier = frontier_offset > 0 && idx >= frontier_offset;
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

    fn build_pass2_multi_kmer_scorer(
        &self,
        seed_centroids: &[SeedCentroidEntry],
        extra_native_seeds: &super::dp_refine::ExtraNativeMemberSeeds,
    ) -> MultiQueryKmerScorer {
        let kmer_indices = select_strided_indices(seed_centroids.len(), MAX_PASS2_KMER_SCORERS);
        let extra_slots = MAX_PASS2_KMER_SCORERS.saturating_sub(kmer_indices.len());
        let extra_indices = select_strided_indices(extra_native_seeds.count(), extra_slots);
        let mut scorers = Vec::with_capacity(1 + kmer_indices.len() + extra_indices.len());
        scorers.push(QueryKmerScorer::new(self.query));
        for idx in kmer_indices {
            scorers.push(QueryKmerScorer::new(&seed_centroids[idx].residues));
        }
        for idx in extra_indices {
            scorers.push(QueryKmerScorer::new(extra_native_seeds.slice(idx)));
        }
        MultiQueryKmerScorer::from_scorers(&scorers)
    }

    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "64-bit centroid_data_offset maps into 64-bit slice"
    )]
    fn score_pass2_candidate_packed(
        &self,
        arena: &[u8],
        multi_scorer: &MultiQueryKmerScorer,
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
        let pssm_min_pct_id = self.pass2_min_pct_id();
        let (accepted, mut best_score) =
            multi_scorer.evaluate_packed_centroid(slice, len, pssm_min_pct_id);
        if accepted {
            best_score.best_diagonal_hits = best_score.best_diagonal_hits.max(1);
            best_score.exact_3mer_hits = best_score
                .exact_3mer_hits
                .saturating_add(u16::from(stage0_votes.min(4)));
        } else if stage0_votes >= 2
            || matches!(policy, TwilightAcceptancePolicy::PssmShortlistFloor)
        {
            best_score = PrefilterScore {
                best_diagonal_hits: 0,
                exact_3mer_hits: u16::from(stage0_votes.min(4)).max(1),
            };
        } else {
            return None;
        }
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
        );
        let syncmer_indices: Vec<usize> = if shortlist_spec.tier.is_pass3_frontier() {
            select_strided_indices(
                shortlist_spec.frontier_seed_positions.len(),
                MAX_PASS2_SYNCMER_SEEDS / 2,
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
            PssmSyncmerExpansionConfig {
                min_alt_log_odds: 2,
                max_mutations_per_window: 3,
                max_total_buckets: 384,
            },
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
            self.shortlist_cap().max(SHORTLIST_CAP_SPARSE_QUERY)
        } else if shortlist_spec.tier.is_pass3_dense() {
            (self.shortlist_cap() / 2).max(SHORTLIST_CAP_SINGLE_PASS)
        } else {
            self.shortlist_cap()
        };

        if total_clusters <= shortlist_cap {
            return self.collect_small_vault_pass2_shortlist(&view, seen_clusters);
        }

        let arena = view.centroid_arena();
        let multi_scorer = self.build_pass2_multi_kmer_scorer(
            shortlist_spec.seed_centroids,
            shortlist_spec.extra_native_seeds,
        );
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
            let merged_sel = cand_votes
                .into_par_iter()
                .fold(
                    || pvault_core::sort::TopKU64Selector::with_capacity(shortlist_cap),
                    |mut sel, cand| {
                        let raw_cid = cand.cluster_id;
                        let votes = cand.votes;
                        if let Some(cid) = ClusterId::new(raw_cid)
                            && let Some(meta) = view.cluster_meta(cid)
                            && let Some(key) = self.score_pass2_candidate_packed(
                                arena,
                                &multi_scorer,
                                &meta,
                                (raw_cid, votes, policy),
                            )
                        {
                            sel.push_raw_u64(key);
                        }
                        sel
                    },
                )
                .reduce(
                    || pvault_core::sort::TopKU64Selector::with_capacity(shortlist_cap),
                    pvault_core::sort::TopKU64Selector::merge,
                );
            return merged_sel.into_id_sorted_usize_vec();
        }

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
                            &multi_scorer,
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
}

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
) -> Pass2BucketCsrs {
    let mut seed_offsets: Vec<usize> = Vec::with_capacity(seed_centroids.len() + 1);
    let mut seed_data: Vec<SyncmerBucketId> = Vec::with_capacity(seed_centroids.len() * 64);
    let mut tmp_buckets: Vec<SyncmerBucketId> = Vec::with_capacity(128);
    seed_offsets.push(0);
    for (idx, seed) in seed_centroids.iter().enumerate() {
        if frontier_indices.is_none_or(|f| f.binary_search(&idx).is_ok()) {
            extract_open_syncmers_residues(&seed.residues, &mut tmp_buckets);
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
