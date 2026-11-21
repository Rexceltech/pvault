//! DP Alignment, Tandem-Repeat Probing, Hit Finalization & Multi-Domain Search (`pvault_query::reader::search::dp_refine`).

use super::prefilter::{ProfilePassShortlistSpec, ProfilePassTier, TwilightAcceptancePolicy};
use super::{
    HomologSearchContext, HomologSearchParams, MAX_PASS1_PROFILE_SEEDS, MAX_REPEATS_PER_CLUSTER,
    MAX_UNCOVERED_DOMAIN_SPANS, MIN_UNCOVERED_DOMAIN_LEN, MULTIDOMAIN_UNIT_MAX_E_VALUE,
    PASS2_DEEP_TWILIGHT_MAX_E_VALUE, PASS2_SHORT_QUERY_MAX_E_VALUE, PASS2_TWILIGHT_MAX_E_VALUE,
    PASS2_TWILIGHT_MIN_COV, PASS2_TWILIGHT_MIN_PCT_ID, PASS2_TWILIGHT_MIN_QUERY_COV,
    SeedCentroidEntry, TransitiveClusterHit, spans1_overlap,
};
use pvault_core::packed::packed_5bit_byte_len;
use pvault_core::search::{
    AlignerScratch, CentroidAlignment, HomologSearchPassMode, PssmAlignmentOptions,
    PssmSeedCentroid, QueryKmerScorer, QueryPssmProfile, SYNCMER_BYPASS_QUERY_LEN,
    SeqAlignmentOptions, align_pssm_to_scratch_target_with_score_floor,
    align_query_to_scratch_target_with_score_floor, compute_karlin_altschul_stats_with_num_seqs,
    homolog_centroid_len_bounds, rescale_score_to_blosum62_half_bits, with_tls_aligner_scratch,
};
use pvault_core::types::{ClusterId, EntropyBin, RawClusterMeta, Residue, SeqId};
use pvault_storage::backend::VaultStorage;
use pvault_storage::reader::VaultReader;
use pvault_storage::syncmer_index::{SYNCMER_SHORTLIST_GATE, query_syncmer_shortlist_with_bounds};
use rayon::prelude::*;
use roaring::RoaringBitmap;

struct Pass2RepeatProbeSpec<'a> {
    c_idx: usize,
    meta: &'a RawClusterMeta,
    pssm: &'a QueryPssmProfile,
    opts: PssmAlignmentOptions<'a>,
    min_score: i32,
    policy: TwilightAcceptancePolicy,
    base_idx: usize,
}

impl<S: VaultStorage> HomologSearchContext<'_, S> {
    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "c_idx fits in u32 ClusterId"
    )]
    fn build_transitive_hit(
        &self,
        c_idx: usize,
        meta: &RawClusterMeta,
        aln: &CentroidAlignment,
        full_cov_query: u8,
        local_offset_0based: usize,
        ka: pvault_core::search::KarlinAltschulStats,
    ) -> Option<TransitiveClusterHit> {
        let len = meta.centroid_len as usize;
        let off_u16 = u16::try_from(local_offset_0based).unwrap_or(u16::MAX);
        let lca = aln.alignment.as_ref()?.with_query_offset(off_u16)?;
        let pct_id_to_query = if self.full_query_len > len.saturating_mul(2)
            || self.query.len() < self.full_query_len
            || local_offset_0based > 0
        {
            u8::try_from(
                ((usize::from(aln.pct_id_aligned) * usize::from(full_cov_query)) / 100).min(100),
            )
            .unwrap_or(aln.pct_id)
        } else {
            aln.pct_id
        };
        let mut query_to_centroid = aln.query_to_centroid.clone();
        if off_u16 > 0 {
            query_to_centroid.start_pos = query_to_centroid.start_pos.saturating_add(off_u16);
        }
        Some(TransitiveClusterHit {
            cluster_id: ClusterId::new(c_idx as u32)?,
            centroid_seq_id: SeqId::new(meta.first_seq_id)?,
            alignment_score: aln.score,
            bit_score: ka.bit_score,
            e_value: ka.e_value,
            pct_id_to_query,
            pct_id_aligned: aln.pct_id_aligned,
            core_pct_id: aln.core_pct_id,
            cov_query: full_cov_query,
            cov_target: aln.cov_target,
            query_span: lca.query_span,
            centroid_span: lca.target_span,
            centroid_len: meta.centroid_len,
            member_count: meta.member_count,
            aln_len: lca.aln_len.get(),
            matches_1d: lca.matches_1d,
            mismatches_1d: lca.mismatches_1d,
            gap_opens: lca.gap_opens,
            cigar: lca.cigar,
            query_to_centroid,
        })
    }

    #[inline]
    fn finalize_hit_with_offset(
        &self,
        c_idx: usize,
        meta: &RawClusterMeta,
        aln: &CentroidAlignment,
        ent_bins: Option<&[EntropyBin]>,
        local_offset_0based: usize,
    ) -> Option<TransitiveClusterHit> {
        if self.params.min_pct_id > 0 && aln.score <= 0 {
            return None;
        }
        let is_sub_unit_regime = usize::from(meta.centroid_len) * 2 <= self.full_query_len
            || self.query.len() < self.full_query_len
            || local_offset_0based > 0;
        let aligned_cols = if is_sub_unit_regime {
            aln.aligned_cols()
        } else {
            0
        };
        let full_cov_query = if self.query.len() == self.full_query_len && local_offset_0based == 0
        {
            aln.cov_query
        } else {
            let cols = if aligned_cols > 0 {
                aligned_cols
            } else {
                aln.aligned_cols()
            };
            self.full_cov_query_for(aln, cols)
        };
        if full_cov_query < self.params.min_cov && aln.cov_target < self.params.min_cov {
            return None;
        }
        if (self.query.len() < self.full_query_len || local_offset_0based > 0)
            && full_cov_query < self.params.min_cov
        {
            return None;
        }
        let scaled_score =
            rescale_score_to_blosum62_half_bits(aln.score, self.params.scoring_mode, ent_bins);
        let ka = compute_karlin_altschul_stats_with_num_seqs(
            scaled_score,
            self.full_query_len_u16,
            meta.centroid_len,
            self.db_total_residues,
            self.db_num_seqs,
        );
        if let Some(max_ev) = self.params.max_e_value {
            if ka.e_value > max_ev.get() {
                return None;
            }
        } else if self.params.min_pct_id > 0 && self.full_query_len >= 40 {
            let min_len_scaled_score = i32::from(self.full_query_len_u16 / 3).max(28);
            let passes_len_scaled_homolog = meta.centroid_len <= self.full_query_len_u16
                && full_cov_query >= 60
                && scaled_score >= min_len_scaled_score;
            let passes_global_twilight = full_cov_query >= PASS2_TWILIGHT_MIN_COV
                && ka.e_value <= PASS2_TWILIGHT_MAX_E_VALUE;
            let passes_domain_unit = is_sub_unit_regime
                && aln.cov_target >= 60
                && aligned_cols >= 25
                && ka.e_value <= MULTIDOMAIN_UNIT_MAX_E_VALUE;
            if !passes_len_scaled_homolog && !passes_global_twilight && !passes_domain_unit {
                return None;
            }
        }
        self.build_transitive_hit(c_idx, meta, aln, full_cov_query, local_offset_0based, ka)
    }

    #[inline]
    fn finalize_hit(
        &self,
        c_idx: usize,
        meta: &RawClusterMeta,
        aln: &CentroidAlignment,
        ent_bins: Option<&[EntropyBin]>,
    ) -> Option<TransitiveClusterHit> {
        self.finalize_hit_with_offset(c_idx, meta, aln, ent_bins, 0)
    }

    #[inline]
    fn finalize_pass2_hit_with_offset(
        &self,
        c_idx: usize,
        meta: &RawClusterMeta,
        aln: &CentroidAlignment,
        pssm: &QueryPssmProfile,
        ent_bins: Option<&[EntropyBin]>,
        policy_and_offset: (TwilightAcceptancePolicy, usize),
    ) -> Option<TransitiveClusterHit> {
        let (policy, local_offset_0based) = policy_and_offset;
        let is_sub_unit_regime = usize::from(meta.centroid_len) * 2 <= self.full_query_len
            || self.query.len() < self.full_query_len
            || local_offset_0based > 0;
        let aligned_cols = if is_sub_unit_regime {
            aln.aligned_cols()
        } else {
            0
        };
        let full_cov_query = if self.query.len() == self.full_query_len && local_offset_0based == 0
        {
            aln.cov_query
        } else {
            self.full_cov_query_for(aln, aligned_cols)
        };
        if (self.query.len() < self.full_query_len || local_offset_0based > 0)
            && full_cov_query < self.params.min_cov
        {
            return None;
        }
        let is_domain_unit_candidate =
            is_sub_unit_regime && aln.cov_target >= 60 && aligned_cols >= 25;
        let effective_pct = if full_cov_query >= PASS2_TWILIGHT_MIN_COV || is_domain_unit_candidate
        {
            aln.pct_id.max(aln.pct_id_aligned).max(aln.core_pct_id)
        } else {
            aln.pct_id
        };
        let min_pct = match policy {
            TwilightAcceptancePolicy::PssmShortlistFloor => PASS2_TWILIGHT_MIN_PCT_ID,
            TwilightAcceptancePolicy::StrictKmerPrefilter => PASS2_TWILIGHT_MIN_PCT_ID.max(12),
        };
        if (effective_pct < min_pct && effective_pct < self.params.min_pct_id) || aln.score <= 0 {
            return None;
        }
        let req_cov = self.params.min_cov.max(PASS2_TWILIGHT_MIN_COV);
        let passes_global_cov = full_cov_query >= PASS2_TWILIGHT_MIN_QUERY_COV
            && (full_cov_query >= req_cov || aln.cov_target >= req_cov);
        if !passes_global_cov && !is_domain_unit_candidate {
            return None;
        }
        let scaled_score =
            pssm.rescale_score_to_half_bits(aln.score, self.params.scoring_mode, ent_bins);
        let ka = compute_karlin_altschul_stats_with_num_seqs(
            scaled_score,
            self.full_query_len_u16,
            meta.centroid_len,
            self.db_total_residues,
            self.db_num_seqs,
        );
        let twilight_ev_cap = if self.full_query_len < 40 && effective_pct >= self.params.min_pct_id
        {
            PASS2_SHORT_QUERY_MAX_E_VALUE
        } else if effective_pct >= self.params.min_pct_id
            || (full_cov_query >= 60 && aln.pct_id_aligned >= 15)
            || (matches!(policy, TwilightAcceptancePolicy::PssmShortlistFloor)
                && full_cov_query >= 50
                && aln.pct_id_aligned >= 12)
        {
            PASS2_TWILIGHT_MAX_E_VALUE
        } else {
            PASS2_DEEP_TWILIGHT_MAX_E_VALUE
        };
        if let Some(user_max_ev) = self.params.max_e_value {
            if ka.e_value > user_max_ev.get() {
                return None;
            }
        } else if !passes_global_cov {
            if ka.e_value > MULTIDOMAIN_UNIT_MAX_E_VALUE {
                return None;
            }
        } else {
            let min_len_scaled_score = i32::from(self.full_query_len_u16 / 3).max(28);
            let passes_len_scaled_homolog = full_cov_query >= 60
                && effective_pct >= self.params.min_pct_id
                && scaled_score >= min_len_scaled_score;
            if !passes_len_scaled_homolog && ka.e_value > twilight_ev_cap {
                return None;
            }
        }
        self.build_transitive_hit(c_idx, meta, aln, full_cov_query, local_offset_0based, ka)
    }

    #[inline]
    fn align_pass1_candidate(
        &self,
        c_idx: usize,
        meta: &RawClusterMeta,
        scratch: &mut AlignerScratch,
    ) -> Option<TransitiveClusterHit> {
        if !self.unpack_target_residues(meta, scratch) {
            return None;
        }
        let ent_bins = self.unpack_centroid_entropy(c_idx, meta.centroid_len as usize);
        let min_score = self.min_pass1_score_for_len(meta.centroid_len);
        let aln = align_query_to_scratch_target_with_score_floor(
            self.query,
            SeqAlignmentOptions {
                min_pct_id: self.params.min_pct_id,
                min_score,
                comp_bias: self.params.comp_bias,
                scoring_mode: self.params.scoring_mode,
                centroid_entropy_bins: ent_bins.as_deref(),
                precomputed_comp_bias: self.precomputed_comp_bias(),
            },
            scratch,
        )?;
        self.finalize_hit(c_idx, meta, &aln, ent_bins.as_deref())
    }

    fn push_pass1_candidate_hits(
        &self,
        c_idx: usize,
        meta: &RawClusterMeta,
        scratch: &mut AlignerScratch,
        out: &mut Vec<TransitiveClusterHit>,
    ) {
        if !self.unpack_target_residues(meta, scratch) {
            return;
        }
        let c_len = meta.centroid_len as usize;
        let ent_bins = self.unpack_centroid_entropy(c_idx, c_len);
        let min_score = self.min_pass1_score_for_len(meta.centroid_len);
        let Some(aln) = align_query_to_scratch_target_with_score_floor(
            self.query,
            SeqAlignmentOptions {
                min_pct_id: self.params.min_pct_id,
                min_score,
                comp_bias: self.params.comp_bias,
                scoring_mode: self.params.scoring_mode,
                centroid_entropy_bins: ent_bins.as_deref(),
                precomputed_comp_bias: self.precomputed_comp_bias(),
            },
            scratch,
        ) else {
            return;
        };
        let Some(primary) = self.finalize_hit(c_idx, meta, &aln, ent_bins.as_deref()) else {
            return;
        };
        let min_repeat_seg = c_len.div_ceil(2).max(20);
        let p_s0 = usize::from(primary.query_span.start_1based() - 1);
        let p_e0 = usize::from(primary.query_span.end_1based()).min(self.query.len());
        let base_idx = out.len();
        out.push(primary);
        if p_e0 <= p_s0
            || (p_e0 - p_s0) < 15
            || (p_s0 < min_repeat_seg && self.query.len().saturating_sub(p_e0) < min_repeat_seg)
        {
            return;
        }
        let mut work = Vec::with_capacity(4);
        if p_s0 >= min_repeat_seg {
            work.push((0usize, p_s0));
        }
        if self.query.len().saturating_sub(p_e0) >= min_repeat_seg {
            work.push((p_e0, self.query.len()));
        }
        while (out.len() - base_idx) < MAX_REPEATS_PER_CLUSTER
            && let Some((seg_s0, seg_e0)) = work.pop()
        {
            let sub_q = &self.query[seg_s0..seg_e0];
            let sub_bias = self.precomputed_comp_bias().map(|b| &b[seg_s0..seg_e0]);
            let Some(sub_aln) = align_query_to_scratch_target_with_score_floor(
                sub_q,
                SeqAlignmentOptions {
                    min_pct_id: self.params.min_pct_id,
                    min_score,
                    comp_bias: self.params.comp_bias,
                    scoring_mode: self.params.scoring_mode,
                    centroid_entropy_bins: ent_bins.as_deref(),
                    precomputed_comp_bias: sub_bias,
                },
                scratch,
            ) else {
                continue;
            };
            if sub_aln.aligned_cols() < 15 {
                continue;
            }
            let Some(rep_hit) =
                self.finalize_hit_with_offset(c_idx, meta, &sub_aln, ent_bins.as_deref(), seg_s0)
            else {
                continue;
            };
            let rep_span = rep_hit.query_span;
            if out[base_idx..]
                .iter()
                .any(|h| spans1_overlap(h.query_span, rep_span, 4))
            {
                continue;
            }
            let r_s0 = usize::from(rep_span.start_1based() - 1).max(seg_s0);
            let r_e0 = usize::from(rep_span.end_1based()).min(seg_e0);
            out.push(rep_hit);
            if r_s0.saturating_sub(seg_s0) >= min_repeat_seg {
                work.push((seg_s0, r_s0));
            }
            if seg_e0.saturating_sub(r_e0) >= min_repeat_seg {
                work.push((r_e0, seg_e0));
            }
        }
    }
}

/// Explicit scan-scope classification preventing unbounded full-vault centroid scans on large
/// vaults (`INV-SEARCH-BOUNDED-SCAN-1`).
pub(crate) enum NarrowedClusterScan {
    /// Vault has `<= gate` clusters; full scan is bounded and fast.
    SmallVaultFullScan,
    /// Large vault narrowed by `candidate_seqs` to `<= gate` distinct clusters (sorted ascending).
    NarrowedSubset(Vec<usize>),
    /// Large vault without a sufficiently narrow `candidate_seqs` filter; dense fallback forbidden.
    UnboundedLargeVault,
}

/// Classifies whether an unindexed/short-query centroid scan is bounded within `gate` clusters
/// in $O(\min(K, \text{gate}) \cdot \log N)$ without scanning `(0..total_clusters)` or touching
/// `CentroidArena` (`INV-SEARCH-BOUNDED-SCAN-1`).
pub(crate) fn classify_cluster_scan_scope(
    view: &pvault_storage::format::PinnedIndexView<'_>,
    candidate_seqs: Option<&RoaringBitmap>,
    gate: usize,
) -> NarrowedClusterScan {
    if view.num_clusters() <= gate {
        return NarrowedClusterScan::SmallVaultFullScan;
    }
    let Some(filter_bm) = candidate_seqs else {
        return NarrowedClusterScan::UnboundedLargeVault;
    };
    if filter_bm.is_empty() {
        return NarrowedClusterScan::NarrowedSubset(Vec::new());
    }
    let mut narrowed = Vec::new();
    let mut cursor = 0u32;
    let mut start_cluster_idx = 0usize;
    while let Some(raw_sid) = filter_bm.range(cursor..).next() {
        let Some(sid) = SeqId::new(raw_sid) else {
            break;
        };
        let Some((cid, meta)) = view.cluster_id_for_seq_from(sid, start_cluster_idx) else {
            break;
        };
        if narrowed.len() >= gate {
            return NarrowedClusterScan::UnboundedLargeVault;
        }
        let cid_usize = cid.get() as usize;
        narrowed.push(cid_usize);
        start_cluster_idx = cid_usize.saturating_add(1);
        let next_cursor = meta.seq_id_range().end;
        if next_cursor <= raw_sid {
            break;
        }
        cursor = next_cursor;
    }
    NarrowedClusterScan::NarrowedSubset(narrowed)
}

impl<S: VaultStorage> HomologSearchContext<'_, S> {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "c_idx is bounded by view.num_clusters() <= u32::MAX"
    )]
    fn run_pass1_exact_cluster_list(
        &self,
        view: &pvault_storage::format::PinnedIndexView<'_>,
        cluster_ids: Vec<usize>,
    ) -> Vec<TransitiveClusterHit> {
        cluster_ids
            .into_par_iter()
            .fold(Vec::new, |mut acc, c_idx| {
                if let Some(cid) = ClusterId::new(c_idx as u32)
                    && let Some(meta) = view.cluster_meta(cid)
                {
                    with_tls_aligner_scratch(|scratch| {
                        self.push_pass1_candidate_hits(c_idx, &meta, scratch, &mut acc);
                    });
                }
                acc
            })
            .reduce(Vec::new, |mut a, b| {
                a.extend(b);
                a
            })
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "64-bit centroid_data_offset maps into 64-bit slice and c_idx fits in u32"
    )]
    fn score_pass1_shortlist_clusters(
        &self,
        view: &pvault_storage::format::PinnedIndexView<'_>,
        scorer: &QueryKmerScorer,
        shortlist: Vec<usize>,
        shortlist_cap: usize,
    ) -> pvault_core::sort::TopKU64Selector {
        let arena = view.centroid_arena();
        shortlist
            .into_par_iter()
            .fold(
                || pvault_core::sort::TopKU64Selector::with_capacity(shortlist_cap),
                |mut sel, c_idx| {
                    if let Some(cid) = ClusterId::new(c_idx as u32)
                        && let Some(meta) = view.cluster_meta(cid)
                    {
                        let len = meta.centroid_len;
                        if len >= self.min_centroid_len && len <= self.max_centroid_len {
                            let off = meta.centroid_data_offset as usize;
                            let aa_bytes = packed_5bit_byte_len(len as usize);
                            if let Some(slice) = arena.get(off..off + aa_bytes) {
                                let outcome = scorer.evaluate_packed_centroid(
                                    slice,
                                    len,
                                    self.params.min_pct_id,
                                );
                                if outcome.is_candidate() {
                                    sel.push_raw_u64(outcome.score().pack_desc_u64(c_idx as u32));
                                }
                            }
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

    pub(super) fn run_pass1(&self) -> Vec<TransitiveClusterHit> {
        let view = self.reader.index_view();
        let total_clusters = view.num_clusters();
        let candidate_seqs = self.params.candidate_seqs;
        let shortlist_cap = self.shortlist_cap();

        if self.query.len() < 5 {
            return match classify_cluster_scan_scope(&view, candidate_seqs, SYNCMER_SHORTLIST_GATE)
            {
                NarrowedClusterScan::SmallVaultFullScan => {
                    self.run_pass1_small_vault_full(&view, total_clusters, candidate_seqs)
                }
                NarrowedClusterScan::NarrowedSubset(cids) => {
                    self.run_pass1_exact_cluster_list(&view, cids)
                }
                NarrowedClusterScan::UnboundedLargeVault => Vec::new(),
            };
        }

        if total_clusters <= shortlist_cap {
            return self.run_pass1_small_vault_full(&view, total_clusters, candidate_seqs);
        }

        let scorer = QueryKmerScorer::new(self.query);
        let stage0_shortlist = if self.query.len() >= SYNCMER_BYPASS_QUERY_LEN {
            view.syncmer_index().and_then(|syncmer_view| {
                let mut shortlist = query_syncmer_shortlist_with_bounds(
                    syncmer_view,
                    self.query,
                    &view,
                    candidate_seqs,
                    (self.min_centroid_len, self.max_centroid_len),
                    SYNCMER_SHORTLIST_GATE,
                )?;
                self.expand_sparse_pass1_syncmer_shortlist(syncmer_view, &view, &mut shortlist);
                Some(shortlist)
            })
        } else {
            None
        };

        let merged_sel = if let Some(shortlist) = stage0_shortlist {
            self.score_pass1_shortlist_clusters(&view, &scorer, shortlist, shortlist_cap)
        } else {
            match classify_cluster_scan_scope(&view, candidate_seqs, SYNCMER_SHORTLIST_GATE) {
                NarrowedClusterScan::SmallVaultFullScan => {
                    self.scan_pass1_dense_fallback(&view, &scorer, shortlist_cap)
                }
                NarrowedClusterScan::NarrowedSubset(cids) => {
                    self.score_pass1_shortlist_clusters(&view, &scorer, cids, shortlist_cap)
                }
                NarrowedClusterScan::UnboundedLargeVault => return Vec::new(),
            }
        };

        let candidates = merged_sel.into_id_sorted_usize_vec();
        self.run_pass1_exact_cluster_list(&view, candidates)
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "c_idx is bounded by total_clusters <= SYNCMER_SHORTLIST_GATE <= u32::MAX"
    )]
    fn run_pass1_small_vault_full(
        &self,
        view: &pvault_storage::format::PinnedIndexView<'_>,
        total_clusters: usize,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> Vec<TransitiveClusterHit> {
        (0..total_clusters)
            .into_par_iter()
            .fold(Vec::new, |mut acc, c_idx| {
                if let Some(cid) = ClusterId::new(c_idx as u32)
                    && let Some(meta) = view.cluster_meta(cid)
                {
                    if let Some(filter_bm) = candidate_seqs
                        && filter_bm.range_cardinality(meta.seq_id_range()) == 0
                    {
                        return acc;
                    }
                    with_tls_aligner_scratch(|scratch| {
                        self.push_pass1_candidate_hits(c_idx, &meta, scratch, &mut acc);
                    });
                }
                acc
            })
            .reduce(Vec::new, |mut a, b| {
                a.extend(b);
                a
            })
    }

    pub(super) fn build_explicit_cluster_hit(
        &self,
        c_idx: usize,
        meta: &RawClusterMeta,
    ) -> Option<TransitiveClusterHit> {
        with_tls_aligner_scratch(|scratch| {
            if let Some(hit) = self.align_pass1_candidate(c_idx, meta, scratch) {
                return Some(hit);
            }
            if !self.unpack_target_residues(meta, scratch) {
                return None;
            }
            let aln = pvault_core::align_query_to_centroid(self.query, &scratch.target_aa);
            let ka = compute_karlin_altschul_stats_with_num_seqs(
                aln.score.max(1),
                self.full_query_len_u16,
                meta.centroid_len,
                self.db_total_residues,
                self.db_num_seqs,
            );
            self.build_transitive_hit(c_idx, meta, &aln, aln.cov_query, 0, ka)
        })
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "64-bit centroid_data_offset maps into 64-bit slice and c_idx fits in u32"
    )]
    pub(super) fn try_fast_audit_pass1(&self) -> Option<Vec<TransitiveClusterHit>> {
        let view = self.reader.index_view();
        let syncmer_view = view.syncmer_index()?;
        let shortlist = query_syncmer_shortlist_with_bounds(
            syncmer_view,
            self.query,
            &view,
            self.params.candidate_seqs,
            (self.min_centroid_len, self.max_centroid_len),
            SYNCMER_SHORTLIST_GATE,
        )?;
        if shortlist.is_empty() {
            return None;
        }
        let candidates = if shortlist.len() <= 32 {
            shortlist
        } else {
            let arena = view.centroid_arena();
            let scorer = QueryKmerScorer::new(self.query);
            let mut sel = pvault_core::sort::TopKU64Selector::with_capacity(32);
            for c_idx in shortlist {
                if let Some(cid) = ClusterId::new(c_idx as u32)
                    && let Some(meta) = view.cluster_meta(cid)
                {
                    let len = meta.centroid_len;
                    if len < self.min_centroid_len || len > self.max_centroid_len {
                        continue;
                    }
                    let off = meta.centroid_data_offset as usize;
                    let aa_bytes = packed_5bit_byte_len(len as usize);
                    if let Some(slice) = arena.get(off..off + aa_bytes) {
                        let outcome =
                            scorer.evaluate_packed_centroid(slice, len, self.params.min_pct_id);
                        if outcome.is_candidate() {
                            sel.push_raw_u64(outcome.score().pack_desc_u64(c_idx as u32));
                        }
                    }
                }
            }
            sel.into_id_sorted_usize_vec()
        };
        let mut hits: Vec<TransitiveClusterHit> = candidates
            .into_par_iter()
            .fold(Vec::new, |mut acc, c_idx| {
                if let Some(cid) = ClusterId::new(c_idx as u32)
                    && let Some(meta) = view.cluster_meta(cid)
                {
                    with_tls_aligner_scratch(|scratch| {
                        self.push_pass1_candidate_hits(c_idx, &meta, scratch, &mut acc);
                    });
                }
                acc
            })
            .reduce(Vec::new, |mut a, b| {
                a.extend(b);
                a
            });
        sort_homolog_hits(&mut hits);
        (!hits.is_empty()).then_some(hits)
    }

    pub(super) fn should_run_pass2(&self, hits: &[TransitiveClusterHit]) -> bool {
        if self.query.len() < 5
            || (hits.is_empty() && self.params.external_seed_centroids.is_empty())
        {
            return false;
        }
        match self.params.pass_mode {
            HomologSearchPassMode::SinglePassFast => false,
            HomologSearchPassMode::TwoPassAdaptive => {
                hits.len() < 256
                    || hits
                        .iter()
                        .take(256)
                        .fold(0u32, |acc, h| acc.saturating_add(h.member_count))
                        < 6_000
            }
            HomologSearchPassMode::TwoPassForced | HomologSearchPassMode::ThreePassIterative => {
                true
            }
        }
    }

    pub(super) fn should_run_pass3(
        &self,
        hits: &[TransitiveClusterHit],
        pass2_added: usize,
    ) -> bool {
        if pass2_added == 0 || self.query.len() < 5 || hits.is_empty() {
            return false;
        }
        match self.params.pass_mode {
            HomologSearchPassMode::SinglePassFast | HomologSearchPassMode::TwoPassAdaptive => false,
            HomologSearchPassMode::TwoPassForced => {
                hits.len() < 512
                    || hits
                        .iter()
                        .take(512)
                        .fold(0u32, |acc, h| acc.saturating_add(h.member_count))
                        < 10_000
            }
            HomologSearchPassMode::ThreePassIterative => true,
        }
    }

    fn push_pass2_candidate_hits(
        &self,
        c_idx: usize,
        meta: &RawClusterMeta,
        pssm: &QueryPssmProfile,
        pssm_min_pct_id: u8,
        policy: TwilightAcceptancePolicy,
        out: &mut Vec<TransitiveClusterHit>,
    ) {
        with_tls_aligner_scratch(|scratch| {
            if !self.unpack_target_residues(meta, scratch) {
                return;
            }
            let c_len = meta.centroid_len as usize;
            let ent_bins = self.unpack_centroid_entropy(c_idx, c_len);
            let min_score = self.min_pass2_score_for_len(meta.centroid_len);
            let opts = PssmAlignmentOptions {
                min_pct_id: pssm_min_pct_id,
                comp_bias: self.params.comp_bias,
                scoring_mode: self.params.scoring_mode,
                centroid_entropy_bins: ent_bins.as_deref(),
            };
            let Some(aln) = align_pssm_to_scratch_target_with_score_floor(
                self.query,
                pssm,
                opts,
                min_score,
                self.precomputed_comp_bias(),
                scratch,
            ) else {
                return;
            };
            let Some(primary) = self.finalize_pass2_hit_with_offset(
                c_idx,
                meta,
                &aln,
                pssm,
                ent_bins.as_deref(),
                (policy, 0),
            ) else {
                return;
            };
            let base_idx = out.len();
            out.push(primary);
            self.probe_disjoint_pass2_repeats(
                &Pass2RepeatProbeSpec {
                    c_idx,
                    meta,
                    pssm,
                    opts,
                    min_score,
                    policy,
                    base_idx,
                },
                scratch,
                out,
            );
        });
    }

    fn probe_disjoint_pass2_repeats(
        &self,
        spec: &Pass2RepeatProbeSpec<'_>,
        scratch: &mut AlignerScratch,
        out: &mut Vec<TransitiveClusterHit>,
    ) {
        let primary = &out[spec.base_idx];
        let min_repeat_seg = (spec.meta.centroid_len as usize).div_ceil(2).max(20);
        let p_s0 = usize::from(primary.query_span.start_1based() - 1);
        let p_e0 = usize::from(primary.query_span.end_1based()).min(self.query.len());
        if p_e0 <= p_s0
            || (p_e0 - p_s0) < 15
            || (p_s0 < min_repeat_seg && self.query.len().saturating_sub(p_e0) < min_repeat_seg)
        {
            return;
        }
        let mut work = Vec::with_capacity(4);
        if p_s0 >= min_repeat_seg {
            work.push((0usize, p_s0));
        }
        if self.query.len().saturating_sub(p_e0) >= min_repeat_seg {
            work.push((p_e0, self.query.len()));
        }
        while (out.len() - spec.base_idx) < MAX_REPEATS_PER_CLUSTER
            && let Some((seg_s0, seg_e0)) = work.pop()
        {
            let sub_q = &self.query[seg_s0..seg_e0];
            let sub_pssm = spec.pssm.slice_subwindow(sub_q, seg_s0, seg_e0);
            let sub_bias = self.precomputed_comp_bias().map(|b| &b[seg_s0..seg_e0]);
            let Some(sub_aln) = align_pssm_to_scratch_target_with_score_floor(
                sub_q,
                &sub_pssm,
                spec.opts,
                spec.min_score,
                sub_bias,
                scratch,
            ) else {
                continue;
            };
            if sub_aln.aligned_cols() < 15 {
                continue;
            }
            let Some(rep_hit) = self.finalize_pass2_hit_with_offset(
                spec.c_idx,
                spec.meta,
                &sub_aln,
                &sub_pssm,
                spec.opts.centroid_entropy_bins,
                (spec.policy, seg_s0),
            ) else {
                continue;
            };
            let rep_span = rep_hit.query_span;
            if out[spec.base_idx..]
                .iter()
                .any(|h| spans1_overlap(h.query_span, rep_span, 4))
            {
                continue;
            }
            let r_s0 = usize::from(rep_span.start_1based() - 1).max(seg_s0);
            let r_e0 = usize::from(rep_span.end_1based()).min(seg_e0);
            out.push(rep_hit);
            if r_s0.saturating_sub(seg_s0) >= min_repeat_seg {
                work.push((seg_s0, r_s0));
            }
            if seg_e0.saturating_sub(r_e0) >= min_repeat_seg {
                work.push((r_e0, seg_e0));
            }
        }
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "c_idx fits in u32 ClusterId"
    )]
    pub(super) fn run_profile_pass(
        &self,
        hits: &mut Vec<TransitiveClusterHit>,
        seen_clusters: &mut RoaringBitmap,
        frontier_offset: usize,
        seed_cache: &mut std::collections::HashMap<ClusterId, SeedCentroidEntry>,
    ) -> usize {
        let tier = ProfilePassTier::classify(hits, frontier_offset);
        let (seed_centroids, frontier_seed_positions) =
            self.collect_pass2_seed_centroids(hits, frontier_offset, seed_cache);
        if seed_centroids.is_empty() {
            return 0;
        }
        let seed_refs: Vec<PssmSeedCentroid<'_>> = seed_centroids
            .iter()
            .map(|entry| PssmSeedCentroid {
                residues: entry.residues.as_slice(),
                query_to_centroid: &entry.query_to_centroid,
                pct_id_aligned: entry.pct_id_aligned,
                member_count: entry.member_count,
            })
            .collect();
        let pssm = QueryPssmProfile::from_seed_centroids(self.query, &seed_refs);
        let shortlist_spec = ProfilePassShortlistSpec {
            seed_centroids: &seed_centroids,
            frontier_seed_positions: &frontier_seed_positions,
            pssm: &pssm,
            tier,
        };
        let pass2_shortlist = self.build_pass2_shortlist(seen_clusters, &shortlist_spec);
        if pass2_shortlist.is_empty() {
            return 0;
        }
        for &c_idx in &pass2_shortlist {
            seen_clusters.insert(c_idx as u32);
        }

        let pssm_min_pct_id = self.pass2_min_pct_id();
        let policy = if tier.is_sparse() {
            TwilightAcceptancePolicy::PssmShortlistFloor
        } else {
            TwilightAcceptancePolicy::StrictKmerPrefilter
        };
        let view = self.reader.index_view();

        let mut pass2_hits: Vec<TransitiveClusterHit> = pass2_shortlist
            .into_par_iter()
            .fold(Vec::new, |mut acc, c_idx| {
                if let Some(cid) = ClusterId::new(c_idx as u32)
                    && let Some(meta) = view.cluster_meta(cid)
                    && meta.centroid_len >= self.min_centroid_len
                    && meta.centroid_len <= self.max_centroid_len
                {
                    self.push_pass2_candidate_hits(
                        c_idx,
                        &meta,
                        &pssm,
                        pssm_min_pct_id,
                        policy,
                        &mut acc,
                    );
                }
                acc
            })
            .reduce(Vec::new, |mut a, b| {
                a.extend(b);
                a
            });

        let added = pass2_hits.len();
        if added > 0 {
            sort_homolog_hits(&mut pass2_hits);
            hits.extend(pass2_hits);
        }
        added
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum HitRankingOrder {
    Standard,
    AuditBidirectional,
}

#[inline]
pub(super) fn sort_homolog_hits(hits: &mut [TransitiveClusterHit]) {
    hits.sort_unstable_by(|a, b| {
        b.alignment_score
            .cmp(&a.alignment_score)
            .then_with(|| b.pct_id_aligned.cmp(&a.pct_id_aligned))
            .then_with(|| b.cov_query.cmp(&a.cov_query))
            .then_with(|| a.cluster_id.get().cmp(&b.cluster_id.get()))
            .then_with(|| a.query_span.start().cmp(&b.query_span.start()))
    });
}

#[inline]
fn audit_homolog_rank_key(
    h: &TransitiveClusterHit,
) -> (
    i64,
    u8,
    bool,
    u8,
    u8,
    core::cmp::Reverse<u32>,
    core::cmp::Reverse<u16>,
) {
    let bidir_cov = h.cov_query.min(h.cov_target);
    let bidir_weight = i64::from(50u32 + u32::from(bidir_cov) / 2);
    let non_singleton_mult = if h.member_count > 1 { 105i64 } else { 100i64 };
    let weighted_score = i64::from(h.alignment_score.max(0)) * bidir_weight * non_singleton_mult;
    (
        weighted_score,
        bidir_cov,
        h.member_count > 1,
        h.pct_id_aligned,
        h.cov_query,
        core::cmp::Reverse(h.cluster_id.get()),
        core::cmp::Reverse(h.query_span.start().get()),
    )
}

/// Deterministic MMseqs2-style bidirectional coverage (`min(cov_q, cov_t)`) and non-singleton
/// (`1.05x`) ranking for construct-audit homolog discovery (`INV-D1-EXACT-ANCHOR-4`).
#[inline]
pub(super) fn sort_audit_homolog_hits(hits: &mut [TransitiveClusterHit]) {
    hits.sort_unstable_by_key(|h| core::cmp::Reverse(audit_homolog_rank_key(h)));
}

#[inline]
fn sort_hits_with_order(hits: &mut [TransitiveClusterHit], order: HitRankingOrder) {
    match order {
        HitRankingOrder::Standard => sort_homolog_hits(hits),
        HitRankingOrder::AuditBidirectional => sort_audit_homolog_hits(hits),
    }
}

fn partition_domain_leaders_first(hits: &mut [TransitiveClusterHit]) {
    if hits.len() <= 2 {
        return;
    }
    let primary_span = hits[0].query_span;
    if hits[1..]
        .iter()
        .all(|h| spans1_overlap(primary_span, h.query_span, 10))
    {
        return;
    }
    let mut leaders: Vec<TransitiveClusterHit> = Vec::with_capacity(8);
    let mut rest: Vec<TransitiveClusterHit> = Vec::with_capacity(hits.len());
    for hit in hits.iter().cloned() {
        let span = hit.query_span;
        if leaders.len() < 16
            && span.len() >= 15
            && !leaders
                .iter()
                .any(|l| spans1_overlap(l.query_span, span, 10))
        {
            leaders.push(hit);
        } else {
            rest.push(hit);
        }
    }
    let leader_len = leaders.len();
    for (dst, src) in hits[..leader_len].iter_mut().zip(leaders) {
        *dst = src;
    }
    for (dst, src) in hits[leader_len..].iter_mut().zip(rest) {
        *dst = src;
    }
}

fn extract_uncovered_domain_segments(
    query_len: usize,
    hits: &[TransitiveClusterHit],
) -> Vec<(usize, usize)> {
    let mut covered = vec![false; query_len];
    for hit in hits {
        let s0 = usize::from(hit.query_span.start_1based() - 1).min(query_len);
        let e0 = usize::from(hit.query_span.end_1based()).min(query_len);
        for slot in &mut covered[s0..e0] {
            *slot = true;
        }
    }
    let mut segments = Vec::new();
    let mut cur_start: Option<usize> = None;
    for (idx, &is_cov) in covered.iter().enumerate() {
        if !is_cov {
            if cur_start.is_none() {
                cur_start = Some(idx);
            }
        } else if let Some(s0) = cur_start.take()
            && idx.saturating_sub(s0) >= MIN_UNCOVERED_DOMAIN_LEN
        {
            segments.push((s0, idx));
        }
    }
    if let Some(s0) = cur_start
        && query_len.saturating_sub(s0) >= MIN_UNCOVERED_DOMAIN_LEN
    {
        segments.push((s0, query_len));
    }
    segments.sort_unstable_by(|a, b| (b.1 - b.0).cmp(&(a.1 - a.0)).then_with(|| a.0.cmp(&b.0)));
    segments.truncate(MAX_UNCOVERED_DOMAIN_SPANS);
    segments
}

pub(super) fn run_window_homolog_search<S: VaultStorage>(
    reader: &VaultReader<S>,
    window_query: &[Residue],
    params: &HomologSearchParams<'_>,
    centroid_len_bounds: (u16, u16),
    full_query_len: usize,
) -> Vec<TransitiveClusterHit> {
    let ctx = HomologSearchContext::new_with_bounds_and_full_len(
        reader,
        window_query,
        params,
        centroid_len_bounds,
        full_query_len,
    );
    let mut hits = ctx.run_pass1();
    sort_homolog_hits(&mut hits);
    if ctx.should_run_pass2(&hits) {
        let mut seen_clusters = RoaringBitmap::new();
        for hit in &hits {
            seen_clusters.insert(hit.cluster_id.get());
        }
        let pass1_len = hits.len();
        let mut seed_cache = std::collections::HashMap::with_capacity(MAX_PASS1_PROFILE_SEEDS * 2);
        let pass2_added = ctx.run_profile_pass(&mut hits, &mut seen_clusters, 0, &mut seed_cache);
        if ctx.should_run_pass3(&hits, pass2_added) {
            let _ = ctx.run_profile_pass(&mut hits, &mut seen_clusters, pass1_len, &mut seed_cache);
        }
    }
    hits
}

pub(super) fn run_audit_window_search<S: VaultStorage>(
    reader: &VaultReader<S>,
    window_query: &[Residue],
    params: &HomologSearchParams<'_>,
    centroid_len_bounds: (u16, u16),
    full_query_len: usize,
) -> Vec<TransitiveClusterHit> {
    if !matches!(
        params.pass_mode,
        HomologSearchPassMode::TwoPassForced | HomologSearchPassMode::ThreePassIterative
    ) {
        let ctx = HomologSearchContext::new_with_bounds_and_full_len(
            reader,
            window_query,
            params,
            centroid_len_bounds,
            full_query_len,
        );
        if let Some(mut fast_hits) = ctx.try_fast_audit_pass1() {
            sort_audit_homolog_hits(&mut fast_hits);
            return fast_hits;
        }
        let mut pass1_hits = ctx.run_pass1();
        sort_audit_homolog_hits(&mut pass1_hits);
        if !pass1_hits.is_empty() || params.external_seed_centroids.is_empty() {
            return pass1_hits;
        }
    }
    let mut hits = run_window_homolog_search(
        reader,
        window_query,
        params,
        centroid_len_bounds,
        full_query_len,
    );
    sort_audit_homolog_hits(&mut hits);
    hits
}

pub(super) fn finalize_multidomain_homolog_hits<F>(
    query: &[Residue],
    params: &HomologSearchParams<'_>,
    default_bounds: (u16, u16),
    ranking_order: HitRankingOrder,
    hits: &mut Vec<TransitiveClusterHit>,
    mut sub_search: F,
) where
    F: FnMut(&[Residue], (u16, u16)) -> Vec<TransitiveClusterHit>,
{
    let full_len = query.len();
    if hits.is_empty() && full_len >= 60 && default_bounds.0 > 20 {
        *hits = sub_search(query, (20, default_bounds.1));
        sort_hits_with_order(hits, ranking_order);
    }
    if hits.is_empty() || full_len < 60 {
        return;
    }
    let top_s0 = usize::from(hits[0].query_span.start_1based() - 1);
    let top_e0 = usize::from(hits[0].query_span.end_1based()).min(full_len);
    if top_e0 > top_s0
        && top_s0 < MIN_UNCOVERED_DOMAIN_LEN
        && full_len.saturating_sub(top_e0) < MIN_UNCOVERED_DOMAIN_LEN
    {
        partition_domain_leaders_first(hits);
        return;
    }
    let uncovered = extract_uncovered_domain_segments(full_len, hits);
    let mut added_any = false;
    for (seg_s0, seg_e0) in uncovered {
        let seg_len = seg_e0 - seg_s0;
        let max_possible_cov = u8::try_from(((seg_len * 100) / full_len).min(100)).unwrap_or(100);
        if params.min_cov > max_possible_cov {
            continue;
        }
        let seg_bounds = (20, homolog_centroid_len_bounds(seg_len).1);
        let sub_hits = sub_search(&query[seg_s0..seg_e0], seg_bounds);
        let off_u16 = u16::try_from(seg_s0).unwrap_or(u16::MAX);
        for mut sh in sub_hits {
            sh.query_to_centroid.start_pos = sh.query_to_centroid.start_pos.saturating_add(off_u16);
            let Some(shifted_span) = sh.query_span.checked_shift(off_u16) else {
                continue;
            };
            sh.query_span = shifted_span;
            if sh.cov_query < params.min_cov {
                continue;
            }
            let is_dup = hits.iter().any(|eh| {
                eh.cluster_id == sh.cluster_id && spans1_overlap(eh.query_span, shifted_span, 10)
            });
            if !is_dup {
                hits.push(sh);
                added_any = true;
            }
        }
    }
    if added_any {
        sort_hits_with_order(hits, ranking_order);
    }
    partition_domain_leaders_first(hits);
}
