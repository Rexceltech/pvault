//! Pass 3A exact-member 5-bit PROSITE motif and biophysics evaluators (`pvault_query::dsl::eval::fused::motif_eval`).

use crate::prosite::{PrositePattern, PrositeQueryExt};
use bytes::Bytes;
use pvault_core::biophysics::CompiledBiophysPredicate;
use pvault_core::packed::packed_5bit_byte_len;
use pvault_core::types::{
    ClusterId, ClusterMemberRole, Residue, SeqId, SeqLenInterval, SequenceTermini,
    TOPOLOGY_CC_SENTINEL, TOPOLOGY_IDR_SENTINEL, TOPOLOGY_TM_SENTINEL, unpack_topology_cc,
    unpack_topology_tm,
};
use pvault_storage::MonotonicRunBitmap;
use rayon::prelude::*;
use roaring::RoaringBitmap;

use crate::dsl::ast::{
    NumericPredicate, PredicatePolarity, TerminalWindowPredicate, TerminalWindowPredicateP3dExt,
};
use crate::dsl::eval::context::{DslEval, DslVaultEnv};
use crate::p3d_join::P3dJoinIndex;
use crate::reader::{
    CentroidProfile, ClusterMetaBounds, MemberSimilarityBounds, SoaBiophysScanConfig, SoaScanFlags,
    TerminiScanFilter, VaultSearchExt,
};
use pvault_storage::backend::VaultStorage;

/// Candidate scope invariants propagated into Pass 3A exact-member motif evaluation (`INV-MOTIF-P3D-SUBSET-PROVEN-3`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ExactMotifScanScope {
    /// Whether the conjunction is already restricted to cluster centroids (`is_centroid = true`).
    pub(crate) only_centroids: bool,
    /// Whether prior passes in `eval_fused_and` already restricted `candidates` to a subset of `P3dJoinIndex::acc_matches`.
    pub(crate) known_p3d_subset: bool,
}

/// Cohesive Pass 3A exact-member biophysics, terminal sub-window, and PROSITE motif specification.
#[derive(Copy, Clone, Debug)]
pub(crate) struct ExactMemberPass3ASpec<'a> {
    pub(crate) compiled_biophys: &'a [CompiledBiophysPredicate],
    pub(crate) termini_filter: TerminiScanFilter,
    pub(crate) motif_preds: &'a [(&'a PrositePattern, PredicatePolarity)],
    pub(crate) terminal_preds: &'a [&'a TerminalWindowPredicate],
    pub(crate) tm_helices_preds: &'a [&'a NumericPredicate<u8>],
    pub(crate) coiled_coils_preds: &'a [&'a NumericPredicate<u8>],
    pub(crate) longest_idr_preds: &'a [&'a NumericPredicate<u16>],
    pub(crate) scope: ExactMotifScanScope,
}

impl ExactMemberPass3ASpec<'_> {
    #[inline]
    const fn has_topology_sentinel_preds(&self) -> bool {
        !self.tm_helices_preds.is_empty()
            || !self.coiled_coils_preds.is_empty()
            || !self.longest_idr_preds.is_empty()
    }

    #[inline]
    const fn has_post_soa_preds(&self) -> bool {
        !self.motif_preds.is_empty()
            || !self.terminal_preds.is_empty()
            || self.has_topology_sentinel_preds()
    }

    /// Hoists `Section 6` terminus bit-plane requirements implied by positive anchored `PrositeMotif`s
    /// and `TerminalWindowPredicate`s ahead of candidate budget checks (`INV-TERMINUS-PREDICATE-GUARD-1`).
    #[inline]
    fn hoisted_termini_filter(&self) -> TerminiScanFilter {
        let mut tf = self.termini_filter;
        for &(pat, pol) in self.motif_preds {
            if matches!(pol, PredicatePolarity::Positive) {
                let (req_n, req_c) = pat.required_termini_for_any_branch();
                if req_n {
                    tf = tf.require_n_intact(true);
                }
                if req_c {
                    tf = tf.require_c_intact(true);
                }
            }
        }
        for &tp in self.terminal_preds {
            match tp.terminus {
                pvault_core::biophysics::TerminusKind::NTerm => {
                    tf = tf.require_n_intact(true);
                }
                pvault_core::biophysics::TerminusKind::CTerm => {
                    tf = tf.require_c_intact(true);
                }
            }
        }
        tf
    }
}

enum SoaPreGateOutcome<'a> {
    Completed(RoaringBitmap),
    Continue(std::borrow::Cow<'a, RoaringBitmap>),
}

/// Outcome of Stage-1 centroid/singleton syncmer and packed `CentroidArena` pre-filtering (`INV-MOTIF-STAGE1-CARDINALITY-REUSE-4`).
enum Stage1MotifOutcome<'a> {
    /// Evaluation completed directly over `CentroidAaArena` (`delta_cands == 0`).
    Completed(RoaringBitmap),
    /// Member-level motif evaluation is required, preserving the invariant Range-A `[0..multi_end_u32)` cardinality.
    ContinueToMemberScan {
        active_base: std::borrow::Cow<'a, RoaringBitmap>,
        delta_cands: u64,
    },
}

/// Policy governing whether exact PROSITE/ELM motif evaluation initializes a cold [`P3dJoinIndex`]
/// or reuses an already-populated cache (`INV-LAZY-P3D-JOIN-ON-1D-AND-CENTROID-MOTIFS`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum MotifP3dBridgePolicy {
    /// Zero delta candidates within budget (`delta_cands == 0 && total_cands <= MAX_EXACT_MOTIF_CANDIDATES`):
    /// every candidate already resides uncompressed in 5-bit `CentroidAaArena`, so only use `p3d_join_cache.get()`
    /// if already initialized.
    ReuseWarmCacheOnly,
    /// Delta candidates are present (`delta_cands > 0`): initialize `p3d_join_bitmaps()` so `.p3d`-backed
    /// delta members bypass `.pvpack` decompression.
    InitializeForDeltaMembers,
    /// Every candidate in `active_base` is a verified subset of `p3d_join_bitmaps().acc_matches`.
    AllCandidatesInP3d,
}

impl MotifP3dBridgePolicy {
    #[inline]
    const fn is_all_in_p3d(self) -> bool {
        matches!(self, Self::AllCandidatesInP3d)
    }
}

impl<S: VaultStorage, E: DslVaultEnv<S> + ?Sized> DslEval<'_, S, E> {
    pub(crate) fn eval_exact_member_biophysics_and_motifs(
        self,
        candidates: Option<&RoaringBitmap>,
        spec: ExactMemberPass3ASpec<'_>,
        precomputed_cluster_count: &mut Option<u64>,
    ) -> anyhow::Result<RoaringBitmap> {
        let seq_len_bounds = positive_motif_len_bounds(
            spec.motif_preds,
            spec.tm_helices_preds,
            spec.coiled_coils_preds,
            spec.longest_idr_preds,
        );
        self.eval_exact_member_biophysics_and_motifs_with_len_bounds(
            candidates,
            spec,
            seq_len_bounds,
            precomputed_cluster_count,
        )
    }

    fn eval_exact_member_biophysics_and_motifs_with_len_bounds(
        &self,
        candidates: Option<&RoaringBitmap>,
        spec: ExactMemberPass3ASpec<'_>,
        seq_len_bounds: Option<SeqLenInterval>,
        precomputed_cluster_count: &mut Option<u64>,
    ) -> anyhow::Result<RoaringBitmap> {
        let reader = self.reader();
        let total_seqs = reader.index_view().header().num_seqs;
        let raw_termini = spec.hoisted_termini_filter();
        if total_seqs == 0
            || raw_termini.is_empty()
            || raw_termini.is_impossible_for_vault(reader.column_stats(), total_seqs)
        {
            *precomputed_cluster_count = Some(0);
            return Ok(RoaringBitmap::new());
        }
        let eff_termini = raw_termini.simplify_with_vault_stats(reader.column_stats(), total_seqs);
        if spec.compiled_biophys.is_empty()
            && !eff_termini.is_active()
            && candidates.is_none()
            && spec.scope.only_centroids
            && !spec.motif_preds.is_empty()
            && spec.terminal_preds.is_empty()
            && !spec.has_topology_sentinel_preds()
        {
            return self.eval_unfiltered_centroid_motifs(spec.motif_preds, seq_len_bounds);
        }
        let active_base = match self.prefilter_soa_biophys_and_len_bounds(
            candidates,
            spec,
            eff_termini,
            seq_len_bounds,
            precomputed_cluster_count,
        ) {
            SoaPreGateOutcome::Completed(bm) => return Ok(bm),
            SoaPreGateOutcome::Continue(base) => base,
        };

        let (active_base, decided_non_sentinel) = if spec.motif_preds.is_empty()
            && spec.terminal_preds.is_empty()
            && spec.has_topology_sentinel_preds()
            && let Some(soa) = reader.index_view().soa_biophys()
        {
            let (decided, sentinel_only) =
                partition_sentinel_candidates(active_base.as_ref(), &soa, spec);
            if sentinel_only.is_empty() {
                return Ok(decided);
            }
            (std::borrow::Cow::Owned(sentinel_only), Some(decided))
        } else {
            (active_base, None)
        };

        let multi_end = reader.index_view().header().multi_member_seq_end;
        let multi_end_u32 = u32::try_from(multi_end).unwrap_or(u32::MAX);
        let (active_base, delta_cands) =
            match self.prefilter_motif_candidates_stage1(active_base, spec, multi_end_u32)? {
                Stage1MotifOutcome::Completed(bm) => {
                    return Ok(match decided_non_sentinel {
                        Some(decided) => decided | bm,
                        None => bm,
                    });
                }
                Stage1MotifOutcome::ContinueToMemberScan {
                    active_base,
                    delta_cands,
                } => (active_base, delta_cands),
            };

        let active_base = active_base.as_ref();
        let active_len = active_base.len();
        let bridge_policy = self.resolve_motif_p3d_bridge_policy(
            active_base,
            active_len,
            delta_cands,
            spec.scope.known_p3d_subset,
        )?;
        let sentinel_matches =
            self.eval_exact_member_motif_bitmap(active_base, active_len, spec, bridge_policy)?;
        Ok(match decided_non_sentinel {
            Some(decided) => decided | sentinel_matches,
            None => sentinel_matches,
        })
    }

    fn eval_exact_member_motif_bitmap(
        &self,
        active_base: &RoaringBitmap,
        active_len: u64,
        spec: ExactMemberPass3ASpec<'_>,
        bridge_policy: MotifP3dBridgePolicy,
    ) -> anyhow::Result<RoaringBitmap> {
        let reader = self.reader();
        let all_in_p3d = bridge_policy.is_all_in_p3d();
        let _centroids_guard =
            (!all_in_p3d && active_len >= 4096).then(|| reader.scoped_sequential_centroids());
        let total_cands = usize::try_from(active_len).unwrap_or(usize::MAX);
        if total_cands >= 256 {
            let target_chunks = (rayon::current_num_threads() * 4).clamp(8, 64);
            let chunk_len = total_cands.div_ceil(target_chunks).max(64);
            let num_chunks = total_cands.div_ceil(chunk_len);
            (0..num_chunks)
                .into_par_iter()
                .map(|chunk_idx| {
                    let start_rank = chunk_idx * chunk_len;
                    let count = (total_cands - start_rank).min(chunk_len);
                    let Some(start_seq) = u32::try_from(start_rank)
                        .ok()
                        .and_then(|r| active_base.select(r))
                    else {
                        return Ok(RoaringBitmap::new());
                    };
                    let mut iter = active_base.iter();
                    iter.advance_to(start_seq);
                    self.eval_exact_member_motif_iter(
                        iter.take(count).peekable(),
                        spec,
                        bridge_policy,
                    )
                })
                .try_reduce(RoaringBitmap::new, |a, b| {
                    Ok(pvault_storage::reader::merge_disjoint_roaring_pair(a, b))
                })
        } else {
            self.eval_exact_member_motif_iter(active_base.iter().peekable(), spec, bridge_policy)
        }
    }

    fn prefilter_soa_biophys_and_len_bounds<'b>(
        &self,
        candidates: Option<&'b RoaringBitmap>,
        spec: ExactMemberPass3ASpec<'_>,
        eff_termini: TerminiScanFilter,
        seq_len_bounds: Option<SeqLenInterval>,
        precomputed_cluster_count: &mut Option<u64>,
    ) -> SoaPreGateOutcome<'b> {
        let reader = self.reader();
        let needs_soa_len_gate = seq_len_bounds
            .is_some_and(|iv| iv.has_upper_bound() || spec.has_topology_sentinel_preds());
        let no_post_soa_preds = !spec.has_post_soa_preds();
        if spec.compiled_biophys.is_empty() && !needs_soa_len_gate && !eff_termini.is_active() {
            let base = if let Some(bm) = candidates {
                std::borrow::Cow::Borrowed(bm)
            } else {
                std::borrow::Cow::Owned(self.full_universe_bitmap())
            };
            if no_post_soa_preds {
                return SoaPreGateOutcome::Completed(base.into_owned());
            }
            return SoaPreGateOutcome::Continue(base);
        }
        let cfg = SoaBiophysScanConfig {
            compiled_biophys: spec.compiled_biophys,
            cluster_bounds: ClusterMetaBounds::FULL,
            seq_len_bounds,
            member_bounds: MemberSimilarityBounds::FULL,
            termini: eff_termini,
            flags: SoaScanFlags::INCLUDE_SINGLETONS
                .with_flag_if(SoaScanFlags::ONLY_CENTROIDS, spec.scope.only_centroids),
        };
        let outcome = reader.filter_by_cluster_zone_and_seq_predicate_opt(
            candidates,
            cfg,
            |_, _| true,
            |_, _| true,
        );
        if no_post_soa_preds || outcome.bitmap.is_empty() {
            *precomputed_cluster_count = Some(outcome.matched_cluster_count);
            return SoaPreGateOutcome::Completed(outcome.bitmap);
        }
        SoaPreGateOutcome::Continue(std::borrow::Cow::Owned(outcome.bitmap))
    }

    fn eval_unfiltered_centroid_motifs(
        &self,
        motif_preds: &[(&PrositePattern, PredicatePolarity)],
        seq_len_bounds: Option<SeqLenInterval>,
    ) -> anyhow::Result<RoaringBitmap> {
        let reader = self.reader();
        let index_view = reader.index_view();
        let total_clusters = index_view.num_clusters() as u64;
        let mut current: Option<RoaringBitmap> = None;
        for &(pat, pol) in motif_preds {
            if !crate::prosite::pattern_uses_syncmer_shortlist_o1(&index_view, pat) {
                let cands = current.as_ref().map_or(total_clusters, RoaringBitmap::len);
                enforce_exact_motif_candidate_budget(cands, 0)?;
            }
            let hits = reader.scan_centroid_seq_ids_prosite(pat, current.as_ref());
            match pol {
                PredicatePolarity::Positive => {
                    if hits.is_empty() {
                        return Ok(RoaringBitmap::new());
                    }
                    current = Some(hits);
                }
                PredicatePolarity::Negated => {
                    let base = current.take().unwrap_or_else(|| {
                        reader
                            .filter_by_cluster_zone_and_seq_predicate_opt(
                                None,
                                SoaBiophysScanConfig {
                                    compiled_biophys: &[],
                                    cluster_bounds: ClusterMetaBounds::FULL,
                                    seq_len_bounds,
                                    member_bounds: MemberSimilarityBounds::FULL,
                                    termini: TerminiScanFilter::FULL,
                                    flags: SoaScanFlags::INCLUDE_SINGLETONS
                                        .with_flag_if(SoaScanFlags::ONLY_CENTROIDS, true),
                                },
                                |_, _| true,
                                |_, _| true,
                            )
                            .bitmap
                    });
                    let diff = base - hits;
                    if diff.is_empty() {
                        return Ok(RoaringBitmap::new());
                    }
                    current = Some(diff);
                }
            }
        }
        Ok(current.unwrap_or_default())
    }

    fn resolve_motif_p3d_bridge_policy(
        &self,
        active_base: &RoaringBitmap,
        active_len: u64,
        delta_cands: u64,
        known_p3d_subset: bool,
    ) -> anyhow::Result<MotifP3dBridgePolicy> {
        let has_packed_p3d = self
            .structure_vault()
            .is_some_and(|p3d| p3d.has_packed_residues());
        if known_p3d_subset && has_packed_p3d {
            return Ok(MotifP3dBridgePolicy::AllCandidatesInP3d);
        }
        let (max_total_cands, _) = active_motif_candidate_budgets();
        let zero_delta_within_budget = delta_cands == 0 && active_len <= max_total_cands;
        let all_in_p3d = has_packed_p3d
            && if zero_delta_within_budget {
                self.warm_p3d_join_bitmaps()
            } else {
                self.p3d_join_bitmaps()
            }
            .is_some_and(|j| {
                active_len <= j.acc_matches.len() && active_base.is_subset(&j.acc_matches)
            });
        if all_in_p3d {
            return Ok(MotifP3dBridgePolicy::AllCandidatesInP3d);
        }
        enforce_exact_motif_candidate_budget(active_len, delta_cands)?;
        Ok(if zero_delta_within_budget {
            MotifP3dBridgePolicy::ReuseWarmCacheOnly
        } else {
            MotifP3dBridgePolicy::InitializeForDeltaMembers
        })
    }

    /// Stage 1 centroid/singleton `SyncmerIndex` and packed 5-bit `CentroidArena` evaluation (`INV-MOTIF-CANDIDATE-GUARD`, `INV-MOTIF-STAGE1-CARDINALITY-REUSE-4`).
    fn prefilter_motif_candidates_stage1<'b>(
        &self,
        mut active_base: std::borrow::Cow<'b, RoaringBitmap>,
        spec: ExactMemberPass3ASpec<'_>,
        multi_end_u32: u32,
    ) -> anyhow::Result<Stage1MotifOutcome<'b>> {
        let initial_delta_cands = if spec.scope.only_centroids {
            0
        } else {
            active_base.range_cardinality(0..multi_end_u32)
        };
        if spec.motif_preds.is_empty() {
            return Ok(Stage1MotifOutcome::ContinueToMemberScan {
                active_base,
                delta_cands: initial_delta_cands,
            });
        }
        if initial_delta_cands > 0 {
            let initial_singleton_cands = active_base.range_cardinality(multi_end_u32..=u32::MAX);
            let reader = self.reader();
            let index_view = reader.index_view();
            if initial_singleton_cands > 0
                && spec.motif_preds.iter().any(|&(pat, pol)| {
                    matches!(pol, PredicatePolarity::Positive)
                        && crate::prosite::pattern_uses_syncmer_shortlist_o1(&index_view, pat)
                })
            {
                let mut singletons =
                    RoaringBitmap::from_sorted_iter(active_base.range(multi_end_u32..=u32::MAX))
                        .unwrap_or_default();
                for &(pat, pol) in spec.motif_preds {
                    if matches!(pol, PredicatePolarity::Positive)
                        && crate::prosite::pattern_uses_syncmer_shortlist_o1(&index_view, pat)
                    {
                        singletons = reader.scan_centroid_seq_ids_prosite(pat, Some(&singletons));
                        if singletons.is_empty() {
                            break;
                        }
                    }
                }
                if singletons.len() < initial_singleton_cands {
                    let mut next_bm = active_base.into_owned();
                    next_bm.remove_range(multi_end_u32..=u32::MAX);
                    next_bm =
                        pvault_storage::reader::merge_disjoint_roaring_pair(next_bm, singletons);
                    active_base = std::borrow::Cow::Owned(next_bm);
                }
            }
            return Ok(Stage1MotifOutcome::ContinueToMemberScan {
                active_base,
                delta_cands: initial_delta_cands,
            });
        }

        let reader = self.reader();
        let index_view = reader.index_view();
        let dense_threshold = (index_view.num_clusters() / 4).max(4096) as u64;
        if (!spec.terminal_preds.is_empty()
            || spec.has_topology_sentinel_preds()
            || spec.motif_preds.iter().any(|(pat, _)| {
                !crate::prosite::pattern_uses_syncmer_shortlist_o1(&index_view, pat)
            }))
            && active_base.len() <= dense_threshold
        {
            return Ok(Stage1MotifOutcome::ContinueToMemberScan {
                active_base,
                delta_cands: 0,
            });
        }
        let mut pruned_bm: Option<RoaringBitmap> = None;
        for &(pat, pol) in spec.motif_preds {
            let cur_bm = pruned_bm.as_ref().unwrap_or(active_base.as_ref());
            if !crate::prosite::pattern_uses_syncmer_shortlist_o1(&index_view, pat) {
                enforce_exact_motif_candidate_budget(cur_bm.len(), 0)?;
            }
            let hits = reader.scan_centroid_seq_ids_prosite(pat, Some(cur_bm));
            match pol {
                PredicatePolarity::Positive => {
                    if hits.is_empty() {
                        return Ok(Stage1MotifOutcome::Completed(RoaringBitmap::new()));
                    }
                    pruned_bm = Some(hits);
                }
                PredicatePolarity::Negated => {
                    if !hits.is_empty() {
                        let diff = cur_bm - hits;
                        if diff.is_empty() {
                            return Ok(Stage1MotifOutcome::Completed(RoaringBitmap::new()));
                        }
                        pruned_bm = Some(diff);
                    }
                }
            }
        }
        let final_bm = pruned_bm.map_or(active_base, std::borrow::Cow::Owned);
        if !spec.terminal_preds.is_empty() || spec.has_topology_sentinel_preds() {
            return Ok(Stage1MotifOutcome::ContinueToMemberScan {
                active_base: final_bm,
                delta_cands: 0,
            });
        }
        Ok(Stage1MotifOutcome::Completed(final_bm.into_owned()))
    }

    fn eval_exact_member_motif_iter<I: Iterator<Item = u32>>(
        &self,
        mut iter: std::iter::Peekable<I>,
        spec: ExactMemberPass3ASpec<'_>,
        bridge_policy: MotifP3dBridgePolicy,
    ) -> anyhow::Result<RoaringBitmap> {
        let reader = self.reader();
        let mut out = MonotonicRunBitmap::new();
        let (min_positive_len, max_positive_len) = positive_motif_len_bounds(
            spec.motif_preds,
            spec.tm_helices_preds,
            spec.coiled_coils_preds,
            spec.longest_idr_preds,
        )
        .map_or((0, u16::MAX), SeqLenInterval::as_tuple);
        let view = reader.index_view();
        let multi_end = view.header().multi_member_seq_end;
        let arena = view.centroid_aa_arena();
        let all_in_p3d = bridge_policy.is_all_in_p3d();
        let p3d_bridge = self.structure_vault().and_then(|p3d| {
            let table = p3d.packed_residue_table()?;
            let join_idx = match bridge_policy {
                MotifP3dBridgePolicy::ReuseWarmCacheOnly => self.warm_p3d_join_bitmaps()?,
                MotifP3dBridgePolicy::InitializeForDeltaMembers
                | MotifP3dBridgePolicy::AllCandidatesInP3d => self.p3d_join_bitmaps()?,
            };
            Some((table, join_idx))
        });
        let soa = view.soa_biophys();
        let prefer_p3d_first = p3d_bridge.is_some() && (all_in_p3d || view.num_clusters() > 65_536);
        let range_a_ctx = RangeAMotifEvalCtx {
            soa,
            curated_sp: reader.has_curated_signal_peptide(),
            p3d_bridge: p3d_bridge.as_ref(),
            all_in_p3d,
            min_positive_len,
            max_positive_len,
            motif_preds: spec.motif_preds,
            terminal_preds: spec.terminal_preds,
            tm_helices_preds: spec.tm_helices_preds,
            coiled_coils_preds: spec.coiled_coils_preds,
            longest_idr_preds: spec.longest_idr_preds,
        };

        with_tls_motif_chunk_scratch(|scratch| {
            while let Some(raw_id) = iter.next() {
                let Some(seq_id) = SeqId::new(raw_id) else {
                    continue;
                };
                if prefer_p3d_first
                    && let Some(p3d_hit) = try_eval_p3d_motif_fast_path(
                        &range_a_ctx,
                        seq_id,
                        &mut scratch.cursor_join_idx,
                    )
                {
                    if p3d_hit {
                        out.push_monotonic(raw_id);
                    }
                    continue;
                }
                let matched = if u64::from(raw_id) >= multi_end {
                    view.resolve_singleton_len_and_offset_from(
                        seq_id,
                        &mut scratch.singleton_offset_cursor,
                    )
                    .is_some_and(|(seq_len, centroid_offset)| {
                        seq_len >= min_positive_len
                            && seq_len <= max_positive_len
                            && evaluate_centroid_motif_hit(
                                arena,
                                centroid_offset,
                                seq_len,
                                seq_id,
                                range_a_ctx.seq_termini(seq_id),
                                &range_a_ctx,
                            )
                    })
                } else {
                    scratch.eval_range_a_member(
                        reader,
                        &view,
                        &range_a_ctx,
                        seq_id,
                        iter.peek().copied(),
                    )?
                };
                if matched {
                    out.push_monotonic(raw_id);
                }
            }
            Ok(out.into_bitmap())
        })
    }
}

#[inline]
pub(crate) fn active_motif_candidate_budgets() -> (u64, u64) {
    let q = &pvault_storage::config::PvaultResourceConfig::global().query;
    (
        q.max_exact_motif_candidates.get().get() as u64,
        q.max_exact_motif_delta_candidates.get().get() as u64,
    )
}

pub(crate) fn enforce_exact_motif_candidate_budget(
    total_cands: u64,
    delta_cands: u64,
) -> anyhow::Result<()> {
    let (max_total_cands, max_delta_cands) = active_motif_candidate_budgets();
    enforce_exact_motif_candidate_budget_with_limits(
        total_cands,
        delta_cands,
        max_total_cands,
        max_delta_cands,
    )
}

pub(crate) fn enforce_exact_motif_candidate_budget_with_limits(
    total_cands: u64,
    delta_cands: u64,
    max_total_cands: u64,
    max_delta_cands: u64,
) -> anyhow::Result<()> {
    let (eff_total, eff_delta) =
        pvault_storage::config::QueryBudgetScope::accumulate_motif_candidates(
            total_cands,
            delta_cands,
        );
    if eff_delta <= max_delta_cands && eff_total <= max_total_cands {
        return Ok(());
    }
    anyhow::bail!(
        "Exact PROSITE/ELM motif evaluation requires scanning {eff_total} candidate sequences ({eff_delta} multi-member cluster candidates), exceeding the interactive exact-member budget (max {max_delta_cands} multi-member delta candidates / {max_total_cands} total candidates); narrow the query with selective filters (tax_id, family, gene, reviewed, has_3d, len, or stricter 1D biophysics) or add `is_centroid = true` to restrict to cluster representatives"
    )
}

const MAX_RETAINED_MOTIF_RESIDUE_CAP: usize = 65_536;

std::thread_local! {
    static TLS_MOTIF_CHUNK_SCRATCH: std::cell::RefCell<Option<MemberMotifChunkScratch>> =
        const { std::cell::RefCell::new(None) };
}

struct TlsMotifChunkScratchGuard {
    scratch: Option<MemberMotifChunkScratch>,
}

impl TlsMotifChunkScratchGuard {
    #[inline]
    fn acquire() -> Self {
        let mut scratch = TLS_MOTIF_CHUNK_SCRATCH
            .with(|cell| cell.borrow_mut().take())
            .unwrap_or_else(MemberMotifChunkScratch::new);
        scratch.reset_and_trim_high_water();
        Self {
            scratch: Some(scratch),
        }
    }

    #[inline]
    fn get_mut(&mut self) -> &mut MemberMotifChunkScratch {
        self.scratch
            .get_or_insert_with(MemberMotifChunkScratch::new)
    }
}

impl Drop for TlsMotifChunkScratchGuard {
    #[inline]
    fn drop(&mut self) {
        if let Some(mut scratch) = self.scratch.take() {
            scratch.reset_and_trim_high_water();
            TLS_MOTIF_CHUNK_SCRATCH.with(|cell| {
                let mut slot = cell.borrow_mut();
                if slot.is_none() {
                    *slot = Some(scratch);
                }
            });
        }
    }
}

#[inline]
fn with_tls_motif_chunk_scratch<R>(f: impl FnOnce(&mut MemberMotifChunkScratch) -> R) -> R {
    let mut guard = TlsMotifChunkScratchGuard::acquire();
    f(guard.get_mut())
}

struct MemberMotifChunkScratch {
    cursor_join_idx: usize,
    cursor_cluster_idx: usize,
    singleton_offset_cursor: Option<(usize, u64)>,
    seq_cluster_cache: Option<(ClusterId, CentroidProfile, Bytes)>,
    centroid_span_cache: Option<(ClusterId, Option<(usize, usize)>)>,
    seq_scratch: Vec<Residue>,
}

impl MemberMotifChunkScratch {
    fn new() -> Self {
        Self {
            cursor_join_idx: 0,
            cursor_cluster_idx: 0,
            singleton_offset_cursor: None,
            seq_cluster_cache: None,
            centroid_span_cache: None,
            seq_scratch: Vec::with_capacity(512),
        }
    }

    #[inline]
    fn reset_and_trim_high_water(&mut self) {
        self.cursor_join_idx = 0;
        self.cursor_cluster_idx = 0;
        self.singleton_offset_cursor = None;
        self.seq_cluster_cache = None;
        self.centroid_span_cache = None;
        self.seq_scratch.clear();
        if self.seq_scratch.capacity() > MAX_RETAINED_MOTIF_RESIDUE_CAP {
            self.seq_scratch.shrink_to(MAX_RETAINED_MOTIF_RESIDUE_CAP);
        }
    }

    #[inline]
    fn eval_range_a_member<S: VaultStorage>(
        &mut self,
        reader: &pvault_storage::reader::VaultReader<S>,
        view: &pvault_storage::format::PinnedIndexView<'_>,
        ctx: &RangeAMotifEvalCtx<'_>,
        seq_id: SeqId,
        next_raw_id: Option<u32>,
    ) -> anyhow::Result<bool> {
        let Some((cluster_id, cluster_meta)) =
            view.cluster_id_for_seq_from(seq_id, self.cursor_cluster_idx)
        else {
            return Ok(false);
        };
        self.cursor_cluster_idx = cluster_id.get() as usize;
        let arena = view.centroid_aa_arena();
        let termini = ctx.seq_termini(seq_id);
        if seq_id.get() == cluster_meta.first_seq_id {
            if cluster_meta.centroid_len < ctx.min_positive_len
                || cluster_meta.centroid_len > ctx.max_positive_len
            {
                return Ok(false);
            }
            return Ok(evaluate_centroid_motif_hit(
                arena,
                cluster_meta.centroid_data_offset,
                cluster_meta.centroid_len,
                seq_id,
                termini,
                ctx,
            ));
        }
        let Some((entry, role)) = view.resolve_cluster_member(cluster_id, &cluster_meta, seq_id)
        else {
            return Ok(false);
        };
        if entry.seq_len < ctx.min_positive_len || entry.seq_len > ctx.max_positive_len {
            return Ok(false);
        }
        match role {
            ClusterMemberRole::Centroid => Ok(evaluate_centroid_motif_hit(
                arena,
                cluster_meta.centroid_data_offset,
                cluster_meta.centroid_len,
                seq_id,
                termini,
                ctx,
            )),
            ClusterMemberRole::DeltaRecord { .. } => {
                if let Some(p3d_hit) =
                    try_eval_p3d_motif_fast_path(ctx, seq_id, &mut self.cursor_join_idx)
                {
                    return Ok(p3d_hit);
                }
                let target = pvault_storage::reader::ResolvedMemberDecodeTarget {
                    cluster_id,
                    cluster_meta: &cluster_meta,
                    entry: &entry,
                    role,
                    has_more_in_cluster: next_raw_id
                        .is_some_and(|n| cluster_meta.seq_id_range().contains(&n)),
                };
                self.decode_and_match_delta_member(reader, target, seq_id, termini, ctx)
            }
        }
    }

    #[inline]
    fn decode_and_match_delta_member<S: VaultStorage>(
        &mut self,
        reader: &pvault_storage::reader::VaultReader<S>,
        target: pvault_storage::reader::ResolvedMemberDecodeTarget<'_>,
        seq_id: SeqId,
        termini: SequenceTermini,
        ctx: &RangeAMotifEvalCtx<'_>,
    ) -> anyhow::Result<bool> {
        if ctx.terminal_preds.is_empty()
            && ctx.tm_helices_preds.is_empty()
            && ctx.coiled_coils_preds.is_empty()
            && ctx.longest_idr_preds.is_empty()
            && let [(pat, PredicatePolarity::Positive)] = ctx.motif_preds
            && !pat.has_any_terminal_anchor()
        {
            let outcome = reader.decode_resolved_member_or_preserve_span_with_cluster_cache(
                target,
                &mut self.seq_cluster_cache,
                &mut self.centroid_span_cache,
                |centroid_seq| pat.find_first_unanchored_span_0based(centroid_seq),
                &mut self.seq_scratch,
            )?;
            return Ok(match outcome {
                pvault_codec::delta_codec::MemberMotifDecodeOutcome::PreservedCentroidMatch => true,
                pvault_codec::delta_codec::MemberMotifDecodeOutcome::DecodedFullSequence => pat
                    .is_match(pvault_core::types::PolypeptideSlice::with_termini(
                        &self.seq_scratch,
                        termini,
                    )),
            });
        }
        reader.decode_resolved_member_with_cluster_cache(
            target,
            &mut self.seq_cluster_cache,
            &mut self.seq_scratch,
        )?;
        let poly = pvault_core::types::PolypeptideSlice::with_termini(&self.seq_scratch, termini);
        let sp_override = ctx.sp_override(seq_id);
        let tm_ok = if ctx.tm_helices_preds.is_empty() {
            true
        } else {
            let tm = pvault_core::biophysics::count_tm_helices_19_with_sp(poly, sp_override);
            ctx.tm_helices_preds.iter().all(|np| np.matches_ord(tm))
        };
        let cc_ok = if ctx.coiled_coils_preds.is_empty() {
            true
        } else {
            let cc = pvault_core::biophysics::count_coiled_coils_28(&self.seq_scratch);
            ctx.coiled_coils_preds.iter().all(|np| np.matches_ord(cc))
        };
        let idr_ok = if ctx.longest_idr_preds.is_empty() {
            true
        } else {
            let idr = pvault_core::biophysics::longest_idr_seg20_with_sp(poly, sp_override);
            ctx.longest_idr_preds.iter().all(|np| np.matches_ord(idr))
        };
        Ok(tm_ok
            && cc_ok
            && idr_ok
            && ctx
                .terminal_preds
                .iter()
                .all(|tp| tp.matches_residues_with_termini(&self.seq_scratch, termini))
            && ctx
                .motif_preds
                .iter()
                .all(|(pat, pol)| pol.apply(pat.is_match(poly))))
    }
}

struct RangeAMotifEvalCtx<'a> {
    soa: Option<pvault_core::biophysics::SoaBiophysView<'a>>,
    curated_sp: bool,
    p3d_bridge: Option<&'a (
        pvault_storage::p3d::P3dPackedResidueTable<'a>,
        &'a P3dJoinIndex,
    )>,
    all_in_p3d: bool,
    min_positive_len: u16,
    max_positive_len: u16,
    motif_preds: &'a [(&'a PrositePattern, PredicatePolarity)],
    terminal_preds: &'a [&'a TerminalWindowPredicate],
    tm_helices_preds: &'a [&'a NumericPredicate<u8>],
    coiled_coils_preds: &'a [&'a NumericPredicate<u8>],
    longest_idr_preds: &'a [&'a NumericPredicate<u16>],
}

impl RangeAMotifEvalCtx<'_> {
    #[inline]
    fn seq_termini(&self, seq_id: SeqId) -> SequenceTermini {
        self.soa.as_ref().map_or(SequenceTermini::NONE, |soa| {
            soa.seq_termini(seq_id.get() as usize)
        })
    }

    #[inline]
    fn has_signal_peptide(&self, seq_id: SeqId) -> bool {
        self.soa
            .as_ref()
            .is_some_and(|soa| soa.has_signal_peptide(seq_id.get() as usize))
    }

    #[inline]
    fn sp_override(&self, seq_id: SeqId) -> pvault_core::biophysics::SignalPeptideOverride {
        if self.curated_sp {
            pvault_core::biophysics::SignalPeptideOverride::curated_flag(
                self.has_signal_peptide(seq_id),
            )
        } else {
            pvault_core::biophysics::SignalPeptideOverride::Predicted
        }
    }
}

fn partition_sentinel_candidates(
    active_base: &RoaringBitmap,
    soa: &pvault_core::biophysics::SoaBiophysView<'_>,
    spec: ExactMemberPass3ASpec<'_>,
) -> (RoaringBitmap, RoaringBitmap) {
    use pvault_core::types::BiophysicsColumnId;
    let mut decided = MonotonicRunBitmap::new();
    let mut sentinels = MonotonicRunBitmap::new();
    let check_tm = !spec.tm_helices_preds.is_empty();
    let check_cc = !spec.coiled_coils_preds.is_empty();
    let check_idr = !spec.longest_idr_preds.is_empty();
    let top_col = soa.column(BiophysicsColumnId::Topology);
    let idr_col = soa.column(BiophysicsColumnId::LongestIdr);
    for raw_id in active_base {
        let idx = raw_id as usize;
        let top_q = top_col.get(idx).copied().unwrap_or(0);
        let idr_q = idr_col.get(idx).copied().unwrap_or(0);
        let hits_sentinel = (check_tm && unpack_topology_tm(top_q) == TOPOLOGY_TM_SENTINEL)
            || (check_cc && unpack_topology_cc(top_q) == TOPOLOGY_CC_SENTINEL)
            || (check_idr && idr_q == TOPOLOGY_IDR_SENTINEL);
        if hits_sentinel {
            sentinels.push_monotonic(raw_id);
        } else {
            decided.push_monotonic(raw_id);
        }
    }
    (decided.into_bitmap(), sentinels.into_bitmap())
}

#[inline]
fn try_eval_p3d_motif_fast_path(
    ctx: &RangeAMotifEvalCtx<'_>,
    seq_id: SeqId,
    cursor_join_idx: &mut usize,
) -> Option<bool> {
    let (p3d_table, join_idx) = ctx.p3d_bridge?;
    if !ctx.all_in_p3d && !join_idx.acc_matches.contains(seq_id.get()) {
        return None;
    }
    let join_entry = join_idx.lookup_anchored_seq_entry_from(seq_id, cursor_join_idx)?;
    if join_entry.chain_atom_len < ctx.min_positive_len
        || join_entry.chain_atom_len > ctx.max_positive_len
    {
        return Some(false);
    }
    let slice = p3d_table.resolve_residue_slice(
        join_entry.chain_id,
        join_entry.chain_start_0based,
        join_entry.chain_atom_len,
    )?;
    let termini = ctx.seq_termini(seq_id);
    if !ctx.tm_helices_preds.is_empty()
        || !ctx.coiled_coils_preds.is_empty()
        || !ctx.longest_idr_preds.is_empty()
    {
        let pvault_storage::p3d::P3dResidueSlice::FullChainPacked { packed_5bit, len } = slice
        else {
            return None;
        };
        let len_usize = usize::from(len);
        let sp_override = ctx.sp_override(seq_id);
        if !ctx.tm_helices_preds.is_empty() {
            let tm = if ctx.curated_sp {
                pvault_core::biophysics::count_tm_helices_19_packed_with_sp_override(
                    packed_5bit,
                    len_usize,
                    termini,
                    sp_override,
                )
            } else {
                let may_have_sp = termini.has_intact_n_term() && ctx.has_signal_peptide(seq_id);
                pvault_core::biophysics::count_tm_helices_19_packed_with_sp_hint(
                    packed_5bit,
                    len_usize,
                    may_have_sp,
                )
            };
            if !ctx.tm_helices_preds.iter().all(|np| np.matches_ord(tm)) {
                return Some(false);
            }
        }
        if !ctx.coiled_coils_preds.is_empty() {
            let cc = pvault_core::biophysics::count_coiled_coils_28_packed(packed_5bit, len_usize);
            if !ctx.coiled_coils_preds.iter().all(|np| np.matches_ord(cc)) {
                return Some(false);
            }
        }
        if !ctx.longest_idr_preds.is_empty() {
            let idr = if ctx.curated_sp {
                pvault_core::biophysics::longest_idr_seg20_packed_with_sp_override(
                    packed_5bit,
                    len_usize,
                    termini,
                    sp_override,
                )
            } else {
                let may_have_sp = termini.has_intact_n_term() && ctx.has_signal_peptide(seq_id);
                pvault_core::biophysics::longest_idr_seg20_packed_with_sp_hint(
                    packed_5bit,
                    len_usize,
                    may_have_sp,
                )
            };
            if !ctx.longest_idr_preds.iter().all(|np| np.matches_ord(idr)) {
                return Some(false);
            }
        }
    }
    Some(
        ctx.terminal_preds
            .iter()
            .all(|tp| tp.matches_p3d_residue_slice_with_termini(slice, termini))
            && ctx.motif_preds.iter().all(|(pat, pol)| {
                pol.apply(pat.matches_p3d_residue_slice_with_termini(slice, termini))
            }),
    )
}

#[inline]
fn positive_motif_len_bounds(
    motif_preds: &[(&PrositePattern, PredicatePolarity)],
    tm_helices_preds: &[&NumericPredicate<u8>],
    coiled_coils_preds: &[&NumericPredicate<u8>],
    longest_idr_preds: &[&NumericPredicate<u16>],
) -> Option<SeqLenInterval> {
    let mut min_len = 0u16;
    let mut max_len = u16::MAX;
    for &(pat, pol) in motif_preds {
        if matches!(pol, PredicatePolarity::Positive) {
            let cb = pat.composition_bounds();
            min_len = min_len.max(cb.min_len);
            if let Some(hi) = cb.max_len {
                max_len = max_len.min(hi);
            }
        }
    }
    for &np in tm_helices_preds {
        if !np.matches_ord(0)
            && let Some(min_k) = (1..=64u8).find(|&k| np.matches_ord(k))
        {
            min_len = min_len.max(u16::from(min_k).saturating_mul(19));
        }
    }
    for &np in coiled_coils_preds {
        if !np.matches_ord(0)
            && let Some(min_k) = (1..=64u8).find(|&k| np.matches_ord(k))
        {
            min_len = min_len.max(u16::from(min_k).saturating_mul(28));
        }
    }
    for &np in longest_idr_preds {
        if !np.matches_ord(0)
            && let Some(min_k) = (1..=255u16).find(|&k| np.matches_ord(k))
        {
            min_len = min_len.max(min_k.max(20));
        }
    }
    if min_len > 0 || max_len < u16::MAX {
        SeqLenInterval::try_new(min_len, max_len)
    } else {
        None
    }
}

#[inline]
fn evaluate_centroid_motif_hit(
    arena: &[u8],
    centroid_data_offset: u64,
    centroid_len: u16,
    seq_id: SeqId,
    termini: SequenceTermini,
    ctx: &RangeAMotifEvalCtx<'_>,
) -> bool {
    let Ok(off_usize) = usize::try_from(centroid_data_offset) else {
        return false;
    };
    let aa_bytes = packed_5bit_byte_len(centroid_len as usize);
    arena
        .get(off_usize..off_usize + aa_bytes)
        .is_some_and(|aa_slice| {
            matches_packed_terminal_and_motifs(aa_slice, centroid_len, seq_id, termini, ctx)
        })
}

#[inline]
fn matches_packed_terminal_and_motifs(
    aa_slice: &[u8],
    len: u16,
    seq_id: SeqId,
    termini: SequenceTermini,
    ctx: &RangeAMotifEvalCtx<'_>,
) -> bool {
    let len_usize = usize::from(len);
    let sp_override = ctx.sp_override(seq_id);
    let tm_ok = if ctx.tm_helices_preds.is_empty() {
        true
    } else {
        let tm = pvault_core::biophysics::count_tm_helices_19_packed_with_sp_override(
            aa_slice,
            len_usize,
            termini,
            sp_override,
        );
        ctx.tm_helices_preds.iter().all(|np| np.matches_ord(tm))
    };
    let cc_ok = if ctx.coiled_coils_preds.is_empty() {
        true
    } else {
        let cc = pvault_core::biophysics::count_coiled_coils_28_packed(aa_slice, len_usize);
        ctx.coiled_coils_preds.iter().all(|np| np.matches_ord(cc))
    };
    let idr_ok = if ctx.longest_idr_preds.is_empty() {
        true
    } else {
        let idr = pvault_core::biophysics::longest_idr_seg20_packed_with_sp_override(
            aa_slice,
            len_usize,
            termini,
            sp_override,
        );
        ctx.longest_idr_preds.iter().all(|np| np.matches_ord(idr))
    };
    tm_ok
        && cc_ok
        && idr_ok
        && ctx
            .terminal_preds
            .iter()
            .all(|tp| tp.matches_packed_with_termini(aa_slice, len_usize, termini))
        && ctx
            .motif_preds
            .iter()
            .all(|(pat, pol)| pol.apply(pat.is_match_packed_with_termini(aa_slice, len, termini)))
}
