//! Pass 3A exact-member 5-bit PROSITE motif and biophysics evaluators (`pvault_query::dsl::eval::fused::motif_eval`).

use crate::prosite::{PrositePattern, PrositeQueryExt};
use bytes::Bytes;
use pvault_core::biophysics::{
    AaComposition, BiophysicsMetric, CompiledBiophysPredicate, ConstructTopologyMetrics,
    SoaBiophysView, max_hydropathy_window_19, member_mw_deca_da,
};
use pvault_core::packed::{packed_5bit_byte_len, unpack_residues_5bit_into};
use pvault_core::types::{
    BiophysicsColumnId, ClusterId, ClusterMemberRole, Residue, SeqId, SeqLenInterval,
    SequenceTermini, TOPOLOGY_CC_SENTINEL, TOPOLOGY_IDR_SENTINEL, TOPOLOGY_TM_SENTINEL,
    unpack_topology_cc, unpack_topology_tm,
};
use pvault_storage::MonotonicRunBitmap;
use rayon::prelude::*;
use roaring::RoaringBitmap;

use super::negated_pass3a::{
    LenPreGateMode, NegatedPass3APeelOutcome, Pass3AOuterContext, RunningBase,
};
use super::plan::{FloatBoundaryKind, FloatBoundarySpec, OverflowPredEntry, OverflowPredKind};
use super::{charge_hits_sentinel, refine_mixed_pvovf1_bitmap};
use crate::dsl::ast::{
    NumericPredicate, PredicatePolarity, TerminalWindowPredicate, TerminalWindowPredicateP3dExt,
};
use crate::dsl::eval::context::{DslEval, DslVaultEnv};
use crate::dsl::eval::sort::resolve_mw_sound_interval_for_seq;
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

/// Pass 3A exact float-boundary and `PVOVF1` / legacy saturation-sentinel refinement specification.
#[derive(Copy, Clone, Debug, Default)]
pub(crate) struct Pass3ARefinementSpec<'a> {
    pub(crate) mixed_pvovf1_entries: &'a [OverflowPredEntry<'a>],
    pub(crate) float_boundary_specs: &'a [FloatBoundarySpec<'a>],
    pub(crate) legacy_biophys_sentinels: &'a [OverflowPredEntry<'a>],
    pub(crate) refine_continuous_floats: bool,
    pub(crate) exact_mw_len_bounds: Option<SeqLenInterval>,
    pub(crate) outer_ctx: Pass3AOuterContext<'a>,
}

impl Pass3ARefinementSpec<'_> {
    pub(crate) const EMPTY: Self = Self {
        mixed_pvovf1_entries: &[],
        float_boundary_specs: &[],
        legacy_biophys_sentinels: &[],
        refine_continuous_floats: false,
        exact_mw_len_bounds: None,
        outer_ctx: Pass3AOuterContext::EMPTY,
    };

    #[inline]
    pub(crate) fn has_active_mw_exact_spec(&self) -> bool {
        self.refine_continuous_floats
            && self
                .float_boundary_specs
                .iter()
                .any(|s| matches!(s.kind, FloatBoundaryKind::ClusterApproxMw))
    }

    #[inline]
    pub(crate) fn has_active_float_specs(&self) -> bool {
        if self.refine_continuous_floats {
            !self.float_boundary_specs.is_empty()
        } else {
            self.float_boundary_specs.iter().any(|s| {
                matches!(
                    s.metric,
                    BiophysicsMetric::CysPct | BiophysicsMetric::ProPct
                )
            })
        }
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.mixed_pvovf1_entries.is_empty()
            && !self.has_active_float_specs()
            && self.legacy_biophys_sentinels.is_empty()
    }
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

    #[inline]
    fn has_negated_motif_or_terminal(&self) -> bool {
        self.motif_preds
            .iter()
            .any(|&(_, pol)| matches!(pol, PredicatePolarity::Negated))
            || self
                .terminal_preds
                .iter()
                .any(|tp| tp.polarity.is_negated())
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
            if tp.polarity.is_positive() {
                match tp.terminus {
                    pvault_core::biophysics::TerminusKind::NTerm => {
                        tf = tf.require_n_intact(true);
                    }
                    pvault_core::biophysics::TerminusKind::CTerm => {
                        tf = tf.require_c_intact(true);
                    }
                }
            }
        }
        tf
    }
}

/// Combined sequence-length interval and enforcement mode for Pass 3A pre-gating.
#[derive(Copy, Clone, Debug)]
pub(super) struct Pass3ALenGate {
    pub(super) bounds: Option<SeqLenInterval>,
    pub(super) mode: LenPreGateMode,
}

/// Outcome of the cheap SoA/termini/length pre-gate for a guarded positive anti-join peel.
pub(super) enum PositivePreGateOutcome<'b> {
    Completed(RoaringBitmap),
    NeedsDecode(std::borrow::Cow<'b, RoaringBitmap>),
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
    /// Zero delta candidates within budget (`delta_cands == 0 && total_cands <= MAX_EXACT_SCAN_CANDIDATES`):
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
        self.eval_exact_member_biophysics_and_motifs_with_refinement(
            candidates,
            spec,
            Pass3ARefinementSpec::EMPTY,
            precomputed_cluster_count,
        )
    }

    pub(crate) fn eval_exact_member_biophysics_and_motifs_with_refinement(
        self,
        candidates: Option<&RoaringBitmap>,
        spec: ExactMemberPass3ASpec<'_>,
        refinement: Pass3ARefinementSpec<'_>,
        precomputed_cluster_count: &mut Option<u64>,
    ) -> anyhow::Result<RoaringBitmap> {
        let motif_len_bounds = positive_motif_len_bounds(
            spec.motif_preds,
            spec.tm_helices_preds,
            spec.coiled_coils_preds,
            spec.longest_idr_preds,
        );
        let seq_len_bounds = match (motif_len_bounds, refinement.exact_mw_len_bounds) {
            (Some(a), Some(b)) => {
                if let Some(merged) = a.intersect(b) {
                    Some(merged)
                } else {
                    *precomputed_cluster_count = Some(0);
                    return Ok(RoaringBitmap::new());
                }
            }
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        self.eval_exact_member_biophysics_and_motifs_with_len_gate(
            candidates,
            spec,
            refinement,
            Pass3ALenGate {
                bounds: seq_len_bounds,
                mode: LenPreGateMode::UpperOrTopologyOnly,
            },
            precomputed_cluster_count,
        )
    }

    pub(super) fn materialize_unfiltered_base(&self, scope: ExactMotifScanScope) -> RoaringBitmap {
        if !scope.only_centroids {
            return self.full_universe_bitmap();
        }
        let reader = self.reader();
        if reader.index_view().soa_biophys().is_some() {
            reader
                .filter_by_cluster_zone_and_seq_predicate_opt(
                    self.universe_mask(),
                    SoaBiophysScanConfig {
                        compiled_biophys: &[],
                        cluster_bounds: ClusterMetaBounds::FULL,
                        seq_len_bounds: None,
                        member_bounds: MemberSimilarityBounds::FULL,
                        termini: TerminiScanFilter::FULL,
                        flags: SoaScanFlags::INCLUDE_SINGLETONS
                            .with_flag_if(SoaScanFlags::ONLY_CENTROIDS, true),
                    },
                    |_, _| true,
                    |_, _| true,
                )
                .bitmap
        } else {
            reader.filter_by_seq_entry_predicate(self.universe_mask(), |_, entry| {
                entry.local_delta_len == 0
            })
        }
    }

    pub(super) fn prefilter_positive_pregate_only<'b>(
        &self,
        candidates: Option<&'b RoaringBitmap>,
        spec: ExactMemberPass3ASpec<'_>,
        len_gate: Pass3ALenGate,
    ) -> anyhow::Result<PositivePreGateOutcome<'b>> {
        let reader = self.reader();
        let view = reader.index_view();
        let total_seqs = view.header().num_seqs;
        let raw_termini = spec.hoisted_termini_filter();
        if total_seqs == 0
            || raw_termini.is_empty()
            || raw_termini.is_impossible_for_vault(reader.column_stats(), total_seqs)
        {
            return Ok(PositivePreGateOutcome::Completed(RoaringBitmap::new()));
        }
        let eff_termini = raw_termini.simplify_with_vault_stats(reader.column_stats(), total_seqs);
        if can_use_unfiltered_centroid_motif_fastpath(
            &view,
            candidates,
            spec,
            Pass3ARefinementSpec::EMPTY,
            eff_termini,
            len_gate,
        ) {
            return Ok(PositivePreGateOutcome::Completed(
                self.eval_unfiltered_centroid_motifs(spec.motif_preds, len_gate.bounds)?,
            ));
        }
        let mut ignored_cluster_count = None;
        Ok(
            match self.prefilter_soa_biophys_and_len_bounds(
                candidates,
                spec,
                Pass3ARefinementSpec::EMPTY,
                eff_termini,
                len_gate,
                &mut ignored_cluster_count,
            ) {
                SoaPreGateOutcome::Completed(bm) => PositivePreGateOutcome::Completed(bm),
                SoaPreGateOutcome::Continue(base) => PositivePreGateOutcome::NeedsDecode(base),
            },
        )
    }

    pub(super) fn eval_exact_member_biophysics_and_motifs_with_len_gate(
        &self,
        candidates: Option<&RoaringBitmap>,
        spec: ExactMemberPass3ASpec<'_>,
        refinement: Pass3ARefinementSpec<'_>,
        len_gate: Pass3ALenGate,
        precomputed_cluster_count: &mut Option<u64>,
    ) -> anyhow::Result<RoaringBitmap> {
        let reader = self.reader();
        let view = reader.index_view();
        let total_seqs = view.header().num_seqs;
        let raw_termini = spec.hoisted_termini_filter();
        if total_seqs == 0
            || raw_termini.is_empty()
            || raw_termini.is_impossible_for_vault(reader.column_stats(), total_seqs)
        {
            *precomputed_cluster_count = Some(0);
            return Ok(RoaringBitmap::new());
        }
        let eff_termini = raw_termini.simplify_with_vault_stats(reader.column_stats(), total_seqs);
        let has_negated_pass3a = spec.has_negated_motif_or_terminal();
        if !has_negated_pass3a
            && can_use_unfiltered_centroid_motif_fastpath(
                &view,
                candidates,
                spec,
                refinement,
                eff_termini,
                len_gate,
            )
        {
            return self.eval_unfiltered_centroid_motifs(spec.motif_preds, len_gate.bounds);
        }

        let multi_end_u32 = u32::try_from(view.header().multi_member_seq_end).unwrap_or(u32::MAX);
        let has_outer_pregate_work = !spec.compiled_biophys.is_empty()
            || eff_termini.is_active()
            || soa_len_gate_needed(view.soa_biophys().is_some(), spec, refinement, len_gate)
            || !refinement.is_empty();

        if has_negated_pass3a && !has_outer_pregate_work {
            let running_base = match candidates {
                Some(bm) => RunningBase::Explicit(std::borrow::Cow::Borrowed(bm)),
                None => RunningBase::UnfilteredUniverse,
            };
            return self.finish_after_negated_peel_attempt(
                running_base,
                spec,
                refinement,
                ActiveDecodeRefinement::EMPTY,
                len_gate,
                precomputed_cluster_count,
            );
        }

        let active_base = match self.prefilter_soa_biophys_and_len_bounds(
            candidates,
            spec,
            refinement,
            eff_termini,
            len_gate,
            precomputed_cluster_count,
        ) {
            SoaPreGateOutcome::Completed(bm) => return Ok(bm),
            SoaPreGateOutcome::Continue(base) => base,
        };

        let soa_opt = view.soa_biophys();
        let Some((active_base, decode_refinement)) = run_pass3a_ram_refinements(
            active_base,
            &view,
            soa_opt.as_ref(),
            refinement,
            precomputed_cluster_count,
        ) else {
            *precomputed_cluster_count = Some(0);
            return Ok(RoaringBitmap::new());
        };

        if !spec.has_post_soa_preds() && !decode_refinement.has_work() {
            return Ok(active_base.into_owned());
        }

        if has_negated_pass3a {
            return self.finish_after_negated_peel_attempt(
                RunningBase::Explicit(active_base),
                spec,
                refinement,
                decode_refinement,
                len_gate,
                precomputed_cluster_count,
            );
        }

        self.finish_pass3a_with_optional_partition(
            active_base,
            spec,
            decode_refinement,
            multi_end_u32,
            precomputed_cluster_count,
        )
    }

    fn finish_after_negated_peel_attempt(
        &self,
        running_base: RunningBase<'_>,
        spec: ExactMemberPass3ASpec<'_>,
        refinement: Pass3ARefinementSpec<'_>,
        decode_refinement: ActiveDecodeRefinement<'_>,
        len_gate: Pass3ALenGate,
        precomputed_cluster_count: &mut Option<u64>,
    ) -> anyhow::Result<RoaringBitmap> {
        let view = self.reader().index_view();
        let multi_end_u32 = u32::try_from(view.header().multi_member_seq_end).unwrap_or(u32::MAX);
        let has_post_peel_decode_work =
            spec.has_topology_sentinel_preds() || decode_refinement.has_work();
        match self.try_peel_negated_pass3a(
            running_base,
            spec,
            refinement.outer_ctx,
            has_post_peel_decode_work,
            precomputed_cluster_count,
        )? {
            NegatedPass3APeelOutcome::Completed(bm) => Ok(bm),
            NegatedPass3APeelOutcome::ContinueAfterAllPeeled { active_base } => {
                let peeled_spec = ExactMemberPass3ASpec {
                    motif_preds: &[],
                    terminal_preds: &[],
                    ..spec
                };
                self.finish_pass3a_with_optional_partition(
                    active_base,
                    peeled_spec,
                    decode_refinement,
                    multi_end_u32,
                    precomputed_cluster_count,
                )
            }
            NegatedPass3APeelOutcome::ContinueInlineUnchanged { running_base } => self
                .finish_inline_after_negated_plan(
                    running_base,
                    spec,
                    refinement,
                    decode_refinement,
                    len_gate,
                    precomputed_cluster_count,
                ),
            NegatedPass3APeelOutcome::ContinueInlineFiltered {
                running_base,
                rem_motifs,
                rem_terminals,
            } => {
                let rem_spec = ExactMemberPass3ASpec {
                    motif_preds: &rem_motifs,
                    terminal_preds: &rem_terminals,
                    ..spec
                };
                self.finish_inline_after_negated_plan(
                    running_base,
                    rem_spec,
                    refinement,
                    decode_refinement,
                    len_gate,
                    precomputed_cluster_count,
                )
            }
        }
    }

    fn finish_inline_after_negated_plan(
        &self,
        running_base: RunningBase<'_>,
        spec: ExactMemberPass3ASpec<'_>,
        refinement: Pass3ARefinementSpec<'_>,
        decode_refinement: ActiveDecodeRefinement<'_>,
        len_gate: Pass3ALenGate,
        precomputed_cluster_count: &mut Option<u64>,
    ) -> anyhow::Result<RoaringBitmap> {
        let view = self.reader().index_view();
        if matches!(running_base, RunningBase::UnfilteredUniverse)
            && can_use_unfiltered_centroid_motif_fastpath(
                &view,
                None,
                spec,
                refinement,
                TerminiScanFilter::FULL,
                len_gate,
            )
        {
            *precomputed_cluster_count = None;
            return self.eval_unfiltered_centroid_motifs(spec.motif_preds, len_gate.bounds);
        }
        let active_base = running_base.into_cow(self, spec.scope);
        let multi_end_u32 = u32::try_from(view.header().multi_member_seq_end).unwrap_or(u32::MAX);
        self.finish_pass3a_with_optional_partition(
            active_base,
            spec,
            decode_refinement,
            multi_end_u32,
            precomputed_cluster_count,
        )
    }

    fn finish_pass3a_with_optional_partition(
        &self,
        active_base: std::borrow::Cow<'_, RoaringBitmap>,
        spec: ExactMemberPass3ASpec<'_>,
        decode_refinement: ActiveDecodeRefinement<'_>,
        multi_end_u32: u32,
        precomputed_cluster_count: &mut Option<u64>,
    ) -> anyhow::Result<RoaringBitmap> {
        let view = self.reader().index_view();
        let soa_opt = view.soa_biophys();
        let (active_base, decided_non_sentinel) = if spec.motif_preds.is_empty()
            && spec.terminal_preds.is_empty()
            && (soa_opt.is_some() || decode_refinement.has_work())
        {
            let (decided, need_decode) = partition_decode_candidates(
                active_base.as_ref(),
                &view,
                soa_opt.as_ref(),
                spec,
                decode_refinement,
            );
            if need_decode.is_empty() {
                return Ok(decided);
            }
            (std::borrow::Cow::Owned(need_decode), Some(decided))
        } else {
            (active_base, None)
        };

        *precomputed_cluster_count = None;
        self.finish_pass3a_decode_stage(
            active_base,
            decided_non_sentinel,
            spec,
            decode_refinement,
            multi_end_u32,
        )
    }

    pub(super) fn finish_pass3a_decode_stage(
        &self,
        active_base: std::borrow::Cow<'_, RoaringBitmap>,
        decided_non_sentinel: Option<RoaringBitmap>,
        spec: ExactMemberPass3ASpec<'_>,
        decode_refinement: ActiveDecodeRefinement<'_>,
        multi_end_u32: u32,
    ) -> anyhow::Result<RoaringBitmap> {
        let (active_base, delta_cands) = match self.prefilter_motif_candidates_stage1(
            active_base,
            spec,
            decode_refinement.has_work(),
            multi_end_u32,
        )? {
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
        let sentinel_matches = self.eval_exact_member_motif_bitmap(
            active_base,
            active_len,
            spec,
            decode_refinement,
            bridge_policy,
        )?;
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
        decode_refinement: ActiveDecodeRefinement<'_>,
        bridge_policy: MotifP3dBridgePolicy,
    ) -> anyhow::Result<RoaringBitmap> {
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
                        decode_refinement,
                        bridge_policy,
                    )
                })
                .try_reduce(RoaringBitmap::new, |a, b| {
                    Ok(pvault_storage::reader::merge_disjoint_roaring_pair(a, b))
                })
        } else {
            self.eval_exact_member_motif_iter(
                active_base.iter().peekable(),
                spec,
                decode_refinement,
                bridge_policy,
            )
        }
    }

    fn prefilter_soa_biophys_and_len_bounds<'b>(
        &self,
        candidates: Option<&'b RoaringBitmap>,
        spec: ExactMemberPass3ASpec<'_>,
        refinement: Pass3ARefinementSpec<'_>,
        eff_termini: TerminiScanFilter,
        len_gate: Pass3ALenGate,
        precomputed_cluster_count: &mut Option<u64>,
    ) -> SoaPreGateOutcome<'b> {
        let reader = self.reader();
        let has_refinement = !refinement.is_empty();
        let has_soa = reader.index_view().soa_biophys().is_some();
        let needs_soa_len_gate = soa_len_gate_needed(has_soa, spec, refinement, len_gate);
        let no_post_soa_preds = !spec.has_post_soa_preds() && !has_refinement;
        if (spec.compiled_biophys.is_empty() && !needs_soa_len_gate && !eff_termini.is_active())
            || (!has_soa
                && spec.compiled_biophys.is_empty()
                && !eff_termini.is_active()
                && refinement.has_active_mw_exact_spec())
        {
            let base = if let Some(bm) = candidates {
                std::borrow::Cow::Borrowed(bm)
            } else {
                std::borrow::Cow::Owned(self.materialize_unfiltered_base(spec.scope))
            };
            if no_post_soa_preds {
                return SoaPreGateOutcome::Completed(base.into_owned());
            }
            return SoaPreGateOutcome::Continue(base);
        }
        let cfg = SoaBiophysScanConfig {
            compiled_biophys: spec.compiled_biophys,
            cluster_bounds: ClusterMetaBounds::FULL,
            seq_len_bounds: len_gate.bounds,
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
                self.enforce_exact_scan_budget(cands, 0)?;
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
        let (max_total_cands, _) = active_exact_scan_candidate_budgets();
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
        self.enforce_exact_scan_budget(active_len, delta_cands)?;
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
        has_biophys_decode_checks: bool,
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
            || has_biophys_decode_checks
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
                self.enforce_exact_scan_budget(cur_bm.len(), 0)?;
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
        if !spec.terminal_preds.is_empty()
            || spec.has_topology_sentinel_preds()
            || has_biophys_decode_checks
        {
            return Ok(Stage1MotifOutcome::ContinueToMemberScan {
                active_base: final_bm,
                delta_cands: 0,
            });
        }
        Ok(Stage1MotifOutcome::Completed(final_bm.into_owned()))
    }

    #[inline]
    fn enforce_exact_scan_budget(&self, total_cands: u64, delta_cands: u64) -> anyhow::Result<()> {
        enforce_exact_scan_candidate_budget_for_precision(
            total_cands,
            delta_cands,
            self.float_precision(),
        )
    }

    fn eval_exact_member_motif_iter<I: Iterator<Item = u32>>(
        &self,
        mut iter: std::iter::Peekable<I>,
        spec: ExactMemberPass3ASpec<'_>,
        decode_refinement: ActiveDecodeRefinement<'_>,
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
        let prefer_p3d_first = p3d_bridge.is_some()
            && !decode_refinement.has_work()
            && (all_in_p3d || view.num_clusters() > 65_536);
        let range_a_ctx = RangeAMotifEvalCtx {
            view: &view,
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
            decode_refinement,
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
                            && scratch.evaluate_centroid_motif_hit(
                                arena,
                                CentroidMotifTarget {
                                    centroid_data_offset: centroid_offset,
                                    centroid_len: seq_len,
                                    seq_id,
                                    termini: range_a_ctx.seq_termini(seq_id),
                                },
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
pub(crate) fn active_exact_scan_candidate_budgets() -> (u64, u64) {
    let q = &pvault_storage::config::PvaultResourceConfig::global().query;
    (
        q.max_exact_scan_candidates.get().get() as u64,
        q.max_exact_delta_candidates.get().get() as u64,
    )
}

pub(crate) fn enforce_exact_scan_candidate_budget(
    total_cands: u64,
    delta_cands: u64,
) -> anyhow::Result<()> {
    enforce_exact_scan_candidate_budget_for_precision(
        total_cands,
        delta_cands,
        crate::dsl::ast::FilterFloatPrecision::Quantized,
    )
}

pub(crate) fn enforce_exact_scan_candidate_budget_for_precision(
    total_cands: u64,
    delta_cands: u64,
    precision: crate::dsl::ast::FilterFloatPrecision,
) -> anyhow::Result<()> {
    let (max_total_cands, max_delta_cands) = active_exact_scan_candidate_budgets();
    enforce_exact_scan_candidate_budget_with_limits_and_precision(
        total_cands,
        delta_cands,
        max_total_cands,
        max_delta_cands,
        precision,
    )
}

#[cfg(test)]
pub(crate) fn enforce_exact_scan_candidate_budget_with_limits(
    total_cands: u64,
    delta_cands: u64,
    max_total_cands: u64,
    max_delta_cands: u64,
) -> anyhow::Result<()> {
    enforce_exact_scan_candidate_budget_with_limits_and_precision(
        total_cands,
        delta_cands,
        max_total_cands,
        max_delta_cands,
        crate::dsl::ast::FilterFloatPrecision::Quantized,
    )
}

pub(crate) fn enforce_exact_scan_candidate_budget_with_limits_and_precision(
    total_cands: u64,
    delta_cands: u64,
    max_total_cands: u64,
    max_delta_cands: u64,
    precision: crate::dsl::ast::FilterFloatPrecision,
) -> anyhow::Result<()> {
    let (eff_total, eff_delta) =
        pvault_storage::config::QueryBudgetScope::accumulate_exact_scan_candidates(
            total_cands,
            delta_cands,
        );
    if eff_delta <= max_delta_cands && eff_total <= max_total_cands {
        return Ok(());
    }
    match precision {
        crate::dsl::ast::FilterFloatPrecision::Exact => anyhow::bail!(
            "Exact sequence scan requires evaluating {eff_total} candidate sequences ({eff_delta} multi-member cluster delta candidates), exceeding the interactive exact-scan budget (max {max_delta_cands} multi-member delta candidates / {max_total_cands} total candidates); PRECISION EXACT was requested—switch to default float_precision = quantized (or remove PRECISION EXACT), narrow the query with selective filters (tax_id, family, gene, reviewed, has_3d, len, or stricter 1D biophysics), or add `is_centroid = true` to restrict to cluster representatives"
        ),
        crate::dsl::ast::FilterFloatPrecision::Quantized => anyhow::bail!(
            "Exact sequence scan requires evaluating {eff_total} candidate sequences ({eff_delta} multi-member cluster delta candidates), exceeding the interactive exact-scan budget (max {max_delta_cands} multi-member delta candidates / {max_total_cands} total candidates); motif and exact predicates require decoding sequence strings even in default quantized mode—narrow the query with selective filters (tax_id, family, gene, reviewed, has_3d, len, or stricter 1D biophysics) or add `is_centroid = true` to restrict to cluster representatives"
        ),
    }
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
            return Ok(self.evaluate_centroid_motif_hit(
                arena,
                CentroidMotifTarget {
                    centroid_data_offset: cluster_meta.centroid_data_offset,
                    centroid_len: cluster_meta.centroid_len,
                    seq_id,
                    termini,
                },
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
            ClusterMemberRole::Centroid => Ok(self.evaluate_centroid_motif_hit(
                arena,
                CentroidMotifTarget {
                    centroid_data_offset: cluster_meta.centroid_data_offset,
                    centroid_len: cluster_meta.centroid_len,
                    seq_id,
                    termini,
                },
                ctx,
            )),
            ClusterMemberRole::DeltaRecord { .. } => {
                if !ctx.decode_refinement.has_work()
                    && let Some(p3d_hit) =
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
            && !ctx.decode_refinement.has_work()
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
        if ctx.decode_refinement.has_work()
            && !eval_exact_biophys_on_residues(
                &self.seq_scratch,
                seq_id.get(),
                ctx,
                &mut self.cursor_cluster_idx,
            )
        {
            return Ok(false);
        }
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
            let cc = pvault_core::biophysics::count_coiled_coils_28_with_sp(poly, sp_override);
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

#[derive(Copy, Clone, Debug)]
pub(super) struct ActiveDecodeRefinement<'a> {
    float_boundary_specs: &'a [FloatBoundarySpec<'a>],
    active_float_mask: u32,
    legacy_biophys_sentinels: &'a [OverflowPredEntry<'a>],
}

impl ActiveDecodeRefinement<'_> {
    pub(super) const EMPTY: Self = Self {
        float_boundary_specs: &[],
        active_float_mask: 0,
        legacy_biophys_sentinels: &[],
    };

    #[inline]
    const fn has_work(&self) -> bool {
        self.active_float_mask != 0 || !self.legacy_biophys_sentinels.is_empty()
    }
}

struct RangeAMotifEvalCtx<'a> {
    view: &'a pvault_storage::format::PinnedIndexView<'a>,
    soa: Option<SoaBiophysView<'a>>,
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
    decode_refinement: ActiveDecodeRefinement<'a>,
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

#[inline]
fn soa_col_for_continuous_float(metric: BiophysicsMetric) -> Option<BiophysicsColumnId> {
    match metric {
        BiophysicsMetric::IsoelectricPoint => Some(BiophysicsColumnId::IsoelectricPoint),
        BiophysicsMetric::NetChargePh74 => Some(BiophysicsColumnId::NetChargePh74),
        BiophysicsMetric::Gravy => Some(BiophysicsColumnId::Gravy),
        BiophysicsMetric::AromaticPct => Some(BiophysicsColumnId::AromaticPct),
        BiophysicsMetric::ShannonEntropyBits => Some(BiophysicsColumnId::ShannonEntropyBits),
        BiophysicsMetric::AliphaticIndex => Some(BiophysicsColumnId::AliphaticIndex),
        BiophysicsMetric::Uv280Extinction => Some(BiophysicsColumnId::Uv280Extinction),
        BiophysicsMetric::FractionChargedResidues => {
            Some(BiophysicsColumnId::FractionChargedResidues)
        }
        BiophysicsMetric::MaxHydropathyWindow19 => Some(BiophysicsColumnId::MaxHydropathyWindow19),
        _ => None,
    }
}

#[inline]
fn is_pvovf1_authoritative_float_sentinel(
    metric: BiophysicsMetric,
    raw_byte: u8,
    has_pvovf1: bool,
) -> bool {
    if !has_pvovf1 {
        return false;
    }
    match metric {
        BiophysicsMetric::Uv280Extinction => raw_byte == u8::MAX,
        // `SoaBiophysView` stores `NetChargePh74` order-preserving biased (`q ^ 0x80`: `-127 => 1`, `+127 => 255`).
        BiophysicsMetric::NetChargePh74 => raw_byte <= 1 || raw_byte == u8::MAX,
        _ => false,
    }
}

#[inline]
fn exact_pct_display_rounded(count: u16, seq_len: u16) -> f32 {
    if count == 0 || seq_len == 0 {
        0.0
    } else {
        (((f32::from(count) * 100.0) / f32::from(seq_len)) * 100.0).round() / 100.0
    }
}

#[inline]
fn soa_len_gate_needed(
    has_soa: bool,
    spec: ExactMemberPass3ASpec<'_>,
    refinement: Pass3ARefinementSpec<'_>,
    len_gate: Pass3ALenGate,
) -> bool {
    has_soa
        && len_gate.bounds.is_some_and(|iv| {
            iv.has_upper_bound()
                || (len_gate.mode == LenPreGateMode::FullInterval && iv.min() > 1)
                || spec.has_topology_sentinel_preds()
                || refinement.has_active_mw_exact_spec()
        })
}

#[inline]
fn can_use_unfiltered_centroid_motif_fastpath(
    view: &pvault_storage::format::PinnedIndexView<'_>,
    candidates: Option<&RoaringBitmap>,
    spec: ExactMemberPass3ASpec<'_>,
    refinement: Pass3ARefinementSpec<'_>,
    eff_termini: TerminiScanFilter,
    len_gate: Pass3ALenGate,
) -> bool {
    let has_pos_syncmer = spec.motif_preds.iter().any(|&(pat, pol)| {
        matches!(pol, PredicatePolarity::Positive)
            && crate::prosite::pattern_uses_syncmer_shortlist_o1(view, pat)
    });
    let has_soa = view.soa_biophys().is_some();
    let blocked_by_full_len_gate = len_gate.mode == LenPreGateMode::FullInterval
        && has_soa
        && len_gate
            .bounds
            .is_some_and(|iv| iv.min() > 1 || iv.has_upper_bound())
        && !has_pos_syncmer;
    let blocked_by_legacy_negated = !has_soa
        && spec
            .motif_preds
            .iter()
            .any(|&(_, pol)| matches!(pol, PredicatePolarity::Negated));
    !eff_termini.is_active()
        && !blocked_by_full_len_gate
        && !blocked_by_legacy_negated
        && candidates.is_none()
        && spec.scope.only_centroids
        && !spec.motif_preds.is_empty()
        && spec.terminal_preds.is_empty()
        && !spec.has_topology_sentinel_preds()
        && refinement.is_empty()
        && (spec.compiled_biophys.is_empty() || has_pos_syncmer)
}

fn run_pass3a_ram_refinements<'a, 'b>(
    mut active_base: std::borrow::Cow<'b, RoaringBitmap>,
    view: &pvault_storage::format::PinnedIndexView<'_>,
    soa_opt: Option<&SoaBiophysView<'_>>,
    refinement: Pass3ARefinementSpec<'a>,
    precomputed_cluster_count: &mut Option<u64>,
) -> Option<(
    std::borrow::Cow<'b, RoaringBitmap>,
    ActiveDecodeRefinement<'a>,
)> {
    if !refinement.mixed_pvovf1_entries.is_empty()
        && let Some(soa) = soa_opt
    {
        let mut owned = active_base.into_owned();
        if !refine_mixed_pvovf1_bitmap(
            &mut owned,
            soa,
            refinement.mixed_pvovf1_entries,
            refinement.refine_continuous_floats,
            precomputed_cluster_count,
        ) {
            return None;
        }
        active_base = std::borrow::Cow::Owned(owned);
    }

    let active_float_mask = if refinement.has_active_float_specs() {
        let (next_base, mask) = apply_ram_float_refinement(
            active_base,
            view,
            soa_opt,
            refinement.float_boundary_specs,
            refinement.refine_continuous_floats,
            precomputed_cluster_count,
        );
        if next_base.is_empty() {
            return None;
        }
        active_base = next_base;
        mask
    } else {
        0u32
    };

    Some((
        active_base,
        ActiveDecodeRefinement {
            float_boundary_specs: refinement.float_boundary_specs,
            active_float_mask,
            legacy_biophys_sentinels: refinement.legacy_biophys_sentinels,
        },
    ))
}

fn apply_ram_pct_float_spec<'b>(
    mut active_base: std::borrow::Cow<'b, RoaringBitmap>,
    view: &pvault_storage::format::PinnedIndexView<'_>,
    soa: &SoaBiophysView<'_>,
    spec: &FloatBoundarySpec<'_>,
    precomputed_cluster_count: &mut Option<u64>,
) -> (std::borrow::Cow<'b, RoaringBitmap>, bool) {
    let ovf_opt = soa.overflow();
    let is_cys = spec.metric == BiophysicsMetric::CysPct;
    let cnt_col = soa.column(if is_cys {
        BiophysicsColumnId::CysCount
    } else {
        BiophysicsColumnId::ProCount
    });
    let mut kept = MonotonicRunBitmap::new();
    let mut any_legacy_255 = false;
    let orig_len = active_base.len();
    for raw_id in active_base.iter() {
        let raw_cnt = cnt_col.get(raw_id as usize).copied().unwrap_or(0);
        let Some(seq_len) = view.seq_lens().get(raw_id as usize).copied().or_else(|| {
            SeqId::new(raw_id)
                .and_then(|sid| view.seq_entry(sid))
                .map(|e| e.seq_len)
        }) else {
            continue;
        };
        if raw_cnt == u8::MAX {
            if let Some(ref ovf) = ovf_opt {
                let exact_cnt = if is_cys {
                    ovf.lookup_cys(raw_id)
                } else {
                    ovf.lookup_pro(raw_id)
                }
                .unwrap_or(u16::from(raw_cnt));
                let pct = exact_pct_display_rounded(exact_cnt, seq_len);
                if spec.preds.iter().all(|p| p.matches_f32(pct)) {
                    kept.push_monotonic(raw_id);
                }
            } else {
                any_legacy_255 = true;
                kept.push_monotonic(raw_id);
            }
        } else {
            let pct = exact_pct_display_rounded(u16::from(raw_cnt), seq_len);
            if spec.preds.iter().all(|p| p.matches_f32(pct)) {
                kept.push_monotonic(raw_id);
            }
        }
    }
    let next_bm = kept.into_bitmap();
    if next_bm.len() != orig_len {
        *precomputed_cluster_count = None;
        active_base = std::borrow::Cow::Owned(next_bm);
    }
    (active_base, any_legacy_255)
}

fn apply_ram_mw_exact_prefilter<'b>(
    mut active_base: std::borrow::Cow<'b, RoaringBitmap>,
    view: &pvault_storage::format::PinnedIndexView<'_>,
    soa_opt: Option<&SoaBiophysView<'_>>,
    spec: &FloatBoundarySpec<'_>,
    precomputed_cluster_count: &mut Option<u64>,
) -> (std::borrow::Cow<'b, RoaringBitmap>, bool) {
    let mut kept = MonotonicRunBitmap::new();
    let mut any_ambiguous = false;
    let mut cluster_cursor = 0usize;
    let orig_len = active_base.len();
    for raw_id in active_base.iter() {
        let (mw_lo, mw_hi) =
            resolve_mw_sound_interval_for_seq(view, &[], soa_opt, raw_id, &mut cluster_cursor);
        let mut all_possible = true;
        let mut all_definite = true;
        for pred in &spec.preds {
            let (p, d) = pred.cell_overlap(mw_lo, mw_hi);
            if !p {
                all_possible = false;
                break;
            }
            all_definite &= d;
        }
        if all_possible {
            kept.push_monotonic(raw_id);
            if !all_definite {
                any_ambiguous = true;
            }
        }
    }
    let next_bm = kept.into_bitmap();
    if next_bm.len() != orig_len {
        *precomputed_cluster_count = None;
        active_base = std::borrow::Cow::Owned(next_bm);
    }
    (active_base, any_ambiguous)
}

/// Evaluates `CysPct` and `ProPct` exact float boundaries in RAM (zero `.pvpack` I/O for all
/// `count < 255` rows and all `PVOVF1` `count == 255` rows; NEVER inspects raw clamped `SoA`
/// percentage bytes when `count == 255`), pre-filters `ClusterApproxMw` (`MolecularWeightDa`)
/// via sound per-row Dalton intervals (`INV-MW-EXACT-SOUND-BOUNDS-2`) even when `soa_opt.is_none()`,
/// and under `refine_continuous_floats` (`FilterFloatPrecision::Exact`) flags all continuous-float
/// boundary bins (including sparse `PVOVF1` `charge`/`a280` sentinel boundary rows) for exact
/// Pass 3A `.pvpack` verification (`INV-DSL-FLOAT-PRECISION-1`).
fn apply_ram_float_refinement<'b>(
    mut active_base: std::borrow::Cow<'b, RoaringBitmap>,
    view: &pvault_storage::format::PinnedIndexView<'_>,
    soa_opt: Option<&SoaBiophysView<'_>>,
    specs: &[FloatBoundarySpec<'_>],
    refine_continuous_floats: bool,
    precomputed_cluster_count: &mut Option<u64>,
) -> (std::borrow::Cow<'b, RoaringBitmap>, u32) {
    let mut active_mask = 0u32;

    for (idx, spec) in specs.iter().enumerate() {
        if idx >= 32 {
            break;
        }
        match spec.kind {
            FloatBoundaryKind::ClusterApproxMw => {
                if !refine_continuous_floats {
                    continue;
                }
                let (next_base, any_ambiguous) = apply_ram_mw_exact_prefilter(
                    active_base,
                    view,
                    soa_opt,
                    spec,
                    precomputed_cluster_count,
                );
                active_base = next_base;
                if active_base.is_empty() {
                    return (active_base, 0);
                }
                if any_ambiguous {
                    active_mask |= 1u32 << idx;
                }
            }
            FloatBoundaryKind::QuantizedByteLut { .. } => {
                let Some(soa) = soa_opt else {
                    continue;
                };
                if matches!(
                    spec.metric,
                    BiophysicsMetric::CysPct | BiophysicsMetric::ProPct
                ) {
                    let (next_base, any_legacy_255) = apply_ram_pct_float_spec(
                        active_base,
                        view,
                        soa,
                        spec,
                        precomputed_cluster_count,
                    );
                    active_base = next_base;
                    if any_legacy_255 {
                        active_mask |= 1u32 << idx;
                    }
                    if active_base.is_empty() {
                        return (active_base, 0);
                    }
                    continue;
                }
                if !refine_continuous_floats {
                    continue;
                }
                let mut cursor = 0usize;
                if active_base.iter().any(|raw_id| {
                    seq_hits_active_float_boundary(raw_id, view, Some(soa), spec, &mut cursor)
                }) {
                    active_mask |= 1u32 << idx;
                }
            }
        }
    }

    (active_base, active_mask)
}

#[inline]
fn seq_hits_legacy_biophys_sentinel(
    raw_id: u32,
    view: &pvault_storage::format::PinnedIndexView<'_>,
    soa: &SoaBiophysView<'_>,
    entry: &OverflowPredEntry<'_>,
) -> bool {
    let idx = raw_id as usize;
    let OverflowPredKind::Biophys {
        metric,
        charge_side,
        ..
    } = entry.kind
    else {
        return false;
    };
    match metric {
        BiophysicsMetric::CysCount | BiophysicsMetric::CysPct => {
            soa.column(BiophysicsColumnId::CysCount).get(idx).copied() == Some(u8::MAX)
        }
        BiophysicsMetric::ProCount | BiophysicsMetric::ProPct => {
            soa.column(BiophysicsColumnId::ProCount).get(idx).copied() == Some(u8::MAX)
        }
        BiophysicsMetric::TrpTyrCount => {
            soa.column(BiophysicsColumnId::TrpTyrCount)
                .get(idx)
                .copied()
                == Some(u8::MAX)
        }
        BiophysicsMetric::Uv280Extinction => {
            soa.column(BiophysicsColumnId::Uv280Extinction)
                .get(idx)
                .copied()
                == Some(u8::MAX)
        }
        BiophysicsMetric::NetChargePh74 => soa
            .column(BiophysicsColumnId::NetChargePh74)
            .get(idx)
            .is_some_and(|&b| charge_hits_sentinel(b, charge_side)),
        BiophysicsMetric::MolecularWeightDa => {
            let Some(sid) = SeqId::new(raw_id) else {
                return false;
            };
            let Some(seq_len) = view
                .seq_lens()
                .get(idx)
                .copied()
                .or_else(|| view.seq_entry(sid).map(|e| e.seq_len))
            else {
                return false;
            };
            let mass_q = if idx >= soa.multi_member_seq_end() {
                soa.singleton_mean_res_mass_q(idx)
            } else {
                view.cluster_id_for_seq(sid)
                    .and_then(|cid| {
                        soa.cluster_mean_res_mass_q()
                            .get(cid.get() as usize)
                            .copied()
                    })
                    .unwrap_or(0)
            };
            member_mw_deca_da(seq_len, mass_q) == u16::MAX
        }
        _ => false,
    }
}

#[inline]
fn seq_hits_active_float_boundary(
    raw_id: u32,
    view: &pvault_storage::format::PinnedIndexView<'_>,
    soa_opt: Option<&SoaBiophysView<'_>>,
    spec: &FloatBoundarySpec<'_>,
    cluster_cursor: &mut usize,
) -> bool {
    match &spec.kind {
        FloatBoundaryKind::ClusterApproxMw => {
            let (mw_lo, mw_hi) =
                resolve_mw_sound_interval_for_seq(view, &[], soa_opt, raw_id, cluster_cursor);
            spec.preds.iter().any(|p| !p.cell_overlap(mw_lo, mw_hi).1)
        }
        FloatBoundaryKind::QuantizedByteLut { boundary_lut, .. } => {
            let Some(soa) = soa_opt else {
                return false;
            };
            let idx = raw_id as usize;
            let ovf_opt = soa.overflow();
            let has_pvovf1 = ovf_opt.is_some();
            if spec.metric == BiophysicsMetric::CysPct {
                return !has_pvovf1
                    && soa.column(BiophysicsColumnId::CysCount).get(idx).copied() == Some(u8::MAX);
            }
            if spec.metric == BiophysicsMetric::ProPct {
                return !has_pvovf1
                    && soa.column(BiophysicsColumnId::ProCount).get(idx).copied() == Some(u8::MAX);
            }
            let Some(col_id) = soa_col_for_continuous_float(spec.metric) else {
                return false;
            };
            let b = soa.column(col_id).get(idx).copied().unwrap_or(0);
            if let Some(ref ovf) = ovf_opt
                && is_pvovf1_authoritative_float_sentinel(spec.metric, b, true)
            {
                return match spec.metric {
                    BiophysicsMetric::Uv280Extinction => {
                        ovf.lookup_a280_x100(raw_id).is_some_and(|raw| {
                            let v = f32::from(raw) / 100.0;
                            spec.preds
                                .iter()
                                .any(|p| !p.cell_overlap(v - 0.0051, v + 0.0051).1)
                        })
                    }
                    BiophysicsMetric::NetChargePh74 => {
                        ovf.lookup_charge_x10(raw_id).is_some_and(|raw| {
                            #[expect(
                                clippy::cast_precision_loss,
                                reason = "|charge_x10| <= 660_000 < 2^24 is exactly representable in f32"
                            )]
                            let v = (raw as f32) / 10.0;
                            spec.preds
                                .iter()
                                .any(|p| !p.cell_overlap(v - 0.0501, v + 0.0501).1)
                        })
                    }
                    _ => false,
                };
            }
            FloatBoundarySpec::lut_contains(boundary_lut, b)
        }
    }
}

#[inline]
fn seq_needs_biophys_decode(
    raw_id: u32,
    view: &pvault_storage::format::PinnedIndexView<'_>,
    soa_opt: Option<&SoaBiophysView<'_>>,
    decode_refinement: ActiveDecodeRefinement<'_>,
    cluster_cursor: &mut usize,
) -> bool {
    if decode_refinement.active_float_mask != 0 {
        for (i, spec) in decode_refinement.float_boundary_specs.iter().enumerate() {
            if i < 32
                && (decode_refinement.active_float_mask & (1u32 << i)) != 0
                && seq_hits_active_float_boundary(raw_id, view, soa_opt, spec, cluster_cursor)
            {
                return true;
            }
        }
    }
    if let Some(soa) = soa_opt {
        for entry in decode_refinement.legacy_biophys_sentinels {
            if seq_hits_legacy_biophys_sentinel(raw_id, view, soa, entry) {
                return true;
            }
        }
    }
    false
}

fn eval_exact_biophys_on_residues(
    residues: &[Residue],
    raw_id: u32,
    ctx: &RangeAMotifEvalCtx<'_>,
    cluster_cursor: &mut usize,
) -> bool {
    let soa_opt = ctx.soa.as_ref();
    if !seq_needs_biophys_decode(
        raw_id,
        ctx.view,
        soa_opt,
        ctx.decode_refinement,
        cluster_cursor,
    ) {
        return true;
    }
    let comp = AaComposition::from_residues(residues);
    let need_hydro19 = ctx
        .decode_refinement
        .float_boundary_specs
        .iter()
        .enumerate()
        .any(|(i, s)| {
            i < 32
                && (ctx.decode_refinement.active_float_mask & (1u32 << i)) != 0
                && s.metric == BiophysicsMetric::MaxHydropathyWindow19
        });
    let max_h19 = if need_hydro19 {
        max_hydropathy_window_19(residues)
    } else {
        0.0
    };
    let dto = comp.to_summary_dto_with_topology(max_h19, ConstructTopologyMetrics::default());

    if ctx.decode_refinement.active_float_mask != 0 {
        for (i, spec) in ctx
            .decode_refinement
            .float_boundary_specs
            .iter()
            .enumerate()
        {
            if i < 32
                && (ctx.decode_refinement.active_float_mask & (1u32 << i)) != 0
                && seq_hits_active_float_boundary(raw_id, ctx.view, soa_opt, spec, cluster_cursor)
                && let Some(val) = dto.metric_value(spec.metric)
                && !spec.preds.iter().all(|p| p.matches_f32(val))
            {
                return false;
            }
        }
    }
    if let Some(soa) = soa_opt {
        for entry in ctx.decode_refinement.legacy_biophys_sentinels {
            if seq_hits_legacy_biophys_sentinel(raw_id, ctx.view, soa, entry)
                && let OverflowPredKind::Biophys { metric, pred, .. } = entry.kind
                && let Some(val) = dto.metric_value(metric)
                && !pred.matches_f32(val)
            {
                return false;
            }
        }
    }
    true
}

fn partition_decode_candidates(
    active_base: &RoaringBitmap,
    view: &pvault_storage::format::PinnedIndexView<'_>,
    soa_opt: Option<&SoaBiophysView<'_>>,
    spec: ExactMemberPass3ASpec<'_>,
    decode_refinement: ActiveDecodeRefinement<'_>,
) -> (RoaringBitmap, RoaringBitmap) {
    let mut decided = MonotonicRunBitmap::new();
    let mut need_decode = MonotonicRunBitmap::new();
    let check_tm = !spec.tm_helices_preds.is_empty();
    let check_cc = !spec.coiled_coils_preds.is_empty();
    let check_idr = !spec.longest_idr_preds.is_empty();
    let top_col = soa_opt.map(|s| s.column(BiophysicsColumnId::Topology));
    let idr_col = soa_opt.map(|s| s.column(BiophysicsColumnId::LongestIdr));
    let mut cluster_cursor = 0usize;
    for raw_id in active_base {
        let idx = raw_id as usize;
        let hits_topo_sentinel = match (top_col, idr_col) {
            (Some(tc), Some(ic)) => {
                let top_q = tc.get(idx).copied().unwrap_or(0);
                let idr_q = ic.get(idx).copied().unwrap_or(0);
                (check_tm && unpack_topology_tm(top_q) == TOPOLOGY_TM_SENTINEL)
                    || (check_cc && unpack_topology_cc(top_q) == TOPOLOGY_CC_SENTINEL)
                    || (check_idr && idr_q == TOPOLOGY_IDR_SENTINEL)
            }
            _ => false,
        };
        let hits_biophys_decode = decode_refinement.has_work()
            && seq_needs_biophys_decode(
                raw_id,
                view,
                soa_opt,
                decode_refinement,
                &mut cluster_cursor,
            );
        if hits_topo_sentinel || hits_biophys_decode {
            need_decode.push_monotonic(raw_id);
        } else {
            decided.push_monotonic(raw_id);
        }
    }
    (decided.into_bitmap(), need_decode.into_bitmap())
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
        let packed_input = if ctx.curated_sp {
            pvault_core::biophysics::PackedTopologyInput::with_termini(
                packed_5bit,
                len_usize,
                termini,
            )
            .with_sp_override(ctx.sp_override(seq_id))
        } else {
            let may_have_sp = termini.has_intact_n_term() && ctx.has_signal_peptide(seq_id);
            pvault_core::biophysics::PackedTopologyInput::with_sp_hint(
                packed_5bit,
                len_usize,
                may_have_sp,
            )
        };
        if !ctx.tm_helices_preds.is_empty() {
            let tm = pvault_core::biophysics::count_tm_helices_19_packed(packed_input);
            if !ctx.tm_helices_preds.iter().all(|np| np.matches_ord(tm)) {
                return Some(false);
            }
        }
        if !ctx.coiled_coils_preds.is_empty() {
            let cc = pvault_core::biophysics::count_coiled_coils_28_packed(packed_input);
            if !ctx.coiled_coils_preds.iter().all(|np| np.matches_ord(cc)) {
                return Some(false);
            }
        }
        if !ctx.longest_idr_preds.is_empty() {
            let idr = pvault_core::biophysics::longest_idr_seg20_packed(packed_input);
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
            && let Some(min_k) = (1..=u8::MAX).find(|&k| np.matches_ord(k))
        {
            min_len = min_len.max(u16::from(min_k).saturating_mul(19));
        }
    }
    for &np in coiled_coils_preds {
        if !np.matches_ord(0)
            && let Some(min_k) = (1..=u8::MAX).find(|&k| np.matches_ord(k))
        {
            min_len = min_len.max(pvault_core::biophysics::min_seq_len_for_coiled_coils(min_k));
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

#[derive(Copy, Clone)]
struct CentroidMotifTarget {
    centroid_data_offset: u64,
    centroid_len: u16,
    seq_id: SeqId,
    termini: SequenceTermini,
}

impl MemberMotifChunkScratch {
    #[inline]
    fn evaluate_centroid_motif_hit(
        &mut self,
        arena: &[u8],
        target: CentroidMotifTarget,
        ctx: &RangeAMotifEvalCtx<'_>,
    ) -> bool {
        let Ok(off_usize) = usize::try_from(target.centroid_data_offset) else {
            return false;
        };
        let aa_bytes = packed_5bit_byte_len(target.centroid_len as usize);
        arena
            .get(off_usize..off_usize + aa_bytes)
            .is_some_and(|aa_slice| self.matches_packed_terminal_and_motifs(aa_slice, target, ctx))
    }

    #[inline]
    fn matches_packed_terminal_and_motifs(
        &mut self,
        aa_slice: &[u8],
        target: CentroidMotifTarget,
        ctx: &RangeAMotifEvalCtx<'_>,
    ) -> bool {
        let len = target.centroid_len;
        let len_usize = usize::from(len);
        let seq_id = target.seq_id;
        let termini = target.termini;
        if ctx.decode_refinement.has_work()
            && seq_needs_biophys_decode(
                seq_id.get(),
                ctx.view,
                ctx.soa.as_ref(),
                ctx.decode_refinement,
                &mut self.cursor_cluster_idx,
            )
        {
            if !unpack_residues_5bit_into(aa_slice, len_usize, &mut self.seq_scratch) {
                return false;
            }
            if !eval_exact_biophys_on_residues(
                &self.seq_scratch,
                seq_id.get(),
                ctx,
                &mut self.cursor_cluster_idx,
            ) {
                return false;
            }
        }
        let packed_input = pvault_core::biophysics::PackedTopologyInput::with_termini(
            aa_slice, len_usize, termini,
        )
        .with_sp_override(ctx.sp_override(seq_id));
        let tm_ok = if ctx.tm_helices_preds.is_empty() {
            true
        } else {
            let tm = pvault_core::biophysics::count_tm_helices_19_packed(packed_input);
            ctx.tm_helices_preds.iter().all(|np| np.matches_ord(tm))
        };
        let cc_ok = if ctx.coiled_coils_preds.is_empty() {
            true
        } else {
            let cc = pvault_core::biophysics::count_coiled_coils_28_packed(packed_input);
            ctx.coiled_coils_preds.iter().all(|np| np.matches_ord(cc))
        };
        let idr_ok = if ctx.longest_idr_preds.is_empty() {
            true
        } else {
            let idr = pvault_core::biophysics::longest_idr_seg20_packed(packed_input);
            ctx.longest_idr_preds.iter().all(|np| np.matches_ord(idr))
        };
        tm_ok
            && cc_ok
            && idr_ok
            && ctx
                .terminal_preds
                .iter()
                .all(|tp| tp.matches_packed_with_termini(aa_slice, len_usize, termini))
            && ctx.motif_preds.iter().all(|(pat, pol)| {
                pol.apply(pat.is_match_packed_with_termini(aa_slice, len, termini))
            })
    }
}
