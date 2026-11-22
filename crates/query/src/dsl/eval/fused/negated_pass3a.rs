//! Cost-based `ComplementPositive` anti-join planner and evaluator for negated Pass 3A
//! `PrositeMotif` and `TerminalWindowPredicate` predicates (`pvault_query::dsl::eval::fused::negated_pass3a`).

use std::borrow::Cow;

use pvault_core::biophysics::{CompiledBiophysPredicate, TerminusKind, TopologyComponentMask};
use pvault_core::column_stats::VaultColumnStats;
use pvault_core::types::SeqLenInterval;
use pvault_storage::backend::VaultStorage;
use pvault_storage::config::QueryBudgetScope;
use pvault_storage::format::PinnedIndexView;
use roaring::RoaringBitmap;

use super::motif_eval::{
    ActiveDecodeRefinement, ExactMemberPass3ASpec, ExactMotifScanScope, Pass3ALenGate,
    Pass3ARefinementSpec, PositivePreGateOutcome, active_exact_scan_candidate_budgets,
};
use super::plan::{
    CorrelationGroup, SYNTHETIC_MOTIF_SOA_MAX_SURVIVAL_PERMILLE, TopologyBoundContext,
    combine_damped_correlation_groups, compile_biophys_and_motif_bounds_with_len,
    is_stats_populated_for_metric,
};
use crate::dsl::ast::{PredicatePolarity, TerminalWindowPredicate};
use crate::dsl::eval::context::{DslEval, DslVaultEnv};
use crate::prosite::{PrositePattern, pattern_uses_syncmer_shortlist_o1};
use crate::reader::{TerminiScanFilter, TerminusBound};

/// Minimum total candidate count to trigger non-budget cost-based `ComplementPositive` anti-join.
pub(crate) const COMPLEMENT_MIN_CANDIDATES: u64 = 32_768;

/// Minimum Range-A delta candidate count to trigger non-budget cost-based `ComplementPositive` anti-join.
pub(crate) const COMPLEMENT_MIN_DELTA_CANDIDATES: u64 = 16_384;

/// Maximum positive pre-filter survival fraction (in permille, `250` = `25%`) for non-budget
/// Sharp Pruning `ComplementPositive` anti-join (both per-predicate and aggregate).
pub(crate) const COMPLEMENT_MAX_SURVIVAL_PERMILLE: u16 = 250;

/// Conservative Stage-1 `SyncmerIndex` survival permille (`63‰` ≈ `1/16`, `INV-MOTIF-SYNCMER-SELECTIVITY-BAILOUT-7`).
const SYNCMER_STAGE1_SURVIVAL_PERMILLE: u64 = 63;

/// Physical execution strategy for a negated Pass 3A `PrositeMotif` (`PredicatePolarity::Negated`)
/// or negated `TerminalWindowPredicate` (`tp.polarity.is_negated()`)
/// (`Option<NegatedPass3AStrategy>` is 1 byte).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum NegatedPass3AStrategy {
    /// Evaluate the negated predicate inline inside the fused exact-member decode pass over `C`.
    InlineFilter = 1,
    /// Evaluate the positive predicate `P` over `C` (leveraging `P`'s hoisted `Section 6` terminus
    /// bit-planes, synthetic `SoaBiophysView` bounds, sequence-length bounds, and Stage-1
    /// `SyncmerIndex` shortlist) and compute the set difference `C \ eval(C ∧ P)`.
    ComplementPositive = 2,
}

const _: () = assert!(core::mem::size_of::<Option<NegatedPass3AStrategy>>() == 1);

/// Per-predicate plan classification for a negated Pass 3A predicate (`Option<T>` is 1 byte).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum NegatedPass3APlanDecision {
    /// Positive form `P`'s pre-filters contradict vault stats or already-enforced outer bounds
    /// (`eval(C ∧ P) == ∅`), so `¬P` is unconditionally satisfied on `C` in $O(1)$.
    TautologyEmptyPositive = 1,
    /// Evaluate inline inside the fused Pass 3A decode pass over `C`.
    InlineFilter = 2,
    /// Peel via positive evaluation + anti-join subtraction `C \ eval(C ∧ P)`.
    ComplementPositive = 3,
}

const _: () = assert!(core::mem::size_of::<Option<NegatedPass3APlanDecision>>() == 1);

/// Controls whether `prefilter_soa_biophys_and_len_bounds` enforces lower sequence-length bounds
/// (`min_len > 1`) in addition to upper bounds and topology/MW gates (`Option<T>` is 1 byte).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum LenPreGateMode {
    /// Default Pass 3A behavior: enforce `seq_len_bounds` only for upper bounds, topology sentinels,
    /// or `Exact`-mode MW bounds.
    UpperOrTopologyOnly = 1,
    /// Enforce any non-trivial `[min_len, max_len]` interval (`min > 1 || has_upper_bound`) in
    /// `SoaBiophysScanConfig` prior to `enforce_exact_scan_candidate_budget`.
    FullInterval = 2,
}

const _: () = assert!(core::mem::size_of::<Option<LenPreGateMode>>() == 1);

/// Already-enforced outer conjunction bounds propagated into Pass 3A so negated pre-filter
/// profiling credits strictly net-new selectivity and detects $O(1)$ tautologies.
#[derive(Copy, Clone, Debug, Default)]
pub(crate) struct Pass3AOuterContext<'a> {
    pub(crate) termini: TerminiScanFilter,
    pub(crate) len_bounds: Option<SeqLenInterval>,
    pub(crate) topology_mask: Option<TopologyComponentMask>,
    pub(crate) compiled_biophys: &'a [CompiledBiophysPredicate],
}

impl Pass3AOuterContext<'_> {
    pub(crate) const EMPTY: Self = Self {
        termini: TerminiScanFilter::FULL,
        len_bounds: None,
        topology_mask: None,
        compiled_biophys: &[],
    };
}

/// Unified handle to a negated Pass 3A predicate (`Motif` or `TerminalWindow`).
#[derive(Copy, Clone, Debug)]
pub(crate) enum NegatedPass3APred<'a> {
    Motif(&'a PrositePattern),
    Terminal(&'a TerminalWindowPredicate),
}

/// Snapshot of active candidate counts and cumulative `QueryBudgetScope` headroom.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct CandidateBudgetSnapshot {
    pub(crate) cand_total: u64,
    pub(crate) cand_delta: u64,
    pub(crate) cand_singletons: u64,
    pub(crate) spent_total: u64,
    pub(crate) spent_delta: u64,
    pub(crate) max_total: u64,
    pub(crate) max_delta: u64,
}

impl CandidateBudgetSnapshot {
    #[inline]
    pub(crate) const fn exceeds_remaining_budget(self) -> bool {
        self.spent_total.saturating_add(self.cand_total) > self.max_total
            || self.spent_delta.saturating_add(self.cand_delta) > self.max_delta
    }

    #[inline]
    pub(crate) const fn exceeds_delta_budget(self) -> bool {
        self.spent_delta.saturating_add(self.cand_delta) > self.max_delta
    }

    #[inline]
    pub(crate) const fn meets_sharp_pruning_size(self) -> bool {
        self.cand_total >= COMPLEMENT_MIN_CANDIDATES
            || self.cand_delta >= COMPLEMENT_MIN_DELTA_CANDIDATES
    }

    #[inline]
    pub(crate) const fn remaining_budget(self) -> (u64, u64) {
        (
            self.max_total.saturating_sub(self.spent_total),
            self.max_delta.saturating_sub(self.spent_delta),
        )
    }

    pub(crate) fn capture(
        running_base: &RunningBase<'_>,
        view: &PinnedIndexView<'_>,
        scope: ExactMotifScanScope,
        multi_end_u32: u32,
    ) -> Self {
        let (cand_total, cand_delta) = running_base.cardinalities(view, scope, multi_end_u32);
        let cand_singletons = if scope.only_centroids {
            cand_total
        } else {
            cand_total.saturating_sub(cand_delta)
        };
        let (max_total, max_delta) = active_exact_scan_candidate_budgets();
        let (spent_total, spent_delta) = QueryBudgetScope::accumulate_exact_scan_candidates(0, 0);
        Self {
            cand_total,
            cand_delta,
            cand_singletons,
            spent_total,
            spent_delta,
            max_total,
            max_delta,
        }
    }
}

/// Strictly net-new cheap pre-filters unlocked by the positive form `P` of a negated Pass 3A predicate.
#[derive(Clone, Debug)]
pub(crate) struct PositivePrefilterProfile {
    pub(crate) compiled_biophys: Vec<CompiledBiophysPredicate>,
    pub(crate) seq_len_bounds: Option<SeqLenInterval>,
    pub(crate) has_net_new_len_bound: bool,
    pub(crate) is_positive_impossible: bool,
    pub(crate) has_non_trivial_prefilter: bool,
    pub(crate) est_survival_permille: u16,
}

impl PositivePrefilterProfile {
    const IMPOSSIBLE: Self = Self {
        compiled_biophys: Vec::new(),
        seq_len_bounds: None,
        has_net_new_len_bound: false,
        is_positive_impossible: true,
        has_non_trivial_prefilter: false,
        est_survival_permille: 0,
    };

    #[inline]
    pub(super) fn len_gate(&self) -> Pass3ALenGate {
        let mode = if self.has_net_new_len_bound
            || self
                .seq_len_bounds
                .is_some_and(SeqLenInterval::has_upper_bound)
        {
            LenPreGateMode::FullInterval
        } else {
            LenPreGateMode::UpperOrTopologyOnly
        };
        Pass3ALenGate {
            bounds: self.seq_len_bounds,
            mode,
        }
    }
}

/// Deferred candidate universe base avoiding eager `full_universe_bitmap()` / centroid materialization
/// until a non-empty `pos_hits` must be subtracted or the final bitmap is returned.
pub(crate) enum RunningBase<'b> {
    UnfilteredUniverse,
    Explicit(Cow<'b, RoaringBitmap>),
}

impl<'b> RunningBase<'b> {
    #[inline]
    pub(crate) fn as_candidates(&self) -> Option<&RoaringBitmap> {
        match self {
            Self::UnfilteredUniverse => None,
            Self::Explicit(bm) => Some(bm.as_ref()),
        }
    }

    #[inline]
    pub(crate) fn cardinalities(
        &self,
        view: &PinnedIndexView<'_>,
        scope: ExactMotifScanScope,
        multi_end_u32: u32,
    ) -> (u64, u64) {
        match self {
            Self::UnfilteredUniverse => {
                if scope.only_centroids {
                    (view.num_clusters() as u64, 0)
                } else {
                    let total = view.header().num_seqs;
                    (total, view.header().multi_member_seq_end.min(total))
                }
            }
            Self::Explicit(bm) => {
                let total = bm.len();
                let delta = if scope.only_centroids {
                    0
                } else {
                    bm.range_cardinality(0..multi_end_u32)
                };
                (total, delta)
            }
        }
    }

    pub(crate) fn into_cow<S: VaultStorage, E: DslVaultEnv<S> + ?Sized>(
        self,
        eval: &DslEval<'_, S, E>,
        scope: ExactMotifScanScope,
    ) -> Cow<'b, RoaringBitmap> {
        match self {
            Self::UnfilteredUniverse => Cow::Owned(eval.materialize_unfiltered_base(scope)),
            Self::Explicit(bm) => bm,
        }
    }

    pub(crate) fn into_owned<S: VaultStorage, E: DslVaultEnv<S> + ?Sized>(
        self,
        eval: &DslEval<'_, S, E>,
        scope: ExactMotifScanScope,
    ) -> RoaringBitmap {
        match self {
            Self::UnfilteredUniverse => eval.materialize_unfiltered_base(scope),
            Self::Explicit(bm) => bm.into_owned(),
        }
    }

    /// Subtracts `pos_hits` from `self`, returning `false` iff the resulting set is empty.
    pub(crate) fn subtract_hits<S: VaultStorage, E: DslVaultEnv<S> + ?Sized>(
        &mut self,
        eval: &DslEval<'_, S, E>,
        scope: ExactMotifScanScope,
        pos_hits: &RoaringBitmap,
        precomputed_cluster_count: &mut Option<u64>,
    ) -> bool {
        if pos_hits.is_empty() {
            return true;
        }
        *precomputed_cluster_count = None;
        let mut owned = match core::mem::replace(self, Self::UnfilteredUniverse) {
            Self::UnfilteredUniverse => eval.materialize_unfiltered_base(scope),
            Self::Explicit(bm) => bm.into_owned(),
        };
        owned -= pos_hits;
        if owned.is_empty() {
            *precomputed_cluster_count = Some(0);
            *self = Self::Explicit(Cow::Owned(owned));
            return false;
        }
        *self = Self::Explicit(Cow::Owned(owned));
        true
    }
}

/// Outcome returned from [`DslEval::try_peel_negated_pass3a`].
pub(crate) enum NegatedPass3APeelOutcome<'a, 'b> {
    /// All Pass 3A work finished cleanly (zero remaining inline predicates, topology sentinels,
    /// or float decode refinements).
    Completed(RoaringBitmap),
    /// All motif and terminal predicates were resolved via `ComplementPositive` / $O(1)$ tautology
    /// elision; caller should proceed into `partition_decode_candidates` with empty motif/terminal slices.
    ContinueAfterAllPeeled { active_base: Cow<'b, RoaringBitmap> },
    /// No predicates were peeled or elided; caller should continue inline with original `spec`.
    ContinueInlineUnchanged { running_base: RunningBase<'b> },
    /// Some predicates were peeled or elided (or a guarded peel aborted and fell back to inline);
    /// caller should continue inline with the remaining `rem_motifs` and `rem_terminals`.
    ContinueInlineFiltered {
        running_base: RunningBase<'b>,
        rem_motifs: Vec<(&'a PrositePattern, PredicatePolarity)>,
        rem_terminals: Vec<&'a TerminalWindowPredicate>,
    },
}

/// Pure cost-model decision for a single non-contradictory negated Pass 3A predicate
/// (`INV-NEG3A-COST-TRIGGER-2`).
#[inline]
#[must_use]
pub(crate) const fn choose_negated_pass3a_strategy(
    profile: &PositivePrefilterProfile,
    snap: CandidateBudgetSnapshot,
) -> NegatedPass3AStrategy {
    if !profile.has_non_trivial_prefilter {
        return NegatedPass3AStrategy::InlineFilter;
    }
    if snap.exceeds_remaining_budget() {
        return NegatedPass3AStrategy::ComplementPositive;
    }
    if snap.meets_sharp_pruning_size()
        && profile.est_survival_permille <= COMPLEMENT_MAX_SURVIVAL_PERMILLE
    {
        return NegatedPass3AStrategy::ComplementPositive;
    }
    NegatedPass3AStrategy::InlineFilter
}

/// Classifies a single negated Pass 3A predicate into `TautologyEmptyPositive`, `InlineFilter`,
/// or `ComplementPositive`.
#[inline]
#[must_use]
pub(crate) const fn classify_negated_pass3a_decision(
    profile: &PositivePrefilterProfile,
    snap: CandidateBudgetSnapshot,
) -> NegatedPass3APlanDecision {
    if profile.is_positive_impossible {
        return NegatedPass3APlanDecision::TautologyEmptyPositive;
    }
    match choose_negated_pass3a_strategy(profile, snap) {
        NegatedPass3AStrategy::InlineFilter => NegatedPass3APlanDecision::InlineFilter,
        NegatedPass3AStrategy::ComplementPositive => NegatedPass3APlanDecision::ComplementPositive,
    }
}

/// Evaluates whether a set of `ComplementPositive` survival estimates satisfies the multi-predicate
/// aggregate Sharp Pruning cap when `!snap.exceeds_remaining_budget()`.
#[must_use]
pub(crate) fn aggregate_sharp_pruning_allowed(
    survivals_permille: &[u16],
    snap: CandidateBudgetSnapshot,
) -> bool {
    if snap.exceeds_remaining_budget() {
        return true;
    }
    if survivals_permille.is_empty() {
        return false;
    }
    let agg_pm: u32 = survivals_permille.iter().map(|&pm| u32::from(pm)).sum();
    if agg_pm > u32::from(COMPLEMENT_MAX_SURVIVAL_PERMILLE) {
        return false;
    }
    let (rem_total, rem_delta) = snap.remaining_budget();
    let agg_pm_u128 = u128::from(agg_pm);
    #[expect(
        clippy::cast_possible_truncation,
        reason = "agg_pm <= 250 guarantees ceil(cand * agg_pm / 1000) <= cand, fitting in u64"
    )]
    let est_total = (u128::from(snap.cand_total) * agg_pm_u128).div_ceil(1000) as u64;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "agg_pm <= 250 guarantees ceil(cand_delta * agg_pm / 1000) <= cand_delta, fitting in u64"
    )]
    let est_delta = (u128::from(snap.cand_delta) * agg_pm_u128).div_ceil(1000) as u64;
    est_total <= rem_total && est_delta <= rem_delta
}

#[inline]
fn conditional_permille(joint_pm: u16, outer_pm: u16) -> u16 {
    if joint_pm == 0 {
        return 0;
    }
    let num = u32::from(joint_pm) * 1000;
    let den = u32::from(outer_pm.max(1));
    let q = num.div_ceil(den).min(1000) as u16;
    q.max(1)
}

#[derive(Copy, Clone)]
struct ProfileVaultCtx<'a> {
    view: &'a PinnedIndexView<'a>,
    stats: &'a VaultColumnStats,
    curated_signal_peptide: bool,
    outer_ctx: Pass3AOuterContext<'a>,
}

fn eval_net_termini(
    req_n: bool,
    req_c: bool,
    ctx: ProfileVaultCtx<'_>,
    termini_group: &mut Vec<u16>,
) -> Result<bool, ()> {
    if !req_n && !req_c {
        return Ok(false);
    }
    if ctx.view.soa_biophys().is_none() {
        return Err(());
    }
    let total_seqs = ctx.view.header().num_seqs;
    let mut raw = TerminiScanFilter::FULL;
    if req_n {
        raw = raw.require_n_intact(true);
    }
    if req_c {
        raw = raw.require_c_intact(true);
    }
    let enforced = ctx.outer_ctx.termini;
    let combined = enforced.intersect(raw);
    if combined.is_empty() || combined.is_impossible_for_vault(ctx.stats, total_seqs) {
        return Err(());
    }
    let mut net = TerminiScanFilter::FULL;
    if req_n && enforced.n_term != TerminusBound::Intact {
        net = net.require_n_intact(true);
    }
    if req_c && enforced.c_term != TerminusBound::Intact {
        net = net.require_c_intact(true);
    }
    let eff = net.simplify_with_vault_stats(ctx.stats, total_seqs);
    if !eff.is_active() {
        return Ok(false);
    }
    let (eff_n, eff_c) = eff.as_reqs();
    if let Some(want_n) = eff_n {
        termini_group.push(ctx.stats.estimate_intact_n_term_survival_permille(want_n));
    }
    if let Some(want_c) = eff_c {
        termini_group.push(ctx.stats.estimate_intact_c_term_survival_permille(want_c));
    }
    Ok(true)
}

fn eval_net_len_bounds(
    p_len_opt: Option<SeqLenInterval>,
    ctx: ProfileVaultCtx<'_>,
    len_group: &mut Vec<u16>,
) -> Result<(Option<SeqLenInterval>, bool), ()> {
    let Some(p_iv) = p_len_opt else {
        return Ok((None, false));
    };
    let outer_len = ctx.outer_ctx.len_bounds;
    let eff_iv = if let Some(outer_iv) = outer_len {
        let Some(inter) = outer_iv.intersect(p_iv) else {
            return Err(());
        };
        if inter == outer_iv {
            return Ok((Some(p_iv), false));
        }
        inter
    } else {
        if p_iv.min() <= 1 && !p_iv.has_upper_bound() {
            return Ok((Some(p_iv), false));
        }
        p_iv
    };
    if ctx.view.soa_biophys().is_none() {
        return Ok((Some(p_iv), false));
    }
    let cond_pm = if ctx.stats.seq_len_cdf.sample_count() > 0 {
        let joint = ctx.stats.estimate_seq_len_survival_permille(eff_iv);
        let pm = match outer_len {
            Some(outer_iv) => {
                let outer_pm = ctx.stats.estimate_seq_len_survival_permille(outer_iv);
                conditional_permille(joint, outer_pm)
            }
            None => joint,
        };
        if pm > SYNTHETIC_MOTIF_SOA_MAX_SURVIVAL_PERMILLE {
            return Ok((Some(p_iv), false));
        }
        pm
    } else {
        500
    };
    len_group.push(cond_pm);
    Ok((Some(p_iv), true))
}

fn normalize_synthesized_biophys_predicate(
    cp: CompiledBiophysPredicate,
    outer_ctx: Pass3AOuterContext<'_>,
    stats: &VaultColumnStats,
) -> Result<Option<(CompiledBiophysPredicate, u16)>, ()> {
    if cp.active_quantized_bins() == 0 {
        return Err(());
    }
    if cp.is_always_true() {
        return Ok(None);
    }
    if let Some(m_mask) = cp.topology_mask() {
        return normalize_topology_predicate(cp, m_mask, outer_ctx, stats);
    }
    if let Some(p_lut) = cp.lut256() {
        return normalize_u8_lut_predicate(cp, p_lut, outer_ctx, stats);
    }
    let pm = cp.est_survival_permille(Some(stats));
    if is_stats_populated_for_metric(&cp, Some(stats))
        && pm > SYNTHETIC_MOTIF_SOA_MAX_SURVIVAL_PERMILLE
    {
        return Ok(None);
    }
    Ok(Some((cp, pm)))
}

fn normalize_topology_predicate(
    cp: CompiledBiophysPredicate,
    m_mask: TopologyComponentMask,
    outer_ctx: Pass3AOuterContext<'_>,
    stats: &VaultColumnStats,
) -> Result<Option<(CompiledBiophysPredicate, u16)>, ()> {
    let mut outer_mask = outer_ctx.topology_mask;
    for outer_cp in outer_ctx.compiled_biophys {
        if let Some(om) = outer_cp.topology_mask() {
            outer_mask = Some(outer_mask.map_or(om, |acc| acc.intersect(om)));
        }
    }
    let (eff_cp, cond_pm) = if let Some(om) = outer_mask {
        let combined = om.intersect(m_mask);
        let combined_cp = CompiledBiophysPredicate::from_topology_mask(combined);
        if combined_cp.active_quantized_bins() == 0 {
            return Err(());
        }
        if combined == om {
            return Ok(None);
        }
        let outer_cp = CompiledBiophysPredicate::from_topology_mask(om);
        let pm = conditional_permille(
            combined_cp.est_survival_permille(Some(stats)),
            outer_cp.est_survival_permille(Some(stats)),
        );
        (combined_cp, pm)
    } else {
        let pm = cp.est_survival_permille(Some(stats));
        (cp, pm)
    };
    if is_stats_populated_for_metric(&eff_cp, Some(stats))
        && cond_pm > SYNTHETIC_MOTIF_SOA_MAX_SURVIVAL_PERMILLE
    {
        return Ok(None);
    }
    Ok(Some((eff_cp, cond_pm)))
}

fn normalize_u8_lut_predicate(
    cp: CompiledBiophysPredicate,
    p_lut: [u64; 4],
    outer_ctx: Pass3AOuterContext<'_>,
    stats: &VaultColumnStats,
) -> Result<Option<(CompiledBiophysPredicate, u16)>, ()> {
    let metric = cp.metric();
    let col_id = cp.soa_column_id();
    let mut outer_lut = [u64::MAX; 4];
    let mut has_outer = false;
    for outer_cp in outer_ctx.compiled_biophys {
        if outer_cp.soa_column_id() == col_id
            && let Some(o_lut) = outer_cp.lut256()
        {
            for w in 0..4 {
                outer_lut[w] &= o_lut[w];
            }
            has_outer = true;
        }
    }
    let (eff_cp, cond_pm) = if has_outer {
        let outer_cp = CompiledBiophysPredicate::from_u8_lut(metric, outer_lut);
        let Some(norm_outer_lut) = outer_cp.lut256() else {
            return Ok(None);
        };
        let combined_lut = [
            norm_outer_lut[0] & p_lut[0],
            norm_outer_lut[1] & p_lut[1],
            norm_outer_lut[2] & p_lut[2],
            norm_outer_lut[3] & p_lut[3],
        ];
        let combined_cp = CompiledBiophysPredicate::from_u8_lut(metric, combined_lut);
        if combined_cp.active_quantized_bins() == 0 {
            return Err(());
        }
        if combined_cp.lut256() == Some(norm_outer_lut) {
            return Ok(None);
        }
        let pm = if is_stats_populated_for_metric(&combined_cp, Some(stats)) {
            conditional_permille(
                combined_cp.est_survival_permille(Some(stats)),
                outer_cp.est_survival_permille(Some(stats)),
            )
        } else {
            conditional_permille(
                combined_cp.active_quantized_bins(),
                outer_cp.active_quantized_bins(),
            )
        };
        (combined_cp, pm)
    } else {
        let pm = cp.est_survival_permille(Some(stats));
        (cp, pm)
    };
    if is_stats_populated_for_metric(&eff_cp, Some(stats))
        && cond_pm > SYNTHETIC_MOTIF_SOA_MAX_SURVIVAL_PERMILLE
    {
        return Ok(None);
    }
    Ok(Some((eff_cp, cond_pm)))
}

fn collect_net_synthesized_biophys(
    pred: NegatedPass3APred<'_>,
    ctx: ProfileVaultCtx<'_>,
    groups: &mut [Vec<u16>; CorrelationGroup::COUNT],
) -> Result<Vec<CompiledBiophysPredicate>, ()> {
    if ctx.view.soa_biophys().is_none() {
        return Ok(Vec::new());
    }
    let outer_max_len = ctx
        .outer_ctx
        .len_bounds
        .map(SeqLenInterval::max)
        .filter(|&hi| hi < u16::MAX);
    let topo_ctx = TopologyBoundContext {
        user_topology_mask: None,
        n_term_non_intact: ctx.outer_ctx.termini.n_term.as_req_opt() == Some(false),
        curated_signal_peptide: ctx.curated_signal_peptide,
    };
    let raw_compiled = match pred {
        NegatedPass3APred::Motif(pat) => compile_biophys_and_motif_bounds_with_len(
            &[],
            &[(pat, PredicatePolarity::Positive)],
            &[],
            outer_max_len,
            topo_ctx,
            Some(ctx.stats),
        ),
        NegatedPass3APred::Terminal(tp) => {
            let mut pos_tp = tp.clone();
            pos_tp.polarity = PredicatePolarity::Positive;
            compile_biophys_and_motif_bounds_with_len(
                &[],
                &[],
                &[&pos_tp],
                outer_max_len,
                topo_ctx,
                Some(ctx.stats),
            )
        }
    };
    let mut compiled = Vec::with_capacity(raw_compiled.len());
    for cp in raw_compiled {
        if let Some((norm_cp, cond_pm)) =
            normalize_synthesized_biophys_predicate(cp, ctx.outer_ctx, ctx.stats)?
        {
            let g = CorrelationGroup::of_metric(norm_cp.metric()) as usize;
            groups[g].push(cond_pm);
            compiled.push(norm_cp);
        }
    }
    Ok(compiled)
}

fn combine_soa_and_syncmer_survival(
    soa_pm: u16,
    has_soa_or_term_or_len: bool,
    uses_stage1_syncmer: bool,
    snap: CandidateBudgetSnapshot,
) -> u16 {
    if !uses_stage1_syncmer || snap.cand_total == 0 {
        return soa_pm;
    }
    let syncmer_pm = if snap.cand_delta == 0 {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "SYNCMER_STAGE1_SURVIVAL_PERMILLE = 63 fits in u16"
        )]
        {
            SYNCMER_STAGE1_SURVIVAL_PERMILLE as u16
        }
    } else {
        let eff_singletons = (u128::from(snap.cand_singletons)
            * u128::from(SYNCMER_STAGE1_SURVIVAL_PERMILLE))
        .div_ceil(1000);
        let eff_total = u128::from(snap.cand_delta) + eff_singletons;
        let pm = ((eff_total * 1000).div_ceil(u128::from(snap.cand_total))).min(1000) as u16;
        pm.max(1)
    };
    if has_soa_or_term_or_len {
        let combined = (u32::from(soa_pm) * u32::from(syncmer_pm)).div_ceil(1000);
        combined.clamp(1, 1000) as u16
    } else {
        syncmer_pm
    }
}

/// Computes the strictly net-new [`PositivePrefilterProfile`] for a negated Pass 3A predicate.
#[must_use]
pub(crate) fn build_positive_prefilter_profile(
    pred: NegatedPass3APred<'_>,
    view: &PinnedIndexView<'_>,
    stats: &VaultColumnStats,
    curated_signal_peptide: bool,
    outer_ctx: Pass3AOuterContext<'_>,
    snap: CandidateBudgetSnapshot,
) -> PositivePrefilterProfile {
    let ctx = ProfileVaultCtx {
        view,
        stats,
        curated_signal_peptide,
        outer_ctx,
    };
    let (req_n, req_c) = match pred {
        NegatedPass3APred::Motif(pat) => pat.required_termini_for_any_branch(),
        NegatedPass3APred::Terminal(tp) => match tp.terminus {
            TerminusKind::NTerm => (true, false),
            TerminusKind::CTerm => (false, true),
        },
    };
    let mut groups: [Vec<u16>; CorrelationGroup::COUNT] = Default::default();
    let Ok(has_net_termini) = eval_net_termini(
        req_n,
        req_c,
        ctx,
        &mut groups[CorrelationGroup::Termini as usize],
    ) else {
        return PositivePrefilterProfile::IMPOSSIBLE;
    };

    let p_len_opt = match pred {
        NegatedPass3APred::Motif(pat) => {
            let cb = pat.composition_bounds();
            let max_l = cb.max_len.unwrap_or(u16::MAX);
            (cb.min_len > 1 || cb.max_len.is_some())
                .then(|| SeqLenInterval::try_new(cb.min_len, max_l))
                .flatten()
        }
        NegatedPass3APred::Terminal(_) => None,
    };
    let Ok((seq_len_bounds, has_net_new_len_bound)) = eval_net_len_bounds(
        p_len_opt,
        ctx,
        &mut groups[CorrelationGroup::LengthMass as usize],
    ) else {
        return PositivePrefilterProfile::IMPOSSIBLE;
    };

    let Ok(compiled_biophys) = collect_net_synthesized_biophys(pred, ctx, &mut groups) else {
        return PositivePrefilterProfile::IMPOSSIBLE;
    };

    let has_soa_or_term_or_len =
        has_net_termini || has_net_new_len_bound || !compiled_biophys.is_empty();
    let uses_stage1_syncmer = match pred {
        NegatedPass3APred::Motif(pat) => {
            (snap.cand_delta == 0 || snap.cand_singletons > 0)
                && pattern_uses_syncmer_shortlist_o1(view, pat)
        }
        NegatedPass3APred::Terminal(_) => false,
    };
    let syncmer_feasible = uses_stage1_syncmer && !snap.exceeds_delta_budget();
    let has_non_trivial_prefilter = has_soa_or_term_or_len || syncmer_feasible;
    if !has_non_trivial_prefilter {
        return PositivePrefilterProfile {
            compiled_biophys,
            seq_len_bounds,
            has_net_new_len_bound,
            is_positive_impossible: false,
            has_non_trivial_prefilter: false,
            est_survival_permille: 1000,
        };
    }

    let soa_pm = if has_soa_or_term_or_len {
        combine_damped_correlation_groups(&mut groups)
    } else {
        1000
    };
    let est_survival_permille =
        combine_soa_and_syncmer_survival(soa_pm, has_soa_or_term_or_len, uses_stage1_syncmer, snap);

    PositivePrefilterProfile {
        compiled_biophys,
        seq_len_bounds,
        has_net_new_len_bound,
        is_positive_impossible: false,
        has_non_trivial_prefilter: true,
        est_survival_permille,
    }
}

struct PlannedNegatedEntry<'a> {
    pred: NegatedPass3APred<'a>,
    profile: PositivePrefilterProfile,
    decision: NegatedPass3APlanDecision,
}

#[derive(Copy, Clone)]
struct GuardedPeelBudget {
    rem_total: u64,
    rem_delta: u64,
    peel_spent_total: u64,
    peel_spent_delta: u64,
}

impl GuardedPeelBudget {
    #[inline]
    const fn new(snap: CandidateBudgetSnapshot) -> Self {
        let (rem_total, rem_delta) = snap.remaining_budget();
        Self {
            rem_total,
            rem_delta,
            peel_spent_total: 0,
            peel_spent_delta: 0,
        }
    }

    #[inline]
    const fn allows(self, pos: (u64, u64), running: (u64, u64), has_subsequent_work: bool) -> bool {
        let (fb_total, fb_delta) = if has_subsequent_work { running } else { (0, 0) };
        let headroom_ok = self
            .peel_spent_total
            .saturating_add(pos.0)
            .saturating_add(fb_total)
            <= self.rem_total
            && self
                .peel_spent_delta
                .saturating_add(pos.1)
                .saturating_add(fb_delta)
                <= self.rem_delta;
        if !headroom_ok {
            return false;
        }
        if has_subsequent_work {
            pos.0 <= running.0 / 4 && pos.1 <= running.1 / 4
        } else {
            true
        }
    }

    #[inline]
    fn record_spent(&mut self, pos: (u64, u64)) {
        self.peel_spent_total = self.peel_spent_total.saturating_add(pos.0);
        self.peel_spent_delta = self.peel_spent_delta.saturating_add(pos.1);
    }
}

#[derive(Copy, Clone)]
struct GuardedPeelStepCtx {
    running_counts: (u64, u64),
    has_subsequent_work: bool,
    multi_end_u32: u32,
}

fn collect_remaining_preds<'a>(
    spec: ExactMemberPass3ASpec<'a>,
    kept_negated: &[PlannedNegatedEntry<'a>],
) -> (
    Vec<(&'a PrositePattern, PredicatePolarity)>,
    Vec<&'a TerminalWindowPredicate>,
) {
    let mut rem_motifs = Vec::with_capacity(spec.motif_preds.len());
    for &(pat, pol) in spec.motif_preds {
        if matches!(pol, PredicatePolarity::Positive) {
            rem_motifs.push((pat, pol));
        }
    }
    let mut rem_terminals = Vec::with_capacity(spec.terminal_preds.len());
    for &tp in spec.terminal_preds {
        if tp.polarity.is_positive() {
            rem_terminals.push(tp);
        }
    }
    for entry in kept_negated {
        match entry.pred {
            NegatedPass3APred::Motif(pat) => rem_motifs.push((pat, PredicatePolarity::Negated)),
            NegatedPass3APred::Terminal(tp) => rem_terminals.push(tp),
        }
    }
    (rem_motifs, rem_terminals)
}

fn plan_negated_entries<'a>(
    spec: ExactMemberPass3ASpec<'a>,
    ctx: ProfileVaultCtx<'_>,
    snap: CandidateBudgetSnapshot,
) -> (Vec<PlannedNegatedEntry<'a>>, bool) {
    let mut planned = Vec::with_capacity(spec.motif_preds.len() + spec.terminal_preds.len());
    let mut any_tautology = false;
    let negated_iter = spec
        .motif_preds
        .iter()
        .filter(|&&(_, pol)| matches!(pol, PredicatePolarity::Negated))
        .map(|&(pat, _)| NegatedPass3APred::Motif(pat))
        .chain(
            spec.terminal_preds
                .iter()
                .filter(|tp| tp.polarity.is_negated())
                .map(|&tp| NegatedPass3APred::Terminal(tp)),
        );
    for pred in negated_iter {
        let profile = build_positive_prefilter_profile(
            pred,
            ctx.view,
            ctx.stats,
            ctx.curated_signal_peptide,
            ctx.outer_ctx,
            snap,
        );
        let decision = classify_negated_pass3a_decision(&profile, snap);
        if decision == NegatedPass3APlanDecision::TautologyEmptyPositive {
            any_tautology = true;
        } else {
            planned.push(PlannedNegatedEntry {
                pred,
                profile,
                decision,
            });
        }
    }
    (planned, any_tautology)
}

impl<'e, S: VaultStorage, E: DslVaultEnv<S> + ?Sized> DslEval<'e, S, E> {
    /// Plans and (when dominant and cost-justified) executes `ComplementPositive` anti-joins
    /// for negated Pass 3A `PrositeMotif` and `TerminalWindowPredicate` predicates.
    pub(super) fn try_peel_negated_pass3a<'a, 'b>(
        &self,
        mut running_base: RunningBase<'b>,
        spec: ExactMemberPass3ASpec<'a>,
        outer_ctx: Pass3AOuterContext<'_>,
        has_post_peel_decode_work: bool,
        precomputed_cluster_count: &mut Option<u64>,
    ) -> anyhow::Result<NegatedPass3APeelOutcome<'a, 'b>>
    where
        'e: 'b,
    {
        let reader = self.reader();
        let view = reader.index_view();
        let multi_end_u32 = u32::try_from(view.header().multi_member_seq_end).unwrap_or(u32::MAX);

        if matches!(running_base, RunningBase::UnfilteredUniverse)
            && let Some(umask) = self.universe_mask()
        {
            running_base = if spec.scope.only_centroids {
                RunningBase::Explicit(Cow::Owned(self.materialize_unfiltered_base(spec.scope)))
            } else {
                RunningBase::Explicit(Cow::Borrowed(umask))
            };
        }
        if matches!(&running_base, RunningBase::Explicit(bm) if bm.is_empty()) {
            *precomputed_cluster_count = Some(0);
            return Ok(NegatedPass3APeelOutcome::Completed(RoaringBitmap::new()));
        }

        let snap =
            CandidateBudgetSnapshot::capture(&running_base, &view, spec.scope, multi_end_u32);
        let has_positive_motif_or_term = spec
            .motif_preds
            .iter()
            .any(|&(_, pol)| matches!(pol, PredicatePolarity::Positive))
            || spec
                .terminal_preds
                .iter()
                .any(|tp| tp.polarity.is_positive());

        let profile_ctx = ProfileVaultCtx {
            view: &view,
            stats: reader.column_stats(),
            curated_signal_peptide: reader.has_curated_signal_peptide(),
            outer_ctx,
        };
        let (mut planned, any_tautology) = plan_negated_entries(spec, profile_ctx, snap);

        if planned.is_empty() && !has_positive_motif_or_term {
            return Ok(self.finish_all_negated_peeled(
                running_base,
                spec.scope,
                has_post_peel_decode_work,
            ));
        }

        let all_complement = !has_positive_motif_or_term
            && planned
                .iter()
                .all(|e| e.decision == NegatedPass3APlanDecision::ComplementPositive);
        let survivals: Vec<u16> = planned
            .iter()
            .map(|e| e.profile.est_survival_permille)
            .collect();
        if !all_complement || !aggregate_sharp_pruning_allowed(&survivals, snap) {
            if !any_tautology {
                return Ok(NegatedPass3APeelOutcome::ContinueInlineUnchanged { running_base });
            }
            let (rem_motifs, rem_terminals) = collect_remaining_preds(spec, &planned);
            return Ok(NegatedPass3APeelOutcome::ContinueInlineFiltered {
                running_base,
                rem_motifs,
                rem_terminals,
            });
        }

        planned.sort_by_key(|e| {
            (
                e.profile.est_survival_permille,
                matches!(e.pred, NegatedPass3APred::Terminal(_)),
            )
        });

        let use_cardinality_guard =
            !snap.exceeds_remaining_budget() && (planned.len() > 1 || has_post_peel_decode_work);
        if use_cardinality_guard {
            self.execute_guarded_complement_peels(
                running_base,
                spec,
                &planned,
                snap,
                has_post_peel_decode_work,
                precomputed_cluster_count,
            )
        } else {
            self.execute_direct_complement_peels(
                running_base,
                spec.scope,
                &planned,
                has_post_peel_decode_work,
                precomputed_cluster_count,
            )
        }
    }

    fn finish_all_negated_peeled<'a, 'b>(
        &self,
        running_base: RunningBase<'b>,
        scope: ExactMotifScanScope,
        has_post_peel_decode_work: bool,
    ) -> NegatedPass3APeelOutcome<'a, 'b> {
        if has_post_peel_decode_work {
            let active_base = running_base.into_cow(self, scope);
            NegatedPass3APeelOutcome::ContinueAfterAllPeeled { active_base }
        } else {
            NegatedPass3APeelOutcome::Completed(running_base.into_owned(self, scope))
        }
    }

    fn execute_direct_complement_peels<'a, 'b>(
        &self,
        mut running_base: RunningBase<'b>,
        scope: ExactMotifScanScope,
        planned: &[PlannedNegatedEntry<'a>],
        has_post_peel_decode_work: bool,
        precomputed_cluster_count: &mut Option<u64>,
    ) -> anyhow::Result<NegatedPass3APeelOutcome<'a, 'b>> {
        for entry in planned {
            let pos_hits = self.eval_positive_single_pred(
                running_base.as_candidates(),
                entry.pred,
                &entry.profile,
                scope,
            )?;
            if !running_base.subtract_hits(self, scope, &pos_hits, precomputed_cluster_count) {
                return Ok(NegatedPass3APeelOutcome::Completed(RoaringBitmap::new()));
            }
        }
        Ok(self.finish_all_negated_peeled(running_base, scope, has_post_peel_decode_work))
    }

    fn execute_guarded_complement_peels<'a, 'b>(
        &self,
        mut running_base: RunningBase<'b>,
        spec: ExactMemberPass3ASpec<'a>,
        planned: &[PlannedNegatedEntry<'a>],
        snap: CandidateBudgetSnapshot,
        has_post_peel_decode_work: bool,
        precomputed_cluster_count: &mut Option<u64>,
    ) -> anyhow::Result<NegatedPass3APeelOutcome<'a, 'b>> {
        let view = self.reader().index_view();
        let multi_end_u32 = u32::try_from(view.header().multi_member_seq_end).unwrap_or(u32::MAX);
        let mut guard = GuardedPeelBudget::new(snap);

        for (idx, entry) in planned.iter().enumerate() {
            let step_ctx = GuardedPeelStepCtx {
                running_counts: running_base.cardinalities(&view, spec.scope, multi_end_u32),
                has_subsequent_work: (idx + 1 < planned.len()) || has_post_peel_decode_work,
                multi_end_u32,
            };
            let pos_hits_opt = self.eval_guarded_positive_pred(
                running_base.as_candidates(),
                entry,
                spec.scope,
                &mut guard,
                step_ctx,
            )?;
            let Some(pos_hits) = pos_hits_opt else {
                let (rem_motifs, rem_terminals) = collect_remaining_preds(spec, &planned[idx..]);
                return Ok(NegatedPass3APeelOutcome::ContinueInlineFiltered {
                    running_base,
                    rem_motifs,
                    rem_terminals,
                });
            };
            if !running_base.subtract_hits(self, spec.scope, &pos_hits, precomputed_cluster_count) {
                return Ok(NegatedPass3APeelOutcome::Completed(RoaringBitmap::new()));
            }
        }
        Ok(self.finish_all_negated_peeled(running_base, spec.scope, has_post_peel_decode_work))
    }

    fn eval_guarded_positive_pred(
        &self,
        candidates: Option<&RoaringBitmap>,
        entry: &PlannedNegatedEntry<'_>,
        scope: ExactMotifScanScope,
        guard: &mut GuardedPeelBudget,
        step_ctx: GuardedPeelStepCtx,
    ) -> anyhow::Result<Option<RoaringBitmap>> {
        let len_gate = entry.profile.len_gate();
        match entry.pred {
            NegatedPass3APred::Motif(pat) => {
                let pos_motifs = [(pat, PredicatePolarity::Positive)];
                let pos_spec = ExactMemberPass3ASpec {
                    compiled_biophys: &entry.profile.compiled_biophys,
                    termini_filter: TerminiScanFilter::FULL,
                    motif_preds: &pos_motifs,
                    terminal_preds: &[],
                    tm_helices_preds: &[],
                    coiled_coils_preds: &[],
                    longest_idr_preds: &[],
                    scope,
                };
                self.eval_guarded_positive_spec(candidates, pos_spec, len_gate, guard, step_ctx)
            }
            NegatedPass3APred::Terminal(tp) => {
                let mut pos_tp = tp.clone();
                pos_tp.polarity = PredicatePolarity::Positive;
                let pos_terms = [&pos_tp];
                let pos_spec = ExactMemberPass3ASpec {
                    compiled_biophys: &entry.profile.compiled_biophys,
                    termini_filter: TerminiScanFilter::FULL,
                    motif_preds: &[],
                    terminal_preds: &pos_terms,
                    tm_helices_preds: &[],
                    coiled_coils_preds: &[],
                    longest_idr_preds: &[],
                    scope,
                };
                self.eval_guarded_positive_spec(candidates, pos_spec, len_gate, guard, step_ctx)
            }
        }
    }

    fn eval_guarded_positive_spec(
        &self,
        candidates: Option<&RoaringBitmap>,
        pos_spec: ExactMemberPass3ASpec<'_>,
        len_gate: Pass3ALenGate,
        guard: &mut GuardedPeelBudget,
        step_ctx: GuardedPeelStepCtx,
    ) -> anyhow::Result<Option<RoaringBitmap>> {
        let view = self.reader().index_view();
        let pre = self.prefilter_positive_pregate_only(candidates, pos_spec, len_gate)?;
        let c_pos = match pre {
            PositivePreGateOutcome::Completed(bm) => return Ok(Some(bm)),
            PositivePreGateOutcome::NeedsDecode(bm) => bm,
        };
        let pos_total = c_pos.len();
        let pos_delta = if pos_spec.scope.only_centroids {
            0
        } else {
            c_pos.range_cardinality(0..step_ctx.multi_end_u32)
        };
        let syncmer_zero_budget = pos_delta == 0
            && pos_spec.terminal_preds.is_empty()
            && !pos_spec.motif_preds.is_empty()
            && pos_spec
                .motif_preds
                .iter()
                .all(|&(pat, _)| pattern_uses_syncmer_shortlist_o1(&view, pat));
        if !syncmer_zero_budget
            && !guard.allows(
                (pos_total, pos_delta),
                step_ctx.running_counts,
                step_ctx.has_subsequent_work,
            )
        {
            return Ok(None);
        }
        let hits = self.finish_pass3a_decode_stage(
            c_pos,
            None,
            pos_spec,
            ActiveDecodeRefinement::EMPTY,
            step_ctx.multi_end_u32,
        )?;
        if !syncmer_zero_budget {
            guard.record_spent((pos_total, pos_delta));
        }
        Ok(Some(hits))
    }

    fn eval_positive_single_pred(
        &self,
        candidates: Option<&RoaringBitmap>,
        pred: NegatedPass3APred<'_>,
        profile: &PositivePrefilterProfile,
        scope: ExactMotifScanScope,
    ) -> anyhow::Result<RoaringBitmap> {
        let mut ignored_cluster_count = None;
        let len_gate = profile.len_gate();
        match pred {
            NegatedPass3APred::Motif(pat) => {
                let pos_motifs = [(pat, PredicatePolarity::Positive)];
                let pos_spec = ExactMemberPass3ASpec {
                    compiled_biophys: &profile.compiled_biophys,
                    termini_filter: TerminiScanFilter::FULL,
                    motif_preds: &pos_motifs,
                    terminal_preds: &[],
                    tm_helices_preds: &[],
                    coiled_coils_preds: &[],
                    longest_idr_preds: &[],
                    scope,
                };
                self.eval_exact_member_biophysics_and_motifs_with_len_gate(
                    candidates,
                    pos_spec,
                    Pass3ARefinementSpec::EMPTY,
                    len_gate,
                    &mut ignored_cluster_count,
                )
            }
            NegatedPass3APred::Terminal(tp) => {
                let mut pos_tp = tp.clone();
                pos_tp.polarity = PredicatePolarity::Positive;
                let pos_terms = [&pos_tp];
                let pos_spec = ExactMemberPass3ASpec {
                    compiled_biophys: &profile.compiled_biophys,
                    termini_filter: TerminiScanFilter::FULL,
                    motif_preds: &[],
                    terminal_preds: &pos_terms,
                    tm_helices_preds: &[],
                    coiled_coils_preds: &[],
                    longest_idr_preds: &[],
                    scope,
                };
                self.eval_exact_member_biophysics_and_motifs_with_len_gate(
                    candidates,
                    pos_spec,
                    Pass3ARefinementSpec::EMPTY,
                    len_gate,
                    &mut ignored_cluster_count,
                )
            }
        }
    }
}
