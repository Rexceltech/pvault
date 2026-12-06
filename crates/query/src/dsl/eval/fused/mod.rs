//! Multi-Predicate Conjunction Planner & Fused Scan Evaluators (`pvault_query::dsl::eval::fused`).

pub(crate) mod motif_eval;
pub(crate) mod negated_pass3a;
mod pass_scans;
pub(crate) mod plan;

use pvault_core::biophysics::{BiophysicsMetric, CompiledBiophysPredicate, SoaBiophysView};
use pvault_core::predicates::{ChargeSentinelSide, SentinelOverlap};
use pvault_core::types::{
    BiophysicsColumnId, TOPOLOGY_CC_SENTINEL, TOPOLOGY_IDR_SENTINEL, TOPOLOGY_TM_SENTINEL,
    unpack_topology_cc, unpack_topology_tm,
};
use pvault_storage::MonotonicRunBitmap;
use roaring::RoaringBitmap;

use crate::dsl::ast::FilterExpr;
use crate::dsl::eval::context::{DslEval, DslVaultEnv};
use crate::dsl::eval::sort::{PVOVF1_NON_OVERFLOW_MAX_MW_DA, pvovf1_mw_exact_margin_da};
use crate::p3d_join::P3dJoinIndex;
use pvault_storage::backend::VaultStorage;

use self::motif_eval::{ExactMemberPass3ASpec, ExactMotifScanScope, Pass3ARefinementSpec};
use self::negated_pass3a::Pass3AOuterContext;
use self::plan::{
    FusedAndPlan, OverflowPredEntry, OverflowPredKind, collect_and_conjuncts,
    estimate_tier0_expr_cardinality,
};
use super::p3d_bridge::{P3dBaseGuarantee, P3dPredicateSplit};

/// Execution schedule for cross-vault `.p3d` predicates within `eval_fused_and` (`INV-P3D-1D-PREFILTER-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum P3dPassSchedule {
    /// Either no `.p3d` predicates exist or a `.p3djoin`-exempt vault (`ColabFoldEnvDb`) defers `.p3d` after 1D pruning.
    StandardPass3B,
    /// Attached `.p3d` vault where hoisting `.p3d` immediately after Pass 0 minimizes cache-line work (or no 1D Pass 1/2 work exists).
    HoistBeforePass12,
    /// Attached `.p3d` vault with cached `.p3djoin` and 1D Pass 1 / Pass 2 / `SoaBiophysView` predicates:
    /// seed `running` with `p3d_acc_matches_for_universe` in Pass 0, prune via 1D Pass 1/Pass 2 +
    /// `SoaBiophysView` first, and evaluate `.p3d` predicates on the narrowed survivors before Pass 3A.
    SeedAccInPass0ThenDefer,
}

#[derive(Copy, Clone, Debug)]
struct Pass3ExecContext<'a> {
    candidates: Option<&'a RoaringBitmap>,
    or_exclude: Option<&'a RoaringBitmap>,
    p3d_schedule: P3dPassSchedule,
    biophys_evaluated_in_pass12: bool,
    widen_floats: bool,
    active_compiled_biophys: &'a [CompiledBiophysPredicate],
}

impl<S: VaultStorage, E: DslVaultEnv<S> + ?Sized> DslEval<'_, S, E> {
    pub(super) fn eval_fused_and(
        self,
        children: &[FilterExpr],
        candidates: Option<&RoaringBitmap>,
    ) -> anyhow::Result<RoaringBitmap> {
        let mut ignored_cluster_count = None;
        self.eval_fused_and_inner(children, candidates, None, &mut ignored_cluster_count)
    }

    pub(in crate::dsl::eval) fn eval_fused_and_with_or_exclude(
        self,
        children: &[FilterExpr],
        candidates: Option<&RoaringBitmap>,
        or_exclude: Option<&RoaringBitmap>,
    ) -> anyhow::Result<RoaringBitmap> {
        let mut ignored_cluster_count = None;
        self.eval_fused_and_inner(children, candidates, or_exclude, &mut ignored_cluster_count)
    }

    pub(super) fn eval_fused_and_with_cluster_count(
        self,
        children: &[FilterExpr],
        candidates: Option<&RoaringBitmap>,
        precomputed_cluster_count: &mut Option<u64>,
    ) -> anyhow::Result<RoaringBitmap> {
        self.eval_fused_and_inner(children, candidates, None, precomputed_cluster_count)
    }

    fn eval_fused_and_inner(
        self,
        children: &[FilterExpr],
        candidates: Option<&RoaringBitmap>,
        or_exclude: Option<&RoaringBitmap>,
        precomputed_cluster_count: &mut Option<u64>,
    ) -> anyhow::Result<RoaringBitmap> {
        let candidates = candidates.or(self.universe_mask());
        let mut flat = Vec::with_capacity(children.len());
        collect_and_conjuncts(children, &mut flat);
        if flat.is_empty() {
            return Ok(candidates
                .cloned()
                .unwrap_or_else(|| self.full_universe_bitmap()));
        }
        if flat.len() == 1
            && !matches!(
                flat[0],
                FilterExpr::Pred(p) if p.eval_route() == crate::dsl::ast::PredEvalRoute::FusedPipeline
            )
        {
            return self.eval_expr_with_candidates(flat[0], candidates);
        }

        if candidates.is_some_and(RoaringBitmap::is_empty) {
            *precomputed_cluster_count = Some(0);
            return Ok(RoaringBitmap::new());
        }
        let reader = self.reader();
        let view = reader.index_view();
        let advisor = self.tier0_advisor_with_join(&view, self.prebuilt_p3d_join_bitmaps());
        let plan = FusedAndPlan::from_flat_conjuncts_with_context(
            flat,
            Some(reader.column_stats()),
            Some(advisor),
        );
        if plan.is_contradictory() {
            *precomputed_cluster_count = Some(0);
            return Ok(RoaringBitmap::new());
        }
        self.eval_fused_and_planned(
            &plan,
            &view,
            candidates,
            or_exclude,
            precomputed_cluster_count,
        )
    }

    fn eval_fused_and_planned(
        self,
        plan: &FusedAndPlan<'_>,
        view: &pvault_storage::format::PinnedIndexView<'_>,
        candidates: Option<&RoaringBitmap>,
        or_exclude: Option<&RoaringBitmap>,
        precomputed_cluster_count: &mut Option<u64>,
    ) -> anyhow::Result<RoaringBitmap> {
        let mut running: Option<RoaringBitmap> = None;

        let (p3d_schedule, has_large_p3d) = self.choose_p3d_pass_schedule(plan, candidates);

        if !self.run_fused_pass0_and_hoisted_p3d(
            plan,
            &mut running,
            candidates,
            or_exclude,
            p3d_schedule,
            precomputed_cluster_count,
        )? {
            *precomputed_cluster_count = Some(0);
            return Ok(RoaringBitmap::new());
        }

        let exact_floats = self.float_precision().is_exact();
        if exact_floats && plan.exact_mw_len_bounds.is_contradictory() {
            *precomputed_cluster_count = Some(0);
            return Ok(RoaringBitmap::new());
        }
        let Some(ran_pvovf1_sentinel_only) = self.try_run_pvovf1_sentinel_only_prefilter(
            plan,
            view,
            &mut running,
            candidates,
            exact_floats,
            precomputed_cluster_count,
        ) else {
            *precomputed_cluster_count = Some(0);
            return Ok(RoaringBitmap::new());
        };

        let widen_floats = exact_floats && !plan.float_boundary_specs.is_empty();
        let active_compiled = plan.active_compiled_biophys(widen_floats, ran_pvovf1_sentinel_only);

        let skip_pass12_for_centroid_motif = self.universe_mask().is_none()
            && running.is_none()
            && candidates.is_none()
            && plan.is_pure_centroid_motif_scan();
        let has_active_pass12_biophys =
            !active_compiled.is_empty() || plan.termini_filter.is_active();
        let biophys_evaluated_in_pass12 = !skip_pass12_for_centroid_motif
            && has_active_pass12_biophys
            && plan.can_fuse_exact_biophys_with_pass1_or_pass2(has_large_p3d);

        if !skip_pass12_for_centroid_motif
            && !self.run_fused_pass12_stage(
                plan,
                &active_compiled,
                &mut running,
                candidates,
                biophys_evaluated_in_pass12,
                precomputed_cluster_count,
            )?
        {
            *precomputed_cluster_count = Some(0);
            return Ok(RoaringBitmap::new());
        }

        if !self.run_fused_pass3_remaining(
            plan,
            &mut running,
            Pass3ExecContext {
                candidates,
                or_exclude,
                p3d_schedule,
                biophys_evaluated_in_pass12,
                widen_floats,
                active_compiled_biophys: &active_compiled,
            },
            precomputed_cluster_count,
        )? {
            *precomputed_cluster_count = Some(0);
            return Ok(RoaringBitmap::new());
        }

        Ok(running
            .or_else(|| candidates.cloned())
            .unwrap_or_else(|| self.full_universe_bitmap()))
    }

    fn run_fused_pass0_and_hoisted_p3d(
        self,
        plan: &FusedAndPlan<'_>,
        running: &mut Option<RoaringBitmap>,
        candidates: Option<&RoaringBitmap>,
        or_exclude: Option<&RoaringBitmap>,
        p3d_schedule: P3dPassSchedule,
        precomputed_cluster_count: &mut Option<u64>,
    ) -> anyhow::Result<bool> {
        if !self.run_fused_pass0(plan, running, candidates, p3d_schedule)? {
            return Ok(false);
        }
        if matches!(p3d_schedule, P3dPassSchedule::HoistBeforePass12)
            && !self.run_hoisted_p3d_pass(
                plan,
                running,
                candidates,
                or_exclude,
                precomputed_cluster_count,
            )
        {
            return Ok(false);
        }
        Ok(true)
    }

    fn run_fused_pass12_stage(
        &self,
        plan: &FusedAndPlan<'_>,
        active_compiled: &[CompiledBiophysPredicate],
        running: &mut Option<RoaringBitmap>,
        candidates: Option<&RoaringBitmap>,
        biophys_evaluated_in_pass12: bool,
        precomputed_cluster_count: &mut Option<u64>,
    ) -> anyhow::Result<bool> {
        let exact_floats = self.float_precision().is_exact();
        if biophys_evaluated_in_pass12 || plan.can_fuse_cluster_and_seq_dir() {
            if !self.run_fused_pass1_and_pass2_pipelined(
                plan,
                active_compiled,
                running,
                candidates,
                biophys_evaluated_in_pass12,
                precomputed_cluster_count,
            )? {
                return Ok(false);
            }
        } else {
            if !self.run_fused_pass1_clusters(
                plan,
                running,
                candidates,
                precomputed_cluster_count,
            )? {
                return Ok(false);
            }
            if !self.run_fused_pass2_seq_dir(plan, running, candidates)? {
                return Ok(false);
            }
        }
        if biophys_evaluated_in_pass12
            && plan.has_pvovf1_mixed_post_scan()
            && let Some(soa) = self.reader().index_view().soa_biophys()
        {
            let bm = running.get_or_insert_with(|| {
                candidates
                    .cloned()
                    .unwrap_or_else(|| self.full_universe_bitmap())
            });
            if !refine_mixed_pvovf1_bitmap(
                bm,
                &soa,
                &plan.overflow_entries,
                exact_floats,
                precomputed_cluster_count,
            ) {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn try_run_pvovf1_sentinel_only_prefilter(
        &self,
        plan: &FusedAndPlan<'_>,
        view: &pvault_storage::format::PinnedIndexView<'_>,
        running: &mut Option<RoaringBitmap>,
        initial_candidates: Option<&RoaringBitmap>,
        exact_floats: bool,
        precomputed_cluster_count: &mut Option<u64>,
    ) -> Option<bool> {
        if !plan.has_pvovf1_sentinel_only_for_precision(exact_floats) {
            return Some(false);
        }
        let Some(ovf) = view.soa_biophys().and_then(|s| s.overflow()) else {
            return Some(false);
        };
        self.apply_pvovf1_sentinel_only_scans(
            plan,
            &ovf,
            running,
            initial_candidates,
            exact_floats,
            precomputed_cluster_count,
        )
        .then_some(true)
    }

    fn apply_pvovf1_sentinel_only_scans(
        &self,
        plan: &FusedAndPlan<'_>,
        ovf: &pvault_core::biophysics::BiophysOverflowView<'_>,
        running: &mut Option<RoaringBitmap>,
        initial_candidates: Option<&RoaringBitmap>,
        exact_floats: bool,
        precomputed_cluster_count: &mut Option<u64>,
    ) -> bool {
        let umask = self.universe_mask();
        for entry in &plan.overflow_entries {
            if entry.overlap != SentinelOverlap::SentinelOnly {
                continue;
            }
            if exact_floats
                && matches!(
                    entry.kind,
                    OverflowPredKind::Biophys {
                        metric: BiophysicsMetric::MolecularWeightDa,
                        ..
                    }
                )
            {
                // Exact-mode `MolecularWeightDa` sentinel-only scans run below with strict
                // `PVOVF1_NON_OVERFLOW_MAX_MW_DA` (`655_349.5`) non-overlap verification.
                continue;
            }
            let cand = running.as_ref().or(initial_candidates);
            let matched = eval_pvovf1_sentinel_only_entry(entry, ovf, cand, umask, exact_floats);
            if matched.is_empty() {
                return false;
            }
            *precomputed_cluster_count = None;
            *running = Some(matched);
        }
        if exact_floats {
            let (ids, vals) = ovf.mw_da_entries();
            for &(metric, pred) in &plan.exact_biophys_preds {
                if metric != BiophysicsMetric::MolecularWeightDa
                    || pred.cell_overlap(0.0, PVOVF1_NON_OVERFLOW_MAX_MW_DA).0
                    || !pred
                        .cell_overlap(
                            PVOVF1_NON_OVERFLOW_MAX_MW_DA,
                            pvault_core::biophysics::MAX_SEQ_MW_DA,
                        )
                        .0
                {
                    continue;
                }
                let cand = running.as_ref().or(initial_candidates);
                let matched = scan_ovf_pairs(ids, vals, cand, umask, |v| {
                    #[expect(
                        clippy::cast_precision_loss,
                        reason = "exact_mw_da <= MAX_SEQ_MW_DA (16.0M) < 2^24 is exactly representable in f32"
                    )]
                    let val_f = v as f32;
                    let margin = pvovf1_mw_exact_margin_da(v);
                    pred.cell_overlap((val_f - margin).max(0.0), val_f + margin)
                        .0
                });
                if matched.is_empty() {
                    return false;
                }
                *precomputed_cluster_count = None;
                *running = Some(matched);
            }
        }
        true
    }

    fn run_hoisted_p3d_pass(
        &self,
        plan: &FusedAndPlan<'_>,
        running: &mut Option<RoaringBitmap>,
        candidates: Option<&RoaringBitmap>,
        or_exclude: Option<&RoaringBitmap>,
        precomputed_cluster_count: &mut Option<u64>,
    ) -> bool {
        if let (Some(cur), Some(ex)) = (running.as_mut(), or_exclude) {
            *precomputed_cluster_count = None;
            *cur -= ex;
            if cur.is_empty() {
                return false;
            }
        }
        let cand = running.as_ref().or(candidates);
        if cand.is_some_and(RoaringBitmap::is_empty) {
            return false;
        }
        let next = self.eval_fused_p3d_predicates(cand, &plan.p3d_preds);
        if next.is_empty() {
            return false;
        }
        *running = Some(next);
        true
    }

    pub(crate) fn choose_p3d_pass_schedule(
        self,
        plan: &FusedAndPlan<'_>,
        candidates: Option<&RoaringBitmap>,
    ) -> (P3dPassSchedule, bool) {
        let p3d_num_chains = self
            .structure_vault()
            .map_or(0, |p3d| p3d.index_view().header().num_chains);
        let has_p3d = !plan.p3d_preds.is_empty() && p3d_num_chains > 0;
        if !has_p3d {
            return (P3dPassSchedule::StandardPass3B, false);
        }
        if self.is_coindexed_p3d() || !plan.has_pre_p3d_1d_work() {
            return (P3dPassSchedule::HoistBeforePass12, true);
        }
        let join_opt = self.p3d_join_bitmaps();
        self.choose_p3d_pass_schedule_with_join(plan, candidates, join_opt)
    }

    pub(crate) fn choose_p3d_pass_schedule_for_explain(
        self,
        plan: &FusedAndPlan<'_>,
        candidates: Option<&RoaringBitmap>,
    ) -> (P3dPassSchedule, bool) {
        let p3d_num_chains = self
            .structure_vault()
            .map_or(0, |p3d| p3d.index_view().header().num_chains);
        let has_p3d = !plan.p3d_preds.is_empty() && p3d_num_chains > 0;
        if !has_p3d {
            return (P3dPassSchedule::StandardPass3B, false);
        }
        if self.is_coindexed_p3d() || !plan.has_pre_p3d_1d_work() {
            return (P3dPassSchedule::HoistBeforePass12, true);
        }
        let join_opt = self.prebuilt_p3d_join_bitmaps();
        self.choose_p3d_pass_schedule_with_join(plan, candidates, join_opt)
    }
}

fn estimate_pass0_3d_seq_candidates(
    plan: &FusedAndPlan<'_>,
    candidates: Option<&RoaringBitmap>,
    advisor: self::plan::Tier0IndexAdvisor<'_>,
    universe_seqs: u64,
    acc_len: u64,
) -> u64 {
    let mut cand_est = candidates.map_or(universe_seqs, RoaringBitmap::len);
    for e in &plan.tier0_exprs {
        let est = estimate_tier0_expr_cardinality(e, Some(advisor));
        if est.is_exact_zero() || cand_est == 0 {
            cand_est = 0;
            break;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "est.count <= universe_seqs guarantees product / universe_seqs <= cand_est"
        )]
        let next = ((u128::from(cand_est) * u128::from(est.count.min(universe_seqs)))
            / u128::from(universe_seqs.max(1))) as u64;
        cand_est = next.max(1).min(est.count).min(cand_est);
    }
    if cand_est == 0 || acc_len == 0 {
        0
    } else if cand_est >= universe_seqs {
        acc_len
    } else {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "cand_est < universe_seqs guarantees product / universe_seqs <= acc_len"
        )]
        let scaled = ((u128::from(cand_est) * u128::from(acc_len))
            / u128::from(universe_seqs.max(1))) as u64;
        scaled.max(1).min(acc_len).min(cand_est)
    }
}

struct HotP3dCostComparison<'a> {
    plan: &'a FusedAndPlan<'a>,
    split: &'a P3dPredicateSplit<'a>,
    join_idx: &'a P3dJoinIndex,
    p3d_num_chains: u64,
    parent_num_seqs: u64,
    est_pass0_3d_seqs: u64,
    est_post_1d_3d_seqs: u64,
    est_hoisted_1d_seqs: u64,
    est_survivor_chains: u64,
    has_positive_cofactor_index: bool,
}

fn should_defer_hot_p3d_by_cache_lines(cmp: &HotP3dCostComparison<'_>) -> bool {
    if cmp.split.would_pre_evaluate_for_seq_count(
        cmp.p3d_num_chains,
        cmp.join_idx,
        cmp.est_post_1d_3d_seqs,
    ) {
        return false;
    }
    let m = u64::try_from(cmp.join_idx.seq_to_chain.len()).unwrap_or(u64::MAX);
    let full_join_len = cmp.join_idx.acc_matches.len();
    let c_ondemand_defer = P3dPredicateSplit::ondemand_probe_cache_lines(
        cmp.join_idx,
        cmp.est_post_1d_3d_seqs,
        cmp.est_post_1d_3d_seqs >= full_join_len,
    );
    let c_1d_defer = cmp
        .plan
        .active_1d_cache_lines(cmp.est_pass0_3d_seqs, cmp.parent_num_seqs);
    let c_p3d_linear = if cmp.has_positive_cofactor_index {
        cmp.est_survivor_chains.saturating_add(m.div_ceil(5))
    } else {
        cmp.p3d_num_chains.div_ceil(2).saturating_add(m.div_ceil(5))
    };
    let c_ondemand_hoist = P3dPredicateSplit::ondemand_probe_cache_lines(
        cmp.join_idx,
        cmp.est_pass0_3d_seqs,
        cmp.est_pass0_3d_seqs >= full_join_len,
    );
    let c_p3d_hoist = if cmp.split.would_pre_evaluate_for_seq_count(
        cmp.p3d_num_chains,
        cmp.join_idx,
        cmp.est_pass0_3d_seqs,
    ) && !cmp.has_positive_cofactor_index
    {
        c_p3d_linear
    } else {
        c_ondemand_hoist.min(c_p3d_linear)
    };
    let c_1d_hoist = cmp
        .plan
        .active_1d_cache_lines(cmp.est_hoisted_1d_seqs, cmp.parent_num_seqs);
    c_1d_defer.saturating_add(c_ondemand_defer) < c_p3d_hoist.saturating_add(c_1d_hoist)
}

#[inline]
fn scale_permille_nonzero(base: u64, permille: u64) -> u64 {
    if permille == 0 || base == 0 {
        0
    } else {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "permille <= 1000 guarantees quotient <= base"
        )]
        let scaled = ((u128::from(base) * u128::from(permille)) / 1000) as u64;
        scaled.max(1)
    }
}

impl<S: VaultStorage, E: DslVaultEnv<S> + ?Sized> DslEval<'_, S, E> {
    fn choose_p3d_pass_schedule_with_join(
        self,
        plan: &FusedAndPlan<'_>,
        candidates: Option<&RoaringBitmap>,
        join_opt: Option<&P3dJoinIndex>,
    ) -> (P3dPassSchedule, bool) {
        let Some(p3d) = self.structure_vault() else {
            return (P3dPassSchedule::StandardPass3B, false);
        };
        let p3d_view = p3d.index_view();
        let p3d_num_chains = p3d_view.header().num_chains;
        if plan.p3d_preds.is_empty() || p3d_num_chains == 0 {
            return (P3dPassSchedule::StandardPass3B, false);
        }
        if self.is_coindexed_p3d() || !plan.has_pre_p3d_1d_work() {
            return (P3dPassSchedule::HoistBeforePass12, true);
        }
        if !self.requires_p3d_join_sidecar() {
            return (P3dPassSchedule::StandardPass3B, false);
        }
        let Some(join_idx) = join_opt else {
            return (P3dPassSchedule::HoistBeforePass12, true);
        };

        let reader = self.reader();
        let view = reader.index_view();
        let priors = super::vault_shape_priors(&view);
        let universe_seqs = self.effective_universe_seqs(priors.num_seqs);
        let advisor = self.tier0_advisor_with_join(&view, Some(join_idx));
        let p3d_soa = p3d_view.soa_3d();
        let p3d_stats = Some(p3d.column_stats());
        let cofactor_view = Some(p3d_soa.cofactor_sub_arena());
        let split = P3dPredicateSplit::from_slice(&plan.p3d_preds, p3d_stats);
        let p3d_est = split.estimate_survival(p3d_stats, cofactor_view, p3d_num_chains);

        let acc_len = self.p3d_universe_acc_count(join_idx);
        let est_pass0_3d_seqs =
            estimate_pass0_3d_seq_candidates(plan, candidates, advisor, universe_seqs, acc_len);

        let est_1d_pm = u64::from(
            plan.est_fused_1d_survival_permille_with_priors(reader.column_stats(), priors)
                .unwrap_or(1000),
        );
        let est_hot_p3d_pm = u64::from(p3d_est.est_hot_survival_permille);
        let est_post_1d_3d_seqs = scale_permille_nonzero(est_pass0_3d_seqs, est_1d_pm);
        let est_hoisted_1d_seqs = scale_permille_nonzero(est_pass0_3d_seqs, est_hot_p3d_pm);

        let defer = if p3d_est.has_cold_chain_preds {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "est_hot_p3d_pm <= 1000 guarantees quotient <= acc_len"
            )]
            let est_p3d_seq_survivors =
                ((u128::from(acc_len) * u128::from(est_hot_p3d_pm)) / 1000) as u64;
            !(est_p3d_seq_survivors <= 256
                && est_post_1d_3d_seqs > 2_048
                && est_hoisted_1d_seqs < est_post_1d_3d_seqs)
        } else if est_hot_p3d_pm == 0 {
            false
        } else if est_1d_pm == 0 || est_hot_p3d_pm >= 1000 {
            true
        } else {
            should_defer_hot_p3d_by_cache_lines(&HotP3dCostComparison {
                plan,
                split: &split,
                join_idx,
                p3d_num_chains,
                parent_num_seqs: priors.num_seqs,
                est_pass0_3d_seqs,
                est_post_1d_3d_seqs,
                est_hoisted_1d_seqs,
                est_survivor_chains: p3d_est.est_survivor_chains,
                has_positive_cofactor_index: p3d_est.has_positive_cofactor_index,
            })
        };

        let schedule = if defer {
            P3dPassSchedule::SeedAccInPass0ThenDefer
        } else {
            P3dPassSchedule::HoistBeforePass12
        };
        (schedule, true)
    }

    fn eval_expr_list_into_running(
        &self,
        exprs: &[&FilterExpr],
        running: &mut Option<RoaringBitmap>,
        candidates: Option<&RoaringBitmap>,
        precomputed_cluster_count: &mut Option<u64>,
    ) -> anyhow::Result<bool> {
        for expr in exprs {
            *precomputed_cluster_count = None;
            let cand = running.as_ref().or(candidates);
            let next = self.eval_expr_with_candidates(expr, cand)?;
            if next.is_empty() {
                return Ok(false);
            }
            *running = Some(next);
        }
        Ok(true)
    }

    fn apply_or_exclude_before_pass3(
        &self,
        plan: &FusedAndPlan<'_>,
        running: &mut Option<RoaringBitmap>,
        ctx: Pass3ExecContext<'_>,
        precomputed_cluster_count: &mut Option<u64>,
    ) -> bool {
        let Some(ex) = ctx.or_exclude else {
            return true;
        };
        let hoisted_p3d = matches!(ctx.p3d_schedule, P3dPassSchedule::HoistBeforePass12);
        if !plan.has_pass3_remaining_work(plan::Pass3ExecFlags {
            hoisted_p3d,
            fuse_exact_biophys: ctx.biophys_evaluated_in_pass12,
            widen_floats: ctx.widen_floats,
        }) {
            return true;
        }
        if let Some(cur) = running.as_mut() {
            *precomputed_cluster_count = None;
            *cur -= ex;
            if cur.is_empty() {
                *precomputed_cluster_count = Some(0);
                return false;
            }
            return true;
        }
        if let Some(c) = ctx.candidates {
            let rem = c - ex;
            if rem.is_empty() {
                *precomputed_cluster_count = Some(0);
                return false;
            }
            *running = Some(rem);
            return true;
        }
        if plan.is_pure_centroid_motif_scan() {
            return true;
        }
        let universe_seqs =
            self.effective_universe_seqs(self.reader().index_view().header().num_seqs);
        if ex.len() >= (universe_seqs / 4).max(1) {
            let rem = self.full_universe_bitmap() - ex;
            if rem.is_empty() {
                *precomputed_cluster_count = Some(0);
                return false;
            }
            *running = Some(rem);
        }
        true
    }

    fn run_fused_pass3_remaining(
        &self,
        plan: &FusedAndPlan<'_>,
        running: &mut Option<RoaringBitmap>,
        ctx: Pass3ExecContext<'_>,
        precomputed_cluster_count: &mut Option<u64>,
    ) -> anyhow::Result<bool> {
        if !self.apply_or_exclude_before_pass3(plan, running, ctx, precomputed_cluster_count) {
            return Ok(false);
        }
        let candidates = ctx.candidates;
        let p3d_schedule = ctx.p3d_schedule;

        if !self.eval_expr_list_into_running(
            &plan.deferred_post_1d_exprs,
            running,
            candidates,
            precomputed_cluster_count,
        )? {
            return Ok(false);
        }

        // Pass 3B (Remaining): deferred `p3d_preds` (after 1D pruning), `.p3djoin`-exempt vaults,
        // & `tier3b_other_exprs` (`has_3d = false`, `NOT (<p3d_pred>)`, Tier-3B `OR`s).
        if !matches!(p3d_schedule, P3dPassSchedule::HoistBeforePass12) && !plan.p3d_preds.is_empty()
        {
            *precomputed_cluster_count = None;
            let cand = running.as_ref().or(candidates);
            if cand.is_some_and(RoaringBitmap::is_empty) {
                return Ok(false);
            }
            let guarantee = if running.is_some()
                && ((matches!(p3d_schedule, P3dPassSchedule::SeedAccInPass0ThenDefer)
                    && plan.implies_has_3d())
                    || plan.has_3d_with_ensemble)
            {
                P3dBaseGuarantee::KnownAccMatchesSubset
            } else {
                P3dBaseGuarantee::Arbitrary
            };
            let next =
                self.eval_fused_p3d_predicates_with_guarantee(cand, &plan.p3d_preds, guarantee);
            if next.is_empty() {
                return Ok(false);
            }
            *running = Some(next);
        }

        if !self.eval_expr_list_into_running(
            &plan.tier3b_other_exprs,
            running,
            candidates,
            precomputed_cluster_count,
        )? {
            return Ok(false);
        }

        // Deferred Cold `.pvpack` Prose Description Scan (`INV-DESC-DEFER-AFTER-SIMD`):
        // Evaluated after in-memory Tier-0 bitmaps, Pass 1 `ClusterDir`, Pass 2 `SeqDir`,
        // `SoaBiophysView` SIMD filters, and `.p3d` Pass 3B have narrowed `running`.
        if !self.eval_expr_list_into_running(
            &plan.deferred_cold_desc_exprs,
            running,
            candidates,
            precomputed_cluster_count,
        )? {
            return Ok(false);
        }

        // Pass 3A: Fused Tier-3A ExactMember Biophysics, Terminal Sub-Window & PROSITE Motif Pass
        self.run_fused_pass3a_exact_and_constellations(
            plan,
            running,
            ctx,
            precomputed_cluster_count,
        )
    }

    fn run_fused_pass3a_exact_and_constellations(
        &self,
        plan: &FusedAndPlan<'_>,
        running: &mut Option<RoaringBitmap>,
        ctx: Pass3ExecContext<'_>,
        precomputed_cluster_count: &mut Option<u64>,
    ) -> anyhow::Result<bool> {
        let candidates = ctx.candidates;
        let (rem_compiled_biophys, rem_termini_filter): (
            &[CompiledBiophysPredicate],
            crate::reader::TerminiScanFilter,
        ) = if ctx.biophys_evaluated_in_pass12 {
            (&[], crate::reader::TerminiScanFilter::FULL)
        } else {
            (ctx.active_compiled_biophys, plan.termini_filter)
        };
        let refinement = build_pass3a_refinement_spec(plan, ctx);
        let has_core_pass3a_work = !rem_compiled_biophys.is_empty()
            || rem_termini_filter.is_active()
            || !plan.exact_motif_preds.is_empty()
            || !plan.terminal_biophys_preds.is_empty()
            || !plan.tm_helices_preds.is_empty()
            || !plan.coiled_coils_preds.is_empty()
            || !plan.longest_idr_preds.is_empty();
        if has_core_pass3a_work || !refinement.is_empty() {
            if has_core_pass3a_work {
                *precomputed_cluster_count = None;
            }
            let cand = running.as_ref().or(candidates);
            if cand.is_some_and(RoaringBitmap::is_empty) {
                return Ok(false);
            }
            let known_p3d_subset = plan.implies_has_3d()
                && !self.is_coindexed_p3d()
                && self.requires_p3d_join_sidecar()
                && self
                    .structure_vault()
                    .is_some_and(|p3d| p3d.index_view().header().num_chains > 0)
                && self.p3d_join_bitmaps().is_some();
            let scope = ExactMotifScanScope {
                only_centroids: plan.only_centroids(),
                known_p3d_subset,
            };
            let next = self.eval_exact_member_biophysics_and_motifs_with_refinement(
                cand,
                ExactMemberPass3ASpec {
                    compiled_biophys: rem_compiled_biophys,
                    termini_filter: rem_termini_filter,
                    motif_preds: &plan.exact_motif_preds,
                    terminal_preds: &plan.terminal_biophys_preds,
                    tm_helices_preds: &plan.tm_helices_preds,
                    coiled_coils_preds: &plan.coiled_coils_preds,
                    longest_idr_preds: &plan.longest_idr_preds,
                    scope,
                },
                refinement,
                precomputed_cluster_count,
            )?;
            if next.is_empty() {
                return Ok(false);
            }
            *running = Some(next);
        }

        if !self.eval_expr_list_into_running(
            &plan.tier3a_other_exprs,
            running,
            candidates,
            precomputed_cluster_count,
        )? {
            return Ok(false);
        }

        if !plan.constellation_preds.is_empty() {
            *precomputed_cluster_count = None;
            let cand = running.as_ref().or(candidates);
            if cand.is_some_and(RoaringBitmap::is_empty) {
                return Ok(false);
            }
            let next = self.eval_p3d_constellation_predicates(cand, &plan.constellation_preds)?;
            if next.is_empty() {
                return Ok(false);
            }
            *running = Some(next);
        }
        Ok(true)
    }
}

fn build_pass3a_refinement_spec<'a>(
    plan: &'a FusedAndPlan<'a>,
    ctx: Pass3ExecContext<'a>,
) -> Pass3ARefinementSpec<'a> {
    let mixed_pvovf1_entries: &[OverflowPredEntry<'_>] =
        if !ctx.biophys_evaluated_in_pass12 && plan.has_pvovf1_mixed_post_scan() {
            &plan.overflow_entries
        } else {
            &[]
        };
    let legacy_biophys_sentinels: &[OverflowPredEntry<'_>] = if plan.has_legacy_biophys_sentinels()
    {
        &plan.overflow_entries
    } else {
        &[]
    };
    Pass3ARefinementSpec {
        mixed_pvovf1_entries,
        float_boundary_specs: plan.float_boundary_specs.as_slice(),
        legacy_biophys_sentinels,
        refine_continuous_floats: ctx.widen_floats,
        exact_mw_len_bounds: ctx
            .widen_floats
            .then(|| plan.exact_mw_len_bounds.interval())
            .flatten(),
        outer_ctx: Pass3AOuterContext {
            termini: plan.termini_filter,
            len_bounds: plan.enforced_len_bounds(),
            topology_mask: plan.topology_mask,
            compiled_biophys: ctx.active_compiled_biophys,
        },
    }
}

fn scan_ovf_pairs<V: Copy>(
    ids: &[u32],
    vals: &[V],
    cand: Option<&RoaringBitmap>,
    umask: Option<&RoaringBitmap>,
    mut matches: impl FnMut(V) -> bool,
) -> RoaringBitmap {
    let mut out = MonotonicRunBitmap::new();
    if let Some(c) = cand
        && c.len() < u64::try_from(ids.len()).unwrap_or(u64::MAX)
    {
        for raw_id in c {
            if umask.is_some_and(|u| !u.contains(raw_id)) {
                continue;
            }
            if let Ok(pos) = ids.binary_search(&raw_id)
                && matches(vals[pos])
            {
                out.push_monotonic(raw_id);
            }
        }
        return out.into_bitmap();
    }
    for (&raw_id, &val) in ids.iter().zip(vals.iter()) {
        if cand.is_some_and(|c| !c.contains(raw_id)) || umask.is_some_and(|u| !u.contains(raw_id)) {
            continue;
        }
        if matches(val) {
            out.push_monotonic(raw_id);
        }
    }
    out.into_bitmap()
}

fn eval_pvovf1_sentinel_only_entry(
    entry: &OverflowPredEntry<'_>,
    ovf: &pvault_core::biophysics::BiophysOverflowView<'_>,
    cand: Option<&RoaringBitmap>,
    umask: Option<&RoaringBitmap>,
    exact_floats: bool,
) -> RoaringBitmap {
    match &entry.kind {
        OverflowPredKind::Biophys { metric, pred, .. } => match metric {
            BiophysicsMetric::CysCount => {
                let (ids, vals) = ovf.cys_entries();
                scan_ovf_pairs(ids, vals, cand, umask, |v| pred.matches_f32(f32::from(v)))
            }
            BiophysicsMetric::ProCount => {
                let (ids, vals) = ovf.pro_entries();
                scan_ovf_pairs(ids, vals, cand, umask, |v| pred.matches_f32(f32::from(v)))
            }
            BiophysicsMetric::TrpTyrCount => {
                let (ids, vals) = ovf.trp_tyr_entries();
                scan_ovf_pairs(ids, vals, cand, umask, |v| pred.matches_f32(f32::from(v)))
            }
            BiophysicsMetric::Uv280Extinction => {
                let (ids, vals) = ovf.a280_x100_entries();
                scan_ovf_pairs(ids, vals, cand, umask, |v| {
                    let val_f = f32::from(v) / 100.0;
                    if exact_floats {
                        pred.cell_overlap(val_f - 0.0051, val_f + 0.0051).0
                    } else {
                        pred.matches_f32(val_f)
                    }
                })
            }
            BiophysicsMetric::NetChargePh74 => {
                let (ids, vals) = ovf.charge_x10_entries();
                scan_ovf_pairs(ids, vals, cand, umask, |v| {
                    #[expect(
                        clippy::cast_precision_loss,
                        reason = "|charge_x10| <= 660_000 < 2^24 is exactly representable in f32"
                    )]
                    let val_f = (v as f32) / 10.0;
                    if exact_floats {
                        pred.cell_overlap(val_f - 0.0501, val_f + 0.0501).0
                    } else {
                        pred.matches_f32(val_f)
                    }
                })
            }
            BiophysicsMetric::MolecularWeightDa => {
                let (ids, vals) = ovf.mw_da_entries();
                scan_ovf_pairs(ids, vals, cand, umask, |v| {
                    #[expect(
                        clippy::cast_precision_loss,
                        reason = "exact_mw_da <= MAX_SEQ_MW_DA (16.0M) < 2^24 is exactly representable in f32"
                    )]
                    let val_f = v as f32;
                    if exact_floats {
                        let margin = pvovf1_mw_exact_margin_da(v);
                        pred.cell_overlap((val_f - margin).max(0.0), val_f + margin)
                            .0
                    } else {
                        pred.matches_f32(val_f)
                    }
                })
            }
            _ => RoaringBitmap::new(),
        },
        OverflowPredKind::TmHelices(np) => {
            let (ids, vals) = ovf.tm_helices_entries();
            scan_ovf_pairs(ids, vals, cand, umask, |v| np.matches_ord(v))
        }
        OverflowPredKind::CoiledCoils(np) => {
            let (ids, vals) = ovf.coiled_coils_entries();
            scan_ovf_pairs(ids, vals, cand, umask, |v| np.matches_ord(v))
        }
        OverflowPredKind::LongestIdr(np) => {
            let (ids, vals) = ovf.longest_idr_entries();
            scan_ovf_pairs(ids, vals, cand, umask, |v| np.matches_ord(v))
        }
    }
}

#[inline]
fn charge_hits_sentinel(charge_q_biased: u8, side: ChargeSentinelSide) -> bool {
    // `SoaBiophysView` stores signed `NetChargePh74` bytes XOR'd with `0x80` (`-127 => 1`, `+127 => 255`).
    match side {
        ChargeSentinelSide::Neither => false,
        ChargeSentinelSide::NegOnly => charge_q_biased <= 1,
        ChargeSentinelSide::PosOnly => charge_q_biased == u8::MAX,
        ChargeSentinelSide::Both => charge_q_biased <= 1 || charge_q_biased == u8::MAX,
    }
}

fn refine_ovf_column_adaptive<V: Copy>(
    running: &mut RoaringBitmap,
    ids: &[u32],
    vals: &[V],
    mut is_sentinel: impl FnMut(u32) -> bool,
    mut matches: impl FnMut(V) -> bool,
) -> bool {
    let mut removed_any = false;
    if (ids.len() as u64) <= running.len() {
        for (&raw_id, &val) in ids.iter().zip(vals.iter()) {
            if running.contains(raw_id) && !matches(val) {
                running.remove(raw_id);
                removed_any = true;
            }
        }
    } else {
        let mut to_remove = Vec::new();
        for raw_id in running.iter() {
            if !is_sentinel(raw_id) {
                continue;
            }
            if let Ok(pos) = ids.binary_search(&raw_id)
                && !matches(vals[pos])
            {
                to_remove.push(raw_id);
            }
        }
        if !to_remove.is_empty() {
            for raw_id in to_remove {
                running.remove(raw_id);
            }
            removed_any = true;
        }
    }
    removed_any
}

fn refine_single_mixed_pvovf1_biophys(
    running: &mut RoaringBitmap,
    soa: &SoaBiophysView<'_>,
    ovf: &pvault_core::biophysics::BiophysOverflowView<'_>,
    metric: BiophysicsMetric,
    pred: &crate::dsl::ast::NumericPredicate<f32>,
    charge_side: ChargeSentinelSide,
    exact_floats: bool,
) -> bool {
    match metric {
        BiophysicsMetric::CysCount => {
            let col = soa.column(BiophysicsColumnId::CysCount);
            let (ids, vals) = ovf.cys_entries();
            refine_ovf_column_adaptive(
                running,
                ids,
                vals,
                |id| col.get(id as usize).copied() == Some(u8::MAX),
                |v| pred.matches_f32(f32::from(v)),
            )
        }
        BiophysicsMetric::ProCount => {
            let col = soa.column(BiophysicsColumnId::ProCount);
            let (ids, vals) = ovf.pro_entries();
            refine_ovf_column_adaptive(
                running,
                ids,
                vals,
                |id| col.get(id as usize).copied() == Some(u8::MAX),
                |v| pred.matches_f32(f32::from(v)),
            )
        }
        BiophysicsMetric::TrpTyrCount => {
            let col = soa.column(BiophysicsColumnId::TrpTyrCount);
            let (ids, vals) = ovf.trp_tyr_entries();
            refine_ovf_column_adaptive(
                running,
                ids,
                vals,
                |id| col.get(id as usize).copied() == Some(u8::MAX),
                |v| pred.matches_f32(f32::from(v)),
            )
        }
        BiophysicsMetric::Uv280Extinction => {
            let col = soa.column(BiophysicsColumnId::Uv280Extinction);
            let (ids, vals) = ovf.a280_x100_entries();
            refine_ovf_column_adaptive(
                running,
                ids,
                vals,
                |id| col.get(id as usize).copied() == Some(u8::MAX),
                |v| {
                    let val_f = f32::from(v) / 100.0;
                    if exact_floats {
                        pred.cell_overlap(val_f - 0.0051, val_f + 0.0051).0
                    } else {
                        pred.matches_f32(val_f)
                    }
                },
            )
        }
        BiophysicsMetric::NetChargePh74 => {
            let col = soa.column(BiophysicsColumnId::NetChargePh74);
            let (ids, vals) = ovf.charge_x10_entries();
            refine_ovf_column_adaptive(
                running,
                ids,
                vals,
                |id| {
                    col.get(id as usize)
                        .is_some_and(|&b| charge_hits_sentinel(b, charge_side))
                },
                |v| {
                    #[expect(
                        clippy::cast_precision_loss,
                        reason = "|charge_x10| <= 660_000 < 2^24 is exactly representable in f32"
                    )]
                    let val_f = (v as f32) / 10.0;
                    if exact_floats {
                        pred.cell_overlap(val_f - 0.0501, val_f + 0.0501).0
                    } else {
                        pred.matches_f32(val_f)
                    }
                },
            )
        }
        _ => false,
    }
}

/// Adaptive `min(|R|, |O|)` RAM refinement for `PVOVF1` `Mixed` sentinel entries (`0` `.pvpack` I/O).
/// Unconditionally clears `*precomputed_cluster_count` whenever any sequence is removed.
pub(super) fn refine_mixed_pvovf1_bitmap(
    running: &mut RoaringBitmap,
    soa: &SoaBiophysView<'_>,
    entries: &[OverflowPredEntry<'_>],
    exact_floats: bool,
    precomputed_cluster_count: &mut Option<u64>,
) -> bool {
    let Some(ovf) = soa.overflow() else {
        return !running.is_empty();
    };
    let mut removed_any = false;
    for entry in entries {
        if entry.overlap != SentinelOverlap::Mixed || entry.resolved_inline_in_soa_with_pvovf1 {
            continue;
        }
        let col_removed = match &entry.kind {
            OverflowPredKind::Biophys {
                metric,
                pred,
                charge_side,
            } => refine_single_mixed_pvovf1_biophys(
                running,
                soa,
                &ovf,
                *metric,
                pred,
                *charge_side,
                exact_floats,
            ),
            OverflowPredKind::TmHelices(np) => {
                let col = soa.column(BiophysicsColumnId::Topology);
                let (ids, vals) = ovf.tm_helices_entries();
                refine_ovf_column_adaptive(
                    running,
                    ids,
                    vals,
                    |id| {
                        col.get(id as usize)
                            .is_some_and(|&b| unpack_topology_tm(b) == TOPOLOGY_TM_SENTINEL)
                    },
                    |v| np.matches_ord(v),
                )
            }
            OverflowPredKind::CoiledCoils(np) => {
                let col = soa.column(BiophysicsColumnId::Topology);
                let (ids, vals) = ovf.coiled_coils_entries();
                refine_ovf_column_adaptive(
                    running,
                    ids,
                    vals,
                    |id| {
                        col.get(id as usize)
                            .is_some_and(|&b| unpack_topology_cc(b) == TOPOLOGY_CC_SENTINEL)
                    },
                    |v| np.matches_ord(v),
                )
            }
            OverflowPredKind::LongestIdr(np) => {
                let col = soa.column(BiophysicsColumnId::LongestIdr);
                let (ids, vals) = ovf.longest_idr_entries();
                refine_ovf_column_adaptive(
                    running,
                    ids,
                    vals,
                    |id| col.get(id as usize).copied() == Some(TOPOLOGY_IDR_SENTINEL),
                    |v| np.matches_ord(v),
                )
            }
        };
        removed_any |= col_removed;
        if running.is_empty() {
            *precomputed_cluster_count = None;
            return false;
        }
    }
    if removed_any {
        *precomputed_cluster_count = None;
    }
    !running.is_empty()
}
