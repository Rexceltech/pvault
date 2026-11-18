//! Multi-Predicate Conjunction Planner & Fused Scan Evaluators (`pvault_query::dsl::eval::fused`).

pub(crate) mod motif_eval;
mod pass_scans;
pub(crate) mod plan;

use pvault_core::biophysics::CompiledBiophysPredicate;
use roaring::RoaringBitmap;

use crate::dsl::ast::FilterExpr;
use crate::dsl::eval::context::{DslEval, DslVaultEnv};
use crate::p3d_join::P3dJoinIndex;
use pvault_storage::backend::VaultStorage;

use self::motif_eval::{ExactMemberPass3ASpec, ExactMotifScanScope};
use self::plan::{FusedAndPlan, collect_and_conjuncts, estimate_tier0_expr_cardinality};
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
    fuse_exact_biophys: bool,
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
        let mut running: Option<RoaringBitmap> = None;

        let (p3d_schedule, has_large_p3d) = self.choose_p3d_pass_schedule(&plan, candidates);

        // Pass 0: Tier-0 Bitmaps & Hoisted Coarse LengthBucket Unions
        if !self.run_fused_pass0(&plan, &mut running, candidates, p3d_schedule)? {
            *precomputed_cluster_count = Some(0);
            return Ok(RoaringBitmap::new());
        }

        if matches!(p3d_schedule, P3dPassSchedule::HoistBeforePass12)
            && !self.run_hoisted_p3d_pass(
                &plan,
                &mut running,
                candidates,
                or_exclude,
                precomputed_cluster_count,
            )
        {
            *precomputed_cluster_count = Some(0);
            return Ok(RoaringBitmap::new());
        }

        let skip_pass12_for_centroid_motif =
            running.is_none() && candidates.is_none() && plan.is_pure_centroid_motif_scan();
        let fuse_exact_biophys = skip_pass12_for_centroid_motif
            || plan.can_fuse_exact_biophys_with_pass1_or_pass2(has_large_p3d);

        if !skip_pass12_for_centroid_motif {
            if fuse_exact_biophys || plan.can_fuse_cluster_and_seq_dir() {
                if !self.run_fused_pass1_and_pass2_pipelined(
                    &plan,
                    &mut running,
                    candidates,
                    fuse_exact_biophys,
                    precomputed_cluster_count,
                )? {
                    *precomputed_cluster_count = Some(0);
                    return Ok(RoaringBitmap::new());
                }
            } else {
                if !self.run_fused_pass1_clusters(
                    &plan,
                    &mut running,
                    candidates,
                    precomputed_cluster_count,
                )? {
                    *precomputed_cluster_count = Some(0);
                    return Ok(RoaringBitmap::new());
                }
                if !self.run_fused_pass2_seq_dir(&plan, &mut running, candidates)? {
                    *precomputed_cluster_count = Some(0);
                    return Ok(RoaringBitmap::new());
                }
            }
        }

        if !self.run_fused_pass3_remaining(
            &plan,
            &mut running,
            Pass3ExecContext {
                candidates,
                or_exclude,
                p3d_schedule,
                fuse_exact_biophys,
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
        if !plan.has_pass3_remaining_work(hoisted_p3d, ctx.fuse_exact_biophys) {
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
        let fuse_exact_biophys = ctx.fuse_exact_biophys;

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
                && (matches!(p3d_schedule, P3dPassSchedule::SeedAccInPass0ThenDefer)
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
            candidates,
            fuse_exact_biophys,
            precomputed_cluster_count,
        )
    }

    fn run_fused_pass3a_exact_and_constellations(
        &self,
        plan: &FusedAndPlan<'_>,
        running: &mut Option<RoaringBitmap>,
        candidates: Option<&RoaringBitmap>,
        fuse_exact_biophys: bool,
        precomputed_cluster_count: &mut Option<u64>,
    ) -> anyhow::Result<bool> {
        let (rem_compiled_biophys, rem_termini_filter): (
            &[CompiledBiophysPredicate],
            crate::reader::TerminiScanFilter,
        ) = if fuse_exact_biophys {
            (&[], crate::reader::TerminiScanFilter::FULL)
        } else {
            (&plan.compiled_exact_biophys, plan.termini_filter)
        };
        if !rem_compiled_biophys.is_empty()
            || rem_termini_filter.is_active()
            || !plan.exact_motif_preds.is_empty()
            || !plan.terminal_biophys_preds.is_empty()
            || !plan.tm_helices_preds.is_empty()
            || !plan.coiled_coils_preds.is_empty()
            || !plan.longest_idr_preds.is_empty()
        {
            *precomputed_cluster_count = None;
            let cand = running.as_ref().or(candidates);
            if cand.is_some_and(RoaringBitmap::is_empty) {
                return Ok(false);
            }
            let known_p3d_subset = (plan.has_3d_with_ensemble || !plan.p3d_preds.is_empty())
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
            let next = self.eval_exact_member_biophysics_and_motifs(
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
