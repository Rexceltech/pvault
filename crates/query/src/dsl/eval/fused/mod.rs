//! Multi-Predicate Conjunction Planner & Fused Scan Evaluators (`pvault_query::dsl::eval::fused`).

pub(crate) mod motif_eval;
mod pass_scans;
pub(crate) mod plan;

use pvault_core::biophysics::CompiledBiophysPredicate;
use roaring::RoaringBitmap;

use crate::dsl::ast::FilterExpr;
use crate::service::VaultService;
use pvault_storage::backend::VaultStorage;

use self::motif_eval::{ExactMemberPass3ASpec, ExactMotifScanScope};
use self::plan::{FusedAndPlan, collect_and_conjuncts};
use super::p3d_bridge::P3dBaseGuarantee;

/// Execution schedule for cross-vault `.p3d` predicates within `eval_fused_and` (`INV-P3D-1D-PREFILTER-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum P3dPassSchedule {
    /// Either no `.p3d` predicates exist or the attached `.p3d` vault is small (`<= 256` chains).
    StandardPass3B,
    /// Large `.p3d` vault with no 1D Pass 1 / Pass 2 / `SoaBiophysView` predicates: evaluate `.p3d`
    /// immediately after Pass 0.
    HoistBeforePass12,
    /// Large `.p3d` vault with cached `.p3djoin` and 1D Pass 1 / Pass 2 / `SoaBiophysView` predicates:
    /// seed `running` with `p3d_acc_matches_for_universe` in Pass 0, prune via 1D Pass 1/Pass 2 +
    /// `SoaBiophysView` first, and evaluate `.p3d` predicates on the narrowed survivors before Pass 3A.
    SeedAccInPass0ThenDefer,
}

impl<S: VaultStorage> VaultService<S> {
    pub(super) fn eval_fused_and(
        &self,
        children: &[FilterExpr],
        candidates: Option<&RoaringBitmap>,
    ) -> anyhow::Result<RoaringBitmap> {
        let mut ignored_cluster_count = None;
        self.eval_fused_and_with_cluster_count(children, candidates, &mut ignored_cluster_count)
    }

    pub(super) fn eval_fused_and_with_cluster_count(
        &self,
        children: &[FilterExpr],
        candidates: Option<&RoaringBitmap>,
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
        let plan =
            FusedAndPlan::from_flat_conjuncts_with_stats(flat, Some(self.reader().column_stats()));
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

        if matches!(p3d_schedule, P3dPassSchedule::HoistBeforePass12) {
            let cand = running.as_ref().or(candidates);
            if cand.is_some_and(RoaringBitmap::is_empty) {
                return Ok(RoaringBitmap::new());
            }
            let next = self.eval_fused_p3d_predicates(cand, &plan.p3d_preds);
            if next.is_empty() {
                return Ok(next);
            }
            running = Some(next);
        }

        let skip_pass12_for_centroid_motif =
            running.is_none() && candidates.is_none() && plan.is_pure_centroid_motif_scan();
        let fuse_exact_biophys = skip_pass12_for_centroid_motif
            || plan.can_fuse_exact_biophys_with_pass1_or_pass2(has_large_p3d);

        if !skip_pass12_for_centroid_motif {
            if fuse_exact_biophys || plan.can_fuse_cluster_and_seq_dir() {
                // Pipelined Pass 1 -> ZoneMap -> Pass 2 -> MemberBiophys Operator Fusion
                // (`INV-FUSED-CLUSTER-SEQ-SCAN` & `INV-BIOPHYS-ZONE-PRUNING`):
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
                // Pass 1: Fused Cluster-Level Pass (Tier-1 over surviving clusters)
                if !self.run_fused_pass1_clusters(
                    &plan,
                    &mut running,
                    candidates,
                    precomputed_cluster_count,
                )? {
                    *precomputed_cluster_count = Some(0);
                    return Ok(RoaringBitmap::new());
                }

                // Pass 2: Fused Tier-2 SeqDir Pass (single RawSeqEntry lookup per candidate)
                if !self.run_fused_pass2_seq_dir(&plan, &mut running, candidates)? {
                    *precomputed_cluster_count = Some(0);
                    return Ok(RoaringBitmap::new());
                }
            }
        }

        if !self.run_fused_pass3_remaining(
            &plan,
            &mut running,
            candidates,
            p3d_schedule,
            fuse_exact_biophys,
            precomputed_cluster_count,
        )? {
            *precomputed_cluster_count = Some(0);
            return Ok(RoaringBitmap::new());
        }

        Ok(running
            .or_else(|| candidates.cloned())
            .unwrap_or_else(|| self.full_universe_bitmap()))
    }

    pub(crate) fn choose_p3d_pass_schedule(
        &self,
        plan: &FusedAndPlan<'_>,
        candidates: Option<&RoaringBitmap>,
    ) -> (P3dPassSchedule, bool) {
        let p3d_num_chains = self
            .structure_vault()
            .map_or(0, |p3d| p3d.index_view().header().num_chains);
        let has_large_p3d = !plan.p3d_preds.is_empty() && p3d_num_chains > 256;
        // Empirically selective fused 1D scans (`INV-HIST-CROSSOVER-4`) also justify pruning in 1D
        // before evaluating `.p3d` predicates on the narrowed survivors.
        let est_1d_selective = has_large_p3d
            && plan
                .est_fused_1d_survival_permille(self.reader().column_stats())
                .is_some_and(|pm| {
                    let num_seqs = u64::from(self.reader().metadata().num_seqs());
                    num_seqs.saturating_mul(u64::from(pm)) / 1000
                        <= p3d_num_chains.saturating_mul(4)
                });
        let has_selective_pass0 = candidates
            .is_some_and(|c| c.len() <= p3d_num_chains.saturating_mul(4))
            || !plan.tier0_exprs.is_empty()
            || est_1d_selective;
        let defer_p3d_after_pass12 = has_large_p3d
            && has_selective_pass0
            && !self.is_coindexed_p3d()
            && self.p3d_join_bitmaps().is_some()
            && (plan.has_pass1_or_pass2() || !plan.compiled_exact_biophys.is_empty());
        let schedule = if defer_p3d_after_pass12 {
            P3dPassSchedule::SeedAccInPass0ThenDefer
        } else if has_large_p3d {
            P3dPassSchedule::HoistBeforePass12
        } else {
            P3dPassSchedule::StandardPass3B
        };
        (schedule, has_large_p3d)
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

    fn run_fused_pass3_remaining(
        &self,
        plan: &FusedAndPlan<'_>,
        running: &mut Option<RoaringBitmap>,
        candidates: Option<&RoaringBitmap>,
        p3d_schedule: P3dPassSchedule,
        fuse_exact_biophys: bool,
        precomputed_cluster_count: &mut Option<u64>,
    ) -> anyhow::Result<bool> {
        if !self.eval_expr_list_into_running(
            &plan.deferred_post_1d_exprs,
            running,
            candidates,
            precomputed_cluster_count,
        )? {
            return Ok(false);
        }

        // Pass 3B (Remaining): deferred large-vault `p3d_preds` (after 1D pruning), small vaults <= 256 chains,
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
        let rem_compiled_biophys: &[CompiledBiophysPredicate] = if fuse_exact_biophys {
            &[]
        } else {
            &plan.compiled_exact_biophys
        };
        if !rem_compiled_biophys.is_empty()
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
                && self
                    .structure_vault()
                    .is_some_and(|p3d| p3d.index_view().header().num_chains > 256)
                && self.p3d_join_bitmaps().is_some();
            let scope = ExactMotifScanScope {
                only_centroids: plan.only_centroids(),
                known_p3d_subset,
            };
            let next = self.eval_exact_member_biophysics_and_motifs(
                cand,
                ExactMemberPass3ASpec {
                    compiled_biophys: rem_compiled_biophys,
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
