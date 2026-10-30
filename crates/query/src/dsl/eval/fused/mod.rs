//! Multi-Predicate Conjunction Planner & Fused Scan Evaluators (`pvault_query::dsl::eval::fused`).

pub(crate) mod motif_eval;
mod pass_scans;
mod plan;

use pvault_core::biophysics::CompiledBiophysPredicate;
use roaring::RoaringBitmap;

use crate::backend::VaultStorage;
use crate::dsl::ast::FilterExpr;
use crate::service::VaultService;

use self::plan::{FusedAndPlan, collect_and_conjuncts};

impl<S: VaultStorage> VaultService<S> {
    pub(super) fn eval_fused_and(
        &self,
        children: &[FilterExpr],
        candidates: Option<&RoaringBitmap>,
    ) -> anyhow::Result<RoaringBitmap> {
        let mut flat = Vec::with_capacity(children.len());
        collect_and_conjuncts(children, &mut flat);
        if flat.is_empty() {
            return Ok(candidates
                .cloned()
                .unwrap_or_else(|| self.full_universe_bitmap()));
        }
        if flat.len() == 1 {
            return self.eval_expr_with_candidates(flat[0], candidates);
        }

        if candidates.is_some_and(RoaringBitmap::is_empty) {
            return Ok(RoaringBitmap::new());
        }
        let plan = FusedAndPlan::from_flat_conjuncts(flat);
        let mut running: Option<RoaringBitmap> = None;

        // Pass 3B (Hoisted when P3dJoinIndex + ChainPassBitset is active on large .p3d vaults):
        // Evaluates 550K chains in ~1-3 ms and prunes the candidate set before Pass 1 / Pass 2 scans.
        let hoist_p3d_preds = !plan.p3d_preds.is_empty()
            && self
                .structure_vault()
                .is_some_and(|p3d| p3d.index_view().header().num_chains > 256);

        // Pass 0: Tier-0 Bitmaps & Hoisted Coarse LengthBucket Unions
        if !self.run_fused_pass0(&plan, &mut running, candidates, hoist_p3d_preds)? {
            return Ok(RoaringBitmap::new());
        }

        if hoist_p3d_preds {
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
            || plan.can_fuse_exact_biophys_with_pass1_or_pass2(hoist_p3d_preds);

        if !skip_pass12_for_centroid_motif {
            if fuse_exact_biophys || plan.can_fuse_cluster_and_seq_dir() {
                // Pipelined Pass 1 -> ZoneMap -> Pass 2 -> MemberBiophys Operator Fusion
                // (`INV-FUSED-CLUSTER-SEQ-SCAN` & `INV-BIOPHYS-ZONE-PRUNING`):
                if !self.run_fused_pass1_and_pass2_pipelined(
                    &plan,
                    &mut running,
                    candidates,
                    fuse_exact_biophys,
                )? {
                    return Ok(RoaringBitmap::new());
                }
            } else {
                // Pass 1: Fused Cluster-Level Pass (Tier-1 over surviving clusters)
                if !self.run_fused_pass1_clusters(&plan, &mut running, candidates)? {
                    return Ok(RoaringBitmap::new());
                }

                // Pass 2: Fused Tier-2 SeqDir Pass (single RawSeqEntry lookup per candidate)
                if !self.run_fused_pass2_seq_dir(&plan, &mut running, candidates)? {
                    return Ok(RoaringBitmap::new());
                }
            }
        }

        if !self.run_fused_pass3_remaining(
            &plan,
            &mut running,
            candidates,
            hoist_p3d_preds,
            fuse_exact_biophys,
        )? {
            return Ok(RoaringBitmap::new());
        }

        Ok(running
            .or_else(|| candidates.cloned())
            .unwrap_or_else(|| self.full_universe_bitmap()))
    }

    fn run_fused_pass3_remaining(
        &self,
        plan: &FusedAndPlan<'_>,
        running: &mut Option<RoaringBitmap>,
        candidates: Option<&RoaringBitmap>,
        hoist_p3d_preds: bool,
        fuse_exact_biophys: bool,
    ) -> anyhow::Result<bool> {
        // Pass 3B (Remaining): non-hoisted `p3d_preds` (small vaults <= 256 chains) & `tier3b_other_exprs`
        // (`has_3d = false`, `NOT (<p3d_pred>)`, Tier-3B `OR`s) after Pass 1 & Pass 2 have narrowed `running`.
        if !hoist_p3d_preds && !plan.p3d_preds.is_empty() {
            let cand = running.as_ref().or(candidates);
            if cand.is_some_and(RoaringBitmap::is_empty) {
                return Ok(false);
            }
            let next = self.eval_fused_p3d_predicates(cand, &plan.p3d_preds);
            if next.is_empty() {
                return Ok(false);
            }
            *running = Some(next);
        }

        for expr in &plan.tier3b_other_exprs {
            let cand = running.as_ref().or(candidates);
            let next = self.eval_expr_with_candidates(expr, cand)?;
            if next.is_empty() {
                return Ok(false);
            }
            *running = Some(next);
        }

        // Pass 3A: Fused Tier-3A ExactMember Biophysics & PROSITE Motif Pass
        let rem_compiled_biophys: &[CompiledBiophysPredicate] = if fuse_exact_biophys {
            &[]
        } else {
            &plan.compiled_exact_biophys
        };
        if !rem_compiled_biophys.is_empty() || !plan.exact_motif_preds.is_empty() {
            let cand = running.as_ref().or(candidates);
            if cand.is_some_and(RoaringBitmap::is_empty) {
                return Ok(false);
            }
            let next = self.eval_exact_member_biophysics_and_motifs(
                cand,
                rem_compiled_biophys,
                &plan.exact_motif_preds,
                plan.only_centroids(),
            )?;
            if next.is_empty() {
                return Ok(false);
            }
            *running = Some(next);
        }

        for expr in &plan.tier3a_other_exprs {
            let cand = running.as_ref().or(candidates);
            let next = self.eval_expr_with_candidates(expr, cand)?;
            if next.is_empty() {
                return Ok(false);
            }
            *running = Some(next);
        }
        Ok(true)
    }
}
