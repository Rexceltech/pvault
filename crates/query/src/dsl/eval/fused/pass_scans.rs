//! Pass 0 (Index Bitmaps), Pass 1 (`ClusterDir`), and Pass 2 (`SeqDir` + `SeqBiophys`) scan evaluators (`pvault_query::dsl::eval::fused::pass_scans`).

use pvault_core::biophysics::CompiledBiophysPredicate;
use pvault_core::types::{LengthBucket, SeqId, SeqLenInterval};
use roaring::RoaringBitmap;

/// Candidate cardinality threshold below which fused scans switch from parallel shard scans to
/// direct $O(|C|)$ point probes (`INV-TINY-CANDIDATE-PROBE`).
const TINY_CANDIDATE_PROBE_CAP: u64 = 128;

use crate::dsl::ast::ConformationFilter;
use crate::dsl::eval::context::{DslEval, DslVaultEnv};
use crate::reader::{
    ClusterPass1ScanConfig, SingletonScanPolicy, SoaBiophysScanConfig, SoaScanFlags,
};
use pvault_storage::backend::VaultStorage;

use super::P3dPassSchedule;
use super::plan::FusedAndPlan;

impl<S: VaultStorage, E: DslVaultEnv<S> + ?Sized> DslEval<'_, S, E> {
    pub(super) fn run_fused_pass0(
        self,
        plan: &FusedAndPlan<'_>,
        running: &mut Option<RoaringBitmap>,
        initial_candidates: Option<&RoaringBitmap>,
        p3d_schedule: P3dPassSchedule,
    ) -> anyhow::Result<bool> {
        let num_seqs = self.reader().metadata().num_seqs();
        for expr in &plan.tier0_exprs {
            if let Some(cur) = running.as_mut() {
                if let crate::dsl::ast::FilterExpr::Bitmap(sb) = expr {
                    let bm = self.resolve_vault_scoped_bitmap(sb)?;
                    *cur &= bm;
                    Self::clamp_bitmap_to_vault(cur, num_seqs);
                    if cur.is_empty() {
                        return Ok(false);
                    }
                    continue;
                } else if let crate::dsl::ast::FilterExpr::Not(inner) = expr
                    && let crate::dsl::ast::FilterExpr::Bitmap(ex_sb) = inner.as_ref()
                {
                    let ex_bm = self.resolve_vault_scoped_bitmap(ex_sb)?;
                    *cur -= ex_bm;
                    Self::clamp_bitmap_to_vault(cur, num_seqs);
                    if cur.is_empty() {
                        return Ok(false);
                    }
                    continue;
                }
            }
            let cand = running.as_ref().or(initial_candidates);
            let next = self.eval_expr_with_candidates(expr, cand)?;
            if next.is_empty() {
                return Ok(false);
            }
            *running = Some(next);
        }

        let seed_3d_in_pass0 = match p3d_schedule {
            P3dPassSchedule::SeedAccInPass0ThenDefer => plan.implies_has_3d(),
            P3dPassSchedule::HoistBeforePass12 => {
                plan.has_3d_with_ensemble && !plan.has_positive_p3d_pred()
            }
            P3dPassSchedule::StandardPass3B => {
                plan.has_3d_with_ensemble
                    && (!plan.has_positive_p3d_pred() || plan.has_pass1_or_pass2())
            }
        };
        if seed_3d_in_pass0 {
            let cand = running.as_ref().or(initial_candidates);
            let next = self.eval_has_3d_filter(cand, ConformationFilter::With3dEnsemble);
            if next.is_empty() {
                return Ok(false);
            }
            *running = Some(next);
        }

        // Skip materializing a coarse LengthBucket union over the full vault when the query will
        // either restrict to `.p3d` chains (`p3d_schedule != StandardPass3B` or `has_3d_with_ensemble`),
        // execute without a SeqDir Pass 2 scan (or as a pure centroid motif scan using `SyncmerIndex`), or
        // immediately run a pipelined cluster/zone + SeqDir scan that checks `entry.seq_len` directly
        // without allocating a multi-hundred-million-bit intermediate bitmap.
        let has_tier0_candidates = running.is_some();
        let has_large_p3d = !matches!(p3d_schedule, P3dPassSchedule::StandardPass3B);
        let skip_full_vault_len_bucket_union = has_large_p3d
            || plan.has_3d_with_ensemble
            || (!has_tier0_candidates
                && initial_candidates.is_none()
                && (!plan.has_seq_dir_pass2() || plan.is_pure_centroid_motif_scan()))
            || (!has_tier0_candidates
                && plan.p3d_preds.is_empty()
                && plan.tier1_other_exprs.is_empty()
                && (plan.can_fuse_exact_biophys_with_pass1_or_pass2(false)
                    || plan.can_fuse_cluster_and_seq_dir()));

        if !plan.hoisted_len_bounds.is_empty() {
            return Ok(self.apply_hoisted_len_bucket_bounds(
                plan,
                running,
                initial_candidates,
                p3d_schedule,
                skip_full_vault_len_bucket_union,
            ));
        }

        Ok(true)
    }

    fn apply_hoisted_len_bucket_bounds(
        &self,
        plan: &FusedAndPlan<'_>,
        running: &mut Option<RoaringBitmap>,
        initial_candidates: Option<&RoaringBitmap>,
        p3d_schedule: P3dPassSchedule,
        skip_full_vault_len_bucket_union: bool,
    ) -> bool {
        let mut merged_iv = SeqLenInterval::FULL;
        for &iv in &plan.hoisted_len_bounds {
            let Some(next_iv) = merged_iv.intersect(iv) else {
                return false;
            };
            merged_iv = next_iv;
        }
        if skip_full_vault_len_bucket_union {
            return true;
        }
        let meta = self.reader().metadata();
        let (b_lo, b_hi) = merged_iv.spanning_length_buckets();
        let min_b = b_lo.as_usize();
        let max_b = b_hi.as_usize();
        let covers_all_buckets = merged_iv.covers_all_length_buckets();
        if let Some(cur) = running {
            if min_b == max_b {
                *cur &= meta.bitmap_for_length_bucket(b_lo);
                if cur.is_empty() {
                    return false;
                }
            }
        } else if let Some(init) = initial_candidates {
            if min_b == max_b {
                let intersected = init & meta.bitmap_for_length_bucket(b_lo);
                if intersected.is_empty() {
                    return false;
                }
                *running = Some(intersected);
            }
        } else if !covers_all_buckets && !matches!(p3d_schedule, P3dPassSchedule::HoistBeforePass12)
        {
            use roaring::MultiOps;

            let bucket_union = if min_b == max_b {
                meta.bitmap_for_length_bucket(b_lo).clone()
            } else {
                LengthBucket::ALL[min_b..=max_b]
                    .iter()
                    .map(|&b| meta.bitmap_for_length_bucket(b))
                    .symmetric_difference()
            };
            if bucket_union.is_empty() {
                return false;
            }
            *running = Some(bucket_union);
        }
        true
    }

    fn build_soa_biophys_scan_config<'a>(
        plan: &'a FusedAndPlan<'a>,
        compiled_biophys: &'a [CompiledBiophysPredicate],
    ) -> SoaBiophysScanConfig<'a> {
        let seq_len_bounds = plan.fused_soa_seq_len_bounds();
        let fuse_seq_len = seq_len_bounds.is_some();
        let has_seq_pred = plan.has_residual_seq_dir_pass2(fuse_seq_len);
        let flags = SoaScanFlags::empty()
            .with_flag_if(
                SoaScanFlags::HAS_CLUSTER_PRED,
                plan.has_residual_cluster_pass1(),
            )
            .with_flag_if(SoaScanFlags::HAS_SEQ_PRED, has_seq_pred)
            .with_flag_if(
                SoaScanFlags::NEEDS_MEMBER_DELTAS,
                plan.needs_member_deltas(),
            )
            .with_flag_if(SoaScanFlags::ONLY_CENTROIDS, plan.only_centroids())
            .with_flag_if(
                SoaScanFlags::INCLUDE_SINGLETONS,
                plan.can_match_any_singleton(),
            )
            .with_flag_if(
                SoaScanFlags::SINGLETON_NEEDS_PRED,
                plan.singleton_needs_residual_pred(fuse_seq_len),
            );
        SoaBiophysScanConfig {
            compiled_biophys,
            cluster_bounds: plan.cluster_bounds,
            seq_len_bounds,
            member_bounds: plan.member_bounds,
            termini: plan.termini_filter,
            flags,
        }
    }

    pub(super) fn run_fused_pass1_and_pass2_pipelined(
        &self,
        plan: &FusedAndPlan<'_>,
        compiled_biophys: &[CompiledBiophysPredicate],
        running: &mut Option<RoaringBitmap>,
        initial_candidates: Option<&RoaringBitmap>,
        fuse_exact_biophys: bool,
        precomputed_cluster_count: &mut Option<u64>,
    ) -> anyhow::Result<bool> {
        if running
            .as_ref()
            .or(initial_candidates)
            .is_some_and(RoaringBitmap::is_empty)
        {
            return Ok(false);
        }
        let reader = self.reader();
        let view = reader.index_view();
        // Broad Pass-0 bitmap deferral (`INV-HIST-CROSSOVER-4`): scan the full vault contiguously and
        // intersect afterwards instead of galloping through a broad candidate bitmap.
        let deferred_pass0 =
            if self.should_defer_broad_pass0(plan, running.as_ref(), initial_candidates) {
                running.take()
            } else {
                None
            };
        let base_cands = running.as_ref().or(initial_candidates);
        let _ent_guard = (base_cands.is_none() && !plan.conserved_pct_preds.is_empty())
            .then(|| reader.scoped_sequential_centroid_entropy());

        let active_biophys = if fuse_exact_biophys {
            compiled_biophys
        } else {
            &[]
        };

        let mut outcome = if deferred_pass0.is_none()
            && let Some(cands) = base_cands
            && cands.len() <= TINY_CANDIDATE_PROBE_CAP
        {
            Self::probe_tiny_candidates_pipelined(
                plan,
                active_biophys,
                &view,
                cands,
                fuse_exact_biophys,
            )
        } else if fuse_exact_biophys || view.soa_biophys().is_some() {
            let cfg = Self::build_soa_biophys_scan_config(plan, active_biophys);
            reader.filter_by_cluster_zone_and_seq_predicate_opt(
                base_cands,
                cfg,
                |cid, cmeta| plan.matches_cluster_pass1(&view, cid, cmeta),
                |_, entry| plan.matches_seq_dir_pass2(*entry),
            )
        } else {
            let singleton_policy =
                SingletonScanPolicy::from_can_match(plan.can_match_any_singleton());
            reader.filter_by_cluster_and_seq_predicate_with_policy_opt(
                base_cands,
                singleton_policy,
                |cid, cmeta| plan.matches_cluster_pass1(&view, cid, cmeta),
                |_, entry| plan.matches_seq_dir_pass2(*entry),
            )
        };
        if let Some(ref broad) = deferred_pass0 {
            outcome.bitmap &= broad;
        }
        if outcome.bitmap.is_empty() {
            return Ok(false);
        }
        *precomputed_cluster_count = if plan.tier2_other_exprs.is_empty()
            && plan.deferred_post_1d_exprs.is_empty()
            && deferred_pass0.is_none()
        {
            Some(outcome.matched_cluster_count)
        } else {
            None
        };
        *running = Some(outcome.bitmap);

        for expr in &plan.tier2_other_exprs {
            let cand = running.as_ref().or(initial_candidates);
            let next = self.eval_expr_with_candidates(expr, cand)?;
            if next.is_empty() {
                return Ok(false);
            }
            *running = Some(next);
        }
        Ok(true)
    }

    /// Decides whether a broad Pass-0 `running` bitmap (`> 25%` of the vault) should be intersected
    /// *after* a contiguous full-vault fused scan whose estimated survival is `< 12.5%`
    /// (`INV-HIST-CROSSOVER-4`). Restricted to plans without `.p3d` predicates so `.p3d` subset
    /// guarantees are unaffected; the result is identical because every fused predicate is
    /// evaluated pointwise per sequence (`f(B) = B ∩ f(U)`).
    fn should_defer_broad_pass0(
        &self,
        plan: &FusedAndPlan<'_>,
        running: Option<&RoaringBitmap>,
        initial_candidates: Option<&RoaringBitmap>,
    ) -> bool {
        const BROAD_PASS0_MIN_PERMILLE: u64 = 250;
        const SELECTIVE_SCAN_MAX_PERMILLE: u16 = 125;
        let Some(bm) = running else {
            return false;
        };
        if initial_candidates.is_some()
            || !plan.p3d_preds.is_empty()
            || plan.has_3d_with_ensemble
            || self.universe_mask().is_some()
        {
            return false;
        }
        let num_seqs = u64::from(self.reader().metadata().num_seqs());
        if num_seqs == 0
            || bm.len().saturating_mul(1000) <= num_seqs.saturating_mul(BROAD_PASS0_MIN_PERMILLE)
        {
            return false;
        }
        plan.est_fused_1d_survival_permille(self.reader().column_stats())
            .is_some_and(|pm| pm < SELECTIVE_SCAN_MAX_PERMILLE)
    }

    pub(super) fn run_fused_pass1_clusters(
        &self,
        plan: &FusedAndPlan<'_>,
        running: &mut Option<RoaringBitmap>,
        initial_candidates: Option<&RoaringBitmap>,
        precomputed_cluster_count: &mut Option<u64>,
    ) -> anyhow::Result<bool> {
        if plan.has_cluster_pass1() {
            let base_cands = running.as_ref().or(initial_candidates);
            if base_cands.is_some_and(RoaringBitmap::is_empty) {
                return Ok(false);
            }
            let reader = self.reader();
            let view = reader.index_view();
            let _ent_guard = (base_cands.is_none() && !plan.conserved_pct_preds.is_empty())
                .then(|| reader.scoped_sequential_centroid_entropy());
            let singleton_policy =
                SingletonScanPolicy::from_can_match(plan.can_match_any_singleton());
            let outcome = if let Some(cands) = base_cands
                && cands.len() <= TINY_CANDIDATE_PROBE_CAP
            {
                Self::probe_tiny_candidates_cluster_pass1(plan, &view, cands)
            } else {
                reader.filter_by_cluster_bounds_and_predicate_with_policy_opt(
                    base_cands,
                    ClusterPass1ScanConfig {
                        cluster_bounds: plan.cluster_bounds,
                        has_residual_pred: plan.has_residual_cluster_pass1(),
                        singleton_policy,
                    },
                    |cid, cmeta| plan.matches_cluster_pass1(&view, cid, cmeta),
                )
            };
            if outcome.bitmap.is_empty() {
                return Ok(false);
            }
            if plan.is_pure_cluster_pass1() {
                *precomputed_cluster_count = Some(outcome.matched_cluster_count);
            }
            *running = Some(outcome.bitmap);
        }

        for expr in &plan.tier1_other_exprs {
            let cand = running.as_ref().or(initial_candidates);
            let next = self.eval_expr_with_candidates(expr, cand)?;
            if next.is_empty() {
                return Ok(false);
            }
            *running = Some(next);
        }
        Ok(true)
    }

    pub(super) fn run_fused_pass2_seq_dir(
        &self,
        plan: &FusedAndPlan<'_>,
        running: &mut Option<RoaringBitmap>,
        initial_candidates: Option<&RoaringBitmap>,
    ) -> anyhow::Result<bool> {
        if plan.has_seq_dir_pass2() {
            let base_cands = running.as_ref().or(initial_candidates);
            if base_cands.is_some_and(RoaringBitmap::is_empty) {
                return Ok(false);
            }
            let out = if let Some(cands) = base_cands
                && cands.len() <= TINY_CANDIDATE_PROBE_CAP
            {
                let view = self.reader().index_view();
                let mut bm = RoaringBitmap::new();
                for raw_id in cands {
                    let Some(seq_id) = SeqId::new(raw_id) else {
                        continue;
                    };
                    let Some(entry) = view.seq_entry(seq_id) else {
                        continue;
                    };
                    if plan.matches_seq_dir_pass2(entry) {
                        bm.insert(raw_id);
                    }
                }
                bm
            } else {
                self.reader()
                    .filter_by_seq_entry_predicate(base_cands, |_, entry| {
                        plan.matches_seq_dir_pass2(*entry)
                    })
            };
            if out.is_empty() {
                return Ok(false);
            }
            *running = Some(out);
        }

        for expr in &plan.tier2_other_exprs {
            let cand = running.as_ref().or(initial_candidates);
            let next = self.eval_expr_with_candidates(expr, cand)?;
            if next.is_empty() {
                return Ok(false);
            }
            *running = Some(next);
        }
        Ok(true)
    }

    /// Direct point-probe evaluation for tiny candidate sets (`<= 128` `SeqId`s), avoiding
    /// parallel superblock/shard scan dispatch (`INV-TINY-CANDIDATE-PROBE`).
    fn probe_tiny_candidates_pipelined(
        plan: &FusedAndPlan<'_>,
        compiled_biophys: &[CompiledBiophysPredicate],
        view: &pvault_storage::format::PinnedIndexView<'_>,
        cands: &RoaringBitmap,
        fuse_exact_biophys: bool,
    ) -> crate::reader::ClusterFilterOutcome {
        let needs_soa = fuse_exact_biophys || plan.termini_filter.is_active();
        let soa = needs_soa.then(|| view.soa_biophys()).flatten();
        if needs_soa && soa.is_none() {
            return crate::reader::ClusterFilterOutcome::default();
        }
        let multi_end = view.header().multi_member_seq_end;
        let can_singleton = plan.can_match_any_singleton();
        let mut out = crate::reader::ClusterFilterOutcome::default();
        let mut last_cid: Option<u32> = None;
        for raw_id in cands {
            if u64::from(raw_id) >= multi_end && !can_singleton {
                continue;
            }
            let Some(seq_id) = SeqId::new(raw_id) else {
                continue;
            };
            let Some(cid) = view.cluster_id_for_seq(seq_id) else {
                continue;
            };
            let Some(cmeta) = view.cluster_meta(cid) else {
                continue;
            };
            if !plan.matches_cluster_pass1(view, cid, &cmeta) {
                continue;
            }
            let Some(entry) = view.seq_entry(seq_id) else {
                continue;
            };
            if !plan.matches_seq_dir_pass2(entry) {
                continue;
            }
            if let Some(soa_view) = &soa {
                if !plan.termini_filter.matches_soa(soa_view, raw_id as usize) {
                    continue;
                }
                if fuse_exact_biophys
                    && !soa_view.evaluate_member_for_cluster(
                        compiled_biophys,
                        raw_id as usize,
                        entry.seq_len,
                        usize::try_from(cid.get()).unwrap_or(usize::MAX),
                    )
                {
                    continue;
                }
            }
            out.bitmap.insert(raw_id);
            if last_cid != Some(cid.get()) {
                out.matched_cluster_count += 1;
                last_cid = Some(cid.get());
            }
        }
        out
    }

    fn probe_tiny_candidates_cluster_pass1(
        plan: &FusedAndPlan<'_>,
        view: &pvault_storage::format::PinnedIndexView<'_>,
        cands: &RoaringBitmap,
    ) -> crate::reader::ClusterFilterOutcome {
        let multi_end = view.header().multi_member_seq_end;
        let can_singleton = plan.can_match_any_singleton();
        let mut out = crate::reader::ClusterFilterOutcome::default();
        let mut last_cid: Option<u32> = None;
        for raw_id in cands {
            if u64::from(raw_id) >= multi_end && !can_singleton {
                continue;
            }
            let Some(seq_id) = SeqId::new(raw_id) else {
                continue;
            };
            let Some(cid) = view.cluster_id_for_seq(seq_id) else {
                continue;
            };
            let Some(cmeta) = view.cluster_meta(cid) else {
                continue;
            };
            if !plan.matches_cluster_pass1(view, cid, &cmeta) {
                continue;
            }
            out.bitmap.insert(raw_id);
            if last_cid != Some(cid.get()) {
                out.matched_cluster_count += 1;
                last_cid = Some(cid.get());
            }
        }
        out
    }
}
