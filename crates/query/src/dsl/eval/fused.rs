//! Multi-Predicate Conjunction Planner & Fused Scan Evaluators (`pvault_query::dsl::eval::fused`).

use bytes::Bytes;
use pvault_core::biophysics::{BiophysicsMetric, CompiledBiophysPredicate};
use pvault_core::packed::packed_5bit_byte_len;
use pvault_core::search::PrositePattern;
use pvault_core::types::{
    ClusterId, ClusterMemberRole, LengthBucket, Percentage, RawClusterMeta, RawSeqEntry, Residue,
    SeqId,
};
use pvault_storage::format::PinnedIndexView;
use rayon::prelude::*;
use roaring::RoaringBitmap;

use crate::backend::VaultStorage;
use crate::dsl::ast::{
    EvalCostTier, FieldPredicate, FilterExpr, MAX_EXACT_BIOPHYSICS_CANDIDATES, NumericPredicate,
    PredicatePolarity,
};
use crate::reader::{CentroidProfile, SoaBiophysScanConfig, VaultSearchExt};
use crate::service::{ConformationFilter, VaultService};

/// Partitioned 5-pass execution plan for a flattened `FilterExpr::And` conjunction.
struct FusedAndPlan<'a> {
    tier0_exprs: Vec<&'a FilterExpr>,
    hoisted_len_bounds: Vec<(u16, u16)>,
    has_3d_with_ensemble: bool,

    cluster_size_preds: Vec<&'a NumericPredicate<u32>>,
    centroid_len_preds: Vec<&'a NumericPredicate<u16>>,
    conserved_pct_preds: Vec<&'a NumericPredicate<f32>>,
    tier1_other_exprs: Vec<&'a FilterExpr>,

    is_centroid_preds: Vec<bool>,
    seq_len_preds: Vec<&'a NumericPredicate<u16>>,
    pct_id_preds: Vec<&'a NumericPredicate<Percentage>>,
    cov_preds: Vec<&'a NumericPredicate<Percentage>>,
    tier2_other_exprs: Vec<&'a FilterExpr>,

    p3d_preds: Vec<&'a FieldPredicate>,
    tier3b_other_exprs: Vec<&'a FilterExpr>,

    exact_biophys_preds: Vec<(BiophysicsMetric, &'a NumericPredicate<f32>)>,
    compiled_exact_biophys: Vec<CompiledBiophysPredicate>,
    exact_motif_preds: Vec<(&'a PrositePattern, PredicatePolarity)>,
    tier3a_other_exprs: Vec<&'a FilterExpr>,
}

impl<'a> FusedAndPlan<'a> {
    fn from_flat_conjuncts(flat: Vec<&'a FilterExpr>) -> Self {
        let mut plan = Self {
            tier0_exprs: Vec::new(),
            hoisted_len_bounds: Vec::new(),
            has_3d_with_ensemble: false,
            cluster_size_preds: Vec::new(),
            centroid_len_preds: Vec::new(),
            conserved_pct_preds: Vec::new(),
            tier1_other_exprs: Vec::new(),
            is_centroid_preds: Vec::new(),
            seq_len_preds: Vec::new(),
            pct_id_preds: Vec::new(),
            cov_preds: Vec::new(),
            tier2_other_exprs: Vec::new(),
            p3d_preds: Vec::new(),
            tier3b_other_exprs: Vec::new(),
            exact_biophys_preds: Vec::new(),
            compiled_exact_biophys: Vec::new(),
            exact_motif_preds: Vec::new(),
            tier3a_other_exprs: Vec::new(),
        };

        for expr in flat {
            match expr {
                FilterExpr::Pred(p) => plan.push_field_predicate(expr, p),
                _ => match expr.max_cost_tier() {
                    EvalCostTier::Tier0IndexBitmap => plan.tier0_exprs.push(expr),
                    EvalCostTier::Tier1ClusterDir => plan.tier1_other_exprs.push(expr),
                    EvalCostTier::Tier2SeqDir => plan.tier2_other_exprs.push(expr),
                    EvalCostTier::Tier3BStructure3D => plan.tier3b_other_exprs.push(expr),
                    EvalCostTier::Tier3ABiophysics1D => plan.tier3a_other_exprs.push(expr),
                },
            }
        }

        plan.tier0_exprs
            .sort_by_key(|e| matches!(e, FilterExpr::Not(_)));
        plan.exact_biophys_preds
            .sort_by_key(|(m, _)| m.eval_priority());
        plan.compiled_exact_biophys =
            compile_biophys_and_motif_bounds(&plan.exact_biophys_preds, &plan.exact_motif_preds);
        plan.p3d_preds.sort_by_key(|p| p.p3d_eval_priority());
        plan
    }

    fn push_field_predicate(&mut self, expr: &'a FilterExpr, p: &'a FieldPredicate) {
        match p {
            FieldPredicate::ClusterSize(np) => self.cluster_size_preds.push(np),
            FieldPredicate::CentroidLen(np) => self.centroid_len_preds.push(np),
            FieldPredicate::ConservedPct(np) => self.conserved_pct_preds.push(np),
            FieldPredicate::IsCentroid(want) => self.is_centroid_preds.push(*want),
            FieldPredicate::SeqLen(np) => {
                if let Some(bounds) = np.positive_bounds(0, u16::MAX) {
                    self.hoisted_len_bounds.push(bounds);
                }
                self.seq_len_preds.push(np);
            }
            FieldPredicate::PctId(np) => self.pct_id_preds.push(np),
            FieldPredicate::Cov(np) => self.cov_preds.push(np),
            FieldPredicate::StructureSource { .. }
            | FieldPredicate::Structure3diMotif { .. }
            | FieldPredicate::Structure3d { .. } => {
                self.p3d_preds.push(p);
            }
            FieldPredicate::Biophysics1d { metric, pred } => {
                self.exact_biophys_preds.push((*metric, pred));
            }
            FieldPredicate::PrositeMotif {
                pattern, polarity, ..
            } => {
                self.exact_motif_preds.push((pattern, *polarity));
            }
            FieldPredicate::Has3d(ConformationFilter::With3dEnsemble) => {
                self.has_3d_with_ensemble = true;
            }
            FieldPredicate::Has3d(ConformationFilter::Without3dEnsemble) => {
                self.tier3b_other_exprs.push(expr);
            }
            _ => self.tier0_exprs.push(expr),
        }
    }

    #[inline]
    const fn has_cluster_pass1(&self) -> bool {
        !self.cluster_size_preds.is_empty()
            || !self.centroid_len_preds.is_empty()
            || !self.conserved_pct_preds.is_empty()
    }

    #[inline]
    const fn has_seq_dir_pass2(&self) -> bool {
        !self.is_centroid_preds.is_empty()
            || !self.seq_len_preds.is_empty()
            || !self.pct_id_preds.is_empty()
            || !self.cov_preds.is_empty()
    }

    #[inline]
    const fn has_pass1_or_pass2(&self) -> bool {
        self.has_cluster_pass1()
            || !self.tier1_other_exprs.is_empty()
            || self.has_seq_dir_pass2()
            || !self.tier2_other_exprs.is_empty()
    }

    #[inline]
    const fn can_fuse_cluster_and_seq_dir(&self) -> bool {
        self.has_cluster_pass1() && self.tier1_other_exprs.is_empty() && self.has_seq_dir_pass2()
    }

    #[inline]
    fn can_fuse_exact_biophys_with_pass1_or_pass2(&self, hoist_p3d_preds: bool) -> bool {
        !self.compiled_exact_biophys.is_empty()
            && self.tier1_other_exprs.is_empty()
            && self.tier2_other_exprs.is_empty()
            && self.tier3b_other_exprs.is_empty()
            && (hoist_p3d_preds || self.p3d_preds.is_empty())
            && (self.has_cluster_pass1() || self.has_seq_dir_pass2())
    }

    #[inline]
    fn only_centroids(&self) -> bool {
        self.is_centroid_preds.contains(&true) && !self.is_centroid_preds.contains(&false)
    }

    #[inline]
    const fn needs_member_deltas(&self) -> bool {
        !self.is_centroid_preds.is_empty()
            || !self.pct_id_preds.is_empty()
            || !self.cov_preds.is_empty()
    }

    #[inline]
    fn can_match_any_singleton(&self) -> bool {
        let Some(p100) = Percentage::new(100) else {
            return false;
        };
        self.cluster_size_preds.iter().all(|np| np.matches_ord(1))
            && self
                .conserved_pct_preds
                .iter()
                .all(|np| np.matches_f32(100.0))
            && self.is_centroid_preds.iter().all(|&want| want)
            && self.pct_id_preds.iter().all(|np| np.matches_ord(p100))
            && self.cov_preds.iter().all(|np| np.matches_ord(p100))
    }

    #[inline]
    const fn singleton_needs_pred(&self) -> bool {
        !self.centroid_len_preds.is_empty() || !self.seq_len_preds.is_empty()
    }

    #[inline]
    fn matches_cluster_pass1(
        &self,
        view: &PinnedIndexView<'_>,
        cid: ClusterId,
        cmeta: &RawClusterMeta,
    ) -> bool {
        if !self
            .cluster_size_preds
            .iter()
            .all(|np| np.matches_ord(cmeta.member_count))
        {
            return false;
        }
        if !self
            .centroid_len_preds
            .iter()
            .all(|np| np.matches_ord(cmeta.centroid_len))
        {
            return false;
        }
        if !self.conserved_pct_preds.is_empty() {
            let Some(pct) = view.cluster_conserved_pct(cid) else {
                return false;
            };
            if !self
                .conserved_pct_preds
                .iter()
                .all(|np| np.matches_f32(pct))
            {
                return false;
            }
        }
        true
    }

    #[inline]
    fn matches_seq_dir_pass2(&self, entry: RawSeqEntry) -> bool {
        if !self
            .is_centroid_preds
            .iter()
            .all(|&want| (entry.local_delta_len == 0) == want)
        {
            return false;
        }
        if !self
            .seq_len_preds
            .iter()
            .all(|np| np.matches_ord(entry.seq_len))
        {
            return false;
        }
        if !self.pct_id_preds.is_empty() {
            let Some(pct) = Percentage::new(entry.pct_id_to_centroid) else {
                return false;
            };
            if !self.pct_id_preds.iter().all(|np| np.matches_ord(pct)) {
                return false;
            }
        }
        if !self.cov_preds.is_empty() {
            let Some(cov) = Percentage::new(entry.cov_to_centroid) else {
                return false;
            };
            if !self.cov_preds.iter().all(|np| np.matches_ord(cov)) {
                return false;
            }
        }
        true
    }
}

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

        if running.is_none()
            && let Some(init) = candidates
        {
            running = Some(init.clone());
        }

        let fuse_exact_biophys = plan.can_fuse_exact_biophys_with_pass1_or_pass2(hoist_p3d_preds);

        if fuse_exact_biophys || plan.can_fuse_cluster_and_seq_dir() {
            // Pipelined Pass 1 -> ZoneMap -> Pass 2 -> MemberBiophys Operator Fusion
            // (`INV-FUSED-CLUSTER-SEQ-SCAN` & `INV-BIOPHYS-ZONE-PRUNING`):
            if !self.run_fused_pass1_and_pass2_pipelined(&plan, &mut running, fuse_exact_biophys)? {
                return Ok(RoaringBitmap::new());
            }
        } else {
            // Pass 1: Fused Cluster-Level Pass (Tier-1 over surviving clusters)
            if !self.run_fused_pass1_clusters(&plan, &mut running)? {
                return Ok(RoaringBitmap::new());
            }

            // Pass 2: Fused Tier-2 SeqDir Pass (single RawSeqEntry lookup per candidate)
            if !self.run_fused_pass2_seq_dir(&plan, &mut running)? {
                return Ok(RoaringBitmap::new());
            }
        }

        // Pass 3B (Remaining): non-hoisted `p3d_preds` (small vaults <= 256 chains) & `tier3b_other_exprs`
        // (`has_3d = false`, `NOT (<p3d_pred>)`, Tier-3B `OR`s) after Pass 1 & Pass 2 have narrowed `running`.
        if !hoist_p3d_preds && !plan.p3d_preds.is_empty() {
            if running.as_ref().is_some_and(RoaringBitmap::is_empty) {
                return Ok(RoaringBitmap::new());
            }
            let next = self.eval_fused_p3d_predicates(running.as_ref(), &plan.p3d_preds);
            if next.is_empty() {
                return Ok(next);
            }
            running = Some(next);
        }

        for expr in &plan.tier3b_other_exprs {
            let next = self.eval_expr_with_candidates(expr, running.as_ref())?;
            if next.is_empty() {
                return Ok(next);
            }
            running = Some(next);
        }

        // Pass 3A: Fused Tier-3A ExactMember Biophysics & PROSITE Motif Pass
        let rem_compiled_biophys: &[CompiledBiophysPredicate] = if fuse_exact_biophys {
            &[]
        } else {
            &plan.compiled_exact_biophys
        };
        if !rem_compiled_biophys.is_empty() || !plan.exact_motif_preds.is_empty() {
            if running.as_ref().is_some_and(RoaringBitmap::is_empty) {
                return Ok(RoaringBitmap::new());
            }
            let next = self.eval_exact_member_biophysics_and_motifs(
                running.as_ref(),
                rem_compiled_biophys,
                &plan.exact_motif_preds,
            )?;
            if next.is_empty() {
                return Ok(next);
            }
            running = Some(next);
        }

        for expr in &plan.tier3a_other_exprs {
            let next = self.eval_expr_with_candidates(expr, running.as_ref())?;
            if next.is_empty() {
                return Ok(next);
            }
            running = Some(next);
        }

        Ok(running.unwrap_or_else(|| self.full_universe_bitmap()))
    }

    fn run_fused_pass0(
        &self,
        plan: &FusedAndPlan<'_>,
        running: &mut Option<RoaringBitmap>,
        initial_candidates: Option<&RoaringBitmap>,
        hoist_p3d_preds: bool,
    ) -> anyhow::Result<bool> {
        for expr in &plan.tier0_exprs {
            let cand = running.as_ref().or(initial_candidates);
            let next = self.eval_expr_with_candidates(expr, cand)?;
            if next.is_empty() {
                return Ok(false);
            }
            *running = Some(next);
        }

        if plan.has_3d_with_ensemble
            && !hoist_p3d_preds
            && (plan.p3d_preds.is_empty() || plan.has_pass1_or_pass2())
        {
            let cand = running.as_ref().or(initial_candidates);
            let next = self.eval_has_3d_filter(cand, ConformationFilter::With3dEnsemble);
            if next.is_empty() {
                return Ok(false);
            }
            *running = Some(next);
        }

        // Skip materializing a coarse LengthBucket union over the full vault when the query will
        // either restrict to `.p3d` chains (`hoist_p3d_preds` or `has_3d_with_ensemble`) or
        // immediately run a pipelined cluster/zone + SeqDir scan that checks `entry.seq_len` directly
        // without allocating a multi-hundred-million-bit intermediate bitmap.
        let has_prior_candidates = running.is_some() || initial_candidates.is_some();
        let skip_full_vault_len_bucket_union = hoist_p3d_preds
            || plan.has_3d_with_ensemble
            || (!has_prior_candidates
                && plan.p3d_preds.is_empty()
                && plan.tier1_other_exprs.is_empty()
                && (plan.can_fuse_exact_biophys_with_pass1_or_pass2(false)
                    || plan.can_fuse_cluster_and_seq_dir()));

        if !plan.hoisted_len_bounds.is_empty() {
            let mut merged_min = 0u16;
            let mut merged_max = u16::MAX;
            for &(lo, hi) in &plan.hoisted_len_bounds {
                merged_min = merged_min.max(lo);
                merged_max = merged_max.min(hi);
            }
            if merged_min > merged_max {
                return Ok(false);
            }
            if !skip_full_vault_len_bucket_union {
                let meta = self.reader().metadata();
                let min_b = LengthBucket::from_len(merged_min).as_usize();
                let max_b = LengthBucket::from_len(merged_max).as_usize();
                if let Some(cur) = running {
                    // When a single LengthBucket covers `[merged_min..=merged_max]`, intersect `cur`
                    // in-place in O(containers(cur)) with zero allocation. When spanning multiple
                    // LengthBuckets (`min_b < max_b`), skip materializing a multi-hundred-million-bit
                    // full-vault union because `cur` is already filtered by Tier-0 bitmaps and Pass 2
                    // (`seq_len_preds`) checks `entry.seq_len` directly.
                    if min_b == max_b {
                        *cur &= meta.bitmap_for_length_bucket(LengthBucket::ALL[min_b]);
                        if cur.is_empty() {
                            return Ok(false);
                        }
                    }
                } else if let Some(init) = initial_candidates {
                    if min_b == max_b {
                        let mut intersected = meta
                            .bitmap_for_length_bucket(LengthBucket::ALL[min_b])
                            .clone();
                        intersected &= init;
                        if intersected.is_empty() {
                            return Ok(false);
                        }
                        *running = Some(intersected);
                    }
                } else {
                    let mut bucket_union = meta
                        .bitmap_for_length_bucket(LengthBucket::ALL[min_b])
                        .clone();
                    for b_idx in (min_b + 1)..=max_b {
                        bucket_union |= meta.bitmap_for_length_bucket(LengthBucket::ALL[b_idx]);
                    }
                    if bucket_union.is_empty() {
                        return Ok(false);
                    }
                    *running = Some(bucket_union);
                }
            }
        }

        Ok(true)
    }

    fn run_fused_pass1_and_pass2_pipelined(
        &self,
        plan: &FusedAndPlan<'_>,
        running: &mut Option<RoaringBitmap>,
        fuse_exact_biophys: bool,
    ) -> anyhow::Result<bool> {
        if running.as_ref().is_some_and(RoaringBitmap::is_empty) {
            return Ok(false);
        }
        let reader = self.reader();
        let view = reader.index_view();
        let _ent_guard = (running.is_none() && !plan.conserved_pct_preds.is_empty())
            .then(|| reader.scoped_sequential_centroid_entropy());

        let next = if fuse_exact_biophys {
            let has_seq_pred = plan.has_seq_dir_pass2();
            let cfg = SoaBiophysScanConfig {
                compiled_biophys: &plan.compiled_exact_biophys,
                has_cluster_pred: plan.has_cluster_pass1(),
                has_seq_pred,
                needs_member_deltas: plan.needs_member_deltas(),
                only_centroids: plan.only_centroids(),
                include_singletons: plan.can_match_any_singleton(),
                singleton_needs_pred: plan.singleton_needs_pred(),
            };
            reader.filter_by_cluster_zone_and_seq_predicate_opt(
                running.as_ref(),
                cfg,
                |cid, cmeta| plan.matches_cluster_pass1(&view, cid, cmeta),
                |_, entry| plan.matches_seq_dir_pass2(*entry),
            )
        } else {
            reader.filter_by_cluster_and_seq_predicate_opt(
                running.as_ref(),
                |cid, cmeta| plan.matches_cluster_pass1(&view, cid, cmeta),
                |_, entry| plan.matches_seq_dir_pass2(*entry),
            )
        };
        if next.is_empty() {
            return Ok(false);
        }
        *running = Some(next);

        for expr in &plan.tier2_other_exprs {
            let next = self.eval_expr_with_candidates(expr, running.as_ref())?;
            if next.is_empty() {
                return Ok(false);
            }
            *running = Some(next);
        }
        Ok(true)
    }

    fn run_fused_pass1_clusters(
        &self,
        plan: &FusedAndPlan<'_>,
        running: &mut Option<RoaringBitmap>,
    ) -> anyhow::Result<bool> {
        if plan.has_cluster_pass1() {
            if running.as_ref().is_some_and(RoaringBitmap::is_empty) {
                return Ok(false);
            }
            let reader = self.reader();
            let view = reader.index_view();
            let _ent_guard = (running.is_none() && !plan.conserved_pct_preds.is_empty())
                .then(|| reader.scoped_sequential_centroid_entropy());
            let next = reader.filter_by_cluster_predicate_opt(running.as_ref(), |cid, cmeta| {
                plan.matches_cluster_pass1(&view, cid, cmeta)
            });
            if next.is_empty() {
                return Ok(false);
            }
            *running = Some(next);
        }

        for expr in &plan.tier1_other_exprs {
            let next = self.eval_expr_with_candidates(expr, running.as_ref())?;
            if next.is_empty() {
                return Ok(false);
            }
            *running = Some(next);
        }
        Ok(true)
    }

    fn run_fused_pass2_seq_dir(
        &self,
        plan: &FusedAndPlan<'_>,
        running: &mut Option<RoaringBitmap>,
    ) -> anyhow::Result<bool> {
        if plan.has_seq_dir_pass2() {
            if running.as_ref().is_some_and(RoaringBitmap::is_empty) {
                return Ok(false);
            }
            let out = self
                .reader()
                .filter_by_seq_entry_predicate(running.as_ref(), |_, entry| {
                    plan.matches_seq_dir_pass2(*entry)
                });
            if out.is_empty() {
                return Ok(false);
            }
            *running = Some(out);
        }

        for expr in &plan.tier2_other_exprs {
            let next = self.eval_expr_with_candidates(expr, running.as_ref())?;
            if next.is_empty() {
                return Ok(false);
            }
            *running = Some(next);
        }
        Ok(true)
    }

    pub(super) fn eval_fused_biophysics_and_motifs(
        &self,
        candidates: Option<&RoaringBitmap>,
        biophys_preds: &[(BiophysicsMetric, &NumericPredicate<f32>)],
        motif_preds: &[(&PrositePattern, PredicatePolarity)],
    ) -> anyhow::Result<RoaringBitmap> {
        if candidates.is_some_and(RoaringBitmap::is_empty)
            || (biophys_preds.is_empty() && motif_preds.is_empty())
        {
            return Ok(RoaringBitmap::new());
        }
        let compiled_biophys = compile_biophys_and_motif_bounds(biophys_preds, motif_preds);
        self.eval_exact_member_biophysics_and_motifs(candidates, &compiled_biophys, motif_preds)
    }

    pub(crate) fn eval_centroid_motif_fallback(
        &self,
        candidates: Option<&RoaringBitmap>,
        motif_preds: &[(&PrositePattern, PredicatePolarity)],
    ) -> RoaringBitmap {
        let reader = self.reader();
        let mut current: Option<RoaringBitmap> = candidates.cloned();
        let mut unanchored: Vec<(&PrositePattern, PredicatePolarity)> = Vec::new();

        for &(pat, pol) in motif_preds {
            if pat.strict_syncmer_anchors().is_empty() {
                unanchored.push((pat, pol));
            } else {
                match pol {
                    PredicatePolarity::Positive => {
                        let hits = reader.scan_centroids_prosite(pat, current.as_ref());
                        if hits.is_empty() {
                            return RoaringBitmap::new();
                        }
                        current = Some(hits);
                    }
                    PredicatePolarity::Negated => {
                        let hits = reader.scan_centroids_prosite(pat, current.as_ref());
                        if !hits.is_empty() {
                            let base = current.unwrap_or_else(|| self.full_universe_bitmap());
                            let diff = base - hits;
                            if diff.is_empty() {
                                return RoaringBitmap::new();
                            }
                            current = Some(diff);
                        }
                    }
                }
            }
        }

        if unanchored.is_empty() {
            return current.unwrap_or_else(|| self.full_universe_bitmap());
        }

        let view = reader.index_view();
        let arena = view.centroid_aa_arena();
        let _seq_guard = current
            .is_none()
            .then(|| reader.scoped_sequential_centroids());
        reader.filter_by_cluster_predicate_opt(current.as_ref(), |cid, cmeta| {
            let len = cmeta.centroid_len;
            let Some(off) = view.canonical_seq_offset(cid) else {
                return false;
            };
            let Ok(off_usize) = usize::try_from(off) else {
                return false;
            };
            let aa_bytes = packed_5bit_byte_len(len as usize);
            let Some(aa_slice) = arena.get(off_usize..off_usize + aa_bytes) else {
                return false;
            };
            matches_packed_motifs(aa_slice, len, &unanchored)
        })
    }

    fn eval_exact_member_biophysics_and_motifs(
        &self,
        candidates: Option<&RoaringBitmap>,
        compiled_biophys: &[CompiledBiophysPredicate],
        motif_preds: &[(&PrositePattern, PredicatePolarity)],
    ) -> anyhow::Result<RoaringBitmap> {
        let reader = self.reader();
        let owned_base;
        let active_base = if compiled_biophys.is_empty() {
            if let Some(bm) = candidates {
                bm
            } else {
                owned_base = self.full_universe_bitmap();
                &owned_base
            }
        } else {
            let cfg = SoaBiophysScanConfig {
                compiled_biophys,
                has_cluster_pred: false,
                has_seq_pred: false,
                needs_member_deltas: false,
                only_centroids: false,
                include_singletons: true,
                singleton_needs_pred: false,
            };
            owned_base = reader.filter_by_cluster_zone_and_seq_predicate_opt(
                candidates,
                cfg,
                |_, _| true,
                |_, _| true,
            );
            if motif_preds.is_empty() || owned_base.is_empty() {
                return Ok(owned_base);
            }
            &owned_base
        };

        if motif_preds.is_empty() {
            return Ok(active_base.clone());
        }

        if active_base.len() > MAX_EXACT_BIOPHYSICS_CANDIDATES {
            return Ok(self.eval_centroid_motif_fallback(Some(active_base), motif_preds));
        }
        if active_base.len() >= 256 {
            let candidates: Vec<u32> = active_base.iter().collect();
            let target_chunks = (rayon::current_num_threads() * 4).clamp(8, 64);
            let chunk_len = candidates.len().div_ceil(target_chunks).max(64);
            return candidates
                .par_chunks(chunk_len)
                .map(|chunk| self.eval_exact_member_motif_chunk(chunk, motif_preds))
                .try_reduce(RoaringBitmap::new, |mut a, b| {
                    a |= b;
                    Ok(a)
                });
        }
        let candidates: Vec<u32> = active_base.iter().collect();
        self.eval_exact_member_motif_chunk(&candidates, motif_preds)
    }

    #[inline]
    fn try_eval_p3d_motif_fast_path(
        p3d_bridge: Option<(
            &crate::p3d::StructureVaultReader<crate::p3d::LocalP3dMmapStorage>,
            &crate::service::P3dJoinIndex,
        )>,
        seq_id: SeqId,
        min_positive_len: u16,
        motif_preds: &[(&PrositePattern, PredicatePolarity)],
        cursor_join_idx: &mut usize,
        seq_scratch: &mut Vec<Residue>,
    ) -> Option<bool> {
        let (p3d, join_idx) = p3d_bridge?;
        if !join_idx.acc_matches.contains(seq_id.get()) {
            return None;
        }
        let join_entry = join_idx.lookup_anchored_seq_entry_from(seq_id, cursor_join_idx)?;
        if join_entry.slice_len < min_positive_len {
            return Some(false);
        }
        match p3d.resolve_residue_slice(
            join_entry.chain_id,
            join_entry.chain_start_0based,
            join_entry.slice_len,
        )? {
            crate::p3d::P3dResidueSlice::FullChainPacked { packed_5bit, len } => {
                Some(matches_packed_motifs(packed_5bit, len, motif_preds))
            }
            slice @ crate::p3d::P3dResidueSlice::SubChainWindow { .. } => {
                if slice.unpack_into(seq_scratch) {
                    Some(
                        motif_preds
                            .iter()
                            .all(|(pat, pol)| pol.apply(pat.is_match(seq_scratch))),
                    )
                } else {
                    None
                }
            }
        }
    }

    fn eval_exact_member_motif_chunk(
        &self,
        chunk: &[u32],
        motif_preds: &[(&PrositePattern, PredicatePolarity)],
    ) -> anyhow::Result<RoaringBitmap> {
        let reader = self.reader();
        let mut out = RoaringBitmap::new();
        let mut run_start = 0u32;
        let mut run_end = 0u32;

        let min_positive_len: u16 = motif_preds
            .iter()
            .filter(|(_, pol)| matches!(pol, PredicatePolarity::Positive))
            .map(|(pat, _)| u16::try_from(pat.min_len()).unwrap_or(u16::MAX))
            .max()
            .unwrap_or(0);

        let view = reader.index_view();
        let arena = view.centroid_aa_arena();
        let p3d_bridge = self.structure_vault().and_then(|p3d| {
            if p3d.has_packed_residues() {
                Some((p3d.as_ref(), self.p3d_join_bitmaps()?))
            } else {
                None
            }
        });
        let mut cursor_join_idx = 0usize;
        let mut cursor_cluster_idx = 0usize;
        let mut seq_cluster_cache: Option<(ClusterId, CentroidProfile, Bytes)> = None;
        let mut seq_scratch: Vec<Residue> = Vec::with_capacity(512);

        for (idx, &raw_id) in chunk.iter().enumerate() {
            let Some(seq_id) = SeqId::new(raw_id) else {
                continue;
            };
            let matched = if let Some(p3d_hit) = Self::try_eval_p3d_motif_fast_path(
                p3d_bridge,
                seq_id,
                min_positive_len,
                motif_preds,
                &mut cursor_join_idx,
                &mut seq_scratch,
            ) {
                p3d_hit
            } else {
                let Some((cluster_id, cluster_meta)) =
                    view.cluster_id_for_seq_from(seq_id, cursor_cluster_idx)
                else {
                    continue;
                };
                cursor_cluster_idx = cluster_id.get() as usize;
                let Some((entry, role)) = view.resolve_cluster_member(&cluster_meta, seq_id) else {
                    continue;
                };
                if entry.seq_len < min_positive_len {
                    continue;
                }
                match role {
                    ClusterMemberRole::Centroid => {
                        let len = cluster_meta.centroid_len;
                        let Some(off) = view.canonical_seq_offset(cluster_id) else {
                            continue;
                        };
                        let Ok(off_usize) = usize::try_from(off) else {
                            continue;
                        };
                        let aa_bytes = packed_5bit_byte_len(len as usize);
                        arena
                            .get(off_usize..off_usize + aa_bytes)
                            .is_some_and(|aa_slice| {
                                matches_packed_motifs(aa_slice, len, motif_preds)
                            })
                    }
                    ClusterMemberRole::DeltaRecord { .. } => {
                        let has_more_in_cluster = chunk.get(idx + 1).is_some_and(|&next_raw| {
                            cluster_meta.seq_id_range().contains(&next_raw)
                        });
                        reader.decode_resolved_member_with_cluster_cache(
                            cluster_id,
                            &cluster_meta,
                            &entry,
                            role,
                            has_more_in_cluster,
                            &mut seq_cluster_cache,
                            &mut seq_scratch,
                        )?;
                        motif_preds
                            .iter()
                            .all(|(pat, pol)| pol.apply(pat.is_match(&seq_scratch)))
                    }
                }
            };

            if matched {
                if run_start < run_end && raw_id == run_end {
                    run_end = raw_id.saturating_add(1);
                } else {
                    if run_start < run_end {
                        out.insert_range(run_start..run_end);
                    }
                    run_start = raw_id;
                    run_end = raw_id.saturating_add(1);
                }
            }
        }
        if run_start < run_end {
            out.insert_range(run_start..run_end);
        }
        Ok(out)
    }
}

fn compile_biophys_and_motif_bounds(
    biophys_preds: &[(BiophysicsMetric, &NumericPredicate<f32>)],
    motif_preds: &[(&PrositePattern, PredicatePolarity)],
) -> Vec<CompiledBiophysPredicate> {
    let mut compiled: Vec<CompiledBiophysPredicate> = biophys_preds
        .iter()
        .map(|&(m, p)| CompiledBiophysPredicate::from_predicate(m, |v| p.matches_f32(v)))
        .collect();

    let mut min_cys = 0u16;
    let mut min_trp_tyr = 0u16;
    let mut min_pro = 0u16;
    for &(pat, polarity) in motif_preds {
        if matches!(polarity, PredicatePolarity::Positive) {
            let b = pat.composition_bounds();
            min_cys = min_cys.max(b.min_cys);
            min_trp_tyr = min_trp_tyr.max(b.min_trp_tyr);
            min_pro = min_pro.max(b.min_pro);
        }
    }
    if min_cys > 0 {
        let lo = f32::from(min_cys);
        compiled.push(CompiledBiophysPredicate::from_predicate(
            BiophysicsMetric::CysCount,
            |v| v >= lo,
        ));
    }
    if min_trp_tyr > 0 {
        let lo = f32::from(min_trp_tyr);
        compiled.push(CompiledBiophysPredicate::from_predicate(
            BiophysicsMetric::TrpTyrCount,
            |v| v >= lo,
        ));
    }
    if min_pro > 0 {
        let lo = f32::from(min_pro);
        compiled.push(CompiledBiophysPredicate::from_predicate(
            BiophysicsMetric::ProCount,
            |v| v >= lo,
        ));
    }
    compiled.sort_by_key(|cp| {
        (
            cp.needs_seq_len(),
            cp.active_quantized_bins(),
            cp.metric().eval_priority(),
        )
    });
    compiled
}

#[inline]
fn matches_packed_motifs(
    aa_slice: &[u8],
    len: u16,
    motif_preds: &[(&PrositePattern, PredicatePolarity)],
) -> bool {
    motif_preds
        .iter()
        .all(|(pat, pol)| pol.apply(pat.is_match_packed(aa_slice, len)))
}

fn collect_and_conjuncts<'a>(children: &'a [FilterExpr], out: &mut Vec<&'a FilterExpr>) {
    for child in children {
        if let FilterExpr::And(nested) = child {
            collect_and_conjuncts(nested, out);
        } else {
            out.push(child);
        }
    }
}
