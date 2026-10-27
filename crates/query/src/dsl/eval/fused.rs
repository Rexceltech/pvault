//! Multi-Predicate Conjunction Planner & Fused Scan Evaluators (`pvault_query::dsl::eval::fused`).

use bytes::Bytes;
use pvault_core::biophysics::{AaComposition, BiophysicsMetric, CompiledBiophysPredicate};
use pvault_core::packed::packed_5bit_byte_len;
use pvault_core::search::PrositePattern;
use pvault_core::types::{
    ClusterId, ClusterMemberRole, LengthBucket, Percentage, RawClusterBiophysZone, RawClusterMeta,
    RawSeqBiophys, RawSeqEntry, Residue, SeqId, ZoneMatch,
};
use pvault_storage::format::PinnedIndexView;
use rayon::prelude::*;
use roaring::RoaringBitmap;

use crate::backend::VaultStorage;
use crate::dsl::ast::{
    BiophysicsEvalMode, EvalCostTier, FieldPredicate, FilterExpr, MAX_EXACT_BIOPHYSICS_CANDIDATES,
    NumericPredicate, PredicatePolarity,
};
use crate::reader::{CentroidProfile, VaultSearchExt};
use crate::service::{ConformationFilter, VaultService};

#[inline]
fn evaluate_biophys_zone_conjunction(
    preds: &[CompiledBiophysPredicate],
    zone: &RawClusterBiophysZone,
) -> ZoneMatch {
    let mut all_match = true;
    for cp in preds {
        match cp.evaluate_zone(zone) {
            ZoneMatch::NoneMatch => return ZoneMatch::NoneMatch,
            ZoneMatch::SomeMayMatch => all_match = false,
            ZoneMatch::AllMatch => {}
        }
    }
    if all_match {
        ZoneMatch::AllMatch
    } else {
        ZoneMatch::SomeMayMatch
    }
}

#[inline]
fn evaluate_biophys_member_conjunction(
    preds: &[CompiledBiophysPredicate],
    bio: &RawSeqBiophys,
    seq_len: u16,
    mean_res_mass_q: u8,
) -> bool {
    preds
        .iter()
        .all(|cp| cp.evaluate_member(bio, seq_len, mean_res_mass_q))
}

/// Partitioned 5-pass execution plan for a flattened `FilterExpr::And` conjunction.
struct FusedAndPlan<'a> {
    tier0_exprs: Vec<&'a FilterExpr>,
    hoisted_len_bounds: Vec<(u16, u16)>,
    has_3d_with_ensemble: bool,

    cluster_size_preds: Vec<&'a NumericPredicate<u32>>,
    centroid_len_preds: Vec<&'a NumericPredicate<u16>>,
    conserved_pct_preds: Vec<&'a NumericPredicate<f32>>,
    anchored_centroid_motifs: Vec<&'a PrositePattern>,
    centroid_biophys_preds: Vec<(BiophysicsMetric, &'a NumericPredicate<f32>)>,
    compiled_centroid_biophys: Vec<CompiledBiophysPredicate>,
    centroid_max_cys: u16,
    centroid_motif_preds: Vec<(&'a PrositePattern, PredicatePolarity)>,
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
    exact_biophys_needs_seq_len: bool,
    exact_motif_preds: Vec<(&'a PrositePattern, PredicatePolarity)>,
    tier3a_other_exprs: Vec<&'a FilterExpr>,
}

impl<'a> FusedAndPlan<'a> {
    fn from_flat_conjuncts(flat: Vec<&'a FilterExpr>, biophysics_mode: BiophysicsEvalMode) -> Self {
        let mut plan = Self {
            tier0_exprs: Vec::new(),
            hoisted_len_bounds: Vec::new(),
            has_3d_with_ensemble: false,
            cluster_size_preds: Vec::new(),
            centroid_len_preds: Vec::new(),
            conserved_pct_preds: Vec::new(),
            anchored_centroid_motifs: Vec::new(),
            centroid_biophys_preds: Vec::new(),
            compiled_centroid_biophys: Vec::new(),
            centroid_max_cys: u16::MAX,
            centroid_motif_preds: Vec::new(),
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
            exact_biophys_needs_seq_len: false,
            exact_motif_preds: Vec::new(),
            tier3a_other_exprs: Vec::new(),
        };

        for expr in flat {
            match expr {
                FilterExpr::Pred(p) => plan.push_field_predicate(expr, p, biophysics_mode),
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
        plan.centroid_biophys_preds
            .sort_by_key(|(m, _)| m.eval_priority());
        plan.centroid_max_cys = extract_max_cys_bound(&plan.centroid_biophys_preds);
        plan.compiled_centroid_biophys = plan
            .centroid_biophys_preds
            .iter()
            .map(|&(m, p)| CompiledBiophysPredicate::from_predicate(m, |v| p.matches_f32(v)))
            .collect();
        plan.exact_biophys_preds
            .sort_by_key(|(m, _)| m.eval_priority());
        plan.compiled_exact_biophys = plan
            .exact_biophys_preds
            .iter()
            .map(|&(m, p)| CompiledBiophysPredicate::from_predicate(m, |v| p.matches_f32(v)))
            .collect();
        plan.exact_biophys_needs_seq_len = plan
            .compiled_exact_biophys
            .iter()
            .any(CompiledBiophysPredicate::needs_seq_len);
        plan.p3d_preds.sort_by_key(|p| p.p3d_eval_priority());
        plan
    }

    fn push_field_predicate(
        &mut self,
        expr: &'a FilterExpr,
        p: &'a FieldPredicate,
        biophysics_mode: BiophysicsEvalMode,
    ) {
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
            FieldPredicate::Biophysics1d { metric, pred } => match biophysics_mode {
                BiophysicsEvalMode::CentroidFast => {
                    self.centroid_biophys_preds.push((*metric, pred));
                }
                BiophysicsEvalMode::ExactMember => {
                    self.exact_biophys_preds.push((*metric, pred));
                }
            },
            FieldPredicate::PrositeMotif {
                pattern, polarity, ..
            } => match biophysics_mode {
                BiophysicsEvalMode::CentroidFast => {
                    if matches!(polarity, PredicatePolarity::Positive)
                        && !pattern.strict_syncmer_anchors().is_empty()
                    {
                        self.anchored_centroid_motifs.push(pattern);
                    } else {
                        self.centroid_motif_preds.push((pattern, *polarity));
                    }
                }
                BiophysicsEvalMode::ExactMember => {
                    self.exact_motif_preds.push((pattern, *polarity));
                }
            },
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
            || !self.compiled_centroid_biophys.is_empty()
            || !self.centroid_motif_preds.is_empty()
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
        !self.anchored_centroid_motifs.is_empty()
            || self.has_cluster_pass1()
            || !self.tier1_other_exprs.is_empty()
            || self.has_seq_dir_pass2()
            || !self.tier2_other_exprs.is_empty()
    }

    #[inline]
    fn can_fuse_cluster_and_seq_dir(&self, running: Option<&RoaringBitmap>) -> bool {
        if !self.has_cluster_pass1()
            || !self.tier1_other_exprs.is_empty()
            || !self.has_seq_dir_pass2()
        {
            return false;
        }
        // Only unanchored centroid PROSITE motifs touch the 5.94 GiB `CentroidArena`;
        // `compiled_centroid_biophys` evaluates directly from `SectionKind::BiophysIndex`.
        let touches_centroid_arena = !self.centroid_motif_preds.is_empty();
        if !touches_centroid_arena {
            return true;
        }
        match running {
            None => true,
            Some(bm) => bm.len() < 4_194_304,
        }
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
    fn matches_cluster_pass1(
        &self,
        view: &PinnedIndexView<'_>,
        arena: &[u8],
        seq_biophys: &[RawSeqBiophys],
        zones: &[RawClusterBiophysZone],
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
        if !self.compiled_centroid_biophys.is_empty() {
            let Some(c_bio) = seq_biophys.get(cmeta.first_seq_id as usize) else {
                return false;
            };
            let Some(zone) = zones.get(cid.get() as usize) else {
                return false;
            };
            if !evaluate_biophys_member_conjunction(
                &self.compiled_centroid_biophys,
                c_bio,
                cmeta.centroid_len,
                zone.mean_res_mass_q,
            ) {
                return false;
            }
        }
        if !self.centroid_motif_preds.is_empty() {
            let len = cmeta.centroid_len;
            #[expect(
                clippy::cast_possible_truncation,
                reason = "64-bit centroid_data_offset maps directly into 64-bit CentroidArena slice"
            )]
            let off = cmeta.centroid_data_offset as usize;
            let aa_bytes = packed_5bit_byte_len(len as usize);
            let Some(aa_slice) = arena.get(off..off + aa_bytes) else {
                return false;
            };
            if !matches_packed_motifs(
                aa_slice,
                len,
                self.centroid_max_cys,
                &self.centroid_motif_preds,
            ) {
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
        biophysics_mode: BiophysicsEvalMode,
    ) -> anyhow::Result<RoaringBitmap> {
        let mut flat = Vec::with_capacity(children.len());
        collect_and_conjuncts(children, &mut flat);
        if flat.is_empty() {
            return Ok(candidates
                .cloned()
                .unwrap_or_else(|| self.full_universe_bitmap()));
        }
        if flat.len() == 1 {
            return self.eval_expr_with_candidates(flat[0], candidates, biophysics_mode);
        }

        let plan = FusedAndPlan::from_flat_conjuncts(flat, biophysics_mode);
        let mut running: Option<RoaringBitmap> = candidates.cloned();

        // Pass 0: Tier-0 Bitmaps & Hoisted Coarse LengthBucket Unions
        if !self.run_fused_pass0(&plan, &mut running, biophysics_mode)? {
            return Ok(RoaringBitmap::new());
        }

        // Pass 1A: Sub-millisecond SyncmerIndex-Anchored Centroid Motifs (prunes before .p3d and unanchored scans)
        for pat in &plan.anchored_centroid_motifs {
            let next = self.reader().scan_centroids_prosite(pat, running.as_ref());
            if next.is_empty() {
                return Ok(RoaringBitmap::new());
            }
            running = Some(next);
        }

        // Pass 3B (Hoisted when P3dJoinIndex + ChainPassBitset is active on large .p3d vaults):
        // Evaluates 550K chains in ~1-3 ms and prunes the candidate set before unanchored Pass 1B / Pass 2 scans.
        let hoist_p3d_preds = !plan.p3d_preds.is_empty()
            && self
                .structure_vault()
                .is_some_and(|p3d| p3d.index_view().header().num_chains > 256);

        if hoist_p3d_preds {
            if running.as_ref().is_some_and(RoaringBitmap::is_empty) {
                return Ok(RoaringBitmap::new());
            }
            let next = self.eval_fused_p3d_predicates(running.as_ref(), &plan.p3d_preds);
            if next.is_empty() {
                return Ok(next);
            }
            running = Some(next);
        }

        let fuse_exact_biophys = plan.can_fuse_exact_biophys_with_pass1_or_pass2(hoist_p3d_preds);

        if fuse_exact_biophys || plan.can_fuse_cluster_and_seq_dir(running.as_ref()) {
            // Pipelined Pass 1B -> ZoneMap -> Pass 2 -> MemberBiophys Operator Fusion
            // (`INV-FUSED-CLUSTER-SEQ-SCAN` & `INV-BIOPHYS-ZONE-PRUNING`):
            if !self.run_fused_pass1_and_pass2_pipelined(
                &plan,
                &mut running,
                biophysics_mode,
                fuse_exact_biophys,
            )? {
                return Ok(RoaringBitmap::new());
            }
        } else {
            // Pass 1B: Fused Cluster-Level Pass (Tier-1 + Tier-3A CentroidFast over surviving clusters)
            if !self.run_fused_pass1_clusters(&plan, &mut running, biophysics_mode)? {
                return Ok(RoaringBitmap::new());
            }

            // Pass 2: Fused Tier-2 SeqDir Pass (single RawSeqEntry lookup per candidate)
            if !self.run_fused_pass2_seq_dir(&plan, &mut running, biophysics_mode)? {
                return Ok(RoaringBitmap::new());
            }
        }

        // Pass 3B (Remaining): non-hoisted `p3d_preds` (small vaults <= 256 chains) & `tier3b_other_exprs`
        // (`has_3d = false`, `NOT (<p3d_pred>)`, Tier-3B `OR`s) after Pass 1B & Pass 2 have narrowed `running`.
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
            let next = self.eval_expr_with_candidates(expr, running.as_ref(), biophysics_mode)?;
            if next.is_empty() {
                return Ok(next);
            }
            running = Some(next);
        }

        // Pass 3A: Fused Tier-3A ExactMember Biophysics & PROSITE Motif Pass
        let rem_biophys: &[(BiophysicsMetric, &NumericPredicate<f32>)] = if fuse_exact_biophys {
            &[]
        } else {
            &plan.exact_biophys_preds
        };
        if !rem_biophys.is_empty() || !plan.exact_motif_preds.is_empty() {
            if running.as_ref().is_some_and(RoaringBitmap::is_empty) {
                return Ok(RoaringBitmap::new());
            }
            let next = self.eval_fused_biophysics_and_motifs(
                running.as_ref(),
                rem_biophys,
                &plan.exact_motif_preds,
                biophysics_mode,
            )?;
            if next.is_empty() {
                return Ok(next);
            }
            running = Some(next);
        }

        for expr in &plan.tier3a_other_exprs {
            let next = self.eval_expr_with_candidates(expr, running.as_ref(), biophysics_mode)?;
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
        biophysics_mode: BiophysicsEvalMode,
    ) -> anyhow::Result<bool> {
        for expr in &plan.tier0_exprs {
            let next = self.eval_expr_with_candidates(expr, running.as_ref(), biophysics_mode)?;
            if next.is_empty() {
                return Ok(false);
            }
            *running = Some(next);
        }

        // Skip materializing a coarse LengthBucket union over the full vault when the query will
        // immediately run a full-universe pipelined cluster/zone + SeqDir scan (`running == None`),
        // which checks `entry.seq_len` directly in `filter_cluster_zone_and_seq_slice_full` without
        // allocating a multi-hundred-million-bit intermediate bitmap.
        let skip_full_vault_len_bucket_union = running.is_none()
            && !plan.has_3d_with_ensemble
            && plan.p3d_preds.is_empty()
            && plan.anchored_centroid_motifs.is_empty()
            && plan.tier1_other_exprs.is_empty()
            && (plan.can_fuse_exact_biophys_with_pass1_or_pass2(false)
                || plan.can_fuse_cluster_and_seq_dir(None));

        if !plan.hoisted_len_bounds.is_empty() && !skip_full_vault_len_bucket_union {
            let mut merged_min = 0u16;
            let mut merged_max = u16::MAX;
            for &(lo, hi) in &plan.hoisted_len_bounds {
                merged_min = merged_min.max(lo);
                merged_max = merged_max.min(hi);
            }
            if merged_min > merged_max {
                return Ok(false);
            }
            let meta = self.reader().metadata();
            let min_b = LengthBucket::from_len(merged_min).as_usize();
            let max_b = LengthBucket::from_len(merged_max).as_usize();
            let mut bucket_union = RoaringBitmap::new();
            for b_idx in min_b..=max_b {
                bucket_union |= meta.bitmap_for_length_bucket(LengthBucket::ALL[b_idx]);
            }
            let next = match running.take() {
                Some(mut cur) => {
                    cur &= &bucket_union;
                    cur
                }
                None => bucket_union,
            };
            if next.is_empty() {
                return Ok(false);
            }
            *running = Some(next);
        }

        if plan.has_3d_with_ensemble
            && (plan.p3d_preds.is_empty()
                || !plan.anchored_centroid_motifs.is_empty()
                || plan.has_pass1_or_pass2())
        {
            let next =
                self.eval_has_3d_filter(running.as_ref(), ConformationFilter::With3dEnsemble);
            if next.is_empty() {
                return Ok(false);
            }
            *running = Some(next);
        }
        Ok(true)
    }

    fn run_fused_pass1_and_pass2_pipelined(
        &self,
        plan: &FusedAndPlan<'_>,
        running: &mut Option<RoaringBitmap>,
        biophysics_mode: BiophysicsEvalMode,
        fuse_exact_biophys: bool,
    ) -> anyhow::Result<bool> {
        if running.as_ref().is_some_and(RoaringBitmap::is_empty) {
            return Ok(false);
        }
        let reader = self.reader();
        let view = reader.index_view();
        let arena = view.centroid_aa_arena();
        let seq_biophys = view.seq_biophys();
        let zones = view.cluster_biophys_zones();

        let next = if fuse_exact_biophys {
            let has_seq_pred = plan.has_seq_dir_pass2();
            let needs_entries = has_seq_pred || plan.exact_biophys_needs_seq_len;
            reader.filter_by_cluster_zone_and_seq_predicate_opt(
                running.as_ref(),
                has_seq_pred,
                needs_entries,
                |cid, cmeta, zone| {
                    if plan.has_cluster_pass1()
                        && !plan.matches_cluster_pass1(&view, arena, seq_biophys, zones, cid, cmeta)
                    {
                        return ZoneMatch::NoneMatch;
                    }
                    evaluate_biophys_zone_conjunction(&plan.compiled_exact_biophys, zone)
                },
                |_, entry, bio, zone, zone_all_match| {
                    if has_seq_pred && !plan.matches_seq_dir_pass2(*entry) {
                        return false;
                    }
                    zone_all_match
                        || evaluate_biophys_member_conjunction(
                            &plan.compiled_exact_biophys,
                            bio,
                            entry.seq_len,
                            zone.mean_res_mass_q,
                        )
                },
            )
        } else {
            reader.filter_by_cluster_and_seq_predicate_opt(
                running.as_ref(),
                |cid, cmeta| {
                    plan.matches_cluster_pass1(&view, arena, seq_biophys, zones, cid, cmeta)
                },
                |_, entry| plan.matches_seq_dir_pass2(*entry),
            )
        };
        if next.is_empty() {
            return Ok(false);
        }
        *running = Some(next);

        for expr in &plan.tier2_other_exprs {
            let next = self.eval_expr_with_candidates(expr, running.as_ref(), biophysics_mode)?;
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
        biophysics_mode: BiophysicsEvalMode,
    ) -> anyhow::Result<bool> {
        if plan.has_cluster_pass1() {
            if running.as_ref().is_some_and(RoaringBitmap::is_empty) {
                return Ok(false);
            }
            let reader = self.reader();
            let view = reader.index_view();
            let arena = view.centroid_aa_arena();
            let seq_biophys = view.seq_biophys();
            let zones = view.cluster_biophys_zones();
            let next = reader.filter_by_cluster_predicate_opt(running.as_ref(), |cid, cmeta| {
                plan.matches_cluster_pass1(&view, arena, seq_biophys, zones, cid, cmeta)
            });
            if next.is_empty() {
                return Ok(false);
            }
            *running = Some(next);
        }

        for expr in &plan.tier1_other_exprs {
            let next = self.eval_expr_with_candidates(expr, running.as_ref(), biophysics_mode)?;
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
        biophysics_mode: BiophysicsEvalMode,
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
            let next = self.eval_expr_with_candidates(expr, running.as_ref(), biophysics_mode)?;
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
        biophysics_mode: BiophysicsEvalMode,
    ) -> anyhow::Result<RoaringBitmap> {
        if candidates.is_some_and(RoaringBitmap::is_empty)
            || (biophys_preds.is_empty() && motif_preds.is_empty())
        {
            return Ok(RoaringBitmap::new());
        }
        let max_cys = extract_max_cys_bound(biophys_preds);
        let compiled_biophys: Vec<CompiledBiophysPredicate> = biophys_preds
            .iter()
            .map(|&(m, p)| CompiledBiophysPredicate::from_predicate(m, |v| p.matches_f32(v)))
            .collect();
        match biophysics_mode {
            BiophysicsEvalMode::CentroidFast => Ok(self.eval_centroid_fast_biophysics_and_motifs(
                candidates,
                max_cys,
                &compiled_biophys,
                motif_preds,
            )),
            BiophysicsEvalMode::ExactMember => self.eval_exact_member_biophysics_and_motifs(
                candidates,
                max_cys,
                &compiled_biophys,
                motif_preds,
            ),
        }
    }

    fn eval_centroid_fast_biophysics_and_motifs(
        &self,
        candidates: Option<&RoaringBitmap>,
        max_cys: u16,
        compiled_biophys: &[CompiledBiophysPredicate],
        motif_preds: &[(&PrositePattern, PredicatePolarity)],
    ) -> RoaringBitmap {
        let reader = self.reader();
        let view = reader.index_view();
        let arena = view.centroid_aa_arena();
        let seq_biophys = view.seq_biophys();
        let zones = view.cluster_biophys_zones();
        reader.filter_by_cluster_predicate_opt(candidates, |cid, cmeta| {
            if !compiled_biophys.is_empty() {
                let Some(c_bio) = seq_biophys.get(cmeta.first_seq_id as usize) else {
                    return false;
                };
                let Some(zone) = zones.get(cid.get() as usize) else {
                    return false;
                };
                if !evaluate_biophys_member_conjunction(
                    compiled_biophys,
                    c_bio,
                    cmeta.centroid_len,
                    zone.mean_res_mass_q,
                ) {
                    return false;
                }
            }
            if !motif_preds.is_empty() {
                let len = cmeta.centroid_len;
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "64-bit centroid_data_offset maps directly into 64-bit CentroidArena slice"
                )]
                let off = cmeta.centroid_data_offset as usize;
                let aa_bytes = packed_5bit_byte_len(len as usize);
                let Some(aa_slice) = arena.get(off..off + aa_bytes) else {
                    return false;
                };
                if !matches_packed_motifs(aa_slice, len, max_cys, motif_preds) {
                    return false;
                }
            }
            true
        })
    }

    fn eval_exact_member_biophysics_and_motifs(
        &self,
        candidates: Option<&RoaringBitmap>,
        max_cys: u16,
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
            let needs_entries = compiled_biophys
                .iter()
                .any(CompiledBiophysPredicate::needs_seq_len);
            owned_base = reader.filter_by_cluster_zone_and_seq_predicate_opt(
                candidates,
                false,
                needs_entries,
                |_, _, zone| evaluate_biophys_zone_conjunction(compiled_biophys, zone),
                |_, entry, bio, zone, zone_all_match| {
                    zone_all_match
                        || evaluate_biophys_member_conjunction(
                            compiled_biophys,
                            bio,
                            entry.seq_len,
                            zone.mean_res_mass_q,
                        )
                },
            );
            if motif_preds.is_empty() || owned_base.is_empty() {
                return Ok(owned_base);
            }
            &owned_base
        };

        if active_base.len() > MAX_EXACT_BIOPHYSICS_CANDIDATES {
            anyhow::bail!(
                "Tier-3A exact-member PROSITE motif candidate set ({} sequences) exceeds MAX_EXACT_BIOPHYSICS_CANDIDATES ({}). Narrow your query with Tier 0-2 or biophysics predicates (e.g. tax_id, family, len, cys, pi) or use biophysics_mode='centroid' (--biophysics-mode centroid).",
                active_base.len(),
                MAX_EXACT_BIOPHYSICS_CANDIDATES
            );
        }
        if active_base.len() >= 256 {
            let candidates: Vec<u32> = active_base.iter().collect();
            let target_chunks = (rayon::current_num_threads() * 4).clamp(8, 64);
            let chunk_len = candidates.len().div_ceil(target_chunks).max(64);
            return candidates
                .par_chunks(chunk_len)
                .map(|chunk| self.eval_exact_member_motif_chunk(chunk, max_cys, motif_preds))
                .try_reduce(RoaringBitmap::new, |mut a, b| {
                    a |= b;
                    Ok(a)
                });
        }
        let candidates: Vec<u32> = active_base.iter().collect();
        self.eval_exact_member_motif_chunk(&candidates, max_cys, motif_preds)
    }

    fn eval_exact_member_motif_chunk(
        &self,
        chunk: &[u32],
        max_cys: u16,
        motif_preds: &[(&PrositePattern, PredicatePolarity)],
    ) -> anyhow::Result<RoaringBitmap> {
        let reader = self.reader();
        let mut out = RoaringBitmap::new();
        let mut run_start = 0u32;
        let mut run_end = 0u32;

        let view = reader.index_view();
        let arena = view.centroid_aa_arena();
        let mut seq_cluster_cache: Option<(ClusterId, CentroidProfile, Bytes)> = None;
        let mut seq_scratch: Vec<Residue> = Vec::with_capacity(512);

        for &raw_id in chunk {
            let Some(seq_id) = SeqId::new(raw_id) else {
                continue;
            };
            let Some(cluster_id) = view.cluster_id_for_seq(seq_id) else {
                continue;
            };
            let Some(cluster_meta) = view.cluster_meta(cluster_id) else {
                continue;
            };
            let Some((_, role)) = view.resolve_cluster_member(cluster_meta, seq_id) else {
                continue;
            };

            let matched = match role {
                ClusterMemberRole::Centroid => {
                    let len = cluster_meta.centroid_len;
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "64-bit centroid_data_offset maps directly into 64-bit CentroidArena slice"
                    )]
                    let off = cluster_meta.centroid_data_offset as usize;
                    let aa_bytes = packed_5bit_byte_len(len as usize);
                    arena.get(off..off + aa_bytes).is_some_and(|aa_slice| {
                        matches_packed_motifs(aa_slice, len, max_cys, motif_preds)
                    })
                }
                ClusterMemberRole::DeltaRecord { .. } => {
                    reader.decode_sequence_with_cluster_cache(
                        seq_id,
                        &mut seq_cluster_cache,
                        &mut seq_scratch,
                    )?;
                    let comp = AaComposition::from_residues(&seq_scratch);
                    comp.cys_count() <= max_cys
                        && motif_preds.iter().all(|(pat, pol)| {
                            if !pat.composition_bounds().is_satisfied_by(&comp) {
                                return pol.apply(false);
                            }
                            pol.apply(pat.is_match(&seq_scratch))
                        })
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

#[inline]
fn extract_max_cys_bound(preds: &[(BiophysicsMetric, &NumericPredicate<f32>)]) -> u16 {
    let mut max_cys = u16::MAX;
    for &(metric, pred) in preds {
        if metric == BiophysicsMetric::CysCount
            && let Some((_lo, hi)) = pred.positive_bounds_f32(0.0, f32::from(u16::MAX))
            && (0.0..255.0).contains(&hi)
        {
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "hi is verified in [0.0, 255.0)"
            )]
            let cap = hi.floor() as u16;
            max_cys = max_cys.min(cap);
        }
    }
    max_cys
}

#[inline]
fn matches_packed_motifs(
    aa_slice: &[u8],
    len: u16,
    max_cys: u16,
    motif_preds: &[(&PrositePattern, PredicatePolarity)],
) -> bool {
    let Some(comp) = AaComposition::from_packed_5bit_with_max_cys(aa_slice, len, max_cys) else {
        return false;
    };
    motif_preds.iter().all(|(pat, pol)| {
        if !pat.composition_bounds().is_satisfied_by(&comp) {
            return pol.apply(false);
        }
        pol.apply(pat.is_match_packed(aa_slice, len))
    })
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
