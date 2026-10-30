//! Cost-based conjunction planner and predicate classification (`pvault_query::dsl::eval::fused::plan`).

use pvault_core::biophysics::{
    BiophysicsMetric, CompiledBiophysPredicate, member_cys_pct_q, quantize_u8_sign_preserving,
};
use pvault_core::search::{MotifCompositionBounds, PrositePattern};
use pvault_core::types::{ClusterId, Percentage, RawClusterMeta, RawSeqEntry};
use pvault_storage::format::PinnedIndexView;

use crate::dsl::ast::{
    EvalCostTier, FieldPredicate, FilterExpr, NumericPredicate, PredicatePolarity,
};
use crate::service::ConformationFilter;

/// Partitioned 5-pass execution plan for a flattened `FilterExpr::And` conjunction.
pub(super) struct FusedAndPlan<'a> {
    pub(super) tier0_exprs: Vec<&'a FilterExpr>,
    pub(super) hoisted_len_bounds: Vec<(u16, u16)>,
    pub(super) has_3d_with_ensemble: bool,

    pub(super) cluster_size_preds: Vec<&'a NumericPredicate<u32>>,
    pub(super) centroid_len_preds: Vec<&'a NumericPredicate<u16>>,
    pub(super) conserved_pct_preds: Vec<&'a NumericPredicate<f32>>,
    pub(super) tier1_other_exprs: Vec<&'a FilterExpr>,

    pub(super) is_centroid_preds: Vec<bool>,
    pub(super) seq_len_preds: Vec<&'a NumericPredicate<u16>>,
    pub(super) pct_id_preds: Vec<&'a NumericPredicate<Percentage>>,
    pub(super) cov_preds: Vec<&'a NumericPredicate<Percentage>>,
    pub(super) tier2_other_exprs: Vec<&'a FilterExpr>,

    pub(super) p3d_preds: Vec<&'a FieldPredicate>,
    pub(super) tier3b_other_exprs: Vec<&'a FilterExpr>,

    pub(super) exact_biophys_preds: Vec<(BiophysicsMetric, &'a NumericPredicate<f32>)>,
    pub(super) compiled_exact_biophys: Vec<CompiledBiophysPredicate>,
    pub(super) exact_motif_preds: Vec<(&'a PrositePattern, PredicatePolarity)>,
    pub(super) tier3a_other_exprs: Vec<&'a FilterExpr>,
}

impl<'a> FusedAndPlan<'a> {
    pub(super) fn from_flat_conjuncts(flat: Vec<&'a FilterExpr>) -> Self {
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
        plan.exact_motif_preds.sort_by_key(|(pat, pol)| {
            (
                matches!(pol, PredicatePolarity::Negated),
                pat.strict_syncmer_anchors().is_empty(),
                !pat.anchors().is_anchored(),
            )
        });
        let max_len_opt = plan
            .hoisted_len_bounds
            .iter()
            .map(|&(_, hi)| hi)
            .min()
            .filter(|&hi| hi < u16::MAX);
        plan.compiled_exact_biophys = compile_biophys_and_motif_bounds_with_len(
            &plan.exact_biophys_preds,
            &plan.exact_motif_preds,
            max_len_opt,
        );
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
            | FieldPredicate::StructureLicense { .. }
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
                if matches!(polarity, PredicatePolarity::Positive) {
                    let cb = pattern.composition_bounds();
                    let max_l = cb.max_len.unwrap_or(u16::MAX);
                    if cb.min_len > 1 || cb.max_len.is_some() {
                        self.hoisted_len_bounds.push((cb.min_len, max_l));
                    }
                }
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
    pub(super) const fn has_cluster_pass1(&self) -> bool {
        !self.cluster_size_preds.is_empty()
            || !self.centroid_len_preds.is_empty()
            || !self.conserved_pct_preds.is_empty()
    }

    #[inline]
    pub(super) const fn has_seq_dir_pass2(&self) -> bool {
        !self.is_centroid_preds.is_empty()
            || !self.seq_len_preds.is_empty()
            || !self.pct_id_preds.is_empty()
            || !self.cov_preds.is_empty()
    }

    #[inline]
    pub(super) fn fused_soa_seq_len_bounds(&self) -> Option<(u16, u16)> {
        if self.hoisted_len_bounds.is_empty()
            || !self
                .seq_len_preds
                .iter()
                .all(|np| np.positive_bounds(0, u16::MAX).is_some())
        {
            return None;
        }
        let mut merged_min = 0u16;
        let mut merged_max = u16::MAX;
        for &(lo, hi) in &self.hoisted_len_bounds {
            merged_min = merged_min.max(lo);
            merged_max = merged_max.min(hi);
        }
        if self.seq_len_preds.is_empty() && self.only_centroids() && merged_max == u16::MAX {
            return None;
        }
        Some((merged_min, merged_max))
    }

    #[inline]
    pub(super) fn is_pure_centroid_motif_scan(&self) -> bool {
        self.only_centroids()
            && !self.exact_motif_preds.is_empty()
            && self.exact_biophys_preds.is_empty()
            && !self.has_cluster_pass1()
            && self.tier1_other_exprs.is_empty()
            && self.seq_len_preds.is_empty()
            && self.pct_id_preds.is_empty()
            && self.cov_preds.is_empty()
            && self.tier2_other_exprs.is_empty()
            && self.p3d_preds.is_empty()
            && self.tier3b_other_exprs.is_empty()
    }

    #[inline]
    pub(super) const fn has_residual_seq_dir_pass2(&self, fuse_seq_len_into_soa: bool) -> bool {
        !self.is_centroid_preds.is_empty()
            || (!fuse_seq_len_into_soa && !self.seq_len_preds.is_empty())
            || !self.pct_id_preds.is_empty()
            || !self.cov_preds.is_empty()
    }

    #[inline]
    pub(super) const fn singleton_needs_residual_pred(&self, fuse_seq_len_into_soa: bool) -> bool {
        !self.centroid_len_preds.is_empty()
            || (!fuse_seq_len_into_soa && !self.seq_len_preds.is_empty())
    }

    #[inline]
    pub(super) const fn has_pass1_or_pass2(&self) -> bool {
        self.has_cluster_pass1()
            || !self.tier1_other_exprs.is_empty()
            || self.has_seq_dir_pass2()
            || !self.tier2_other_exprs.is_empty()
    }

    #[inline]
    pub(super) const fn can_fuse_cluster_and_seq_dir(&self) -> bool {
        self.has_cluster_pass1() && self.tier1_other_exprs.is_empty() && self.has_seq_dir_pass2()
    }

    #[inline]
    pub(super) fn can_fuse_exact_biophys_with_pass1_or_pass2(&self, has_large_p3d: bool) -> bool {
        !self.compiled_exact_biophys.is_empty()
            && self.tier1_other_exprs.is_empty()
            && self.tier2_other_exprs.is_empty()
            && self.tier3b_other_exprs.is_empty()
            && (has_large_p3d || self.p3d_preds.is_empty())
            && (self.has_cluster_pass1() || self.has_seq_dir_pass2() || has_large_p3d)
    }

    #[inline]
    pub(super) fn only_centroids(&self) -> bool {
        self.is_centroid_preds.contains(&true) && !self.is_centroid_preds.contains(&false)
    }

    #[inline]
    pub(super) const fn needs_member_deltas(&self) -> bool {
        !self.is_centroid_preds.is_empty()
            || !self.pct_id_preds.is_empty()
            || !self.cov_preds.is_empty()
    }

    #[inline]
    pub(super) fn can_match_any_singleton(&self) -> bool {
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
    pub(super) fn matches_cluster_pass1(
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
    pub(super) fn matches_seq_dir_pass2(&self, entry: RawSeqEntry) -> bool {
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

pub(super) fn compile_biophys_and_motif_bounds(
    biophys_preds: &[(BiophysicsMetric, &NumericPredicate<f32>)],
    motif_preds: &[(&PrositePattern, PredicatePolarity)],
) -> Vec<CompiledBiophysPredicate> {
    compile_biophys_and_motif_bounds_with_len(biophys_preds, motif_preds, None)
}

pub(super) fn compile_biophys_and_motif_bounds_with_len(
    biophys_preds: &[(BiophysicsMetric, &NumericPredicate<f32>)],
    motif_preds: &[(&PrositePattern, PredicatePolarity)],
    max_seq_len_opt: Option<u16>,
) -> Vec<CompiledBiophysPredicate> {
    let mut compiled: Vec<CompiledBiophysPredicate> = biophys_preds
        .iter()
        .map(|&(m, p)| p.compile_biophys_predicate(m))
        .collect();

    let mut bounds = MotifCompositionBounds::default();
    let mut has_pos_motif = false;
    for &(pat, polarity) in motif_preds {
        if matches!(polarity, PredicatePolarity::Positive) {
            let b = *pat.composition_bounds();
            bounds = if has_pos_motif {
                bounds.max_with(b)
            } else {
                has_pos_motif = true;
                b
            };
        }
    }

    if has_pos_motif {
        if bounds.min_cys > 0 {
            let min_cys_u8 = u8::try_from(bounds.min_cys.min(255)).unwrap_or(u8::MAX);
            compiled.push(CompiledBiophysPredicate::from_min_quantized_u8(
                BiophysicsMetric::CysCount,
                min_cys_u8,
            ));
        }
        if bounds.min_trp_tyr > 0 {
            let min_wy_u8 = u8::try_from(bounds.min_trp_tyr.min(255)).unwrap_or(u8::MAX);
            compiled.push(CompiledBiophysPredicate::from_min_quantized_u8(
                BiophysicsMetric::TrpTyrCount,
                min_wy_u8,
            ));
        }
        if bounds.min_pro > 0 {
            let min_pro_u8 = u8::try_from(bounds.min_pro.min(255)).unwrap_or(u8::MAX);
            compiled.push(CompiledBiophysPredicate::from_min_quantized_u8(
                BiophysicsMetric::ProCount,
                min_pro_u8,
            ));
        }
        if let Some(hydro_cp) = CompiledBiophysPredicate::from_coupled_hydro19_trp_tyr(
            bounds.min_max_hydro_19_tenths,
            bounds.min_max_hydro_19_no_wy_tenths,
            bounds.max_wy_hydro_drop_tenths,
        ) {
            compiled.push(hydro_cp);
        }

        let eff_max_len = match (bounds.max_len, max_seq_len_opt) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
        .filter(|&l| l > 0 && l < u16::MAX);

        if let Some(max_l) = eff_max_len {
            push_length_normalized_motif_bounds(&bounds, max_l, &mut compiled);
        }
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

fn push_length_normalized_motif_bounds(
    bounds: &MotifCompositionBounds,
    max_l: u16,
    compiled: &mut Vec<CompiledBiophysPredicate>,
) {
    let max_l_f32 = f32::from(max_l);
    if bounds.min_cys > 0 {
        let cys_u8 = u8::try_from(bounds.min_cys.min(255)).unwrap_or(u8::MAX);
        let min_cys_pct_q = member_cys_pct_q(cys_u8, max_l);
        if min_cys_pct_q > 0 {
            compiled.push(CompiledBiophysPredicate::from_min_quantized_u8(
                BiophysicsMetric::CysPct,
                min_cys_pct_q,
            ));
        }
    }
    if bounds.min_aromatic > 0 {
        let min_arom_pct = (f32::from(bounds.min_aromatic) * 100.0) / max_l_f32;
        let q = quantize_u8_sign_preserving(min_arom_pct, 2.0, 200);
        compiled.push(CompiledBiophysPredicate::from_min_quantized_u8(
            BiophysicsMetric::AromaticPct,
            q,
        ));
    }
    if bounds.min_charged_dekr > 0 {
        let min_fcr = f32::from(bounds.min_charged_dekr) / max_l_f32;
        let q = quantize_u8_sign_preserving(min_fcr, 200.0, 200);
        compiled.push(CompiledBiophysPredicate::from_min_quantized_u8(
            BiophysicsMetric::FractionChargedResidues,
            q,
        ));
    }
    if bounds.min_aliphatic > 0 {
        let min_ai = (f32::from(bounds.min_aliphatic) * 100.0) / max_l_f32;
        let q = quantize_u8_sign_preserving(min_ai, 0.5, 195);
        compiled.push(CompiledBiophysPredicate::from_min_quantized_u8(
            BiophysicsMetric::AliphaticIndex,
            q,
        ));
    }
    if bounds.min_trp_tyr > 0 || bounds.min_cys >= 2 {
        let min_ext =
            f32::from(bounds.min_trp_tyr) * 1_490.0 + f32::from(bounds.min_cys / 2) * 125.0;
        let max_mw = max_l_f32 * 186.213 + 18.015_24;
        let q = quantize_u8_sign_preserving(min_ext / max_mw, 50.0, 255);
        compiled.push(CompiledBiophysPredicate::from_min_quantized_u8(
            BiophysicsMetric::Uv280Extinction,
            q,
        ));
    }
    if bounds.min_distinct_canon_classes >= 2 {
        compiled.push(CompiledBiophysPredicate::from_min_quantized_u8(
            BiophysicsMetric::ShannonEntropyBits,
            1,
        ));
    }
}

pub(super) fn collect_and_conjuncts<'a>(children: &'a [FilterExpr], out: &mut Vec<&'a FilterExpr>) {
    for child in children {
        if let FilterExpr::And(nested) = child {
            collect_and_conjuncts(nested, out);
        } else {
            out.push(child);
        }
    }
}
