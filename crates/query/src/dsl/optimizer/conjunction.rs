//! Conjunctive (`AND`) flattening, cross-tier domain propagation, and description Bloom fusion.

use crate::prosite::PrositeQueryExt;
use pvault_core::biophysics::{
    BiophysicsMetric, CompiledBiophysPredicate, TerminalMetricKind, inferred_len_bounds_for_mw,
};
use pvault_core::types::{ClusterId, Percentage, SeqId, SeqLenInterval, TaxId};

use super::domains::{
    DiscreteInterval, DomainVerdict, check_f32_domain_bounds, interval_to_u16_pred,
    interval_to_u32_pred, is_positive_interval_pred, map_numeric_to_u32, tighten_interval,
    trim_interval_exclusions, update_residue_count_bound,
};
use super::{bump_rewrite, optimize_node};
use crate::dsl::ast::{
    self, CompOp, ConformationFilter, FieldPredicate, FilterExpr, FusedDescriptionPredicate,
    NumericPredicate, PredicatePolarity, StringMatchPredicate, Structure3dMetric,
};

/// Whether the optimizer should emit a synthetic `SeqLen` or `CentroidLen` predicate into the AST.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum SyntheticLenAction {
    /// Do not inject a synthetic length predicate (either no tightening occurred, or tightening
    /// came exclusively from `PrositeMotif`, which already enforces its own length bounds).
    Omit,
    /// Inject a tightened length predicate (`mw -> len` or `is_centroid` cross-tier propagation).
    EmitTightened,
}

impl SyntheticLenAction {
    #[inline]
    const fn from_bool(emit: bool) -> Self {
        if emit {
            Self::EmitTightened
        } else {
            Self::Omit
        }
    }

    #[inline]
    const fn should_emit(self) -> bool {
        matches!(self, Self::EmitTightened)
    }
}

/// Outcome of cross-tier domain propagation inside a conjunctive `AND` group.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum CrossTierPropagationOutcome {
    /// Conjunction is statically unsatisfiable (`FilterExpr::Empty`).
    Contradiction,
    /// Conjunction is satisfiable with explicit synthetic length emission actions.
    Satisfiable {
        seq_len: SyntheticLenAction,
        centroid_len: SyntheticLenAction,
    },
}

fn flatten_and_into(children: &[FilterExpr], out: &mut Vec<FilterExpr>, rewrites: &mut u16) {
    for c in children {
        if let FilterExpr::And(nested) = c {
            bump_rewrite(rewrites);
            flatten_and_into(nested, out, rewrites);
        } else {
            out.push(c.clone());
        }
    }
}

struct AndConjunctionState {
    seq_len_iv: DiscreteInterval<u16>,
    seq_len_pred_count: usize,
    centroid_len_iv: DiscreteInterval<u16>,
    centroid_len_pred_count: usize,
    cluster_size_iv: DiscreteInterval<u32>,
    cluster_size_pred_count: usize,
    cluster_id_iv: DiscreteInterval<u32>,
    seq_id_iv: DiscreteInterval<u32>,
    tax_id_iv: DiscreteInterval<u32>,
    family_id_iv: DiscreteInterval<u32>,
    is_centroid_val: Option<bool>,
    reviewed_val: Option<bool>,
    has_3d_val: Option<ConformationFilter>,
    has_p3d_pred: bool,
    implies_multi_conformation: bool,
    max_cys_count: u16,
    min_cys_count: u16,
    max_trp_tyr_count: u16,
    min_trp_tyr_count: u16,
    max_pro_count: u16,
    min_pro_count: u16,
    max_cys_pct_q: u8,
    max_aromatic_pct_q: u8,
    max_fcr_q: u8,
    min_ai_q: u8,
    max_ai_q: u8,
    max_a280_q: u8,
    max_entropy_q: u8,
    min_pi_q: u8,
    max_pi_q: u8,
    min_gravy_q: i8,
    max_gravy_q: i8,
    min_charge_q: i8,
    max_charge_q: i8,
    min_hydro_19_q: i8,
    max_hydro_19_q: i8,
    tm_helices_mask: u128,
    coiled_coils_mask: u128,
    has_signal_peptide_val: Option<bool>,
    intact_n_term_val: Option<bool>,
    intact_c_term_val: Option<bool>,
    implied_termini: pvault_core::types::SequenceTermini,
    longest_idr_iv: DiscreteInterval<u16>,
    max_mw_inferred_len: Option<SeqLenInterval>,
    max_motif_min_len: u16,
    min_motif_max_len: Option<u16>,
    max_conformations_allowed: f32,
    kept_exprs: Vec<FilterExpr>,
}

const ALL_TM_HELICES_MASK: u128 = (1u128 << 65) - 1;
const ALL_COILED_COILS_MASK: u128 = (1u128 << 65) - 1;

impl AndConjunctionState {
    fn new(cap: usize) -> Self {
        Self {
            seq_len_iv: DiscreteInterval::full(0u16, u16::MAX),
            seq_len_pred_count: 0,
            centroid_len_iv: DiscreteInterval::full(0u16, u16::MAX),
            centroid_len_pred_count: 0,
            cluster_size_iv: DiscreteInterval::full(1u32, u32::MAX),
            cluster_size_pred_count: 0,
            cluster_id_iv: DiscreteInterval::full(0u32, u32::MAX - 1),
            seq_id_iv: DiscreteInterval::full(0u32, u32::MAX - 1),
            tax_id_iv: DiscreteInterval::full(1u32, u32::MAX),
            family_id_iv: DiscreteInterval::full(0u32, u32::MAX - 1),
            is_centroid_val: None,
            reviewed_val: None,
            has_3d_val: None,
            has_p3d_pred: false,
            implies_multi_conformation: false,
            max_cys_count: u16::MAX,
            min_cys_count: 0,
            max_trp_tyr_count: u16::MAX,
            min_trp_tyr_count: 0,
            max_pro_count: u16::MAX,
            min_pro_count: 0,
            max_cys_pct_q: u8::MAX,
            max_aromatic_pct_q: u8::MAX,
            max_fcr_q: u8::MAX,
            min_ai_q: 0,
            max_ai_q: u8::MAX,
            max_a280_q: u8::MAX,
            max_entropy_q: u8::MAX,
            min_pi_q: 0,
            max_pi_q: u8::MAX,
            min_gravy_q: i8::MIN,
            max_gravy_q: i8::MAX,
            min_charge_q: i8::MIN,
            max_charge_q: i8::MAX,
            min_hydro_19_q: i8::MIN,
            max_hydro_19_q: i8::MAX,
            tm_helices_mask: ALL_TM_HELICES_MASK,
            coiled_coils_mask: ALL_COILED_COILS_MASK,
            has_signal_peptide_val: None,
            intact_n_term_val: None,
            intact_c_term_val: None,
            implied_termini: pvault_core::types::SequenceTermini::NONE,
            longest_idr_iv: DiscreteInterval::full(0u16, u16::MAX),
            max_mw_inferred_len: None,
            max_motif_min_len: 0,
            min_motif_max_len: None,
            max_conformations_allowed: f32::INFINITY,
            kept_exprs: Vec::with_capacity(cap),
        }
    }

    fn absorb_item(&mut self, item: FilterExpr, rewrites: &mut u16) -> bool {
        let FilterExpr::Pred(pred) = item else {
            if self.kept_exprs.contains(&item) {
                bump_rewrite(rewrites);
            } else {
                self.kept_exprs.push(item);
            }
            return true;
        };

        match &pred {
            FieldPredicate::SeqLen(np) => {
                self.seq_len_pred_count += 1;
                tighten_interval(&mut self.seq_len_iv, np);
                if self.seq_len_iv.is_contradictory() {
                    bump_rewrite(rewrites);
                    return false;
                }
                self.kept_exprs.push(FilterExpr::Pred(pred));
            }
            FieldPredicate::CentroidLen(np) => {
                self.centroid_len_pred_count += 1;
                tighten_interval(&mut self.centroid_len_iv, np);
                if self.centroid_len_iv.is_contradictory() {
                    bump_rewrite(rewrites);
                    return false;
                }
                self.kept_exprs.push(FilterExpr::Pred(pred));
            }
            FieldPredicate::ClusterSize(np) => {
                self.cluster_size_pred_count += 1;
                tighten_interval(&mut self.cluster_size_iv, np);
                if self.cluster_size_iv.is_contradictory() {
                    bump_rewrite(rewrites);
                    return false;
                }
                self.kept_exprs.push(FilterExpr::Pred(pred));
            }
            FieldPredicate::ClusterId(np) => {
                let u32_np = map_numeric_to_u32(np, ClusterId::get);
                tighten_interval(&mut self.cluster_id_iv, &u32_np);
                if self.cluster_id_iv.is_contradictory() {
                    bump_rewrite(rewrites);
                    return false;
                }
                self.kept_exprs.push(FilterExpr::Pred(pred));
            }
            FieldPredicate::SeqId(np) => {
                let u32_np = map_numeric_to_u32(np, SeqId::get);
                tighten_interval(&mut self.seq_id_iv, &u32_np);
                if self.seq_id_iv.is_contradictory() {
                    bump_rewrite(rewrites);
                    return false;
                }
                self.kept_exprs.push(FilterExpr::Pred(pred));
            }
            FieldPredicate::TaxId(np) => {
                let u32_np = map_numeric_to_u32(np, TaxId::get);
                tighten_interval(&mut self.tax_id_iv, &u32_np);
                if self.tax_id_iv.is_contradictory() {
                    bump_rewrite(rewrites);
                    return false;
                }
                self.kept_exprs.push(FilterExpr::Pred(pred));
            }
            FieldPredicate::FamilyId(np) => {
                tighten_interval(&mut self.family_id_iv, np);
                if self.family_id_iv.is_contradictory() {
                    bump_rewrite(rewrites);
                    return false;
                }
                self.kept_exprs.push(FilterExpr::Pred(pred));
            }
            _ => return self.absorb_secondary_pred(pred, rewrites),
        }
        true
    }

    fn absorb_secondary_pred(&mut self, pred: FieldPredicate, rewrites: &mut u16) -> bool {
        match &pred {
            FieldPredicate::IsCentroid(want) => {
                if let Some(prev) = self.is_centroid_val {
                    bump_rewrite(rewrites);
                    return prev == *want;
                }
                self.is_centroid_val = Some(*want);
                self.kept_exprs.push(FilterExpr::Pred(pred));
            }
            FieldPredicate::Reviewed(want) => {
                if let Some(prev) = self.reviewed_val {
                    bump_rewrite(rewrites);
                    return prev == *want;
                }
                self.reviewed_val = Some(*want);
                self.kept_exprs.push(FilterExpr::Pred(pred));
            }
            FieldPredicate::Has3d(cf) => {
                if let Some(prev) = self.has_3d_val {
                    bump_rewrite(rewrites);
                    return prev == *cf;
                }
                self.has_3d_val = Some(*cf);
                self.kept_exprs.push(FilterExpr::Pred(pred));
            }
            FieldPredicate::ConservedPct(np) => match check_f32_domain_bounds(np, 0.0, 100.0) {
                DomainVerdict::AlwaysFalse => {
                    bump_rewrite(rewrites);
                    return false;
                }
                DomainVerdict::AlwaysTrue | DomainVerdict::Keep => {
                    self.kept_exprs.push(FilterExpr::Pred(pred));
                }
            },
            FieldPredicate::Biophysics1d { metric, pred: np } => {
                let compiled = np.compile_biophys_predicate(*metric);
                let verdict = self.absorb_biophysics_1d(*metric, np, &compiled);
                if verdict == DomainVerdict::AlwaysFalse || compiled.is_always_false() {
                    bump_rewrite(rewrites);
                    return false;
                }
                self.kept_exprs.push(FilterExpr::Pred(pred));
            }
            FieldPredicate::TmHelices(_)
            | FieldPredicate::HasSignalPeptide(_)
            | FieldPredicate::CoiledCoils(_)
            | FieldPredicate::LongestIdr(_)
            | FieldPredicate::HasIntactNTerm(_)
            | FieldPredicate::HasIntactCTerm(_)
            | FieldPredicate::TerminalBiophysics(_) => {
                return self.absorb_topology_or_terminal_pred(pred, rewrites);
            }
            _ => return self.absorb_p3d_or_motif_pred(pred, rewrites),
        }
        true
    }

    fn push_unique_pred(&mut self, pred: FieldPredicate, rewrites: &mut u16) {
        let wrapped = FilterExpr::Pred(pred);
        if self.kept_exprs.contains(&wrapped) {
            bump_rewrite(rewrites);
        } else {
            self.kept_exprs.push(wrapped);
        }
    }

    fn absorb_u8_count_mask_pred(
        &mut self,
        np: &NumericPredicate<u8>,
        all_mask: u128,
        is_tm: bool,
        unit_len: u32,
        rewrites: &mut u16,
    ) -> Option<bool> {
        let mut mask = 0u128;
        for k in 0..=64u8 {
            if np.matches_ord(k) {
                mask |= 1u128 << k;
            }
        }
        if mask == 0 {
            bump_rewrite(rewrites);
            return Some(false);
        }
        if mask == all_mask {
            bump_rewrite(rewrites);
            return Some(true);
        }
        let dst = if is_tm {
            &mut self.tm_helices_mask
        } else {
            &mut self.coiled_coils_mask
        };
        *dst &= mask;
        if *dst == 0 {
            bump_rewrite(rewrites);
            return Some(false);
        }
        let min_k = dst.trailing_zeros();
        if min_k >= 1 {
            let req_len = u16::try_from(min_k.saturating_mul(unit_len)).unwrap_or(u16::MAX);
            self.max_motif_min_len = self.max_motif_min_len.max(req_len);
        }
        None
    }

    fn absorb_topology_or_terminal_pred(
        &mut self,
        pred: FieldPredicate,
        rewrites: &mut u16,
    ) -> bool {
        match &pred {
            FieldPredicate::TmHelices(np) => {
                if let Some(early) =
                    self.absorb_u8_count_mask_pred(np, ALL_TM_HELICES_MASK, true, 19, rewrites)
                {
                    return early;
                }
                self.push_unique_pred(pred, rewrites);
            }
            FieldPredicate::HasSignalPeptide(want) => {
                if let Some(prev) = self.has_signal_peptide_val {
                    bump_rewrite(rewrites);
                    return prev == *want;
                }
                self.has_signal_peptide_val = Some(*want);
                if *want {
                    self.max_motif_min_len = self.max_motif_min_len.max(35);
                    self.implied_termini = pvault_core::types::SequenceTermini::from_flags(
                        true,
                        self.implied_termini.has_intact_c_term(),
                    );
                }
                self.kept_exprs.push(FilterExpr::Pred(pred));
            }
            FieldPredicate::HasIntactNTerm(want) => {
                if let Some(prev) = self.intact_n_term_val {
                    bump_rewrite(rewrites);
                    return prev == *want;
                }
                self.intact_n_term_val = Some(*want);
                if *want {
                    self.implied_termini = pvault_core::types::SequenceTermini::from_flags(
                        true,
                        self.implied_termini.has_intact_c_term(),
                    );
                }
                self.kept_exprs.push(FilterExpr::Pred(pred));
            }
            FieldPredicate::HasIntactCTerm(want) => {
                if let Some(prev) = self.intact_c_term_val {
                    bump_rewrite(rewrites);
                    return prev == *want;
                }
                self.intact_c_term_val = Some(*want);
                if *want {
                    self.implied_termini = pvault_core::types::SequenceTermini::from_flags(
                        self.implied_termini.has_intact_n_term(),
                        true,
                    );
                }
                self.kept_exprs.push(FilterExpr::Pred(pred));
            }
            FieldPredicate::CoiledCoils(np) => {
                if let Some(early) =
                    self.absorb_u8_count_mask_pred(np, ALL_COILED_COILS_MASK, false, 28, rewrites)
                {
                    return early;
                }
                self.push_unique_pred(pred, rewrites);
            }
            FieldPredicate::LongestIdr(np) => {
                let np = np.clone();
                return self.absorb_longest_idr_pred(pred, &np, rewrites);
            }
            FieldPredicate::TerminalBiophysics(tp) => {
                let tp = tp.clone();
                return self.absorb_terminal_biophys_pred(pred, &tp, rewrites);
            }
            _ => unreachable!("absorb_topology_or_terminal_pred called on non-topology predicate"),
        }
        true
    }

    fn absorb_longest_idr_pred(
        &mut self,
        pred: FieldPredicate,
        np: &NumericPredicate<u16>,
        rewrites: &mut u16,
    ) -> bool {
        tighten_interval(&mut self.longest_idr_iv, np);
        if self.longest_idr_iv.is_contradictory() {
            bump_rewrite(rewrites);
            return false;
        }
        let mut matches_all = self.longest_idr_iv.lo == 0
            && self.longest_idr_iv.hi == u16::MAX
            && self.longest_idr_iv.not_eq.is_empty()
            && self.longest_idr_iv.not_between.is_empty();
        if matches!(
            np,
            NumericPredicate::InSet {
                polarity: PredicatePolarity::Positive,
                ..
            }
        ) {
            matches_all = false;
        }
        if matches_all {
            bump_rewrite(rewrites);
            return true;
        }
        if self.longest_idr_iv.lo >= 1 {
            let req_len = self.longest_idr_iv.lo.max(20);
            self.max_motif_min_len = self.max_motif_min_len.max(req_len);
        }
        self.push_unique_pred(pred, rewrites);
        true
    }

    fn absorb_terminal_biophys_pred(
        &mut self,
        pred: FieldPredicate,
        tp: &ast::TerminalWindowPredicate,
        rewrites: &mut u16,
    ) -> bool {
        let (dom_min, dom_max) = match tp.metric {
            TerminalMetricKind::Gravy => (-4.5, 4.5),
            TerminalMetricKind::NetChargePh74 => (
                -(f32::from(tp.window_len) + 1.001),
                f32::from(tp.window_len) + 0.801,
            ),
        };
        if check_f32_domain_bounds(&tp.bounds, dom_min, dom_max) == DomainVerdict::AlwaysFalse {
            bump_rewrite(rewrites);
            return false;
        }
        match tp.terminus {
            pvault_core::biophysics::TerminusKind::NTerm => {
                self.implied_termini = pvault_core::types::SequenceTermini::from_flags(
                    true,
                    self.implied_termini.has_intact_c_term(),
                );
            }
            pvault_core::biophysics::TerminusKind::CTerm => {
                self.implied_termini = pvault_core::types::SequenceTermini::from_flags(
                    self.implied_termini.has_intact_n_term(),
                    true,
                );
            }
        }
        self.push_unique_pred(pred, rewrites);
        true
    }

    fn absorb_p3d_or_motif_pred(&mut self, pred: FieldPredicate, rewrites: &mut u16) -> bool {
        match &pred {
            FieldPredicate::Structure3d { metric, pred: np } => {
                if self.absorb_structure_3d(*metric, np) == DomainVerdict::AlwaysFalse {
                    bump_rewrite(rewrites);
                    return false;
                }
                self.kept_exprs.push(FilterExpr::Pred(pred));
            }
            FieldPredicate::StructureSource { sources, polarity } => {
                self.has_p3d_pred = true;
                if sources.is_empty() && *polarity == PredicatePolarity::Positive {
                    bump_rewrite(rewrites);
                    return false;
                }
                self.kept_exprs.push(FilterExpr::Pred(pred));
            }
            FieldPredicate::StructureLicense { licenses, polarity } => {
                if licenses.is_empty() && *polarity == PredicatePolarity::Positive {
                    bump_rewrite(rewrites);
                    return false;
                }
                self.kept_exprs.push(FilterExpr::Pred(pred));
            }
            FieldPredicate::Location {
                locations,
                polarity,
            } => {
                if locations.is_empty() && *polarity == PredicatePolarity::Positive {
                    bump_rewrite(rewrites);
                    return false;
                }
                self.kept_exprs.push(FilterExpr::Pred(pred));
            }
            FieldPredicate::StructureCofactor {
                cofactors,
                wildcard_any,
                polarity,
            } => {
                self.has_p3d_pred = true;
                if !wildcard_any && cofactors.is_empty() && *polarity == PredicatePolarity::Positive
                {
                    bump_rewrite(rewrites);
                    return false;
                }
                self.kept_exprs.push(FilterExpr::Pred(pred));
            }
            FieldPredicate::Structure3diMotif { .. }
            | FieldPredicate::StructureConstellation { .. } => {
                self.has_p3d_pred = true;
                self.kept_exprs.push(FilterExpr::Pred(pred));
            }
            FieldPredicate::PrositeMotif {
                pattern,
                polarity: PredicatePolarity::Positive,
                ..
            } => {
                let bounds = pattern.composition_bounds();
                self.max_motif_min_len = self.max_motif_min_len.max(bounds.min_len);
                if let Some(m_max) = bounds.max_len {
                    self.min_motif_max_len =
                        Some(self.min_motif_max_len.map_or(m_max, |cur| cur.min(m_max)));
                }
                let (req_n, req_c) = pattern.required_termini_for_any_branch();
                if req_n || req_c {
                    self.implied_termini = pvault_core::types::SequenceTermini::from_flags(
                        self.implied_termini.has_intact_n_term() || req_n,
                        self.implied_termini.has_intact_c_term() || req_c,
                    );
                }
                self.kept_exprs.push(FilterExpr::Pred(pred));
            }
            _ => {
                let wrapped = FilterExpr::Pred(pred);
                if self.kept_exprs.contains(&wrapped) {
                    bump_rewrite(rewrites);
                } else {
                    self.kept_exprs.push(wrapped);
                }
            }
        }
        true
    }

    fn absorb_structure_3d(
        &mut self,
        metric: Structure3dMetric,
        np: &NumericPredicate<f32>,
    ) -> DomainVerdict {
        self.has_p3d_pred = true;
        match metric {
            Structure3dMetric::Plddt
            | Structure3dMetric::MinPlddt
            | Structure3dMetric::HelixPct
            | Structure3dMetric::SheetPct
            | Structure3dMetric::CoilPct => check_f32_domain_bounds(np, 0.0, 100.0),
            Structure3dMetric::BFactor | Structure3dMetric::MaxBFactor => {
                check_f32_domain_bounds(np, 0.5, 127.5)
            }
            Structure3dMetric::Conformations => {
                if let Some((lo, hi)) = np.positive_bounds_f32(1.0, 65535.0) {
                    let lo_int = lo.ceil();
                    let hi_int = if matches!(
                        np,
                        NumericPredicate::Compare {
                            op: CompOp::Lt,
                            val
                        } if (*val - val.round()).abs() <= 1e-4
                    ) {
                        (hi - 1.0).floor()
                    } else {
                        hi.floor()
                    };
                    if lo_int > hi_int || hi_int < 1.0 {
                        DomainVerdict::AlwaysFalse
                    } else {
                        self.max_conformations_allowed = self.max_conformations_allowed.min(hi_int);
                        check_f32_domain_bounds(np, 1.0, 65535.0)
                    }
                } else {
                    check_f32_domain_bounds(np, 1.0, 65535.0)
                }
            }
            Structure3dMetric::Resolution => check_f32_domain_bounds(np, 0.01, 655.35),
            Structure3dMetric::HingeResidues => {
                if !np.matches_f32(0.0) {
                    self.implies_multi_conformation = true;
                }
                check_f32_domain_bounds(np, 0.0, 65535.0)
            }
            Structure3dMetric::HingeRmsd => {
                if !np.matches_f32(0.0) {
                    self.implies_multi_conformation = true;
                }
                check_f32_domain_bounds(np, 0.0, 1000.0)
            }
        }
    }

    #[inline]
    fn tighten_u8_bin_bounds(
        compiled: &CompiledBiophysPredicate,
        min_slot: &mut u8,
        max_slot: &mut u8,
    ) -> bool {
        if let Some(min_q) = compiled.min_active_u8_bin() {
            *min_slot = (*min_slot).max(min_q);
        }
        if let Some(max_q) = compiled.max_active_u8_bin() {
            *max_slot = (*max_slot).min(max_q);
        }
        *min_slot <= *max_slot
    }

    #[inline]
    fn tighten_i8_bin_bounds(
        compiled: &CompiledBiophysPredicate,
        min_slot: &mut i8,
        max_slot: &mut i8,
    ) -> bool {
        if let Some(min_q) = compiled.min_active_i8_bin() {
            *min_slot = (*min_slot).max(min_q);
        }
        if let Some(max_q) = compiled.max_active_i8_bin() {
            *max_slot = (*max_slot).min(max_q);
        }
        *min_slot <= *max_slot
    }

    fn absorb_biophysics_1d(
        &mut self,
        metric: BiophysicsMetric,
        np: &NumericPredicate<f32>,
        compiled: &CompiledBiophysPredicate,
    ) -> DomainVerdict {
        match metric {
            BiophysicsMetric::IsoelectricPoint => {
                if !Self::tighten_u8_bin_bounds(compiled, &mut self.min_pi_q, &mut self.max_pi_q) {
                    return DomainVerdict::AlwaysFalse;
                }
                check_f32_domain_bounds(np, 2.0, 14.0)
            }
            BiophysicsMetric::Gravy => {
                if !Self::tighten_i8_bin_bounds(
                    compiled,
                    &mut self.min_gravy_q,
                    &mut self.max_gravy_q,
                ) {
                    return DomainVerdict::AlwaysFalse;
                }
                check_f32_domain_bounds(np, -4.5, 4.5)
            }
            BiophysicsMetric::MaxHydropathyWindow19 => {
                if !Self::tighten_i8_bin_bounds(
                    compiled,
                    &mut self.min_hydro_19_q,
                    &mut self.max_hydro_19_q,
                ) {
                    return DomainVerdict::AlwaysFalse;
                }
                check_f32_domain_bounds(np, -4.5, 4.5)
            }
            BiophysicsMetric::AliphaticIndex => {
                if !Self::tighten_u8_bin_bounds(compiled, &mut self.min_ai_q, &mut self.max_ai_q) {
                    return DomainVerdict::AlwaysFalse;
                }
                check_f32_domain_bounds(np, 0.0, 390.0)
            }
            BiophysicsMetric::NetChargePh74 => {
                if !Self::tighten_i8_bin_bounds(
                    compiled,
                    &mut self.min_charge_q,
                    &mut self.max_charge_q,
                ) {
                    return DomainVerdict::AlwaysFalse;
                }
                DomainVerdict::Keep
            }
            BiophysicsMetric::CysPct => {
                if let Some(max_q) = compiled.max_active_u8_bin() {
                    self.max_cys_pct_q = self.max_cys_pct_q.min(max_q);
                }
                check_f32_domain_bounds(np, 0.0, 100.0)
            }
            BiophysicsMetric::AromaticPct => {
                if let Some(max_q) = compiled.max_active_u8_bin() {
                    self.max_aromatic_pct_q = self.max_aromatic_pct_q.min(max_q);
                }
                check_f32_domain_bounds(np, 0.0, 100.0)
            }
            BiophysicsMetric::ShannonEntropyBits => {
                if let Some(max_q) = compiled.max_active_u8_bin() {
                    self.max_entropy_q = self.max_entropy_q.min(max_q);
                }
                check_f32_domain_bounds(np, 0.0, 4.322)
            }
            BiophysicsMetric::CysCount => {
                if let Some(min_q) = compiled.min_active_u8_bin() {
                    self.min_cys_count = self.min_cys_count.max(u16::from(min_q));
                }
                update_residue_count_bound(np, &mut self.max_cys_count)
            }
            BiophysicsMetric::TrpTyrCount => {
                if let Some(min_q) = compiled.min_active_u8_bin() {
                    self.min_trp_tyr_count = self.min_trp_tyr_count.max(u16::from(min_q));
                }
                update_residue_count_bound(np, &mut self.max_trp_tyr_count)
            }
            BiophysicsMetric::ProCount => {
                if let Some(min_q) = compiled.min_active_u8_bin() {
                    self.min_pro_count = self.min_pro_count.max(u16::from(min_q));
                }
                update_residue_count_bound(np, &mut self.max_pro_count)
            }
            BiophysicsMetric::MolecularWeightDa => self.absorb_molecular_weight_da(np),
            BiophysicsMetric::Topology | BiophysicsMetric::LongestIdr => DomainVerdict::Keep,
            BiophysicsMetric::Uv280Extinction => {
                if let Some(max_q) = compiled.max_active_u8_bin() {
                    self.max_a280_q = self.max_a280_q.min(max_q);
                }
                check_f32_domain_bounds(np, 0.0, 30.0)
            }
            BiophysicsMetric::FractionChargedResidues => {
                if let Some(max_q) = compiled.max_active_u8_bin() {
                    self.max_fcr_q = self.max_fcr_q.min(max_q);
                }
                check_f32_domain_bounds(np, 0.0, 1.0)
            }
            BiophysicsMetric::ProPct => check_f32_domain_bounds(np, 0.0, 100.0),
        }
    }

    fn absorb_molecular_weight_da(&mut self, np: &NumericPredicate<f32>) -> DomainVerdict {
        if let Some((lo, hi)) = np.positive_bounds_f32(0.0, f32::MAX) {
            let (min_l, max_l) = inferred_len_bounds_for_mw(lo, hi);
            let Some(mw_iv) = SeqLenInterval::try_new(min_l, max_l) else {
                return DomainVerdict::AlwaysFalse;
            };
            self.max_mw_inferred_len = match self.max_mw_inferred_len {
                Some(prev) => {
                    let Some(merged) = prev.intersect(mw_iv) else {
                        return DomainVerdict::AlwaysFalse;
                    };
                    Some(merged)
                }
                None => Some(mw_iv),
            };
        }
        check_f32_domain_bounds(np, 0.0, 12_500_000.0)
    }

    fn has_terminal_biophys_contradiction(&self) -> bool {
        let mut term_bounds: Vec<(
            pvault_core::biophysics::TerminusKind,
            TerminalMetricKind,
            u8,
            f32,
            f32,
        )> = Vec::new();
        for item in &self.kept_exprs {
            if let FilterExpr::Pred(FieldPredicate::TerminalBiophysics(tp)) = item
                && let Some((lo, hi)) = tp.bounds.positive_bounds_f32(-1000.0, 1000.0)
            {
                if lo > hi + 1e-4 {
                    return true;
                }
                if let Some(existing) = term_bounds.iter_mut().find(|(t, m, w, _, _)| {
                    *t == tp.terminus && *m == tp.metric && *w == tp.window_len
                }) {
                    existing.3 = existing.3.max(lo);
                    existing.4 = existing.4.min(hi);
                    if existing.3 > existing.4 + 1e-4 {
                        return true;
                    }
                } else {
                    term_bounds.push((tp.terminus, tp.metric, tp.window_len, lo, hi));
                }
            }
        }
        if term_bounds.is_empty() {
            return false;
        }
        for item in &self.kept_exprs {
            if let FilterExpr::Pred(FieldPredicate::PrositeMotif {
                pattern,
                polarity: PredicatePolarity::Positive,
                ..
            }) = item
            {
                for &(terminus, metric, window_len, _lo, hi) in &term_bounds {
                    for syn in pattern.synthesized_terminal_predicates_for_window(window_len) {
                        if syn.terminus == terminus
                            && syn.metric == metric
                            && let Some((syn_lo, _)) =
                                syn.bounds.positive_bounds_f32(-1000.0, 1000.0)
                            && syn_lo > hi + 1e-4
                        {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }

    fn propagate_cross_tier_bounds(&mut self, rewrites: &mut u16) -> CrossTierPropagationOutcome {
        if self.has_p3d_pred && self.has_3d_val == Some(ConformationFilter::Without3dEnsemble) {
            bump_rewrite(rewrites);
            return CrossTierPropagationOutcome::Contradiction;
        }
        if self.implies_multi_conformation && self.max_conformations_allowed < 2.0 - 1e-4 {
            bump_rewrite(rewrites);
            return CrossTierPropagationOutcome::Contradiction;
        }
        if (self.implied_termini.has_intact_n_term() && self.intact_n_term_val == Some(false))
            || (self.implied_termini.has_intact_c_term() && self.intact_c_term_val == Some(false))
        {
            bump_rewrite(rewrites);
            return CrossTierPropagationOutcome::Contradiction;
        }
        if self.has_terminal_biophys_contradiction() {
            bump_rewrite(rewrites);
            return CrossTierPropagationOutcome::Contradiction;
        }

        let mut inject_centroid_len_bound = false;
        let mut inject_seq_len_bound = false;

        if let Some(mw_iv) = self.max_mw_inferred_len {
            inject_seq_len_bound |= self.seq_len_iv.tighten_lo(mw_iv.min());
            inject_seq_len_bound |= self.seq_len_iv.tighten_hi(mw_iv.max());
        }

        if !self.propagate_centroid_equivalence(
            rewrites,
            &mut inject_seq_len_bound,
            &mut inject_centroid_len_bound,
        ) {
            return CrossTierPropagationOutcome::Contradiction;
        }

        // Tighten length intervals from `PrositeMotif` and `TmHelices` composition bounds for static
        // contradiction detection and `OptimizedFilterPlan::inferred_len_bounds`, WITHOUT emitting
        // synthetic `SeqLen` / `CentroidLen` AST nodes.
        if self.max_motif_min_len > 0 {
            self.seq_len_iv.tighten_lo(self.max_motif_min_len);
            if self.is_centroid_val == Some(true) {
                self.centroid_len_iv.tighten_lo(self.max_motif_min_len);
            }
        }
        if let Some(m_max) = self.min_motif_max_len {
            self.seq_len_iv.tighten_hi(m_max);
            if self.is_centroid_val == Some(true) {
                self.centroid_len_iv.tighten_hi(m_max);
            }
        }

        trim_interval_exclusions(&mut self.seq_len_iv);
        trim_interval_exclusions(&mut self.centroid_len_iv);
        trim_interval_exclusions(&mut self.cluster_size_iv);

        if self.seq_len_iv.is_contradictory()
            || self.centroid_len_iv.is_contradictory()
            || self.cluster_size_iv.is_contradictory()
        {
            bump_rewrite(rewrites);
            return CrossTierPropagationOutcome::Contradiction;
        }

        let min_tm_k = self.tm_helices_mask.trailing_zeros();
        if min_tm_k >= 1 {
            self.min_hydro_19_q = self.min_hydro_19_q.max(40);
        } else if self.tm_helices_mask == 1
            && self.seq_len_iv.lo >= 19
            && (self.has_signal_peptide_val == Some(false)
                || self.intact_n_term_val == Some(false)
                || self.seq_len_iv.hi < 35)
        {
            self.max_hydro_19_q = self.max_hydro_19_q.min(39);
        }
        if self.min_hydro_19_q > self.max_hydro_19_q {
            bump_rewrite(rewrites);
            return CrossTierPropagationOutcome::Contradiction;
        }

        if !self.prune_impossible_kept_motif_exprs(rewrites) {
            return CrossTierPropagationOutcome::Contradiction;
        }

        CrossTierPropagationOutcome::Satisfiable {
            seq_len: SyntheticLenAction::from_bool(inject_seq_len_bound),
            centroid_len: SyntheticLenAction::from_bool(inject_centroid_len_bound),
        }
    }

    fn motif_is_statically_impossible(&self, pattern: &crate::prosite::PrositePattern) -> bool {
        let max_wy_u8 = u8::try_from(self.max_trp_tyr_count.min(255)).unwrap_or(255);
        let b = pattern.composition_bounds();
        let impossible_by_lower = b.min_cys > self.max_cys_count
            || b.min_trp_tyr > self.max_trp_tyr_count
            || b.min_pro > self.max_pro_count
            || (b.min_cys >= 1 && self.max_cys_pct_q == 0)
            || (b.min_aromatic >= 1 && self.max_aromatic_pct_q == 0)
            || (b.min_charged_dekr >= 1 && self.max_fcr_q == 0)
            || (b.min_aliphatic >= 1 && self.max_ai_q == 0)
            || ((b.min_trp_tyr >= 1 || b.min_cys >= 2) && self.max_a280_q == 0)
            || (b.min_distinct_canon_classes >= 2 && self.max_entropy_q == 0)
            || b.required_min_hydro_19_q(max_wy_u8)
                .is_some_and(|req_q| req_q > self.max_hydro_19_q);
        let impossible_by_upper = b.max_cys.is_some_and(|hi| hi < self.min_cys_count)
            || b.max_trp_tyr.is_some_and(|hi| hi < self.min_trp_tyr_count)
            || b.max_pro.is_some_and(|hi| hi < self.min_pro_count)
            || b.both_termini_max_gravy_q
                .is_some_and(|hi| hi < self.min_gravy_q)
            || b.max_aliphatic_index_q()
                .is_some_and(|hi| hi < self.min_ai_q)
            || (b.max_len.is_some_and(|hi| hi < 35) && self.has_signal_peptide_val == Some(true));
        let impossible_by_len = b.min_len > self.seq_len_iv.hi
            || b.max_len.is_some_and(|m_max| m_max < self.seq_len_iv.lo);
        let max_len_for_elec = (self.seq_len_iv.hi < u16::MAX).then_some(self.seq_len_iv.hi);
        let elec = pattern.electrostatic_bounds_for_max_len(max_len_for_elec);
        let impossible_by_elec = elec.min_charge_q.is_some_and(|lo| lo > self.max_charge_q)
            || elec.max_charge_q.is_some_and(|hi| hi < self.min_charge_q)
            || elec.min_pi_q.is_some_and(|lo| lo > self.max_pi_q)
            || elec.max_pi_q.is_some_and(|hi| hi < self.min_pi_q);
        let tm_forced_zero = self.tm_helices_mask == 1;
        let sp_forced_false = self.has_signal_peptide_val == Some(false)
            || self.intact_n_term_val == Some(false)
            || self.seq_len_iv.hi < 35;
        let impossible_by_topo = (b.implies_mature_tm() && tm_forced_zero)
            || (b.implies_sp_or_tm() && tm_forced_zero && sp_forced_false);
        impossible_by_lower
            || impossible_by_upper
            || impossible_by_len
            || impossible_by_elec
            || impossible_by_topo
    }

    fn prune_impossible_kept_motif_exprs(&mut self, rewrites: &mut u16) -> bool {
        let mut filtered_kept = Vec::with_capacity(self.kept_exprs.len());
        let kept = core::mem::take(&mut self.kept_exprs);
        for item in kept {
            if let FilterExpr::Pred(FieldPredicate::PrositeMotif {
                ref pattern,
                polarity,
                ..
            }) = item
                && self.motif_is_statically_impossible(pattern)
            {
                bump_rewrite(rewrites);
                match polarity {
                    PredicatePolarity::Positive => {
                        self.kept_exprs = filtered_kept;
                        return false;
                    }
                    PredicatePolarity::Negated => continue,
                }
            }
            filtered_kept.push(item);
        }
        self.kept_exprs = filtered_kept;
        true
    }

    fn propagate_centroid_equivalence(
        &mut self,
        rewrites: &mut u16,
        inject_seq_len_bound: &mut bool,
        inject_centroid_len_bound: &mut bool,
    ) -> bool {
        if self.is_centroid_val != Some(true) {
            return true;
        }
        let Some(p100) = Percentage::new(100) else {
            return true;
        };
        let mut after_centroid_simp = Vec::with_capacity(self.kept_exprs.len());
        for item in self.kept_exprs.drain(..) {
            match &item {
                FilterExpr::Pred(FieldPredicate::PctId(np) | FieldPredicate::Cov(np)) => {
                    bump_rewrite(rewrites);
                    if !np.matches_ord(p100) {
                        return false;
                    }
                }
                _ => after_centroid_simp.push(item),
            }
        }
        self.kept_exprs = after_centroid_simp;

        let unified_lo = self.seq_len_iv.lo.max(self.centroid_len_iv.lo);
        let unified_hi = self.seq_len_iv.hi.min(self.centroid_len_iv.hi);
        *inject_seq_len_bound |= self.seq_len_iv.tighten_lo(unified_lo);
        *inject_seq_len_bound |= self.seq_len_iv.tighten_hi(unified_hi);
        *inject_centroid_len_bound |= self.centroid_len_iv.tighten_lo(unified_lo);
        *inject_centroid_len_bound |= self.centroid_len_iv.tighten_hi(unified_hi);

        for &v in &self.centroid_len_iv.not_eq {
            self.seq_len_iv.record_ne(v);
        }
        for &(lo, hi) in &self.centroid_len_iv.not_between {
            self.seq_len_iv.record_not_between(lo, hi);
        }
        for &v in &self.seq_len_iv.not_eq {
            self.centroid_len_iv.record_ne(v);
        }
        for &(lo, hi) in &self.seq_len_iv.not_between {
            self.centroid_len_iv.record_not_between(lo, hi);
        }
        true
    }

    fn finalize_conjunction(
        mut self,
        seq_len_action: SyntheticLenAction,
        centroid_len_action: SyntheticLenAction,
        rewrites: &mut u16,
        out_len_bounds: &mut Option<SeqLenInterval>,
    ) -> FilterExpr {
        let can_replace_seq_len = self.seq_len_pred_count > 1
            && self.seq_len_iv.not_eq.is_empty()
            && self.seq_len_iv.not_between.is_empty()
            && self.kept_exprs.iter().all(|e| match e {
                FilterExpr::Pred(FieldPredicate::SeqLen(np)) => is_positive_interval_pred(np),
                _ => true,
            });

        if can_replace_seq_len {
            bump_rewrite(rewrites);
            self.kept_exprs
                .retain(|e| !matches!(e, FilterExpr::Pred(FieldPredicate::SeqLen(_))));
            self.kept_exprs
                .push(FilterExpr::Pred(FieldPredicate::SeqLen(
                    interval_to_u16_pred(self.seq_len_iv.lo, self.seq_len_iv.hi),
                )));
        } else if seq_len_action.should_emit()
            && (self.seq_len_iv.lo > 0 || self.seq_len_iv.hi < u16::MAX)
        {
            bump_rewrite(rewrites);
            self.kept_exprs
                .push(FilterExpr::Pred(FieldPredicate::SeqLen(
                    interval_to_u16_pred(self.seq_len_iv.lo, self.seq_len_iv.hi),
                )));
        }

        let can_replace_centroid_len = self.centroid_len_pred_count > 1
            && self.centroid_len_iv.not_eq.is_empty()
            && self.centroid_len_iv.not_between.is_empty()
            && self.kept_exprs.iter().all(|e| match e {
                FilterExpr::Pred(FieldPredicate::CentroidLen(np)) => is_positive_interval_pred(np),
                _ => true,
            });

        if can_replace_centroid_len {
            bump_rewrite(rewrites);
            self.kept_exprs
                .retain(|e| !matches!(e, FilterExpr::Pred(FieldPredicate::CentroidLen(_))));
            self.kept_exprs
                .push(FilterExpr::Pred(FieldPredicate::CentroidLen(
                    interval_to_u16_pred(self.centroid_len_iv.lo, self.centroid_len_iv.hi),
                )));
        } else if centroid_len_action.should_emit()
            && (self.centroid_len_iv.lo > 0 || self.centroid_len_iv.hi < u16::MAX)
        {
            bump_rewrite(rewrites);
            self.kept_exprs
                .push(FilterExpr::Pred(FieldPredicate::CentroidLen(
                    interval_to_u16_pred(self.centroid_len_iv.lo, self.centroid_len_iv.hi),
                )));
        }

        let can_replace_cluster_size = self.cluster_size_pred_count > 1
            && self.cluster_size_iv.not_eq.is_empty()
            && self.cluster_size_iv.not_between.is_empty()
            && self.kept_exprs.iter().all(|e| match e {
                FilterExpr::Pred(FieldPredicate::ClusterSize(np)) => is_positive_interval_pred(np),
                _ => true,
            });

        if can_replace_cluster_size {
            bump_rewrite(rewrites);
            self.kept_exprs
                .retain(|e| !matches!(e, FilterExpr::Pred(FieldPredicate::ClusterSize(_))));
            self.kept_exprs
                .push(FilterExpr::Pred(FieldPredicate::ClusterSize(
                    interval_to_u32_pred(self.cluster_size_iv.lo, self.cluster_size_iv.hi),
                )));
        }

        if self.seq_len_iv.lo > 0 || self.seq_len_iv.hi < u16::MAX {
            *out_len_bounds = SeqLenInterval::try_new(self.seq_len_iv.lo, self.seq_len_iv.hi);
        } else if self.centroid_len_iv.lo > 0 || self.centroid_len_iv.hi < u16::MAX {
            *out_len_bounds =
                SeqLenInterval::try_new(self.centroid_len_iv.lo, self.centroid_len_iv.hi);
        }

        self.fuse_description_conjuncts(rewrites);

        match self.kept_exprs.len() {
            0 => FilterExpr::All,
            1 => self.kept_exprs.pop().unwrap_or(FilterExpr::All),
            _ => FilterExpr::And(self.kept_exprs),
        }
    }

    fn fuse_description_conjuncts(&mut self, rewrites: &mut u16) {
        use pvault_storage::metadata::HeaderPageTrigramBloom256;

        let mut desc_preds: Vec<StringMatchPredicate> = Vec::new();
        let mut combined_bloom = HeaderPageTrigramBloom256::ZERO;
        let mut desc_node_count = 0usize;
        for expr in &self.kept_exprs {
            match expr {
                FilterExpr::Pred(FieldPredicate::Description(sp)) => {
                    desc_node_count += 1;
                    combined_bloom.union_with(sp.positive_trigram_bloom_256());
                    if !desc_preds.contains(sp) {
                        desc_preds.push(sp.clone());
                    }
                }
                FilterExpr::Pred(FieldPredicate::DescriptionFused(fused)) => {
                    desc_node_count += 1;
                    combined_bloom.union_with(fused.required_bloom);
                    for sp in &fused.preds {
                        if !desc_preds.contains(sp) {
                            desc_preds.push(sp.clone());
                        }
                    }
                }
                _ => {}
            }
        }
        if desc_node_count >= 2 && desc_preds.len() >= 2 && !combined_bloom.is_zero() {
            bump_rewrite(rewrites);
            self.kept_exprs.retain(|e| {
                !matches!(
                    e,
                    FilterExpr::Pred(
                        FieldPredicate::Description(_) | FieldPredicate::DescriptionFused(_)
                    )
                )
            });
            self.kept_exprs
                .push(FilterExpr::Pred(FieldPredicate::DescriptionFused(
                    FusedDescriptionPredicate {
                        preds: desc_preds,
                        required_bloom: combined_bloom,
                    },
                )));
        }
    }
}

pub(super) fn optimize_and(
    children: &[FilterExpr],
    rewrites: &mut u16,
    out_len_bounds: &mut Option<SeqLenInterval>,
) -> FilterExpr {
    let mut flat_raw = Vec::with_capacity(children.len());
    flatten_and_into(children, &mut flat_raw, rewrites);

    let mut flat = Vec::with_capacity(flat_raw.len());
    let mut child_len_bounds: Vec<SeqLenInterval> = Vec::new();
    for c in flat_raw {
        let mut sub_bounds = None;
        let opt = match c {
            FilterExpr::Pred(p) => FilterExpr::Pred(p),
            other => optimize_node(&other, rewrites, &mut sub_bounds),
        };
        match opt {
            FilterExpr::All => {
                bump_rewrite(rewrites);
            }
            FilterExpr::Empty => {
                bump_rewrite(rewrites);
                return FilterExpr::Empty;
            }
            FilterExpr::And(nested) => {
                bump_rewrite(rewrites);
                flat.extend(nested);
            }
            other => {
                if let Some(iv) = sub_bounds {
                    child_len_bounds.push(iv);
                }
                flat.push(other);
            }
        }
    }

    if flat.is_empty() {
        return FilterExpr::All;
    }

    let mut state = AndConjunctionState::new(flat.len() + 2);
    for iv in child_len_bounds {
        state.seq_len_iv.tighten_lo(iv.min());
        state.seq_len_iv.tighten_hi(iv.max());
    }
    for item in flat {
        if !state.absorb_item(item, rewrites) {
            return FilterExpr::Empty;
        }
    }

    let CrossTierPropagationOutcome::Satisfiable {
        seq_len: seq_len_action,
        centroid_len: centroid_len_action,
    } = state.propagate_cross_tier_bounds(rewrites)
    else {
        return FilterExpr::Empty;
    };

    state.finalize_conjunction(
        seq_len_action,
        centroid_len_action,
        rewrites,
        out_len_bounds,
    )
}
