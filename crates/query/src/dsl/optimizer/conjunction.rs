//! Conjunctive (`AND`) flattening, cross-tier domain propagation, and description Bloom fusion.

use crate::prosite::PrositeQueryExt;
use pvault_core::biophysics::{
    BiophysicsMetric, CompiledBiophysPredicate, HESSA_TM_MIN_LEN, MAX_RESIDUE_MASS_DA,
    MAX_SEQ_MW_DA, TERMINAL_WATER_MASS_DA, TerminalMetricKind, inferred_len_bounds_for_mw,
    min_seq_len_for_coiled_coils,
};
use pvault_core::predicates::{CompiledBiophysHybrid, DiscreteBounds, SentinelOverlap};
use pvault_core::types::{ClusterId, Percentage, SeqId, SeqLenInterval, TaxId};

use super::domains::{
    DiscreteDomainVal, DiscreteInterval, DomainVerdict, ExactF32Interval, PositiveIntegerBounds,
    U8Bitset256, check_f32_domain_bounds, interval_to_u16_pred, interval_to_u32_pred,
    is_negated_empty_discrete_interval, is_positive_interval_pred, map_numeric_to_u8,
    map_numeric_to_u32, positive_f32_integer_bounds, tighten_interval, trim_interval_exclusions,
    update_residue_count_bound,
};
use super::{OptimizerConfig, bump_rewrite, optimize_node};
use crate::dsl::ast::{
    self, ConformationFilter, EffectiveF32Interval, FieldPredicate, FilterExpr,
    FusedDescriptionPredicate, NumericPredicate, PredicatePolarity, StringMatchPredicate,
    Structure3dMetric,
};
use crate::dsl::eval::fused::plan::bands_and_bounds::{
    is_negated_numeric_pred, p3d_pred_implies_has_3d,
};

/// Narrowed relational ID/length predicate sub-enum eliminating runtime `unreachable!()`.
enum RelationalIdOrLenPred {
    CentroidLen(NumericPredicate<u16>),
    ClusterSize(NumericPredicate<u32>),
    ClusterId(NumericPredicate<ClusterId>),
    SeqId(NumericPredicate<SeqId>),
    FamilyId(NumericPredicate<u32>),
}

/// Narrowed bounded discrete predicate sub-enum eliminating runtime `unreachable!()`.
enum BoundedDiscretePred {
    ChainCount(NumericPredicate<u32>),
    Pe(NumericPredicate<u8>),
    PctId(NumericPredicate<Percentage>),
    Cov(NumericPredicate<Percentage>),
}

/// Narrowed 2-variant scoped boolean field tag eliminating runtime `unreachable!()`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum ScopedBoolField {
    IsCentroid = 0,
    Reviewed = 1,
}

impl ScopedBoolField {
    #[inline]
    const fn canonical_field(self) -> ast::CanonicalFilterField {
        match self {
            Self::IsCentroid => ast::CanonicalFilterField::IsCentroid,
            Self::Reviewed => ast::CanonicalFilterField::Reviewed,
        }
    }
}

/// Narrowed topology/terminal predicate sub-enum eliminating runtime `unreachable!()`.
enum TopologyOrTerminalPred {
    TmHelices(NumericPredicate<u8>),
    HasSignalPeptide(ast::BoolPredicate),
    HasIntactNTerm(ast::BoolPredicate),
    HasIntactCTerm(ast::BoolPredicate),
    CoiledCoils(NumericPredicate<u8>),
    LongestIdr(NumericPredicate<u16>),
    TerminalBiophysics(ast::TerminalWindowPredicate),
}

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

/// Out-of-band nullability state for nullable discrete relational domains whose full integer range
/// is parseable (such as `family_id: u32`, where `u32::MAX` is a valid literal and cannot serve as
/// an in-band sentinel).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum DomainNullability {
    /// Unassigned (`NULL`) rows remain satisfiable (no positive predicate absorbed yet).
    Nullable = 1,
    /// At least one positive predicate was absorbed, excluding `NULL` rows.
    NonNull = 2,
}

const _: () = assert!(core::mem::size_of::<Option<DomainNullability>>() == 1);

/// Closed 2-variant ADT for discrete `u8` topology count fields carrying exact lower bounds on `len`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum TopologyCountKind {
    TmHelices = 1,
    CoiledCoils = 2,
}

const _: () = assert!(core::mem::size_of::<Option<TopologyCountKind>>() == 1);

impl TopologyCountKind {
    #[inline]
    const fn min_seq_len(self, count: u8) -> u16 {
        match self {
            Self::TmHelices => {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "HESSA_TM_MIN_LEN (19) fits in u16; max 255 * 19 = 4845 <= u16::MAX"
                )]
                let min_tm = HESSA_TM_MIN_LEN as u16;
                (count as u16).saturating_mul(min_tm)
            }
            Self::CoiledCoils => min_seq_len_for_coiled_coils(count),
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
    family_id_nullability: DomainNullability,
    chain_count_iv: DiscreteInterval<u32>,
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
    float_bounds: [Option<ExactF32Interval>; 18],
    tm_helices_mask: U8Bitset256,
    coiled_coils_mask: U8Bitset256,
    has_signal_peptide_val: Option<bool>,
    intact_n_term_val: Option<bool>,
    intact_c_term_val: Option<bool>,
    implied_termini: pvault_core::types::SequenceTermini,
    longest_idr_iv: DiscreteInterval<u16>,
    max_mw_inferred_len: Option<SeqLenInterval>,
    max_motif_min_len: u16,
    min_motif_max_len: Option<u16>,
    max_conformations_allowed: f32,
    cfg: OptimizerConfig,
    kept_exprs: Vec<FilterExpr>,
}

impl AndConjunctionState {
    fn new(cap: usize, cfg: OptimizerConfig) -> Self {
        Self {
            seq_len_iv: DiscreteInterval::full(0u16, u16::MAX),
            seq_len_pred_count: 0,
            centroid_len_iv: DiscreteInterval::full(0u16, u16::MAX),
            centroid_len_pred_count: 0,
            cluster_size_iv: DiscreteInterval::full(1u32, u32::MAX),
            cluster_size_pred_count: 0,
            cluster_id_iv: DiscreteInterval::full(0u32, u32::MAX - 1),
            seq_id_iv: DiscreteInterval::full(0u32, u32::MAX - 1),
            // `0` represents NULL/unassigned taxonomy so negated predicates (`tax_id NOT BETWEEN 1 AND u32::MAX`)
            // remain satisfiable by NULL-taxonomy records while positive predicates tighten `lo >= 1`.
            tax_id_iv: DiscreteInterval::full(0u32, u32::MAX),
            family_id_iv: DiscreteInterval::full(0u32, u32::MAX - 1),
            family_id_nullability: DomainNullability::Nullable,
            // Uniform `(0, u32::MAX)` across all optimizer scopes (true `Has3d` parity): preserves
            // `.pvault` `protein(chain_count = 0)` and `FROM structures` `clusters_of(chain_count = 0)`
            // Domain-2 unlinked 1D-only cluster siblings while `explain.rs` enforces `1..=u32::MAX`
            // on top-level/protein `FROM structures`.
            chain_count_iv: DiscreteInterval::full(0u32, u32::MAX),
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
            float_bounds: [None; 18],
            tm_helices_mask: U8Bitset256::ALL,
            coiled_coils_mask: U8Bitset256::ALL,
            has_signal_peptide_val: None,
            intact_n_term_val: None,
            intact_c_term_val: None,
            implied_termini: pvault_core::types::SequenceTermini::NONE,
            longest_idr_iv: DiscreteInterval::full(0u16, u16::MAX),
            max_mw_inferred_len: None,
            max_motif_min_len: 0,
            min_motif_max_len: None,
            max_conformations_allowed: f32::INFINITY,
            cfg,
            kept_exprs: Vec::with_capacity(cap),
        }
    }

    #[inline]
    const fn skip_negated_fold(&self, field: ast::CanonicalFilterField, is_negated: bool) -> bool {
        is_negated
            && (self.cfg.is_protein_scope()
                || (self.cfg.is_p3d_chain() && field.capabilities().is_nullable_in_p3d_chain()))
    }

    #[inline]
    const fn is_non_contracting_in_scope(&self, field: ast::CanonicalFilterField) -> bool {
        self.cfg.is_p3d_chain() && field.capabilities().is_multi_valued_in_p3d_chain()
    }

    fn absorb_relational_interval<T: DiscreteDomainVal>(
        &mut self,
        full_bounds: (T, T),
        np: &NumericPredicate<T>,
        slot: &mut DiscreteInterval<T>,
        pred: FieldPredicate,
        rewrites: &mut u16,
    ) -> bool {
        let field = pred.canonical_field();
        if self.skip_negated_fold(field, is_negated_numeric_pred(np)) {
            self.push_unique_pred(pred, rewrites);
            return true;
        }
        if is_negated_empty_discrete_interval(np, full_bounds.0, full_bounds.1) {
            bump_rewrite(rewrites);
            return true;
        }
        if self.is_non_contracting_in_scope(field) {
            // `1:N` relational fields on `FROM structures`: check single-predicate emptiness only,
            // never contracting across distinct conjuncts (`INV-P3D-CHAIN-EXPLAIN-AND-ARCH-5`).
            let mut local = DiscreteInterval::full(full_bounds.0, full_bounds.1);
            tighten_interval(&mut local, np);
            if local.is_contradictory() {
                bump_rewrite(rewrites);
                return false;
            }
            self.kept_exprs.push(FilterExpr::Pred(pred));
            return true;
        }
        tighten_interval(slot, np);
        if slot.is_contradictory() {
            bump_rewrite(rewrites);
            return false;
        }
        self.kept_exprs.push(FilterExpr::Pred(pred));
        true
    }

    fn absorb_relational_id_or_len_pred(
        &mut self,
        target: RelationalIdOrLenPred,
        rewrites: &mut u16,
    ) -> bool {
        match target {
            RelationalIdOrLenPred::CentroidLen(np) => {
                let mut slot = core::mem::replace(
                    &mut self.centroid_len_iv,
                    DiscreteInterval::full(0u16, u16::MAX),
                );
                let field = ast::CanonicalFilterField::CentroidLen;
                if !(self.is_non_contracting_in_scope(field)
                    || self.skip_negated_fold(field, is_negated_numeric_pred(&np))
                    || is_negated_empty_discrete_interval(&np, 0u16, u16::MAX))
                {
                    self.centroid_len_pred_count += 1;
                }
                let ok = self.absorb_relational_interval(
                    (0u16, u16::MAX),
                    &np,
                    &mut slot,
                    FieldPredicate::CentroidLen(np.clone()),
                    rewrites,
                );
                self.centroid_len_iv = slot;
                ok
            }
            RelationalIdOrLenPred::ClusterSize(np) => {
                let mut slot = core::mem::replace(
                    &mut self.cluster_size_iv,
                    DiscreteInterval::full(1u32, u32::MAX),
                );
                let field = ast::CanonicalFilterField::ClusterSize;
                if !(self.is_non_contracting_in_scope(field)
                    || self.skip_negated_fold(field, is_negated_numeric_pred(&np))
                    || is_negated_empty_discrete_interval(&np, 1u32, u32::MAX))
                {
                    self.cluster_size_pred_count += 1;
                }
                let ok = self.absorb_relational_interval(
                    (1u32, u32::MAX),
                    &np,
                    &mut slot,
                    FieldPredicate::ClusterSize(np.clone()),
                    rewrites,
                );
                self.cluster_size_iv = slot;
                ok
            }
            RelationalIdOrLenPred::ClusterId(np) => {
                let u32_np = map_numeric_to_u32(&np, ClusterId::get);
                let mut slot = core::mem::replace(
                    &mut self.cluster_id_iv,
                    DiscreteInterval::full(0u32, u32::MAX - 1),
                );
                let ok = self.absorb_relational_interval(
                    (0u32, u32::MAX - 1),
                    &u32_np,
                    &mut slot,
                    FieldPredicate::ClusterId(np),
                    rewrites,
                );
                self.cluster_id_iv = slot;
                ok
            }
            RelationalIdOrLenPred::SeqId(np) => {
                let u32_np = map_numeric_to_u32(&np, SeqId::get);
                let mut slot = core::mem::replace(
                    &mut self.seq_id_iv,
                    DiscreteInterval::full(0u32, u32::MAX - 1),
                );
                let ok = self.absorb_relational_interval(
                    (0u32, u32::MAX - 1),
                    &u32_np,
                    &mut slot,
                    FieldPredicate::SeqId(np),
                    rewrites,
                );
                self.seq_id_iv = slot;
                ok
            }
            RelationalIdOrLenPred::FamilyId(np) => self.absorb_family_id_pred(np, rewrites),
        }
    }

    fn absorb_family_id_pred(&mut self, np: NumericPredicate<u32>, rewrites: &mut u16) -> bool {
        let field = ast::CanonicalFilterField::FamilyId;
        if self.cfg.is_protein_scope() || self.is_non_contracting_in_scope(field) {
            // Multi-domain & nullable on `P3dChain` / `FullLengthProtein` scopes: keep negated
            // `FamilyId` verbatim (orphan/unassigned chains match) and check single-predicate
            // emptiness strictly on positive leaves.
            if !self.skip_negated_fold(field, is_negated_numeric_pred(&np))
                && !is_negated_numeric_pred(&np)
            {
                let mut local = DiscreteInterval::full(0u32, u32::MAX - 1);
                tighten_interval(&mut local, &np);
                if local.is_contradictory() {
                    bump_rewrite(rewrites);
                    return false;
                }
            }
            self.push_unique_pred(FieldPredicate::FamilyId(np), rewrites);
            return true;
        }
        if !is_negated_numeric_pred(&np) {
            self.family_id_nullability = DomainNullability::NonNull;
        } else if is_negated_empty_discrete_interval(&np, 0u32, u32::MAX - 1) {
            bump_rewrite(rewrites);
            return true;
        }
        tighten_interval(&mut self.family_id_iv, &np);
        trim_interval_exclusions(&mut self.family_id_iv);
        if self.family_id_nullability == DomainNullability::NonNull
            && self.family_id_iv.is_contradictory()
        {
            bump_rewrite(rewrites);
            return false;
        }
        self.kept_exprs
            .push(FilterExpr::Pred(FieldPredicate::FamilyId(np)));
        true
    }

    fn absorb_u8_domain_pred(
        &mut self,
        field: ast::CanonicalFilterField,
        np: &NumericPredicate<u8>,
        bounds: (u8, u8),
        pred: FieldPredicate,
        rewrites: &mut u16,
    ) -> bool {
        if self.skip_negated_fold(field, is_negated_numeric_pred(np)) {
            self.push_unique_pred(pred, rewrites);
            return true;
        }
        if is_negated_empty_discrete_interval(np, bounds.0, bounds.1) {
            bump_rewrite(rewrites);
            return true;
        }
        if matches!(
            np.exact_discrete_bounds(bounds.0, bounds.1),
            DiscreteBounds::Empty
        ) {
            bump_rewrite(rewrites);
            return false;
        }
        self.push_unique_pred(pred, rewrites);
        true
    }

    fn absorb_bounded_discrete_pred(
        &mut self,
        target: BoundedDiscretePred,
        rewrites: &mut u16,
    ) -> bool {
        match target {
            BoundedDiscretePred::ChainCount(np) => {
                if self.skip_negated_fold(
                    ast::CanonicalFilterField::ChainCount,
                    is_negated_numeric_pred(&np),
                ) {
                    self.push_unique_pred(FieldPredicate::ChainCount(np), rewrites);
                    return true;
                }
                if is_negated_empty_discrete_interval(&np, 0u32, u32::MAX) {
                    bump_rewrite(rewrites);
                    return true;
                }
                tighten_interval(&mut self.chain_count_iv, &np);
                if self.chain_count_iv.is_contradictory() {
                    bump_rewrite(rewrites);
                    return false;
                }
                self.push_unique_pred(FieldPredicate::ChainCount(np), rewrites);
                true
            }
            BoundedDiscretePred::Pe(np) => self.absorb_u8_domain_pred(
                ast::CanonicalFilterField::Pe,
                &np,
                (0u8, 5u8),
                FieldPredicate::Pe(np.clone()),
                rewrites,
            ),
            BoundedDiscretePred::PctId(np) => {
                let u8_np = map_numeric_to_u8(&np, Percentage::get);
                self.absorb_u8_domain_pred(
                    ast::CanonicalFilterField::PctId,
                    &u8_np,
                    (0u8, 100u8),
                    FieldPredicate::PctId(np),
                    rewrites,
                )
            }
            BoundedDiscretePred::Cov(np) => {
                let u8_np = map_numeric_to_u8(&np, Percentage::get);
                self.absorb_u8_domain_pred(
                    ast::CanonicalFilterField::Cov,
                    &u8_np,
                    (0u8, 100u8),
                    FieldPredicate::Cov(np),
                    rewrites,
                )
            }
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

        match pred {
            FieldPredicate::SeqLen(np) => {
                if self
                    .skip_negated_fold(ast::CanonicalFilterField::Len, is_negated_numeric_pred(&np))
                {
                    self.push_unique_pred(FieldPredicate::SeqLen(np), rewrites);
                    return true;
                }
                if is_negated_empty_discrete_interval(&np, 0u16, u16::MAX) {
                    bump_rewrite(rewrites);
                    return true;
                }
                self.seq_len_pred_count += 1;
                tighten_interval(&mut self.seq_len_iv, &np);
                if self.seq_len_iv.is_contradictory() {
                    bump_rewrite(rewrites);
                    return false;
                }
                self.kept_exprs
                    .push(FilterExpr::Pred(FieldPredicate::SeqLen(np)));
            }
            FieldPredicate::CentroidLen(np) => {
                return self.absorb_relational_id_or_len_pred(
                    RelationalIdOrLenPred::CentroidLen(np),
                    rewrites,
                );
            }
            FieldPredicate::ClusterSize(np) => {
                return self.absorb_relational_id_or_len_pred(
                    RelationalIdOrLenPred::ClusterSize(np),
                    rewrites,
                );
            }
            FieldPredicate::ClusterId(np) => {
                return self.absorb_relational_id_or_len_pred(
                    RelationalIdOrLenPred::ClusterId(np),
                    rewrites,
                );
            }
            FieldPredicate::SeqId(np) => {
                return self
                    .absorb_relational_id_or_len_pred(RelationalIdOrLenPred::SeqId(np), rewrites);
            }
            FieldPredicate::FamilyId(np) => {
                return self.absorb_relational_id_or_len_pred(
                    RelationalIdOrLenPred::FamilyId(np),
                    rewrites,
                );
            }
            FieldPredicate::ChainCount(np) => {
                return self
                    .absorb_bounded_discrete_pred(BoundedDiscretePred::ChainCount(np), rewrites);
            }
            FieldPredicate::Pe(np) => {
                return self.absorb_bounded_discrete_pred(BoundedDiscretePred::Pe(np), rewrites);
            }
            FieldPredicate::PctId(np) => {
                return self.absorb_bounded_discrete_pred(BoundedDiscretePred::PctId(np), rewrites);
            }
            FieldPredicate::Cov(np) => {
                return self.absorb_bounded_discrete_pred(BoundedDiscretePred::Cov(np), rewrites);
            }
            FieldPredicate::TaxId(np) => {
                let u32_np = map_numeric_to_u32(&np, TaxId::get);
                let field = ast::CanonicalFilterField::TaxId;
                if self.skip_negated_fold(field, is_negated_numeric_pred(&u32_np)) {
                    self.push_unique_pred(FieldPredicate::TaxId(np), rewrites);
                    return true;
                }
                if is_negated_empty_discrete_interval(&u32_np, 1u32, u32::MAX) {
                    bump_rewrite(rewrites);
                    return true;
                }
                let lo = u32::from(!is_negated_numeric_pred(&u32_np));
                if !is_negated_numeric_pred(&u32_np) && !self.is_non_contracting_in_scope(field) {
                    self.tax_id_iv.tighten_lo(1);
                }
                let mut slot =
                    core::mem::replace(&mut self.tax_id_iv, DiscreteInterval::full(0u32, u32::MAX));
                let ok = self.absorb_relational_interval(
                    (lo, u32::MAX),
                    &u32_np,
                    &mut slot,
                    FieldPredicate::TaxId(np),
                    rewrites,
                );
                self.tax_id_iv = slot;
                return ok;
            }
            other => return self.absorb_secondary_pred(other, rewrites),
        }
        true
    }

    fn absorb_scoped_bool_pred(
        &mut self,
        target: ScopedBoolField,
        bp: ast::BoolPredicate,
        pred: FieldPredicate,
        rewrites: &mut u16,
    ) -> bool {
        let field = target.canonical_field();
        if self.is_non_contracting_in_scope(field) || self.skip_negated_fold(field, bp.is_negated())
        {
            self.push_unique_pred(pred, rewrites);
            return true;
        }
        let want = bp.effective_value();
        let slot = match target {
            ScopedBoolField::IsCentroid => &mut self.is_centroid_val,
            ScopedBoolField::Reviewed => &mut self.reviewed_val,
        };
        if let Some(prev) = *slot {
            bump_rewrite(rewrites);
            return prev == want;
        }
        *slot = Some(want);
        self.kept_exprs.push(FilterExpr::Pred(pred));
        true
    }

    fn absorb_biophysics_1d_pred(
        &mut self,
        metric: BiophysicsMetric,
        np: NumericPredicate<f32>,
        rewrites: &mut u16,
    ) -> bool {
        if self.cfg.is_protein_scope() && is_negated_numeric_pred(&np) {
            self.push_unique_pred(FieldPredicate::Biophysics1d { metric, pred: np }, rewrites);
            return true;
        }
        let hybrid = np.compile_biophys_hybrid(metric);
        let verdict = self.absorb_biophysics_1d(metric, &np, &hybrid);
        let active_bins = if self.cfg.float_precision.is_exact()
            || matches!(metric, BiophysicsMetric::CysPct | BiophysicsMetric::ProPct)
        {
            &hybrid.possible
        } else {
            &hybrid.quantized_with_sentinels
        };
        if verdict == DomainVerdict::AlwaysFalse
            || (active_bins.is_always_false() && hybrid.sentinel_overlap == SentinelOverlap::None)
        {
            bump_rewrite(rewrites);
            return false;
        }
        let is_int_count_neg_taut = np.is_negated()
            && matches!(
                metric,
                BiophysicsMetric::CysCount
                    | BiophysicsMetric::TrpTyrCount
                    | BiophysicsMetric::ProCount
            )
            && verdict == DomainVerdict::AlwaysTrue;
        if !self.cfg.is_protein_scope()
            && (is_int_count_neg_taut
                || (verdict == DomainVerdict::AlwaysTrue
                    && active_bins.is_always_true()
                    && hybrid.sentinel_overlap == SentinelOverlap::None))
        {
            bump_rewrite(rewrites);
            return true;
        }
        self.kept_exprs
            .push(FilterExpr::Pred(FieldPredicate::Biophysics1d {
                metric,
                pred: np,
            }));
        true
    }

    fn absorb_secondary_pred(&mut self, pred: FieldPredicate, rewrites: &mut u16) -> bool {
        match pred {
            FieldPredicate::IsCentroid(bp) => self.absorb_scoped_bool_pred(
                ScopedBoolField::IsCentroid,
                bp,
                FieldPredicate::IsCentroid(bp),
                rewrites,
            ),
            FieldPredicate::Reviewed(bp) => self.absorb_scoped_bool_pred(
                ScopedBoolField::Reviewed,
                bp,
                FieldPredicate::Reviewed(bp),
                rewrites,
            ),
            FieldPredicate::Has3d(cf) => {
                let eff = cf.effective_filter();
                if let Some(prev) = self.has_3d_val {
                    bump_rewrite(rewrites);
                    return prev == eff;
                }
                self.has_3d_val = Some(eff);
                self.kept_exprs
                    .push(FilterExpr::Pred(FieldPredicate::Has3d(cf)));
                true
            }
            FieldPredicate::ConservedPct(np) => {
                if self.skip_negated_fold(
                    ast::CanonicalFilterField::ConservedPct,
                    is_negated_numeric_pred(&np),
                ) {
                    self.push_unique_pred(FieldPredicate::ConservedPct(np), rewrites);
                    return true;
                }
                match check_f32_domain_bounds(&np, 0.0, 100.0) {
                    DomainVerdict::AlwaysFalse => {
                        bump_rewrite(rewrites);
                        false
                    }
                    DomainVerdict::AlwaysTrue | DomainVerdict::Keep => {
                        self.kept_exprs
                            .push(FilterExpr::Pred(FieldPredicate::ConservedPct(np)));
                        true
                    }
                }
            }
            FieldPredicate::Biophysics1d { metric, pred: np } => {
                self.absorb_biophysics_1d_pred(metric, np, rewrites)
            }
            FieldPredicate::TmHelices(np) => self
                .absorb_topology_or_terminal_pred(TopologyOrTerminalPred::TmHelices(np), rewrites),
            FieldPredicate::HasSignalPeptide(bp) => self.absorb_topology_or_terminal_pred(
                TopologyOrTerminalPred::HasSignalPeptide(bp),
                rewrites,
            ),
            FieldPredicate::CoiledCoils(np) => self.absorb_topology_or_terminal_pred(
                TopologyOrTerminalPred::CoiledCoils(np),
                rewrites,
            ),
            FieldPredicate::LongestIdr(np) => self
                .absorb_topology_or_terminal_pred(TopologyOrTerminalPred::LongestIdr(np), rewrites),
            FieldPredicate::HasIntactNTerm(bp) => self.absorb_topology_or_terminal_pred(
                TopologyOrTerminalPred::HasIntactNTerm(bp),
                rewrites,
            ),
            FieldPredicate::HasIntactCTerm(bp) => self.absorb_topology_or_terminal_pred(
                TopologyOrTerminalPred::HasIntactCTerm(bp),
                rewrites,
            ),
            FieldPredicate::TerminalBiophysics(tp) => self.absorb_topology_or_terminal_pred(
                TopologyOrTerminalPred::TerminalBiophysics(tp),
                rewrites,
            ),
            other => self.absorb_p3d_or_motif_pred(other, rewrites),
        }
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
        kind: TopologyCountKind,
        rewrites: &mut u16,
    ) -> Option<bool> {
        if self.cfg.is_protein_scope() && is_negated_numeric_pred(np) {
            return None;
        }
        let mask = U8Bitset256::from_predicate(np);
        if mask.is_empty() {
            bump_rewrite(rewrites);
            return Some(false);
        }
        if !self.cfg.is_protein_scope() && mask.is_all() {
            bump_rewrite(rewrites);
            return Some(true);
        }
        let dst = match kind {
            TopologyCountKind::TmHelices => &mut self.tm_helices_mask,
            TopologyCountKind::CoiledCoils => &mut self.coiled_coils_mask,
        };
        dst.intersect(mask);
        if dst.is_empty() {
            bump_rewrite(rewrites);
            return Some(false);
        }
        if let Some(min_k) = dst.min_value()
            && min_k >= 1
        {
            self.max_motif_min_len = self.max_motif_min_len.max(kind.min_seq_len(min_k));
        }
        None
    }

    fn absorb_topology_or_terminal_pred(
        &mut self,
        target: TopologyOrTerminalPred,
        rewrites: &mut u16,
    ) -> bool {
        match target {
            TopologyOrTerminalPred::TmHelices(np) => {
                if let Some(early) =
                    self.absorb_u8_count_mask_pred(&np, TopologyCountKind::TmHelices, rewrites)
                {
                    return early;
                }
                self.push_unique_pred(FieldPredicate::TmHelices(np), rewrites);
            }
            TopologyOrTerminalPred::HasSignalPeptide(bp) => {
                if self.cfg.is_protein_scope() && bp.is_negated() {
                    self.push_unique_pred(FieldPredicate::HasSignalPeptide(bp), rewrites);
                    return true;
                }
                let want = bp.effective_value();
                if let Some(prev) = self.has_signal_peptide_val {
                    bump_rewrite(rewrites);
                    return prev == want;
                }
                self.has_signal_peptide_val = Some(want);
                if want {
                    // `resolve_signal_peptide_from_codes` unconditionally requires
                    // `has_intact_n_term && seq_len >= 35` for both curated and predicted SP.
                    self.max_motif_min_len = self.max_motif_min_len.max(35);
                    self.implied_termini = pvault_core::types::SequenceTermini::from_flags(
                        true,
                        self.implied_termini.has_intact_c_term(),
                    );
                }
                self.kept_exprs
                    .push(FilterExpr::Pred(FieldPredicate::HasSignalPeptide(bp)));
            }
            TopologyOrTerminalPred::HasIntactNTerm(bp) => {
                if self.cfg.is_protein_scope() && bp.is_negated() {
                    self.push_unique_pred(FieldPredicate::HasIntactNTerm(bp), rewrites);
                    return true;
                }
                let want = bp.effective_value();
                if let Some(prev) = self.intact_n_term_val {
                    bump_rewrite(rewrites);
                    return prev == want;
                }
                self.intact_n_term_val = Some(want);
                if want {
                    self.implied_termini = pvault_core::types::SequenceTermini::from_flags(
                        true,
                        self.implied_termini.has_intact_c_term(),
                    );
                }
                self.kept_exprs
                    .push(FilterExpr::Pred(FieldPredicate::HasIntactNTerm(bp)));
            }
            TopologyOrTerminalPred::HasIntactCTerm(bp) => {
                if self.cfg.is_protein_scope() && bp.is_negated() {
                    self.push_unique_pred(FieldPredicate::HasIntactCTerm(bp), rewrites);
                    return true;
                }
                let want = bp.effective_value();
                if let Some(prev) = self.intact_c_term_val {
                    bump_rewrite(rewrites);
                    return prev == want;
                }
                self.intact_c_term_val = Some(want);
                if want {
                    self.implied_termini = pvault_core::types::SequenceTermini::from_flags(
                        self.implied_termini.has_intact_n_term(),
                        true,
                    );
                }
                self.kept_exprs
                    .push(FilterExpr::Pred(FieldPredicate::HasIntactCTerm(bp)));
            }
            TopologyOrTerminalPred::CoiledCoils(np) => {
                if let Some(early) =
                    self.absorb_u8_count_mask_pred(&np, TopologyCountKind::CoiledCoils, rewrites)
                {
                    return early;
                }
                self.push_unique_pred(FieldPredicate::CoiledCoils(np), rewrites);
            }
            TopologyOrTerminalPred::LongestIdr(np) => {
                return self.absorb_longest_idr_pred(
                    FieldPredicate::LongestIdr(np.clone()),
                    &np,
                    rewrites,
                );
            }
            TopologyOrTerminalPred::TerminalBiophysics(tp) => {
                return self.absorb_terminal_biophys_pred(
                    FieldPredicate::TerminalBiophysics(tp.clone()),
                    &tp,
                    rewrites,
                );
            }
        }
        true
    }

    fn absorb_longest_idr_pred(
        &mut self,
        pred: FieldPredicate,
        np: &NumericPredicate<u16>,
        rewrites: &mut u16,
    ) -> bool {
        if self.cfg.is_protein_scope() && is_negated_numeric_pred(np) {
            self.push_unique_pred(pred, rewrites);
            return true;
        }
        tighten_interval(&mut self.longest_idr_iv, np);
        if self.longest_idr_iv.is_contradictory() {
            bump_rewrite(rewrites);
            return false;
        }
        let mut matches_all = self.longest_idr_iv.lo == 0
            && self.longest_idr_iv.hi == u16::MAX
            && self.longest_idr_iv.not_eq.is_empty()
            && self.longest_idr_iv.not_between.is_empty();
        if np.is_positive() && matches!(np.pred, ast::PositiveNumericPredicate::InSet { .. }) {
            matches_all = false;
        }
        if !self.cfg.is_protein_scope() && matches_all {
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
        let pos_verdict = check_f32_domain_bounds(
            &NumericPredicate::positive(tp.bounds.clone()),
            dom_min,
            dom_max,
        );
        match tp.polarity {
            PredicatePolarity::Positive => {
                if pos_verdict == DomainVerdict::AlwaysFalse {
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
            }
            PredicatePolarity::Negated => {
                // If the positive inner match is statically impossible, `NOT false` is a tautology
                // even on truncated fragments; if it is always true on intact termini, truncated
                // fragments still match `NOT (intact && true) == true`, so keep the predicate.
                if pos_verdict == DomainVerdict::AlwaysFalse {
                    bump_rewrite(rewrites);
                    return true;
                }
            }
        }
        self.push_unique_pred(pred, rewrites);
        true
    }

    fn absorb_p3d_or_motif_pred(&mut self, pred: FieldPredicate, rewrites: &mut u16) -> bool {
        if p3d_pred_implies_has_3d(&pred) {
            self.has_p3d_pred = true;
        }
        match &pred {
            FieldPredicate::Structure3d { metric, pred: np } => {
                if self.absorb_structure_3d(*metric, np) == DomainVerdict::AlwaysFalse {
                    bump_rewrite(rewrites);
                    return false;
                }
                self.kept_exprs.push(FilterExpr::Pred(pred));
            }
            FieldPredicate::StructureSource { sources, polarity } => {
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
                if !wildcard_any && cofactors.is_empty() && *polarity == PredicatePolarity::Positive
                {
                    bump_rewrite(rewrites);
                    return false;
                }
                self.kept_exprs.push(FilterExpr::Pred(pred));
            }
            FieldPredicate::Structure3diMotif { .. }
            | FieldPredicate::StructureConstellation { .. } => {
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
        let is_positive = !is_negated_numeric_pred(np);
        if !is_positive {
            // Nullable `.p3d` metrics (single-conformer hinge metrics, modality-specific pLDDT /
            // B-factor / resolution, and 1D-only proteins) match negated predicates (`NULL`), so
            // negated `Structure3d` predicates must NEVER fold to `AlwaysFalse` (`INV-P3D-HINGE-NULL-PARITY-7`).
            return DomainVerdict::Keep;
        }
        match metric {
            Structure3dMetric::Plddt
            | Structure3dMetric::MinPlddt
            | Structure3dMetric::HelixPct
            | Structure3dMetric::SheetPct
            | Structure3dMetric::CoilPct => check_f32_domain_bounds(np, 0.0, 100.0),
            Structure3dMetric::BFactor | Structure3dMetric::MaxBFactor => {
                check_f32_domain_bounds(np, 0.5, 127.5)
            }
            Structure3dMetric::Conformations => self.absorb_conformations(np),
            Structure3dMetric::Resolution => check_f32_domain_bounds(np, 0.01, 655.35),
            Structure3dMetric::HingeResidues => {
                self.implies_multi_conformation = true;
                check_f32_domain_bounds(np, 0.0, 65535.0)
            }
            Structure3dMetric::HingeRmsd => {
                self.implies_multi_conformation = true;
                check_f32_domain_bounds(np, 0.0, f32::MAX)
            }
        }
    }

    fn absorb_conformations(&mut self, np: &NumericPredicate<f32>) -> DomainVerdict {
        match positive_f32_integer_bounds(np, 1, 65535) {
            PositiveIntegerBounds::NotApplicable => {}
            PositiveIntegerBounds::Empty => return DomainVerdict::AlwaysFalse,
            PositiveIntegerBounds::Range(_, hi_u32) => {
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "hi_u32 is clamped to 1..=65535, which is exact in f32"
                )]
                let hi_f32 = hi_u32 as f32;
                self.max_conformations_allowed = self.max_conformations_allowed.min(hi_f32);
            }
        }
        check_f32_domain_bounds(np, 1.0, 65535.0)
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

    fn tighten_exact_float_domain(
        &mut self,
        metric: BiophysicsMetric,
        np: &NumericPredicate<f32>,
        domain_min: f32,
        domain_max: f32,
    ) -> DomainVerdict {
        let idx = metric as usize;
        if let Some(slot) = self.float_bounds.get_mut(idx) {
            let iv = slot.get_or_insert_with(|| ExactF32Interval::full(domain_min, domain_max));
            iv.tighten(np);
            if iv.is_empty() {
                return DomainVerdict::AlwaysFalse;
            }
        }
        check_f32_domain_bounds(np, domain_min, domain_max)
    }

    fn absorb_biophysics_1d(
        &mut self,
        metric: BiophysicsMetric,
        np: &NumericPredicate<f32>,
        hybrid: &CompiledBiophysHybrid,
    ) -> DomainVerdict {
        let bins = if self.cfg.float_precision.is_exact()
            || matches!(metric, BiophysicsMetric::CysPct | BiophysicsMetric::ProPct)
        {
            &hybrid.possible
        } else {
            &hybrid.quantized_with_sentinels
        };
        let gravy_limit = if self.cfg.float_precision.is_exact() {
            4.5
        } else {
            // Reachable quantized bin range (`±113 * 0.04 = ±4.52`, `INV-DSL-FLOAT-PRECISION-1`).
            4.52
        };
        match metric {
            BiophysicsMetric::IsoelectricPoint => {
                if !Self::tighten_u8_bin_bounds(bins, &mut self.min_pi_q, &mut self.max_pi_q) {
                    return DomainVerdict::AlwaysFalse;
                }
                self.tighten_exact_float_domain(metric, np, 0.0, 14.0)
            }
            BiophysicsMetric::Gravy => {
                if !Self::tighten_i8_bin_bounds(bins, &mut self.min_gravy_q, &mut self.max_gravy_q)
                {
                    return DomainVerdict::AlwaysFalse;
                }
                self.tighten_exact_float_domain(metric, np, -gravy_limit, gravy_limit)
            }
            BiophysicsMetric::MaxHydropathyWindow19 => {
                if !Self::tighten_i8_bin_bounds(
                    bins,
                    &mut self.min_hydro_19_q,
                    &mut self.max_hydro_19_q,
                ) {
                    return DomainVerdict::AlwaysFalse;
                }
                self.tighten_exact_float_domain(metric, np, -gravy_limit, gravy_limit)
            }
            BiophysicsMetric::AliphaticIndex => {
                if !Self::tighten_u8_bin_bounds(bins, &mut self.min_ai_q, &mut self.max_ai_q) {
                    return DomainVerdict::AlwaysFalse;
                }
                self.tighten_exact_float_domain(metric, np, 0.0, 390.0)
            }
            BiophysicsMetric::NetChargePh74 => {
                if !Self::tighten_i8_bin_bounds(
                    bins,
                    &mut self.min_charge_q,
                    &mut self.max_charge_q,
                ) {
                    return DomainVerdict::AlwaysFalse;
                }
                // Full unclamped physiological net charge domain across `seq_len <= 65,535`.
                self.tighten_exact_float_domain(metric, np, -66_000.0, 66_000.0)
            }
            BiophysicsMetric::CysPct => {
                if let Some(max_q) = bins.max_active_u8_bin() {
                    self.max_cys_pct_q = self.max_cys_pct_q.min(max_q);
                }
                self.tighten_exact_float_domain(metric, np, 0.0, 100.0)
            }
            BiophysicsMetric::AromaticPct => {
                if let Some(max_q) = bins.max_active_u8_bin() {
                    self.max_aromatic_pct_q = self.max_aromatic_pct_q.min(max_q);
                }
                self.tighten_exact_float_domain(metric, np, 0.0, 100.0)
            }
            BiophysicsMetric::ShannonEntropyBits => {
                if let Some(max_q) = bins.max_active_u8_bin() {
                    self.max_entropy_q = self.max_entropy_q.min(max_q);
                }
                self.tighten_exact_float_domain(metric, np, 0.0, 4.322)
            }
            BiophysicsMetric::CysCount => {
                update_residue_count_bound(np, &mut self.min_cys_count, &mut self.max_cys_count)
            }
            BiophysicsMetric::TrpTyrCount => update_residue_count_bound(
                np,
                &mut self.min_trp_tyr_count,
                &mut self.max_trp_tyr_count,
            ),
            BiophysicsMetric::ProCount => {
                update_residue_count_bound(np, &mut self.min_pro_count, &mut self.max_pro_count)
            }
            BiophysicsMetric::MolecularWeightDa => self.absorb_molecular_weight_da(np),
            BiophysicsMetric::Topology | BiophysicsMetric::LongestIdr => DomainVerdict::Keep,
            BiophysicsMetric::Uv280Extinction => {
                if let Some(max_q) = bins.max_active_u8_bin() {
                    self.max_a280_q = self.max_a280_q.min(max_q);
                }
                self.tighten_exact_float_domain(metric, np, 0.0, 30.0)
            }
            BiophysicsMetric::FractionChargedResidues => {
                if let Some(max_q) = bins.max_active_u8_bin() {
                    self.max_fcr_q = self.max_fcr_q.min(max_q);
                }
                self.tighten_exact_float_domain(metric, np, 0.0, 1.0)
            }
            BiophysicsMetric::ProPct => self.tighten_exact_float_domain(metric, np, 0.0, 100.0),
        }
    }

    fn absorb_molecular_weight_da(&mut self, np: &NumericPredicate<f32>) -> DomainVerdict {
        let verdict = self.tighten_exact_float_domain(
            BiophysicsMetric::MolecularWeightDa,
            np,
            0.0,
            MAX_SEQ_MW_DA,
        );
        if matches!(verdict, DomainVerdict::AlwaysFalse) {
            return DomainVerdict::AlwaysFalse;
        }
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
        verdict
    }

    fn has_terminal_biophys_contradiction(&self) -> bool {
        let mut term_bounds: Vec<(
            pvault_core::biophysics::TerminusKind,
            TerminalMetricKind,
            u8,
            EffectiveF32Interval,
        )> = Vec::new();
        for item in &self.kept_exprs {
            if let FilterExpr::Pred(FieldPredicate::TerminalBiophysics(tp)) = item
                && tp.polarity.is_positive()
                && let Some(iv) = tp.bounds.effective_f32_interval()
            {
                if let Some(existing) = term_bounds.iter_mut().find(|(t, m, w, _)| {
                    *t == tp.terminus && *m == tp.metric && *w == tp.window_len
                }) {
                    let Some(merged) = existing.3.intersect(iv) else {
                        return true;
                    };
                    existing.3 = merged;
                } else {
                    term_bounds.push((tp.terminus, tp.metric, tp.window_len, iv));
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
                for &(terminus, metric, window_len, iv) in &term_bounds {
                    for syn in pattern.synthesized_terminal_predicates_for_window(window_len) {
                        if syn.terminus == terminus
                            && syn.metric == metric
                            && syn.polarity.is_positive()
                            && let Some(syn_iv) = syn.bounds.effective_f32_interval()
                            && iv.intersect(syn_iv).is_none()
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
        if self.cfg.is_p3d_chain()
            && self.implies_multi_conformation
            && self.max_conformations_allowed < 2.0
        {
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

        if !self.cfg.is_p3d_chain()
            && !self.propagate_centroid_equivalence(
                rewrites,
                &mut inject_seq_len_bound,
                &mut inject_centroid_len_bound,
            )
        {
            return CrossTierPropagationOutcome::Contradiction;
        }

        // Tighten length intervals from `PrositeMotif` and `TmHelices` composition bounds for static
        // contradiction detection and `OptimizedFilterPlan::inferred_len_bounds`, WITHOUT emitting
        // synthetic `SeqLen` / `CentroidLen` AST nodes.
        if self.max_motif_min_len > 0 {
            self.seq_len_iv.tighten_lo(self.max_motif_min_len);
            if !self.cfg.is_p3d_chain() && self.is_centroid_val == Some(true) {
                self.centroid_len_iv.tighten_lo(self.max_motif_min_len);
            }
        }
        if let Some(m_max) = self.min_motif_max_len {
            self.seq_len_iv.tighten_hi(m_max);
            if !self.cfg.is_p3d_chain() && self.is_centroid_val == Some(true) {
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

    #[inline]
    fn float_bound_below_min_dto(&self, metric: BiophysicsMetric, min_dto: f32) -> bool {
        min_dto > 0.0
            && self
                .float_bounds
                .get(metric as usize)
                .and_then(|slot| *slot)
                .is_some_and(|iv| iv.strictly_below(min_dto))
    }

    #[inline]
    fn conservative_display_floor_2dp(min_raw: f64) -> f32 {
        if min_raw <= 0.005 + 1e-6 {
            0.0
        } else {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "display-rounded 2-decimal percentage/index floor is finite and fits in f32"
            )]
            {
                (((min_raw - 1e-6) * 100.0).round() / 100.0) as f32
            }
        }
    }

    #[inline]
    fn conservative_display_floor_3dp(min_raw: f64) -> f32 {
        if min_raw <= 0.0005 + 1e-7 {
            0.0
        } else {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "display-rounded 3-decimal metric floor is finite and fits in f32"
            )]
            {
                (((min_raw - 1e-7) * 1000.0).round() / 1000.0) as f32
            }
        }
    }

    fn motif_impossible_by_display_rounded_floor(
        &self,
        b: &pvault_core::prosite::MotifCompositionBounds,
    ) -> bool {
        let max_len = self.seq_len_iv.hi;
        if max_len == 0 {
            return false;
        }
        let max_len_f = f64::from(max_len);
        let pct_floor = |min_cnt: u16| -> f32 {
            if min_cnt == 0 {
                0.0
            } else {
                Self::conservative_display_floor_2dp(100.0 * f64::from(min_cnt) / max_len_f)
            }
        };
        let fcr_floor = if b.min_charged_dekr == 0 {
            0.0
        } else {
            Self::conservative_display_floor_3dp(f64::from(b.min_charged_dekr) / max_len_f)
        };
        let a280_floor = if b.min_trp_tyr >= 1 || b.min_cys >= 2 {
            let min_ext = f64::from(b.min_trp_tyr) * 1490.0 + f64::from(b.min_cys / 2) * 125.0;
            let max_mw =
                f64::from(TERMINAL_WATER_MASS_DA) + f64::from(MAX_RESIDUE_MASS_DA) * max_len_f;
            Self::conservative_display_floor_3dp(min_ext / max_mw)
        } else {
            0.0
        };
        let entropy_floor = if b.min_distinct_canon_classes >= 2 {
            let n = f64::from(max_len.max(2));
            let p = 1.0 / n;
            let q = 1.0 - p;
            Self::conservative_display_floor_3dp(-(p * p.log2() + q * q.log2()))
        } else {
            0.0
        };
        let cys_pct_impossible =
            self.float_bound_below_min_dto(BiophysicsMetric::CysPct, pct_floor(b.min_cys));
        if !self.cfg.float_precision.is_exact() {
            // In `Quantized` mode, continuous-float columns evaluate on their stored 8-bit grid
            // (where small non-zero values can round to bin `0`), so only RAM-exact `CysPct`
            // may prune via unquantized display-rounded floors (`INV-DSL-FLOAT-PRECISION-1`).
            return cys_pct_impossible;
        }
        cys_pct_impossible
            || self
                .float_bound_below_min_dto(BiophysicsMetric::AromaticPct, pct_floor(b.min_aromatic))
            || self.float_bound_below_min_dto(
                BiophysicsMetric::AliphaticIndex,
                pct_floor(b.min_aliphatic),
            )
            || self.float_bound_below_min_dto(BiophysicsMetric::FractionChargedResidues, fcr_floor)
            || self.float_bound_below_min_dto(BiophysicsMetric::Uv280Extinction, a280_floor)
            || self.float_bound_below_min_dto(BiophysicsMetric::ShannonEntropyBits, entropy_floor)
    }

    fn motif_is_statically_impossible(&self, pattern: &crate::prosite::PrositePattern) -> bool {
        const _: () = assert!((BiophysicsMetric::ProPct as usize) < 18);
        let max_wy_u8 = u8::try_from(self.max_trp_tyr_count.min(255)).unwrap_or(255);
        let b = pattern.composition_bounds();
        let zero_bin_impossible = (b.min_aromatic >= 1 && self.max_aromatic_pct_q == 0)
            || (b.min_charged_dekr >= 1 && self.max_fcr_q == 0)
            || (b.min_aliphatic >= 1 && self.max_ai_q == 0)
            || ((b.min_trp_tyr >= 1 || b.min_cys >= 2) && self.max_a280_q == 0)
            || (b.min_distinct_canon_classes >= 2 && self.max_entropy_q == 0);
        let impossible_by_lower = b.min_cys > self.max_cys_count
            || b.min_trp_tyr > self.max_trp_tyr_count
            || b.min_pro > self.max_pro_count
            || (b.min_cys >= 1 && self.max_cys_pct_q == 0)
            || zero_bin_impossible
            || self.motif_impossible_by_display_rounded_floor(b)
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
        let tm_forced_zero = self.tm_helices_mask.is_only_zero();
        let sp_forced_false = self.has_signal_peptide_val == Some(false)
            || self.intact_n_term_val == Some(false)
            || self.seq_len_iv.hi < 35;
        let impossible_by_topo = (!self.cfg.curated_sp && b.implies_mature_tm() && tm_forced_zero)
            || ((b.implies_sp_or_tm() || b.implies_mature_tm())
                && tm_forced_zero
                && sp_forced_false);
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
                match polarity {
                    PredicatePolarity::Positive => {
                        bump_rewrite(rewrites);
                        self.kept_exprs = filtered_kept;
                        return false;
                    }
                    PredicatePolarity::Negated if !self.cfg.is_protein_scope() => {
                        bump_rewrite(rewrites);
                        continue;
                    }
                    PredicatePolarity::Negated => {}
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
                FilterExpr::Pred(FieldPredicate::PctId(np) | FieldPredicate::Cov(np))
                    if !(self.cfg.is_protein_scope() && is_negated_numeric_pred(np)) =>
                {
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
        let can_replace_seq_len = (self.seq_len_pred_count > 1
            || (self.seq_len_pred_count >= 1 && seq_len_action.should_emit()))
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

        let can_replace_centroid_len = (self.centroid_len_pred_count > 1
            || (self.centroid_len_pred_count >= 1 && centroid_len_action.should_emit()))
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

        // Never leak `centroid_len_iv` into `out_len_bounds` (`seq_len`) unless `is_centroid == Some(true)`
        // (in which case `propagate_centroid_equivalence` already unified `centroid_len_iv` into `seq_len_iv`).
        if self.seq_len_iv.lo > 0 || self.seq_len_iv.hi < u16::MAX {
            *out_len_bounds = SeqLenInterval::try_new(self.seq_len_iv.lo, self.seq_len_iv.hi);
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

        let protein_scope = self.cfg.is_protein_scope();
        let is_fusable_desc = |sp: &StringMatchPredicate| -> bool {
            !matches!(sp, StringMatchPredicate::Suffix { .. })
                && (!protein_scope || !sp.split_negation().1)
        };
        let is_fusable_group = |fused: &FusedDescriptionPredicate| -> bool {
            !protein_scope || fused.preds.iter().all(|sp| !sp.split_negation().1)
        };
        let mut desc_preds: Vec<StringMatchPredicate> = Vec::new();
        let mut combined_bloom = HeaderPageTrigramBloom256::ZERO;
        let mut desc_node_count = 0usize;
        for expr in &self.kept_exprs {
            match expr {
                FilterExpr::Pred(FieldPredicate::Description(sp)) if is_fusable_desc(sp) => {
                    desc_node_count += 1;
                    combined_bloom.union_with(sp.positive_trigram_bloom_256());
                    if !desc_preds.contains(sp) {
                        desc_preds.push(sp.clone());
                    }
                }
                FilterExpr::Pred(FieldPredicate::DescriptionFused(fused))
                    if is_fusable_group(fused) =>
                {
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
                    FilterExpr::Pred(FieldPredicate::Description(sp)) if is_fusable_desc(sp)
                ) && !matches!(
                    e,
                    FilterExpr::Pred(FieldPredicate::DescriptionFused(fused)) if is_fusable_group(fused)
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
    cfg: OptimizerConfig,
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
            other => optimize_node(&other, cfg, rewrites, &mut sub_bounds),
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

    let mut state = AndConjunctionState::new(flat.len() + 2, cfg);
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
