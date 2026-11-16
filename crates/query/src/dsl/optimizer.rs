//! Algebraic AST Optimizer, Totality-Guarded NNF Pusher, & Domain Constraint Propagator
//! (`pvault_query::dsl::optimizer`).
//!
//! Enforces:
//! - `INV-OPT-SEMANTIC-EQUIVALENCE`: Every AST rewrite preserves the exact matching `RoaringBitmap`.
//! - `INV-OPT-NNF-TOTAL-INVERSION`: Asymmetric De Morgan pushes `NOT` across `OR` (`Not(Or) -> And(Not, ...)`)
//!   while preserving multi-conjunct `Not(And)` so fused `AND` passes prune first; leaf `Not(Pred)`
//!   inversions are strictly restricted to total, non-nullable fields via [`FieldPredicate::try_invert_total`].
//! - `INV-OPT-DOMAIN-BOUNDS`: Cross-tier physical domain propagation (`mw <-> len/centroid_len`,
//!   `motif <-> len/cys/trp_tyr/pro`, `is_centroid = true -> pct_id = 100 / cov = 100`, `hinge > 0 -> conformations >= 2`)
//!   and static contradiction detection (`FilterExpr::Empty`).

use crate::prosite::PrositeQueryExt;
use pvault_core::biophysics::{
    BiophysicsMetric, CompiledBiophysPredicate, TerminalMetricKind, inferred_len_bounds_for_mw,
};
use pvault_core::types::{ClusterId, Percentage, SeqId, SeqLenInterval, TaxId};

use super::ast::{
    CompOp, FieldPredicate, FilterExpr, FusedDescriptionPredicate, MAX_EXPR_NODES,
    NumericPredicate, PredicatePolarity, StringMatchPredicate, Structure3dMetric,
};
use crate::service::ConformationFilter;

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

/// Result of running [`optimize_filter_expr`] on a [`FilterExpr`].
#[derive(Clone, Debug, PartialEq)]
pub struct OptimizedFilterPlan {
    /// Optimized and simplified [`FilterExpr`] (`FilterExpr::Empty` if statically unsatisfiable).
    pub expr: FilterExpr,
    /// `true` if `expr` simplified to [`FilterExpr::Empty`].
    pub short_circuited_empty: bool,
    /// Tightest `[min_len, max_len]` sequence length bounds inferred at the top level.
    pub inferred_len_bounds: Option<SeqLenInterval>,
    /// Number of algebraic/domain rewrite steps applied during optimization.
    pub applied_rewrites: u16,
}

/// Optimizes `expr` into an [`OptimizedFilterPlan`].
#[must_use]
pub fn optimize_filter_expr(expr: &FilterExpr) -> OptimizedFilterPlan {
    let mut rewrites = 0u16;
    let mut top_len_bounds: Option<SeqLenInterval> = None;
    let optimized = optimize_node(expr, &mut rewrites, &mut top_len_bounds);
    let short_circuited_empty = optimized.is_empty();
    OptimizedFilterPlan {
        expr: optimized,
        short_circuited_empty,
        inferred_len_bounds: top_len_bounds,
        applied_rewrites: rewrites,
    }
}

fn bump_rewrite(rewrites: &mut u16) {
    *rewrites = rewrites.saturating_add(1);
}

fn optimize_node(
    expr: &FilterExpr,
    rewrites: &mut u16,
    out_len_bounds: &mut Option<SeqLenInterval>,
) -> FilterExpr {
    match expr {
        FilterExpr::All => FilterExpr::All,
        FilterExpr::Empty => FilterExpr::Empty,
        FilterExpr::Handle(h) => FilterExpr::Handle(h.clone()),
        FilterExpr::Bitmap(bm) => {
            if bm.is_empty() {
                bump_rewrite(rewrites);
                FilterExpr::Empty
            } else {
                FilterExpr::Bitmap(bm.clone())
            }
        }
        FilterExpr::Pred(pred) => optimize_single_pred(pred, rewrites, out_len_bounds),
        FilterExpr::ClustersOf(inner) => {
            let mut inner_bounds = None;
            let opt_inner = optimize_node(inner, rewrites, &mut inner_bounds);
            match opt_inner {
                FilterExpr::All => {
                    bump_rewrite(rewrites);
                    FilterExpr::All
                }
                FilterExpr::Empty => {
                    bump_rewrite(rewrites);
                    FilterExpr::Empty
                }
                other => FilterExpr::ClustersOf(Box::new(other)),
            }
        }
        FilterExpr::Not(inner) => optimize_not(inner, rewrites, out_len_bounds),
        FilterExpr::And(children) => optimize_and(children, rewrites, out_len_bounds),
        FilterExpr::Or(children) => optimize_or(children, rewrites, out_len_bounds),
    }
}

fn optimize_not(
    inner: &FilterExpr,
    rewrites: &mut u16,
    out_len_bounds: &mut Option<SeqLenInterval>,
) -> FilterExpr {
    match inner {
        FilterExpr::All => {
            bump_rewrite(rewrites);
            FilterExpr::Empty
        }
        FilterExpr::Empty => {
            bump_rewrite(rewrites);
            FilterExpr::All
        }
        FilterExpr::Not(double_inner) => {
            bump_rewrite(rewrites);
            optimize_node(double_inner, rewrites, out_len_bounds)
        }
        FilterExpr::Or(branches) => {
            // Asymmetric De Morgan: NOT (A OR B) -> (NOT A) AND (NOT B)
            bump_rewrite(rewrites);
            let negated_branches: Vec<FilterExpr> = branches
                .iter()
                .map(|b| FilterExpr::Not(Box::new(b.clone())))
                .collect();
            optimize_and(&negated_branches, rewrites, out_len_bounds)
        }
        FilterExpr::And(conjuncts) => {
            // Preserve multi-conjunct NOT (A AND B) so fused AND passes prune first!
            let mut inner_bounds = None;
            let opt_and = optimize_and(conjuncts, rewrites, &mut inner_bounds);
            match opt_and {
                FilterExpr::All => {
                    bump_rewrite(rewrites);
                    FilterExpr::Empty
                }
                FilterExpr::Empty => {
                    bump_rewrite(rewrites);
                    FilterExpr::All
                }
                FilterExpr::Pred(p) => {
                    if let Some(inv) = p.try_invert_total() {
                        bump_rewrite(rewrites);
                        optimize_single_pred(&inv, rewrites, out_len_bounds)
                    } else {
                        FilterExpr::Not(Box::new(FilterExpr::Pred(p)))
                    }
                }
                FilterExpr::Not(inner_neg) => {
                    bump_rewrite(rewrites);
                    *inner_neg
                }
                other => FilterExpr::Not(Box::new(other)),
            }
        }
        FilterExpr::Pred(p) => {
            if let Some(inv) = p.try_invert_total() {
                bump_rewrite(rewrites);
                optimize_single_pred(&inv, rewrites, out_len_bounds)
            } else {
                let mut inner_bounds = None;
                let opt_p = optimize_single_pred(p, rewrites, &mut inner_bounds);
                match opt_p {
                    FilterExpr::All => {
                        bump_rewrite(rewrites);
                        FilterExpr::Empty
                    }
                    FilterExpr::Empty => {
                        bump_rewrite(rewrites);
                        FilterExpr::All
                    }
                    other => FilterExpr::Not(Box::new(other)),
                }
            }
        }
        other => {
            let mut inner_bounds = None;
            let opt_inner = optimize_node(other, rewrites, &mut inner_bounds);
            match opt_inner {
                FilterExpr::All => {
                    bump_rewrite(rewrites);
                    FilterExpr::Empty
                }
                FilterExpr::Empty => {
                    bump_rewrite(rewrites);
                    FilterExpr::All
                }
                FilterExpr::Not(double_inner) => {
                    bump_rewrite(rewrites);
                    *double_inner
                }
                FilterExpr::Pred(p) => {
                    if let Some(inv) = p.try_invert_total() {
                        bump_rewrite(rewrites);
                        optimize_single_pred(&inv, rewrites, out_len_bounds)
                    } else {
                        FilterExpr::Not(Box::new(FilterExpr::Pred(p)))
                    }
                }
                kept => FilterExpr::Not(Box::new(kept)),
            }
        }
    }
}

/// Evaluates whether a single atomic [`FieldPredicate`] is statically unsatisfiable (`Empty`),
/// tautological (`All`), or implies tight domain constraints.
fn optimize_single_pred(
    pred: &FieldPredicate,
    rewrites: &mut u16,
    out_len_bounds: &mut Option<SeqLenInterval>,
) -> FilterExpr {
    // When evaluating a single standalone predicate, treat it as a 1-element AND group so all
    // domain bounds and tautology/contradiction rules apply uniformly.
    optimize_and(
        std::slice::from_ref(&FilterExpr::Pred(pred.clone())),
        rewrites,
        out_len_bounds,
    )
}

trait DiscreteDomainVal: Copy + Ord + Eq {
    fn checked_increment(self) -> Option<Self>;
    fn checked_decrement(self) -> Option<Self>;
}

impl DiscreteDomainVal for u16 {
    #[inline]
    fn checked_increment(self) -> Option<Self> {
        self.checked_add(1)
    }

    #[inline]
    fn checked_decrement(self) -> Option<Self> {
        self.checked_sub(1)
    }
}

impl DiscreteDomainVal for u32 {
    #[inline]
    fn checked_increment(self) -> Option<Self> {
        self.checked_add(1)
    }

    #[inline]
    fn checked_decrement(self) -> Option<Self> {
        self.checked_sub(1)
    }
}

#[derive(Clone, Debug)]
struct DiscreteInterval<T: Copy + Ord> {
    lo: T,
    hi: T,
    excluded: bool,
    not_eq: Vec<T>,
    not_between: Vec<(T, T)>,
}

impl<T: Copy + Ord> DiscreteInterval<T> {
    const fn full(min_val: T, max_val: T) -> Self {
        Self {
            lo: min_val,
            hi: max_val,
            excluded: false,
            not_eq: Vec::new(),
            not_between: Vec::new(),
        }
    }

    fn tighten_lo(&mut self, new_lo: T) -> bool {
        if new_lo > self.lo {
            self.lo = new_lo;
            true
        } else {
            false
        }
    }

    fn tighten_hi(&mut self, new_hi: T) -> bool {
        if new_hi < self.hi {
            self.hi = new_hi;
            true
        } else {
            false
        }
    }

    fn is_contradictory(&self) -> bool {
        self.excluded || self.lo > self.hi
    }

    fn record_ne(&mut self, val: T) {
        if !self.not_eq.contains(&val) {
            self.not_eq.push(val);
        }
    }

    fn record_not_between(&mut self, min: T, max: T) {
        if !self.not_between.contains(&(min, max)) {
            self.not_between.push((min, max));
        }
    }
}

fn trim_interval_exclusions<T: DiscreteDomainVal>(iv: &mut DiscreteInterval<T>) -> bool {
    let mut changed = false;
    loop {
        if iv.is_contradictory() {
            break;
        }
        let mut step_changed = false;
        if iv.not_eq.contains(&iv.lo) {
            if let Some(next_lo) = iv.lo.checked_increment() {
                iv.lo = next_lo;
            } else {
                iv.excluded = true;
            }
            step_changed = true;
        }
        if !iv.is_contradictory() && iv.not_eq.contains(&iv.hi) {
            if let Some(prev_hi) = iv.hi.checked_decrement() {
                iv.hi = prev_hi;
            } else {
                iv.excluded = true;
            }
            step_changed = true;
        }
        for &(min, max) in &iv.not_between {
            if iv.is_contradictory() {
                break;
            }
            if min > max {
                continue;
            }
            if iv.lo >= min && iv.hi <= max {
                iv.excluded = true;
                step_changed = true;
                break;
            }
            if min <= iv.lo
                && max >= iv.lo
                && max < iv.hi
                && let Some(next_lo) = max.checked_increment()
            {
                iv.lo = next_lo;
                step_changed = true;
            }
            if max >= iv.hi
                && min <= iv.hi
                && min > iv.lo
                && let Some(prev_hi) = min.checked_decrement()
            {
                iv.hi = prev_hi;
                step_changed = true;
            }
        }
        if !step_changed {
            break;
        }
        changed = true;
    }
    changed
}

fn tighten_interval<T: DiscreteDomainVal>(
    iv: &mut DiscreteInterval<T>,
    np: &NumericPredicate<T>,
) -> bool {
    let mut changed = false;
    match np {
        NumericPredicate::Compare { op, val } => match op {
            CompOp::Eq => {
                changed |= iv.tighten_lo(*val);
                changed |= iv.tighten_hi(*val);
            }
            CompOp::Ne => {
                if !iv.not_eq.contains(val) {
                    iv.not_eq.push(*val);
                }
            }
            CompOp::Lt => {
                if let Some(prev) = val.checked_decrement() {
                    changed |= iv.tighten_hi(prev);
                } else {
                    iv.excluded = true;
                    changed = true;
                }
            }
            CompOp::Le => {
                changed |= iv.tighten_hi(*val);
            }
            CompOp::Gt => {
                if let Some(next) = val.checked_increment() {
                    changed |= iv.tighten_lo(next);
                } else {
                    iv.excluded = true;
                    changed = true;
                }
            }
            CompOp::Ge => {
                changed |= iv.tighten_lo(*val);
            }
        },
        NumericPredicate::Between {
            min,
            max,
            polarity: PredicatePolarity::Positive,
        } => {
            if min > max {
                iv.excluded = true;
                changed = true;
            } else {
                changed |= iv.tighten_lo(*min);
                changed |= iv.tighten_hi(*max);
            }
        }
        NumericPredicate::Between {
            min,
            max,
            polarity: PredicatePolarity::Negated,
        } => {
            let pair = (*min, *max);
            if !iv.not_between.contains(&pair) {
                iv.not_between.push(pair);
            }
        }
        NumericPredicate::InSet {
            values,
            polarity: PredicatePolarity::Positive,
        } => {
            if let (Some(&lo), Some(&hi)) = (values.iter().min(), values.iter().max()) {
                changed |= iv.tighten_lo(lo);
                changed |= iv.tighten_hi(hi);
            } else {
                iv.excluded = true;
                changed = true;
            }
        }
        NumericPredicate::InSet {
            values,
            polarity: PredicatePolarity::Negated,
        } => {
            for &v in values {
                if !iv.not_eq.contains(&v) {
                    iv.not_eq.push(v);
                }
            }
        }
    }
    changed |= trim_interval_exclusions(iv);
    changed
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum DomainVerdict {
    Keep,
    AlwaysTrue,
    AlwaysFalse,
}

/// Checks if an `f32` predicate is statically impossible or tautological over `[domain_min, domain_max]`.
fn check_f32_domain_bounds(
    np: &NumericPredicate<f32>,
    domain_min: f32,
    domain_max: f32,
) -> DomainVerdict {
    match np {
        NumericPredicate::Compare { op, val } => match op {
            CompOp::Eq => {
                if *val < domain_min - 1e-4 || *val > domain_max + 1e-4 {
                    DomainVerdict::AlwaysFalse
                } else {
                    DomainVerdict::Keep
                }
            }
            CompOp::Ne => {
                if *val < domain_min - 1e-4 || *val > domain_max + 1e-4 {
                    DomainVerdict::AlwaysTrue
                } else {
                    DomainVerdict::Keep
                }
            }
            CompOp::Lt => {
                if *val <= domain_min {
                    DomainVerdict::AlwaysFalse
                } else if *val > domain_max {
                    DomainVerdict::AlwaysTrue
                } else {
                    DomainVerdict::Keep
                }
            }
            CompOp::Le => {
                if *val + 1e-5 < domain_min {
                    DomainVerdict::AlwaysFalse
                } else if *val >= domain_max {
                    DomainVerdict::AlwaysTrue
                } else {
                    DomainVerdict::Keep
                }
            }
            CompOp::Gt => {
                if *val >= domain_max {
                    DomainVerdict::AlwaysFalse
                } else if *val < domain_min {
                    DomainVerdict::AlwaysTrue
                } else {
                    DomainVerdict::Keep
                }
            }
            CompOp::Ge => {
                if *val - 1e-5 > domain_max {
                    DomainVerdict::AlwaysFalse
                } else if *val <= domain_min {
                    DomainVerdict::AlwaysTrue
                } else {
                    DomainVerdict::Keep
                }
            }
        },
        NumericPredicate::Between { min, max, polarity } => {
            let impossible_positive =
                *min > *max || *max + 1e-5 < domain_min || *min - 1e-5 > domain_max;
            let covers_all = *min <= domain_min && *max >= domain_max;
            match polarity {
                PredicatePolarity::Positive => {
                    if impossible_positive {
                        DomainVerdict::AlwaysFalse
                    } else if covers_all {
                        DomainVerdict::AlwaysTrue
                    } else {
                        DomainVerdict::Keep
                    }
                }
                PredicatePolarity::Negated => {
                    if impossible_positive {
                        DomainVerdict::AlwaysTrue
                    } else if covers_all {
                        DomainVerdict::AlwaysFalse
                    } else {
                        DomainVerdict::Keep
                    }
                }
            }
        }
        NumericPredicate::InSet { values, polarity } => {
            let any_in_domain = values
                .iter()
                .any(|&v| v >= domain_min - 1e-4 && v <= domain_max + 1e-4);
            match polarity {
                PredicatePolarity::Positive => {
                    if any_in_domain {
                        DomainVerdict::Keep
                    } else {
                        DomainVerdict::AlwaysFalse
                    }
                }
                PredicatePolarity::Negated => {
                    if any_in_domain {
                        DomainVerdict::Keep
                    } else {
                        DomainVerdict::AlwaysTrue
                    }
                }
            }
        }
    }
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

fn map_numeric_to_u32<T: Copy>(
    np: &NumericPredicate<T>,
    to_u32: impl Fn(T) -> u32,
) -> NumericPredicate<u32> {
    match np {
        NumericPredicate::Compare { op, val } => NumericPredicate::Compare {
            op: *op,
            val: to_u32(*val),
        },
        NumericPredicate::Between { min, max, polarity } => NumericPredicate::Between {
            min: to_u32(*min),
            max: to_u32(*max),
            polarity: *polarity,
        },
        NumericPredicate::InSet { values, polarity } => NumericPredicate::InSet {
            values: values.iter().copied().map(to_u32).collect(),
            polarity: *polarity,
        },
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
    max_trp_tyr_count: u16,
    max_pro_count: u16,
    max_cys_pct_q: u8,
    max_aromatic_pct_q: u8,
    max_fcr_q: u8,
    max_ai_q: u8,
    max_a280_q: u8,
    max_entropy_q: u8,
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
            max_trp_tyr_count: u16::MAX,
            max_pro_count: u16::MAX,
            max_cys_pct_q: u8::MAX,
            max_aromatic_pct_q: u8::MAX,
            max_fcr_q: u8::MAX,
            max_ai_q: u8::MAX,
            max_a280_q: u8::MAX,
            max_entropy_q: u8::MAX,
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
        tp: &super::ast::TerminalWindowPredicate,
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

    fn absorb_biophysics_1d(
        &mut self,
        metric: BiophysicsMetric,
        np: &NumericPredicate<f32>,
        compiled: &CompiledBiophysPredicate,
    ) -> DomainVerdict {
        match metric {
            BiophysicsMetric::IsoelectricPoint => check_f32_domain_bounds(np, 2.0, 14.0),
            BiophysicsMetric::Gravy => check_f32_domain_bounds(np, -4.5, 4.5),
            BiophysicsMetric::MaxHydropathyWindow19 => {
                if let Some(min_q) = compiled.min_active_i8_bin() {
                    self.min_hydro_19_q = self.min_hydro_19_q.max(min_q);
                }
                if let Some(max_q) = compiled.max_active_i8_bin() {
                    self.max_hydro_19_q = self.max_hydro_19_q.min(max_q);
                }
                if self.min_hydro_19_q > self.max_hydro_19_q {
                    return DomainVerdict::AlwaysFalse;
                }
                check_f32_domain_bounds(np, -4.5, 4.5)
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
            BiophysicsMetric::AliphaticIndex => {
                if let Some(max_q) = compiled.max_active_u8_bin() {
                    self.max_ai_q = self.max_ai_q.min(max_q);
                }
                check_f32_domain_bounds(np, 0.0, 390.0)
            }
            BiophysicsMetric::CysCount => update_residue_count_bound(np, &mut self.max_cys_count),
            BiophysicsMetric::TrpTyrCount => {
                update_residue_count_bound(np, &mut self.max_trp_tyr_count)
            }
            BiophysicsMetric::ProCount => update_residue_count_bound(np, &mut self.max_pro_count),
            BiophysicsMetric::MolecularWeightDa => {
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
                    check_f32_domain_bounds(np, 0.0, 12_500_000.0)
                } else {
                    check_f32_domain_bounds(np, 0.0, 12_500_000.0)
                }
            }
            BiophysicsMetric::NetChargePh74
            | BiophysicsMetric::Topology
            | BiophysicsMetric::LongestIdr => DomainVerdict::Keep,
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

    fn prune_impossible_kept_motif_exprs(&mut self, rewrites: &mut u16) -> bool {
        let max_wy_u8 = u8::try_from(self.max_trp_tyr_count.min(255)).unwrap_or(255);
        let mut filtered_kept = Vec::with_capacity(self.kept_exprs.len());
        for item in self.kept_exprs.drain(..) {
            if let FilterExpr::Pred(FieldPredicate::PrositeMotif {
                ref pattern,
                polarity,
                ..
            }) = item
            {
                let b = pattern.composition_bounds();
                let impossible_by_counts = b.min_cys > self.max_cys_count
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
                let impossible_by_len = b.min_len > self.seq_len_iv.hi
                    || b.max_len.is_some_and(|m_max| m_max < self.seq_len_iv.lo);
                if impossible_by_counts || impossible_by_len {
                    bump_rewrite(rewrites);
                    match polarity {
                        PredicatePolarity::Positive => return false,
                        PredicatePolarity::Negated => continue,
                    }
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

fn update_residue_count_bound(np: &NumericPredicate<f32>, max_bound: &mut u16) -> DomainVerdict {
    if let Some((lo, hi)) = np.positive_bounds_f32(0.0, 65535.0) {
        if lo.ceil() > hi.floor() {
            DomainVerdict::AlwaysFalse
        } else {
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "hi is clamped to [0.0, 65535.0]"
            )]
            let hi_u16 = hi.floor().clamp(0.0, 65535.0) as u16;
            if hi_u16 < 255 {
                *max_bound = (*max_bound).min(hi_u16);
            }
            check_f32_domain_bounds(np, 0.0, 65535.0)
        }
    } else {
        check_f32_domain_bounds(np, 0.0, 65535.0)
    }
}

fn is_positive_interval_pred<T>(np: &NumericPredicate<T>) -> bool {
    matches!(
        np,
        NumericPredicate::Compare {
            op: CompOp::Eq | CompOp::Lt | CompOp::Le | CompOp::Gt | CompOp::Ge,
            ..
        } | NumericPredicate::Between {
            polarity: PredicatePolarity::Positive,
            ..
        }
    )
}

fn optimize_and(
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

fn interval_to_u16_pred(lo: u16, hi: u16) -> NumericPredicate<u16> {
    if lo == hi {
        NumericPredicate::Compare {
            op: CompOp::Eq,
            val: lo,
        }
    } else if lo == 0 {
        NumericPredicate::Compare {
            op: CompOp::Le,
            val: hi,
        }
    } else if hi == u16::MAX {
        NumericPredicate::Compare {
            op: CompOp::Ge,
            val: lo,
        }
    } else {
        NumericPredicate::Between {
            min: lo,
            max: hi,
            polarity: PredicatePolarity::Positive,
        }
    }
}

fn interval_to_u32_pred(lo: u32, hi: u32) -> NumericPredicate<u32> {
    if lo == hi {
        NumericPredicate::Compare {
            op: CompOp::Eq,
            val: lo,
        }
    } else if lo <= 1 {
        NumericPredicate::Compare {
            op: CompOp::Le,
            val: hi,
        }
    } else if hi == u32::MAX {
        NumericPredicate::Compare {
            op: CompOp::Ge,
            val: lo,
        }
    } else {
        NumericPredicate::Between {
            min: lo,
            max: hi,
            polarity: PredicatePolarity::Positive,
        }
    }
}

fn flatten_or_into(children: &[FilterExpr], out: &mut Vec<FilterExpr>, rewrites: &mut u16) {
    for c in children {
        if let FilterExpr::Or(nested) = c {
            bump_rewrite(rewrites);
            flatten_or_into(nested, out, rewrites);
        } else {
            out.push(c.clone());
        }
    }
}

fn extract_flat_branch_conjuncts(branch: &FilterExpr, out: &mut Vec<FilterExpr>) {
    match branch {
        FilterExpr::And(items) => {
            for item in items {
                extract_flat_branch_conjuncts(item, out);
            }
        }
        other => out.push(other.clone()),
    }
}

fn try_factor_common_or_conjuncts(
    branches: &[FilterExpr],
    rewrites: &mut u16,
    out_len_bounds: &mut Option<SeqLenInterval>,
) -> Option<FilterExpr> {
    if branches.len() < 2 {
        return None;
    }
    let branch_conjuncts: Vec<Vec<FilterExpr>> = branches
        .iter()
        .map(|b| {
            let mut conjuncts = Vec::new();
            extract_flat_branch_conjuncts(b, &mut conjuncts);
            conjuncts
        })
        .collect();
    let first_conjuncts = branch_conjuncts.first()?;
    let mut common = Vec::new();
    for cand in first_conjuncts {
        if branch_conjuncts[1..].iter().all(|b| b.contains(cand)) && !common.contains(cand) {
            common.push(cand.clone());
        }
    }
    if common.is_empty() {
        return None;
    }
    bump_rewrite(rewrites);
    let mut stripped_branches = Vec::with_capacity(branch_conjuncts.len());
    for b in branch_conjuncts {
        let rem: Vec<FilterExpr> = b.into_iter().filter(|x| !common.contains(x)).collect();
        if rem.is_empty() {
            // Absorption law: `A OR (A AND B) -> A`
            return Some(optimize_and(&common, rewrites, out_len_bounds));
        }
        let rem_expr = if rem.len() == 1 {
            rem.into_iter().next().unwrap_or(FilterExpr::All)
        } else {
            FilterExpr::And(rem)
        };
        if !stripped_branches.contains(&rem_expr) {
            stripped_branches.push(rem_expr);
        }
    }
    if stripped_branches.len() == 1 {
        if let Some(only) = stripped_branches.pop() {
            common.push(only);
        }
    } else {
        common.push(FilterExpr::Or(stripped_branches));
    }
    Some(optimize_and(&common, rewrites, out_len_bounds))
}

fn branch_seq_len_interval(branch: &FilterExpr) -> Option<SeqLenInterval> {
    let items: &[FilterExpr] = match branch {
        FilterExpr::And(conjuncts) => conjuncts,
        other => std::slice::from_ref(other),
    };
    let mut iv = DiscreteInterval::full(0u16, u16::MAX);
    for item in items {
        match item {
            FilterExpr::Pred(FieldPredicate::SeqLen(np)) => {
                tighten_interval(&mut iv, np);
            }
            FilterExpr::Pred(FieldPredicate::PrositeMotif {
                pattern,
                polarity: PredicatePolarity::Positive,
                ..
            }) => {
                let bounds = pattern.composition_bounds();
                iv.tighten_lo(bounds.min_len);
                if let Some(max_l) = bounds.max_len {
                    iv.tighten_hi(max_l);
                }
            }
            _ => {}
        }
    }
    if !iv.is_contradictory() && (iv.lo > 0 || iv.hi < u16::MAX) {
        SeqLenInterval::try_new(iv.lo, iv.hi)
    } else {
        None
    }
}

fn branch_has_non_seq_len_pred(branch: &FilterExpr) -> bool {
    match branch {
        FilterExpr::Pred(FieldPredicate::SeqLen(_)) => false,
        FilterExpr::And(items) => items.iter().any(branch_has_non_seq_len_pred),
        _ => true,
    }
}

fn strip_exact_conjunct_if_redundant(branch: FilterExpr, target: &FilterExpr) -> FilterExpr {
    let FilterExpr::And(items) = branch else {
        return branch;
    };
    if !items.contains(target) || items.len() <= 1 {
        return FilterExpr::And(items);
    }
    let rem: Vec<FilterExpr> = items.into_iter().filter(|x| x != target).collect();
    match rem.len() {
        0 => target.clone(),
        1 => rem.into_iter().next().unwrap_or_else(|| target.clone()),
        _ => FilterExpr::And(rem),
    }
}

#[derive(Copy, Clone)]
struct F32Interval {
    lo: f32,
    lo_incl: bool,
    hi: f32,
    hi_incl: bool,
}

impl F32Interval {
    fn from_pred(np: &NumericPredicate<f32>) -> Option<Self> {
        match *np {
            NumericPredicate::Compare { op, val } if !val.is_nan() => match op {
                CompOp::Eq => Some(Self {
                    lo: val,
                    lo_incl: true,
                    hi: val,
                    hi_incl: true,
                }),
                CompOp::Ge => Some(Self {
                    lo: val,
                    lo_incl: true,
                    hi: f32::INFINITY,
                    hi_incl: false,
                }),
                CompOp::Gt => Some(Self {
                    lo: val,
                    lo_incl: false,
                    hi: f32::INFINITY,
                    hi_incl: false,
                }),
                CompOp::Le => Some(Self {
                    lo: f32::NEG_INFINITY,
                    lo_incl: false,
                    hi: val,
                    hi_incl: true,
                }),
                CompOp::Lt => Some(Self {
                    lo: f32::NEG_INFINITY,
                    lo_incl: false,
                    hi: val,
                    hi_incl: false,
                }),
                CompOp::Ne => None,
            },
            NumericPredicate::Between {
                min,
                max,
                polarity: PredicatePolarity::Positive,
            } if !min.is_nan() && !max.is_nan() && min <= max => Some(Self {
                lo: min,
                lo_incl: true,
                hi: max,
                hi_incl: true,
            }),
            _ => None,
        }
    }

    fn can_merge_with(self, next: Self) -> bool {
        if next.lo < self.hi {
            true
        } else if (next.lo - self.hi).abs() == 0.0 {
            self.hi_incl || next.lo_incl
        } else {
            false
        }
    }

    fn merge(self, next: Self) -> Self {
        let (hi, hi_incl) = if next.hi > self.hi {
            (next.hi, next.hi_incl)
        } else if (next.hi - self.hi).abs() == 0.0 {
            (self.hi, self.hi_incl || next.hi_incl)
        } else {
            (self.hi, self.hi_incl)
        };
        Self {
            lo: self.lo,
            lo_incl: self.lo_incl,
            hi,
            hi_incl,
        }
    }

    fn to_pred(self) -> Option<NumericPredicate<f32>> {
        if self.lo.is_infinite() && self.lo.is_sign_negative() && self.hi.is_finite() {
            return Some(NumericPredicate::Compare {
                op: if self.hi_incl { CompOp::Le } else { CompOp::Lt },
                val: self.hi,
            });
        }
        if self.hi.is_infinite() && self.hi.is_sign_positive() && self.lo.is_finite() {
            return Some(NumericPredicate::Compare {
                op: if self.lo_incl { CompOp::Ge } else { CompOp::Gt },
                val: self.lo,
            });
        }
        if self.lo.is_finite() && self.hi.is_finite() && self.lo_incl && self.hi_incl {
            if (self.lo - self.hi).abs() == 0.0 {
                return Some(NumericPredicate::Compare {
                    op: CompOp::Eq,
                    val: self.lo,
                });
            }
            return Some(NumericPredicate::Between {
                min: self.lo,
                max: self.hi,
                polarity: PredicatePolarity::Positive,
            });
        }
        None
    }
}

fn coalesce_positive_ord_set<T: Ord + Copy>(
    items: &mut Vec<FilterExpr>,
    extract: impl Fn(&FilterExpr) -> Option<&NumericPredicate<T>>,
    wrap: impl Fn(NumericPredicate<T>) -> FilterExpr,
    rewrites: &mut u16,
) {
    let mut indices = Vec::new();
    let mut vals: Vec<T> = Vec::new();
    for (idx, expr) in items.iter().enumerate() {
        let Some(np) = extract(expr) else {
            continue;
        };
        match np {
            NumericPredicate::Compare {
                op: CompOp::Eq,
                val,
            } => {
                indices.push(idx);
                vals.push(*val);
            }
            NumericPredicate::InSet {
                values,
                polarity: PredicatePolarity::Positive,
            } => {
                indices.push(idx);
                vals.extend(values.iter().copied());
            }
            _ => {}
        }
    }
    if indices.len() < 2 {
        return;
    }
    vals.sort();
    vals.dedup();
    if vals.len() > MAX_EXPR_NODES {
        return;
    }
    bump_rewrite(rewrites);
    let replacement = if vals.len() == 1 {
        wrap(NumericPredicate::Compare {
            op: CompOp::Eq,
            val: vals[0],
        })
    } else {
        wrap(NumericPredicate::InSet {
            values: vals,
            polarity: PredicatePolarity::Positive,
        })
    };
    let first_idx = indices[0];
    items[first_idx] = replacement;
    for &idx in indices[1..].iter().rev() {
        items.remove(idx);
    }
}

fn coalesce_positive_string_set(
    items: &mut Vec<FilterExpr>,
    extract: impl Fn(&FilterExpr) -> Option<&StringMatchPredicate>,
    wrap: impl Fn(StringMatchPredicate) -> FilterExpr,
    rewrites: &mut u16,
) {
    let mut indices = Vec::new();
    let mut vals: Vec<String> = Vec::new();
    for (idx, expr) in items.iter().enumerate() {
        let Some(sp) = extract(expr) else {
            continue;
        };
        match sp {
            StringMatchPredicate::Exact {
                pattern,
                polarity: PredicatePolarity::Positive,
            } => {
                indices.push(idx);
                if !vals.iter().any(|v| v.eq_ignore_ascii_case(pattern)) {
                    vals.push(pattern.clone());
                }
            }
            StringMatchPredicate::InSet {
                values,
                polarity: PredicatePolarity::Positive,
            } => {
                indices.push(idx);
                for pat in values {
                    if !vals.iter().any(|v| v.eq_ignore_ascii_case(pat)) {
                        vals.push(pat.clone());
                    }
                }
            }
            _ => {}
        }
    }
    if indices.len() < 2 || vals.len() > MAX_EXPR_NODES {
        return;
    }
    bump_rewrite(rewrites);
    let replacement = if vals.len() == 1 {
        wrap(StringMatchPredicate::Exact {
            pattern: vals.into_iter().next().unwrap_or_default(),
            polarity: PredicatePolarity::Positive,
        })
    } else {
        wrap(StringMatchPredicate::InSet {
            values: vals,
            polarity: PredicatePolarity::Positive,
        })
    };
    let first_idx = indices[0];
    items[first_idx] = replacement;
    for &idx in indices[1..].iter().rev() {
        items.remove(idx);
    }
}

fn coalesce_u16_intervals(
    items: &mut Vec<FilterExpr>,
    extract: impl Fn(&FilterExpr) -> Option<&NumericPredicate<u16>>,
    wrap: impl Fn(NumericPredicate<u16>) -> FilterExpr,
    rewrites: &mut u16,
) {
    let mut indices = Vec::new();
    let mut intervals: Vec<(u16, u16)> = Vec::new();
    for (idx, expr) in items.iter().enumerate() {
        let Some(np) = extract(expr) else {
            continue;
        };
        let mut iv = DiscreteInterval::full(0u16, u16::MAX);
        if is_positive_interval_pred(np) {
            tighten_interval(&mut iv, np);
            if !iv.is_contradictory() {
                indices.push(idx);
                intervals.push((iv.lo, iv.hi));
            }
        }
    }
    if indices.len() < 2 {
        return;
    }
    intervals.sort_unstable();
    let mut merged: Vec<(u16, u16)> = Vec::with_capacity(intervals.len());
    for (lo, hi) in intervals {
        if let Some(last) = merged.last_mut()
            && lo <= last.1.saturating_add(1)
        {
            last.1 = last.1.max(hi);
        } else {
            merged.push((lo, hi));
        }
    }
    if merged.len() >= indices.len() {
        return;
    }
    bump_rewrite(rewrites);
    for &idx in indices.iter().rev() {
        items.remove(idx);
    }
    for (lo, hi) in merged {
        items.push(wrap(interval_to_u16_pred(lo, hi)));
    }
}

fn coalesce_f32_intervals(
    items: &mut Vec<FilterExpr>,
    extract: impl Fn(&FilterExpr) -> Option<&NumericPredicate<f32>>,
    wrap: impl Fn(NumericPredicate<f32>) -> FilterExpr,
    rewrites: &mut u16,
) {
    let mut indices = Vec::new();
    let mut ivs: Vec<F32Interval> = Vec::new();
    for (idx, expr) in items.iter().enumerate() {
        if let Some(np) = extract(expr)
            && let Some(iv) = F32Interval::from_pred(np)
        {
            indices.push(idx);
            ivs.push(iv);
        }
    }
    if indices.len() < 2 {
        return;
    }
    ivs.sort_by(|a, b| {
        a.lo.total_cmp(&b.lo)
            .then_with(|| b.lo_incl.cmp(&a.lo_incl))
    });
    let mut merged: Vec<F32Interval> = Vec::with_capacity(ivs.len());
    for iv in ivs {
        if let Some(last) = merged.last_mut()
            && last.can_merge_with(iv)
        {
            let combined = last.merge(iv);
            if combined.to_pred().is_some() {
                *last = combined;
                continue;
            }
        }
        merged.push(iv);
    }
    if merged.len() >= indices.len() {
        return;
    }
    let preds: Option<Vec<FilterExpr>> = merged
        .into_iter()
        .map(|iv| iv.to_pred().map(&wrap))
        .collect();
    let Some(new_exprs) = preds else {
        return;
    };
    bump_rewrite(rewrites);
    for &idx in indices.iter().rev() {
        items.remove(idx);
    }
    items.extend(new_exprs);
}

fn coalesce_or_branches(branches: &mut Vec<FilterExpr>, rewrites: &mut u16) {
    coalesce_or_ord_sets(branches, rewrites);
    coalesce_or_string_sets_and_intervals(branches, rewrites);
}

fn coalesce_or_ord_sets(branches: &mut Vec<FilterExpr>, rewrites: &mut u16) {
    coalesce_positive_ord_set(
        branches,
        |e| match e {
            FilterExpr::Pred(FieldPredicate::TaxId(np)) => Some(np),
            _ => None,
        },
        |np| FilterExpr::Pred(FieldPredicate::TaxId(np)),
        rewrites,
    );
    coalesce_positive_ord_set(
        branches,
        |e| match e {
            FilterExpr::Pred(FieldPredicate::ClusterId(np)) => Some(np),
            _ => None,
        },
        |np| FilterExpr::Pred(FieldPredicate::ClusterId(np)),
        rewrites,
    );
    coalesce_positive_ord_set(
        branches,
        |e| match e {
            FilterExpr::Pred(FieldPredicate::SeqId(np)) => Some(np),
            _ => None,
        },
        |np| FilterExpr::Pred(FieldPredicate::SeqId(np)),
        rewrites,
    );
    coalesce_positive_ord_set(
        branches,
        |e| match e {
            FilterExpr::Pred(FieldPredicate::FamilyId(np)) => Some(np),
            _ => None,
        },
        |np| FilterExpr::Pred(FieldPredicate::FamilyId(np)),
        rewrites,
    );
    coalesce_positive_ord_set(
        branches,
        |e| match e {
            FilterExpr::Pred(FieldPredicate::Pe(np)) => Some(np),
            _ => None,
        },
        |np| FilterExpr::Pred(FieldPredicate::Pe(np)),
        rewrites,
    );
    coalesce_positive_ord_set(
        branches,
        |e| match e {
            FilterExpr::Pred(FieldPredicate::ClusterSize(np)) => Some(np),
            _ => None,
        },
        |np| FilterExpr::Pred(FieldPredicate::ClusterSize(np)),
        rewrites,
    );
}

fn coalesce_or_string_sets_and_intervals(branches: &mut Vec<FilterExpr>, rewrites: &mut u16) {
    coalesce_positive_ord_set(
        branches,
        |e| match e {
            FilterExpr::Pred(FieldPredicate::TaxId(np)) => Some(np),
            _ => None,
        },
        |np| FilterExpr::Pred(FieldPredicate::TaxId(np)),
        rewrites,
    );
    coalesce_positive_ord_set(
        branches,
        |e| match e {
            FilterExpr::Pred(FieldPredicate::ClusterId(np)) => Some(np),
            _ => None,
        },
        |np| FilterExpr::Pred(FieldPredicate::ClusterId(np)),
        rewrites,
    );
    coalesce_positive_ord_set(
        branches,
        |e| match e {
            FilterExpr::Pred(FieldPredicate::SeqId(np)) => Some(np),
            _ => None,
        },
        |np| FilterExpr::Pred(FieldPredicate::SeqId(np)),
        rewrites,
    );
    coalesce_positive_ord_set(
        branches,
        |e| match e {
            FilterExpr::Pred(FieldPredicate::FamilyId(np)) => Some(np),
            _ => None,
        },
        |np| FilterExpr::Pred(FieldPredicate::FamilyId(np)),
        rewrites,
    );
    coalesce_positive_ord_set(
        branches,
        |e| match e {
            FilterExpr::Pred(FieldPredicate::Pe(np)) => Some(np),
            _ => None,
        },
        |np| FilterExpr::Pred(FieldPredicate::Pe(np)),
        rewrites,
    );
    coalesce_positive_ord_set(
        branches,
        |e| match e {
            FilterExpr::Pred(FieldPredicate::ClusterSize(np)) => Some(np),
            _ => None,
        },
        |np| FilterExpr::Pred(FieldPredicate::ClusterSize(np)),
        rewrites,
    );
    coalesce_positive_string_set(
        branches,
        |e| match e {
            FilterExpr::Pred(FieldPredicate::Accession(sp)) => Some(sp),
            _ => None,
        },
        |sp| FilterExpr::Pred(FieldPredicate::Accession(sp)),
        rewrites,
    );
    coalesce_positive_string_set(
        branches,
        |e| match e {
            FilterExpr::Pred(FieldPredicate::FamilyName(sp)) => Some(sp),
            _ => None,
        },
        |sp| FilterExpr::Pred(FieldPredicate::FamilyName(sp)),
        rewrites,
    );
    coalesce_positive_string_set(
        branches,
        |e| match e {
            FilterExpr::Pred(FieldPredicate::Gene(sp)) => Some(sp),
            _ => None,
        },
        |sp| FilterExpr::Pred(FieldPredicate::Gene(sp)),
        rewrites,
    );
    coalesce_positive_string_set(
        branches,
        |e| match e {
            FilterExpr::Pred(FieldPredicate::Ec(sp)) => Some(sp),
            _ => None,
        },
        |sp| FilterExpr::Pred(FieldPredicate::Ec(sp)),
        rewrites,
    );
    coalesce_or_numeric_intervals(branches, rewrites);
}

fn coalesce_or_numeric_intervals(branches: &mut Vec<FilterExpr>, rewrites: &mut u16) {
    coalesce_u16_intervals(
        branches,
        |e| match e {
            FilterExpr::Pred(FieldPredicate::SeqLen(np)) => Some(np),
            _ => None,
        },
        |np| FilterExpr::Pred(FieldPredicate::SeqLen(np)),
        rewrites,
    );
    coalesce_u16_intervals(
        branches,
        |e| match e {
            FilterExpr::Pred(FieldPredicate::CentroidLen(np)) => Some(np),
            _ => None,
        },
        |np| FilterExpr::Pred(FieldPredicate::CentroidLen(np)),
        rewrites,
    );

    // Coalesce overlapping continuous f32 intervals per distinct BiophysicsMetric / Structure3dMetric.
    let mut biophys_metrics = Vec::new();
    let mut s3d_metrics = Vec::new();
    for b in branches.iter() {
        match b {
            FilterExpr::Pred(FieldPredicate::Biophysics1d { metric, .. })
                if !biophys_metrics.contains(metric) =>
            {
                biophys_metrics.push(*metric);
            }
            FilterExpr::Pred(FieldPredicate::Structure3d { metric, .. })
                if !s3d_metrics.contains(metric) =>
            {
                s3d_metrics.push(*metric);
            }
            _ => {}
        }
    }
    for m in biophys_metrics {
        coalesce_f32_intervals(
            branches,
            |e| match e {
                FilterExpr::Pred(FieldPredicate::Biophysics1d { metric, pred }) if *metric == m => {
                    Some(pred)
                }
                _ => None,
            },
            |pred| FilterExpr::Pred(FieldPredicate::Biophysics1d { metric: m, pred }),
            rewrites,
        );
    }
    for m in s3d_metrics {
        coalesce_f32_intervals(
            branches,
            |e| match e {
                FilterExpr::Pred(FieldPredicate::Structure3d { metric, pred }) if *metric == m => {
                    Some(pred)
                }
                _ => None,
            },
            |pred| FilterExpr::Pred(FieldPredicate::Structure3d { metric: m, pred }),
            rewrites,
        );
    }
}

fn optimize_or(
    children: &[FilterExpr],
    rewrites: &mut u16,
    out_len_bounds: &mut Option<SeqLenInterval>,
) -> FilterExpr {
    let mut flat_raw = Vec::with_capacity(children.len());
    flatten_or_into(children, &mut flat_raw, rewrites);

    // Pre-optimization common-conjunct OR factoring (`INV-OPT-OR-COMMON-FACTOR`):
    // Extracts identical conjuncts across OR branches before branch-local cross-tier absorption
    // (such as `mw -> len` interval tightening or `is_centroid -> pct_id` elision) mutates them.
    if let Some(factored) = try_factor_common_or_conjuncts(&flat_raw, rewrites, out_len_bounds) {
        return factored;
    }

    let mut branches = Vec::with_capacity(flat_raw.len());
    for c in flat_raw {
        let mut sub_bounds = None;
        let opt = optimize_node(&c, rewrites, &mut sub_bounds);
        match opt {
            FilterExpr::All => {
                bump_rewrite(rewrites);
                return FilterExpr::All;
            }
            FilterExpr::Empty => {
                bump_rewrite(rewrites);
            }
            FilterExpr::Or(nested) => {
                bump_rewrite(rewrites);
                for n in nested {
                    if !branches.contains(&n) {
                        branches.push(n);
                    }
                }
            }
            other => {
                if branches.contains(&other) {
                    bump_rewrite(rewrites);
                } else {
                    branches.push(other);
                }
            }
        }
    }

    if branches.is_empty() {
        return FilterExpr::Empty;
    }
    if branches.len() == 1 {
        let single = branches.pop().unwrap_or(FilterExpr::Empty);
        *out_len_bounds = branch_seq_len_interval(&single);
        return single;
    }

    // Post-optimization common-conjunct OR factoring: `(A AND B) OR (A AND C) -> A AND (B OR C)`
    // Catches conjuncts that became syntactically identical after branch-local normalization
    // (e.g., `has_3d = true` or merged `len BETWEEN lo AND hi`).
    if let Some(factored) = try_factor_common_or_conjuncts(&branches, rewrites, out_len_bounds) {
        return factored;
    }

    // Disjunctive OR-to-IN and overlapping interval coalescing (`INV-OPT-OR-COALESCE-EQUIV`):
    coalesce_or_branches(&mut branches, rewrites);
    if branches.len() == 1 {
        let single = branches.pop().unwrap_or(FilterExpr::Empty);
        *out_len_bounds = branch_seq_len_interval(&single);
        return single;
    }

    // Disjunctive `SeqLenInterval` bounding-hull hoisting: when every OR branch constrains
    // `seq_len` to `[lo_i, hi_i]`, hoist the union hull `[min_i lo_i, max_i hi_i]` into an
    // outer `And` conjunct so `FusedAndPlan` Pass 0/Pass 2 prunes sequences outside the hull once.
    if branches
        .iter()
        .all(|b| branch_seq_len_interval(b).is_some())
    {
        let mut hull_lo = u16::MAX;
        let mut hull_hi = 0u16;
        for iv in branches.iter().filter_map(branch_seq_len_interval) {
            hull_lo = hull_lo.min(iv.min());
            hull_hi = hull_hi.max(iv.max());
        }
        if (hull_lo > 0 || hull_hi < u16::MAX)
            && let Some(hull_iv) = SeqLenInterval::try_new(hull_lo, hull_hi)
        {
            *out_len_bounds = Some(hull_iv);
            if branches.iter().any(branch_has_non_seq_len_pred) {
                bump_rewrite(rewrites);
                let hull_pred = FilterExpr::Pred(FieldPredicate::SeqLen(interval_to_u16_pred(
                    hull_lo, hull_hi,
                )));
                let stripped: Vec<FilterExpr> = branches
                    .into_iter()
                    .map(|b| strip_exact_conjunct_if_redundant(b, &hull_pred))
                    .collect();
                let mut sorted_branches = stripped;
                sorted_branches.sort_by_key(|b| (b.max_cost_tier(), b.contains_prosite_motif()));
                return FilterExpr::And(vec![hull_pred, FilterExpr::Or(sorted_branches)]);
            }
        }
    }

    // Sort OR branches by ascending `(max_cost_tier, contains_prosite_motif)` so cheaper branches
    // run first and populate the residual candidate mask before expensive branches run.
    branches.sort_by_key(|b| (b.max_cost_tier(), b.contains_prosite_motif()));
    FilterExpr::Or(branches)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_optimizer_contradictions_and_interval_merging() {
        for q in [
            "len >= 300 AND len <= 200",
            "len = 150 AND len != 150",
            "len != 150 AND len = 150",
            "len NOT BETWEEN 100 AND 200 AND len = 150",
            "is_centroid = true AND len != 100 AND centroid_len = 100",
            "cluster_size >= 10 AND cluster_size < 5",
            "tax_id = 9606 AND tax_id = 10090",
            "is_centroid = true AND is_centroid = false",
            "has_3d = true AND has_3d = false",
            "has_3d = false AND plddt >= 80",
            "plddt >= 80 AND has_3d = false",
            "source = 'pdb' AND has_3d = false",
            "motif_3di = 'A-C-D-E-F' AND has_3d = false",
            "cys = 0 AND motif = 'C-x(2,4)-C-x(12)-H-x(3,5)-H'",
            "pro = 0 AND motif = 'P-x(2)-P'",
            "len <= 10 AND motif = 'C-x(2,4)-C-x(12)-H-x(3,5)-H'",
            "is_centroid = true AND pct_id < 90",
            "hinge_residues >= 5 AND conformations = 1",
            "hinge_rmsd >= 2.0 AND conformations < 2",
            "pi > 14.5",
            "gravy > 5.0",
            "seq_entropy > 4.5",
        ] {
            let expr = FilterExpr::parse(q).unwrap_or_else(|e| panic!("parse '{q}': {e}"));
            let plan = optimize_filter_expr(&expr);
            assert!(
                plan.short_circuited_empty && plan.expr.is_empty(),
                "expected '{q}' to optimize to Empty, got {:?}",
                plan.expr
            );
        }

        // Nullable/partial 3D metrics like `resolution >= 0.01` must NOT be elided to `has_3d = true`
        // because computational models in `.p3d` have `resolution_hundredths == 0` and return false.
        let res_expr = FilterExpr::parse("resolution >= 0.01").unwrap();
        let res_plan = optimize_filter_expr(&res_expr);
        assert!(
            matches!(
                res_plan.expr,
                FilterExpr::Pred(FieldPredicate::Structure3d {
                    metric: Structure3dMetric::Resolution,
                    ..
                })
            ),
            "expected resolution >= 0.01 to preserve Structure3d predicate, got {:?}",
            res_plan.expr
        );

        // Verify interval merging on `len`
        let expr = FilterExpr::parse("len >= 100 AND len >= 200 AND len <= 500 AND len <= 400")
            .expect("valid len conjunction");
        let plan = optimize_filter_expr(&expr);
        assert!(!plan.short_circuited_empty);
        assert_eq!(plan.inferred_len_bounds, SeqLenInterval::try_new(200, 400));
        assert_eq!(
            plan.expr,
            FilterExpr::Pred(FieldPredicate::SeqLen(NumericPredicate::Between {
                min: 200,
                max: 400,
                polarity: PredicatePolarity::Positive,
            }))
        );
    }

    #[test]
    fn test_pure_centroid_motif_omits_synthetic_len_preds() {
        let expr = FilterExpr::parse("is_centroid = true AND motif = 'C-x(2)-C'").unwrap();
        let plan = optimize_filter_expr(&expr);
        assert!(!plan.short_circuited_empty);
        assert_eq!(
            plan.inferred_len_bounds,
            SeqLenInterval::try_new(4, u16::MAX)
        );
        let FilterExpr::And(items) = &plan.expr else {
            panic!("expected And in plan.expr, got {:?}", plan.expr);
        };
        assert_eq!(
            items.len(),
            2,
            "expected only IsCentroid and PrositeMotif without synthetic SeqLen/CentroidLen, got {items:?}"
        );
        assert!(
            !items.iter().any(|e| matches!(
                e,
                FilterExpr::Pred(FieldPredicate::SeqLen(_) | FieldPredicate::CentroidLen(_))
            )),
            "unexpected synthetic length predicate in {items:?}"
        );
    }

    #[test]
    fn test_optimizer_asymmetric_de_morgan_and_totality_guard() {
        // NOT (A OR B) -> (NOT A) AND (NOT B) with total leaf inversion on `len` and `has_3d`
        let expr = FilterExpr::parse("NOT (len < 100 OR has_3d = false)").unwrap();
        let plan = optimize_filter_expr(&expr);
        assert_eq!(
            plan.expr,
            FilterExpr::And(vec![
                FilterExpr::Pred(FieldPredicate::SeqLen(NumericPredicate::Compare {
                    op: CompOp::Ge,
                    val: 100,
                })),
                FilterExpr::Pred(FieldPredicate::Has3d(ConformationFilter::With3dEnsemble)),
            ])
        );

        // Multi-conjunct NOT (A AND B) is preserved as Not(And(...)) so fused AND runs first!
        let expr_not_and = FilterExpr::parse("NOT (tax_id = 9606 AND motif = 'C-x(2)-C')").unwrap();
        let plan_not_and = optimize_filter_expr(&expr_not_and);
        assert!(
            matches!(plan_not_and.expr, FilterExpr::Not(ref inner) if matches!(**inner, FilterExpr::And(_))),
            "expected Not(And(...)) to be preserved, got {:?}",
            plan_not_and.expr
        );

        // Partial/nullable fields (`tax_id`, `family_id`) and multi-chain `.p3d` fields (`plddt`)
        // MUST NOT be leaf-inverted by `NOT` (`INV-OPT-NNF-TOTAL-INVERSION`).
        for non_total in [
            "NOT (tax_id = 9606)",
            "NOT (family_id = 1)",
            "NOT (plddt >= 80)",
        ] {
            let e = FilterExpr::parse(non_total).unwrap();
            let p = optimize_filter_expr(&e);
            assert!(
                matches!(p.expr, FilterExpr::Not(_)),
                "expected '{non_total}' to preserve outer FilterExpr::Not, got {:?}",
                p.expr
            );
        }
    }

    #[test]
    fn test_optimizer_mw_and_or_factoring() {
        let mw_expr = FilterExpr::parse("mw BETWEEN 20000 AND 30000").unwrap();
        let exact_plan = optimize_filter_expr(&mw_expr);

        // `mw` injects `SeqLen` bounds unconditionally.
        let FilterExpr::And(exact_items) = exact_plan.expr else {
            panic!("expected And in exact_plan");
        };
        assert!(
            exact_items
                .iter()
                .any(|e| matches!(e, FilterExpr::Pred(FieldPredicate::SeqLen(_))))
        );

        // Common-conjunct OR factoring: `(tax_id = 9606 AND len >= 100) OR (tax_id = 9606 AND len <= 50)`
        let or_expr =
            FilterExpr::parse("(tax_id = 9606 AND len >= 100) OR (tax_id = 9606 AND len <= 50)")
                .unwrap();
        let factored = optimize_filter_expr(&or_expr);
        let FilterExpr::And(top_and) = factored.expr else {
            panic!(
                "expected factored And at top level, got {:?}",
                factored.expr
            );
        };
        assert_eq!(top_and.len(), 2);
        assert!(
            top_and
                .iter()
                .any(|e| matches!(e, FilterExpr::Pred(FieldPredicate::TaxId(_))))
        );
        assert!(top_and.iter().any(|e| matches!(e, FilterExpr::Or(_))));

        // Pre-optimization OR factoring across cross-tier `mw -> len` tightening (`INV-OPT-OR-COMMON-FACTOR`):
        // Without pre-optimization factoring, Branch 0 would merge `len >= 100` into `len >= 253`
        // (inferred from `mw >= 50000`), destroying syntactic equality with `len >= 100` in Branch 1.
        let mw_or_expr =
            FilterExpr::parse("(len >= 100 AND mw >= 50000) OR (len >= 100 AND pi <= 5.0)")
                .unwrap();
        let mw_factored = optimize_filter_expr(&mw_or_expr);
        assert_eq!(
            mw_factored.inferred_len_bounds,
            SeqLenInterval::try_new(100, u16::MAX)
        );
        let FilterExpr::And(mw_top_and) = mw_factored.expr else {
            panic!(
                "expected factored And for mw_or_expr, got {:?}",
                mw_factored.expr
            );
        };
        assert!(
            mw_top_and.contains(&FilterExpr::Pred(FieldPredicate::SeqLen(
                NumericPredicate::Compare {
                    op: CompOp::Ge,
                    val: 100,
                }
            )))
        );
        assert!(mw_top_and.iter().any(|e| matches!(e, FilterExpr::Or(_))));

        // Post-optimization OR factoring after branch-local `len` interval merging:
        let merged_or_expr = FilterExpr::parse(
            "(len >= 100 AND len <= 200 AND cys = 0) OR (len BETWEEN 100 AND 200 AND pi <= 5.0)",
        )
        .unwrap();
        let merged_factored = optimize_filter_expr(&merged_or_expr);
        assert_eq!(
            merged_factored.inferred_len_bounds,
            SeqLenInterval::try_new(100, 200)
        );
        let FilterExpr::And(merged_top_and) = merged_factored.expr else {
            panic!(
                "expected factored And for merged_or_expr, got {:?}",
                merged_factored.expr
            );
        };
        assert!(
            merged_top_and.contains(&FilterExpr::Pred(FieldPredicate::SeqLen(
                NumericPredicate::Between {
                    min: 100,
                    max: 200,
                    polarity: PredicatePolarity::Positive,
                }
            )))
        );

        // Disjunctive `SeqLenInterval` bounding-hull hoisting across distinct branch intervals:
        let hull_or_expr = FilterExpr::parse(
            "(len BETWEEN 100 AND 150 AND cys = 0) OR (len BETWEEN 180 AND 220 AND pi <= 5.0)",
        )
        .unwrap();
        let hull_plan = optimize_filter_expr(&hull_or_expr);
        assert_eq!(
            hull_plan.inferred_len_bounds,
            SeqLenInterval::try_new(100, 220)
        );
        let FilterExpr::And(hull_top_and) = hull_plan.expr else {
            panic!(
                "expected hoisted hull And at top level, got {:?}",
                hull_plan.expr
            );
        };
        assert!(
            hull_top_and.contains(&FilterExpr::Pred(FieldPredicate::SeqLen(
                NumericPredicate::Between {
                    min: 100,
                    max: 220,
                    polarity: PredicatePolarity::Positive,
                }
            )))
        );
    }

    #[test]
    fn test_rm79_motif_biophysics_contradictions_and_both_termini_len() {
        for q in [
            "motif = '<M-x(10,20)-K>' AND len > 25",
            "motif = '<M-x(10,20)-K>' AND len < 12",
            "motif = '[DE]-x(2)-[RK]' AND fcr = 0",
            "motif = '[AVIL]-x(2)-[DE]' AND aliphatic_index = 0",
            "motif = '[FWY]-x(2)-C' AND aromatic_pct = 0",
            "motif = 'C-x(2)-C' AND cys_pct = 0",
            "motif = 'C-x(2)-C' AND a280 = 0",
            "motif = 'W-x(2)-A' AND a280 = 0",
            "motif = '[DE]-x(2)-[RK]' AND seq_entropy = 0",
            "motif = '[LIVMF](19)' AND max_hydro_19 <= 0",
            "n_term_gravy > 4.6",
            "c_term_gravy < -4.6",
            "n_term_gravy(16) >= 2.0 AND n_term_gravy(16) <= 0.5",
            "motif = '<M-I-V-L-F(12)' AND n_term_gravy(16) <= 0.0",
            "motif = '[RK](8)>' AND c_term_charge(8) <= 2.0",
        ] {
            let expr = FilterExpr::parse(q).expect(q);
            let plan = optimize_filter_expr(&expr);
            assert!(
                plan.short_circuited_empty,
                "expected '{q}' to be folded to contradiction, got {:?}",
                plan.expr
            );
            assert_eq!(plan.expr, FilterExpr::Empty);
        }

        // Methionine ('M') has zero weight in Ikai (1980) aliphatic index, so '[LIVM]' must not
        // falsely fold `aliphatic_index = 0` to Empty (`INV-OPT-SEMANTIC-EQUIVALENCE`).
        let non_empty_expr =
            FilterExpr::parse("motif = '[LIVM]-x(2)-[DE]' AND aliphatic_index = 0")
                .expect("parse [LIVM] + aliphatic_index = 0");
        assert!(!optimize_filter_expr(&non_empty_expr).short_circuited_empty);
    }

    #[test]
    fn test_rm100_description_dsl_parsing_and_conjunct_fusion() {
        let e1 = FilterExpr::parse(
            "description ~= 'tyrosine' AND description ~= 'kinase' AND description != 'fragment'",
        )
        .expect("parse multi-conjunct description");
        let plan = optimize_filter_expr(&e1);
        let FilterExpr::Pred(FieldPredicate::DescriptionFused(fused)) = plan.expr else {
            panic!(
                "expected fused DescriptionFused predicate, got {:?}",
                plan.expr
            );
        };
        assert_eq!(fused.preds.len(), 3);
        assert!(!fused.required_bloom.is_zero());

        // Purely negated description conjuncts have a zero positive Bloom mask and must remain unfused
        let neg_only = FilterExpr::parse("description != 'fragment' AND description != 'putative'")
            .expect("parse");
        let neg_plan = optimize_filter_expr(&neg_only);
        assert!(matches!(neg_plan.expr, FilterExpr::And(_)));
    }

    #[test]
    fn test_or_to_in_and_interval_coalescing() {
        let tax_or =
            FilterExpr::parse("tax_id = 9606 OR tax_id = 10090 OR tax_id = 9606").expect("parse");
        let tax_plan = optimize_filter_expr(&tax_or);
        assert!(matches!(
            tax_plan.expr,
            FilterExpr::Pred(FieldPredicate::TaxId(NumericPredicate::InSet { .. }))
        ));

        let acc_or =
            FilterExpr::parse("accession = 'P01308' OR accession = 'P04637'").expect("parse");
        let acc_plan = optimize_filter_expr(&acc_or);
        assert!(matches!(
            acc_plan.expr,
            FilterExpr::Pred(FieldPredicate::Accession(
                super::super::ast::StringMatchPredicate::InSet { .. }
            ))
        ));

        // Overlapping discrete u16 intervals coalesce into a single [100, 300] interval
        let len_or =
            FilterExpr::parse("(len >= 100 AND len <= 200) OR (len >= 150 AND len <= 300)")
                .expect("parse");
        let len_plan = optimize_filter_expr(&len_or);
        assert!(matches!(
            len_plan.expr,
            FilterExpr::Pred(FieldPredicate::SeqLen(_))
        ));

        // Disjoint with a gap (20 vs 22) must NOT merge
        let len_gap = FilterExpr::parse("(len >= 10 AND len <= 20) OR (len >= 22 AND len <= 30)")
            .expect("parse");
        let len_gap_plan = optimize_filter_expr(&len_gap);
        assert!(matches!(len_gap_plan.expr, FilterExpr::Or(ref b) if b.len() == 2));

        // Inclusive-touch continuous f32 intervals merge; exclusive-touch does NOT merge
        let bio_touch = FilterExpr::parse("gravy = -1.0..0.5 OR gravy = 0.5..2.0").expect("parse");
        let bio_touch_plan = optimize_filter_expr(&bio_touch);
        assert!(matches!(
            bio_touch_plan.expr,
            FilterExpr::Pred(FieldPredicate::Biophysics1d {
                metric: BiophysicsMetric::Gravy,
                ..
            })
        ));

        let bio_half_open = FilterExpr::parse("gravy >= 0.5 OR gravy >= 1.0").expect("parse");
        let bio_half_plan = optimize_filter_expr(&bio_half_open);
        assert!(matches!(
            bio_half_plan.expr,
            FilterExpr::Pred(FieldPredicate::Biophysics1d {
                metric: BiophysicsMetric::Gravy,
                ..
            })
        ));

        let bio_excl =
            FilterExpr::parse("(gravy > 0.0 AND gravy < 1.0) OR (gravy > 1.0 AND gravy < 2.0)")
                .expect("parse");
        let bio_excl_plan = optimize_filter_expr(&bio_excl);
        assert!(matches!(bio_excl_plan.expr, FilterExpr::Or(ref b) if b.len() == 2));
    }
}
