//! Algebraic AST Optimizer, Totality-Guarded NNF Pusher, & Domain Constraint Propagator
//! (`pvault_query::dsl::optimizer`).
//!
//! Enforces:
//! - `INV-OPT-SEMANTIC-EQUIVALENCE`: Every AST rewrite preserves the exact matching `RoaringBitmap`
//!   under the active [`BiophysicsEvalMode`].
//! - `INV-OPT-NNF-TOTAL-INVERSION`: Asymmetric De Morgan pushes `NOT` across `OR` (`Not(Or) -> And(Not, ...)`)
//!   while preserving multi-conjunct `Not(And)` so fused `AND` passes prune first; leaf `Not(Pred)`
//!   inversions are strictly restricted to total, non-nullable fields via [`FieldPredicate::try_invert_total`].
//! - `INV-OPT-DOMAIN-BOUNDS`: Mode-aware cross-tier physical domain propagation (`mw <-> len/centroid_len`,
//!   `motif <-> len/cys/trp_tyr`, `is_centroid = true -> pct_id = 100 / cov = 100`, `hinge > 0 -> conformations >= 2`)
//!   and static contradiction detection (`FilterExpr::Empty`).

use pvault_core::biophysics::{
    BiophysicsMetric, CompiledBiophysPredicate, LinearPiPredicate, inferred_len_bounds_for_mw,
};
use pvault_core::types::{ClusterId, Percentage, SeqId, TaxId};

use super::ast::{
    BiophysicsEvalMode, CompOp, FieldPredicate, FilterExpr, NumericPredicate, PredicatePolarity,
    Structure3dMetric,
};
use crate::service::ConformationFilter;

/// Result of running [`optimize_filter_expr`] on a [`FilterExpr`].
#[derive(Clone, Debug, PartialEq)]
pub struct OptimizedFilterPlan {
    /// Optimized and simplified [`FilterExpr`] (`FilterExpr::Empty` if statically unsatisfiable).
    pub expr: FilterExpr,
    /// `true` if `expr` simplified to [`FilterExpr::Empty`].
    pub short_circuited_empty: bool,
    /// Tightest `[min_len, max_len]` sequence length bounds inferred at the top level.
    pub inferred_len_bounds: Option<(u16, u16)>,
    /// Number of algebraic/domain rewrite steps applied during optimization.
    pub applied_rewrites: u16,
}

/// Optimizes `expr` under `biophysics_mode` into an [`OptimizedFilterPlan`].
#[must_use]
pub fn optimize_filter_expr(
    expr: &FilterExpr,
    biophysics_mode: BiophysicsEvalMode,
) -> OptimizedFilterPlan {
    let mut rewrites = 0u16;
    let mut top_len_bounds: Option<(u16, u16)> = None;
    let optimized = optimize_node(expr, biophysics_mode, &mut rewrites, &mut top_len_bounds);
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
    mode: BiophysicsEvalMode,
    rewrites: &mut u16,
    out_len_bounds: &mut Option<(u16, u16)>,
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
        FilterExpr::Pred(pred) => optimize_single_pred(pred, mode, rewrites, out_len_bounds),
        FilterExpr::ClustersOf(inner) => {
            let mut inner_bounds = None;
            let opt_inner = optimize_node(inner, mode, rewrites, &mut inner_bounds);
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
        FilterExpr::Not(inner) => optimize_not(inner, mode, rewrites, out_len_bounds),
        FilterExpr::And(children) => optimize_and(children, mode, rewrites, out_len_bounds),
        FilterExpr::Or(children) => optimize_or(children, mode, rewrites, out_len_bounds),
    }
}

fn optimize_not(
    inner: &FilterExpr,
    mode: BiophysicsEvalMode,
    rewrites: &mut u16,
    out_len_bounds: &mut Option<(u16, u16)>,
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
            optimize_node(double_inner, mode, rewrites, out_len_bounds)
        }
        FilterExpr::Or(branches) => {
            // Asymmetric De Morgan: NOT (A OR B) -> (NOT A) AND (NOT B)
            bump_rewrite(rewrites);
            let negated_branches: Vec<FilterExpr> = branches
                .iter()
                .map(|b| FilterExpr::Not(Box::new(b.clone())))
                .collect();
            optimize_and(&negated_branches, mode, rewrites, out_len_bounds)
        }
        FilterExpr::And(conjuncts) => {
            // Preserve multi-conjunct NOT (A AND B) so fused AND passes prune first!
            let mut inner_bounds = None;
            let opt_and = optimize_and(conjuncts, mode, rewrites, &mut inner_bounds);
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
                        optimize_single_pred(&inv, mode, rewrites, out_len_bounds)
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
                optimize_single_pred(&inv, mode, rewrites, out_len_bounds)
            } else {
                let mut inner_bounds = None;
                let opt_p = optimize_single_pred(p, mode, rewrites, &mut inner_bounds);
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
            let opt_inner = optimize_node(other, mode, rewrites, &mut inner_bounds);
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
                        optimize_single_pred(&inv, mode, rewrites, out_len_bounds)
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
    mode: BiophysicsEvalMode,
    rewrites: &mut u16,
    out_len_bounds: &mut Option<(u16, u16)>,
) -> FilterExpr {
    // When evaluating a single standalone predicate, treat it as a 1-element AND group so all
    // domain bounds and tautology/contradiction rules apply uniformly.
    optimize_and(
        std::slice::from_ref(&FilterExpr::Pred(pred.clone())),
        mode,
        rewrites,
        out_len_bounds,
    )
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

fn trim_u16_interval_exclusions(iv: &mut DiscreteInterval<u16>) -> bool {
    let mut changed = false;
    loop {
        if iv.is_contradictory() {
            break;
        }
        let mut step_changed = false;
        if iv.not_eq.contains(&iv.lo) {
            if iv.lo == u16::MAX {
                iv.excluded = true;
            } else {
                iv.lo += 1;
            }
            step_changed = true;
        }
        if !iv.is_contradictory() && iv.not_eq.contains(&iv.hi) {
            if iv.hi == 0 {
                iv.excluded = true;
            } else {
                iv.hi -= 1;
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
            if min <= iv.lo && max >= iv.lo && max < iv.hi {
                iv.lo = max + 1;
                step_changed = true;
            }
            if max >= iv.hi && min <= iv.hi && min > iv.lo {
                iv.hi = min - 1;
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

fn tighten_u16_interval(iv: &mut DiscreteInterval<u16>, np: &NumericPredicate<u16>) -> bool {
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
                if *val == 0 {
                    iv.excluded = true;
                    changed = true;
                } else {
                    changed |= iv.tighten_hi(val.saturating_sub(1));
                }
            }
            CompOp::Le => {
                changed |= iv.tighten_hi(*val);
            }
            CompOp::Gt => {
                if *val == u16::MAX {
                    iv.excluded = true;
                    changed = true;
                } else {
                    changed |= iv.tighten_lo(val.saturating_add(1));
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
    changed |= trim_u16_interval_exclusions(iv);
    changed
}

fn trim_u32_interval_exclusions(iv: &mut DiscreteInterval<u32>) -> bool {
    let mut changed = false;
    loop {
        if iv.is_contradictory() {
            break;
        }
        let mut step_changed = false;
        if iv.not_eq.contains(&iv.lo) {
            if iv.lo == u32::MAX {
                iv.excluded = true;
            } else {
                iv.lo += 1;
            }
            step_changed = true;
        }
        if !iv.is_contradictory() && iv.not_eq.contains(&iv.hi) {
            if iv.hi == 0 {
                iv.excluded = true;
            } else {
                iv.hi -= 1;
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
            if min <= iv.lo && max >= iv.lo && max < iv.hi {
                iv.lo = max + 1;
                step_changed = true;
            }
            if max >= iv.hi && min <= iv.hi && min > iv.lo {
                iv.hi = min - 1;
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

fn tighten_u32_interval(iv: &mut DiscreteInterval<u32>, np: &NumericPredicate<u32>) -> bool {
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
                if *val == 0 {
                    iv.excluded = true;
                    changed = true;
                } else {
                    changed |= iv.tighten_hi(val.saturating_sub(1));
                }
            }
            CompOp::Le => {
                changed |= iv.tighten_hi(*val);
            }
            CompOp::Gt => {
                if *val == u32::MAX {
                    iv.excluded = true;
                    changed = true;
                } else {
                    changed |= iv.tighten_lo(val.saturating_add(1));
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
    changed |= trim_u32_interval_exclusions(iv);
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

#[expect(
    clippy::too_many_lines,
    reason = "Conjunction optimizer consolidates discrete interval merging and cross-tier domain propagation in one linear pass"
)]
fn optimize_and(
    children: &[FilterExpr],
    mode: BiophysicsEvalMode,
    rewrites: &mut u16,
    out_len_bounds: &mut Option<(u16, u16)>,
) -> FilterExpr {
    let mut flat_raw = Vec::with_capacity(children.len());
    flatten_and_into(children, &mut flat_raw, rewrites);

    let mut flat = Vec::with_capacity(flat_raw.len());
    for c in flat_raw {
        let opt = match c {
            FilterExpr::Pred(p) => FilterExpr::Pred(p),
            other => {
                let mut sub_bounds = None;
                optimize_node(&other, mode, rewrites, &mut sub_bounds)
            }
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
            other => flat.push(other),
        }
    }

    if flat.is_empty() {
        return FilterExpr::All;
    }

    let mut seq_len_iv = DiscreteInterval::full(0u16, u16::MAX);
    let mut seq_len_pred_count = 0usize;

    let mut centroid_len_iv = DiscreteInterval::full(0u16, u16::MAX);
    let mut centroid_len_pred_count = 0usize;

    let mut cluster_size_iv = DiscreteInterval::full(1u32, u32::MAX);
    let mut cluster_size_pred_count = 0usize;

    let mut cluster_id_iv = DiscreteInterval::full(0u32, u32::MAX - 1);
    let mut seq_id_iv = DiscreteInterval::full(0u32, u32::MAX - 1);
    let mut tax_id_iv = DiscreteInterval::full(1u32, u32::MAX);
    let mut family_id_iv = DiscreteInterval::full(0u32, u32::MAX - 1);

    let mut is_centroid_val: Option<bool> = None;
    let mut has_3d_val: Option<ConformationFilter> = None;
    let mut has_p3d_pred = false;

    // Upper bounds on integer-valued biophysical residue counts (`cys`, `trp_tyr`).
    let mut max_cys_count: u16 = u16::MAX;
    let mut max_trp_tyr_count: u16 = u16::MAX;
    let mut max_mw_inferred_len: Option<(u16, u16)> = None;
    let mut max_motif_min_len: u16 = 0;
    let mut implies_multi_conformation = false;
    let mut max_conformations_allowed: f32 = f32::INFINITY;

    let mut kept_exprs: Vec<FilterExpr> = Vec::with_capacity(flat.len() + 2);

    for item in flat {
        let FilterExpr::Pred(pred) = item else {
            if kept_exprs.contains(&item) {
                bump_rewrite(rewrites);
            } else {
                kept_exprs.push(item);
            }
            continue;
        };

        match &pred {
            FieldPredicate::SeqLen(np) => {
                seq_len_pred_count += 1;
                tighten_u16_interval(&mut seq_len_iv, np);
                if seq_len_iv.is_contradictory() {
                    bump_rewrite(rewrites);
                    return FilterExpr::Empty;
                }
                kept_exprs.push(FilterExpr::Pred(pred));
            }
            FieldPredicate::CentroidLen(np) => {
                centroid_len_pred_count += 1;
                tighten_u16_interval(&mut centroid_len_iv, np);
                if centroid_len_iv.is_contradictory() {
                    bump_rewrite(rewrites);
                    return FilterExpr::Empty;
                }
                kept_exprs.push(FilterExpr::Pred(pred));
            }
            FieldPredicate::ClusterSize(np) => {
                cluster_size_pred_count += 1;
                tighten_u32_interval(&mut cluster_size_iv, np);
                if cluster_size_iv.is_contradictory() {
                    bump_rewrite(rewrites);
                    return FilterExpr::Empty;
                }
                kept_exprs.push(FilterExpr::Pred(pred));
            }
            FieldPredicate::ClusterId(np) => {
                let u32_np = map_numeric_to_u32(np, ClusterId::get);
                tighten_u32_interval(&mut cluster_id_iv, &u32_np);
                if cluster_id_iv.is_contradictory() {
                    bump_rewrite(rewrites);
                    return FilterExpr::Empty;
                }
                kept_exprs.push(FilterExpr::Pred(pred));
            }
            FieldPredicate::SeqId(np) => {
                let u32_np = map_numeric_to_u32(np, SeqId::get);
                tighten_u32_interval(&mut seq_id_iv, &u32_np);
                if seq_id_iv.is_contradictory() {
                    bump_rewrite(rewrites);
                    return FilterExpr::Empty;
                }
                kept_exprs.push(FilterExpr::Pred(pred));
            }
            FieldPredicate::TaxId(np) => {
                let u32_np = map_numeric_to_u32(np, TaxId::get);
                tighten_u32_interval(&mut tax_id_iv, &u32_np);
                if tax_id_iv.is_contradictory() {
                    bump_rewrite(rewrites);
                    return FilterExpr::Empty;
                }
                kept_exprs.push(FilterExpr::Pred(pred));
            }
            FieldPredicate::FamilyId(np) => {
                tighten_u32_interval(&mut family_id_iv, np);
                if family_id_iv.is_contradictory() {
                    bump_rewrite(rewrites);
                    return FilterExpr::Empty;
                }
                kept_exprs.push(FilterExpr::Pred(pred));
            }
            FieldPredicate::IsCentroid(want) => {
                if let Some(prev) = is_centroid_val {
                    if prev != *want {
                        bump_rewrite(rewrites);
                        return FilterExpr::Empty;
                    }
                    bump_rewrite(rewrites);
                    continue;
                }
                is_centroid_val = Some(*want);
                kept_exprs.push(FilterExpr::Pred(pred));
            }
            FieldPredicate::Has3d(cf) => {
                if let Some(prev) = has_3d_val {
                    if prev != *cf {
                        bump_rewrite(rewrites);
                        return FilterExpr::Empty;
                    }
                    bump_rewrite(rewrites);
                    continue;
                }
                has_3d_val = Some(*cf);
                kept_exprs.push(FilterExpr::Pred(pred));
            }
            FieldPredicate::ConservedPct(np) => match check_f32_domain_bounds(np, 0.0, 100.0) {
                DomainVerdict::AlwaysFalse => {
                    bump_rewrite(rewrites);
                    return FilterExpr::Empty;
                }
                // `ConservedPct` is partial (requires family association + conservation profile),
                // so never elide `AlwaysTrue` to `All`.
                DomainVerdict::AlwaysTrue | DomainVerdict::Keep => {
                    kept_exprs.push(FilterExpr::Pred(pred));
                }
            },
            FieldPredicate::Structure3d { metric, pred: np } => {
                has_p3d_pred = true;
                let verdict = match metric {
                    Structure3dMetric::Plddt
                    | Structure3dMetric::HelixPct
                    | Structure3dMetric::SheetPct
                    | Structure3dMetric::CoilPct => check_f32_domain_bounds(np, 0.0, 100.0),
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
                                max_conformations_allowed = max_conformations_allowed.min(hi_int);
                                check_f32_domain_bounds(np, 1.0, 65535.0)
                            }
                        } else {
                            check_f32_domain_bounds(np, 1.0, 65535.0)
                        }
                    }
                    Structure3dMetric::Resolution => check_f32_domain_bounds(np, 0.01, 655.35),
                    Structure3dMetric::HingeResidues => {
                        if !np.matches_f32(0.0) {
                            implies_multi_conformation = true;
                        }
                        check_f32_domain_bounds(np, 0.0, 65535.0)
                    }
                    Structure3dMetric::HingeRmsd => {
                        if !np.matches_f32(0.0) {
                            implies_multi_conformation = true;
                        }
                        check_f32_domain_bounds(np, 0.0, 1000.0)
                    }
                };
                match verdict {
                    DomainVerdict::AlwaysFalse => {
                        bump_rewrite(rewrites);
                        return FilterExpr::Empty;
                    }
                    // Many `.p3d` metrics (e.g., `resolution` on computational models where
                    // `resolution_hundredths == 0`, or `helix_pct` without SS arenas) are partial
                    // even among chains in the `.p3d` vault, so keep in-domain predicates intact.
                    DomainVerdict::AlwaysTrue | DomainVerdict::Keep => {
                        kept_exprs.push(FilterExpr::Pred(pred));
                    }
                }
            }
            FieldPredicate::StructureSource { sources, polarity } => {
                has_p3d_pred = true;
                if sources.is_empty() && *polarity == PredicatePolarity::Positive {
                    bump_rewrite(rewrites);
                    return FilterExpr::Empty;
                }
                kept_exprs.push(FilterExpr::Pred(pred));
            }
            FieldPredicate::Structure3diMotif { .. } => {
                has_p3d_pred = true;
                kept_exprs.push(FilterExpr::Pred(pred));
            }
            FieldPredicate::Biophysics1d { metric, pred: np } => {
                let verdict = match metric {
                    BiophysicsMetric::IsoelectricPoint => {
                        let lin = LinearPiPredicate::from_predicate(|ph| np.matches_f32(ph));
                        if lin.is_always_false() {
                            DomainVerdict::AlwaysFalse
                        } else if lin.is_always_true() {
                            DomainVerdict::AlwaysTrue
                        } else {
                            DomainVerdict::Keep
                        }
                    }
                    BiophysicsMetric::Gravy => check_f32_domain_bounds(np, -4.5, 4.5),
                    BiophysicsMetric::CysPct | BiophysicsMetric::AromaticPct => {
                        check_f32_domain_bounds(np, 0.0, 100.0)
                    }
                    BiophysicsMetric::ShannonEntropyBits => check_f32_domain_bounds(np, 0.0, 4.322),
                    BiophysicsMetric::AliphaticIndex => check_f32_domain_bounds(np, 0.0, 390.0),
                    BiophysicsMetric::CysCount => {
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
                                max_cys_count = max_cys_count.min(hi_u16);
                                check_f32_domain_bounds(np, 0.0, 65535.0)
                            }
                        } else {
                            check_f32_domain_bounds(np, 0.0, 65535.0)
                        }
                    }
                    BiophysicsMetric::TrpTyrCount => {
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
                                max_trp_tyr_count = max_trp_tyr_count.min(hi_u16);
                                check_f32_domain_bounds(np, 0.0, 65535.0)
                            }
                        } else {
                            check_f32_domain_bounds(np, 0.0, 65535.0)
                        }
                    }
                    BiophysicsMetric::MolecularWeightDa => {
                        if let Some((lo, hi)) = np.positive_bounds_f32(0.0, f32::MAX) {
                            let (min_l, max_l) = inferred_len_bounds_for_mw(lo, hi);
                            if min_l > max_l {
                                DomainVerdict::AlwaysFalse
                            } else {
                                max_mw_inferred_len = Some(match max_mw_inferred_len {
                                    Some((prev_lo, prev_hi)) => {
                                        (prev_lo.max(min_l), prev_hi.min(max_l))
                                    }
                                    None => (min_l, max_l),
                                });
                                check_f32_domain_bounds(np, 0.0, 12_500_000.0)
                            }
                        } else {
                            check_f32_domain_bounds(np, 0.0, 12_500_000.0)
                        }
                    }
                    BiophysicsMetric::NetChargePh74 => DomainVerdict::Keep,
                    BiophysicsMetric::ProCount => {
                        if let Some((lo, hi)) = np.positive_bounds_f32(0.0, 65535.0) {
                            if lo.ceil() > hi.floor() {
                                DomainVerdict::AlwaysFalse
                            } else {
                                check_f32_domain_bounds(np, 0.0, 65535.0)
                            }
                        } else {
                            check_f32_domain_bounds(np, 0.0, 65535.0)
                        }
                    }
                    BiophysicsMetric::Uv280Extinction => check_f32_domain_bounds(np, 0.0, 30.0),
                    BiophysicsMetric::FractionChargedResidues => {
                        check_f32_domain_bounds(np, 0.0, 1.0)
                    }
                    BiophysicsMetric::MaxHydropathyWindow19 => {
                        check_f32_domain_bounds(np, -4.5, 4.5)
                    }
                };
                let compiled =
                    CompiledBiophysPredicate::from_predicate(*metric, |v| np.matches_f32(v));
                if compiled.is_always_false() {
                    bump_rewrite(rewrites);
                    return FilterExpr::Empty;
                }
                match verdict {
                    DomainVerdict::AlwaysFalse => {
                        bump_rewrite(rewrites);
                        return FilterExpr::Empty;
                    }
                    // Keep `AlwaysTrue` biophysical predicates intact so `ExactMember` mode still
                    // enforces `EXACT_MEMBER_CANDIDATE_CEILING` when a biophysical predicate is present.
                    DomainVerdict::AlwaysTrue | DomainVerdict::Keep => {
                        kept_exprs.push(FilterExpr::Pred(pred));
                    }
                }
            }
            FieldPredicate::PrositeMotif {
                pattern,
                polarity: PredicatePolarity::Positive,
                ..
            } => {
                let bounds = pattern.composition_bounds();
                max_motif_min_len = max_motif_min_len.max(bounds.min_len);
                kept_exprs.push(FilterExpr::Pred(pred));
            }
            _ => {
                let wrapped = FilterExpr::Pred(pred);
                if kept_exprs.contains(&wrapped) {
                    bump_rewrite(rewrites);
                } else {
                    kept_exprs.push(wrapped);
                }
            }
        }
    }

    // Check cross-predicate contradictions and domain propagations (order-independent):
    // 0. Any positive `.p3d` predicate requires a 3D structure and contradicts `has_3d = false`.
    if has_p3d_pred && has_3d_val == Some(ConformationFilter::Without3dEnsemble) {
        bump_rewrite(rewrites);
        return FilterExpr::Empty;
    }

    // 1. Positive HingeResidues / HingeRmsd (> 0) implies Conformations >= 2.
    if implies_multi_conformation && max_conformations_allowed < 2.0 - 1e-4 {
        bump_rewrite(rewrites);
        return FilterExpr::Empty;
    }

    // 2. Motif minimum amino acid counts vs upper bounds on CysCount / TrpTyrCount,
    // and elision of redundant negated motifs when upper bounds make a match impossible.
    let mut filtered_kept = Vec::with_capacity(kept_exprs.len());
    for item in kept_exprs {
        if let FilterExpr::Pred(FieldPredicate::PrositeMotif {
            ref pattern,
            polarity,
            ..
        }) = item
        {
            let b = pattern.composition_bounds();
            let impossible_by_counts =
                b.min_cys > max_cys_count || b.min_trp_tyr > max_trp_tyr_count;
            let active_max_len = match mode {
                BiophysicsEvalMode::CentroidFast => centroid_len_iv.hi,
                BiophysicsEvalMode::ExactMember => seq_len_iv.hi,
            };
            let impossible_by_len = b.min_len > active_max_len;
            if impossible_by_counts || impossible_by_len {
                bump_rewrite(rewrites);
                match polarity {
                    PredicatePolarity::Positive => return FilterExpr::Empty,
                    PredicatePolarity::Negated => continue,
                }
            }
        }
        filtered_kept.push(item);
    }
    let mut kept_exprs = filtered_kept;

    // 3. Apply inferred length bounds from `mw` and positive `motif` according to BiophysicsEvalMode (`INV-OPT-DOMAIN-BOUNDS`).
    let mut inject_centroid_len_bound = false;
    let mut inject_seq_len_bound = false;

    if let Some((mw_lo, mw_hi)) = max_mw_inferred_len {
        if mw_lo > mw_hi {
            bump_rewrite(rewrites);
            return FilterExpr::Empty;
        }
        match mode {
            BiophysicsEvalMode::CentroidFast => {
                inject_centroid_len_bound |= centroid_len_iv.tighten_lo(mw_lo);
                inject_centroid_len_bound |= centroid_len_iv.tighten_hi(mw_hi);
            }
            BiophysicsEvalMode::ExactMember => {
                inject_seq_len_bound |= seq_len_iv.tighten_lo(mw_lo);
                inject_seq_len_bound |= seq_len_iv.tighten_hi(mw_hi);
            }
        }
    }

    if max_motif_min_len > 0 {
        match mode {
            BiophysicsEvalMode::CentroidFast => {
                inject_centroid_len_bound |= centroid_len_iv.tighten_lo(max_motif_min_len);
            }
            BiophysicsEvalMode::ExactMember => {
                inject_seq_len_bound |= seq_len_iv.tighten_lo(max_motif_min_len);
            }
        }
    }

    // 4. When `is_centroid = true`, `seq_len == centroid_len`, `pct_id == 100`, `cov == 100`.
    if is_centroid_val == Some(true)
        && let Some(p100) = Percentage::new(100)
    {
        let mut after_centroid_simp = Vec::with_capacity(kept_exprs.len());
        for item in kept_exprs {
            match &item {
                FilterExpr::Pred(FieldPredicate::PctId(np) | FieldPredicate::Cov(np)) => {
                    bump_rewrite(rewrites);
                    if !np.matches_ord(p100) {
                        return FilterExpr::Empty;
                    }
                    // Redundant on centroids (`pct_id` and `cov` are guaranteed 100), elide!
                }
                _ => after_centroid_simp.push(item),
            }
        }
        kept_exprs = after_centroid_simp;

        let unified_lo = seq_len_iv.lo.max(centroid_len_iv.lo);
        let unified_hi = seq_len_iv.hi.min(centroid_len_iv.hi);
        inject_seq_len_bound |= seq_len_iv.tighten_lo(unified_lo);
        inject_seq_len_bound |= seq_len_iv.tighten_hi(unified_hi);
        inject_centroid_len_bound |= centroid_len_iv.tighten_lo(unified_lo);
        inject_centroid_len_bound |= centroid_len_iv.tighten_hi(unified_hi);

        for &v in &centroid_len_iv.not_eq {
            seq_len_iv.record_ne(v);
        }
        for &(lo, hi) in &centroid_len_iv.not_between {
            seq_len_iv.record_not_between(lo, hi);
        }
        for &v in &seq_len_iv.not_eq {
            centroid_len_iv.record_ne(v);
        }
        for &(lo, hi) in &seq_len_iv.not_between {
            centroid_len_iv.record_not_between(lo, hi);
        }
    }

    // Re-apply stored `!=` and `NOT BETWEEN` exclusions after all bounds and cross-field propagations.
    trim_u16_interval_exclusions(&mut seq_len_iv);
    trim_u16_interval_exclusions(&mut centroid_len_iv);
    trim_u32_interval_exclusions(&mut cluster_size_iv);

    if seq_len_iv.is_contradictory()
        || centroid_len_iv.is_contradictory()
        || cluster_size_iv.is_contradictory()
    {
        bump_rewrite(rewrites);
        return FilterExpr::Empty;
    }

    // 5. Consolidate multiple positive `SeqLen`, `CentroidLen`, or `ClusterSize` predicates when possible,
    // or inject tight inferred bounds (`INV-OPT-DOMAIN-BOUNDS`).
    let can_replace_seq_len_with_single_iv = seq_len_pred_count > 1
        && seq_len_iv.not_eq.is_empty()
        && seq_len_iv.not_between.is_empty()
        && kept_exprs.iter().all(|e| match e {
            FilterExpr::Pred(FieldPredicate::SeqLen(np)) => matches!(
                np,
                NumericPredicate::Compare {
                    op: CompOp::Eq | CompOp::Lt | CompOp::Le | CompOp::Gt | CompOp::Ge,
                    ..
                } | NumericPredicate::Between {
                    polarity: PredicatePolarity::Positive,
                    ..
                }
            ),
            _ => true,
        });

    if can_replace_seq_len_with_single_iv {
        bump_rewrite(rewrites);
        kept_exprs.retain(|e| !matches!(e, FilterExpr::Pred(FieldPredicate::SeqLen(_))));
        kept_exprs.push(FilterExpr::Pred(FieldPredicate::SeqLen(
            interval_to_u16_pred(seq_len_iv.lo, seq_len_iv.hi),
        )));
    } else if inject_seq_len_bound && (seq_len_iv.lo > 0 || seq_len_iv.hi < u16::MAX) {
        bump_rewrite(rewrites);
        kept_exprs.push(FilterExpr::Pred(FieldPredicate::SeqLen(
            interval_to_u16_pred(seq_len_iv.lo, seq_len_iv.hi),
        )));
    }

    let can_replace_centroid_len_with_single_iv = centroid_len_pred_count > 1
        && centroid_len_iv.not_eq.is_empty()
        && centroid_len_iv.not_between.is_empty()
        && kept_exprs.iter().all(|e| match e {
            FilterExpr::Pred(FieldPredicate::CentroidLen(np)) => matches!(
                np,
                NumericPredicate::Compare {
                    op: CompOp::Eq | CompOp::Lt | CompOp::Le | CompOp::Gt | CompOp::Ge,
                    ..
                } | NumericPredicate::Between {
                    polarity: PredicatePolarity::Positive,
                    ..
                }
            ),
            _ => true,
        });

    if can_replace_centroid_len_with_single_iv {
        bump_rewrite(rewrites);
        kept_exprs.retain(|e| !matches!(e, FilterExpr::Pred(FieldPredicate::CentroidLen(_))));
        kept_exprs.push(FilterExpr::Pred(FieldPredicate::CentroidLen(
            interval_to_u16_pred(centroid_len_iv.lo, centroid_len_iv.hi),
        )));
    } else if inject_centroid_len_bound && (centroid_len_iv.lo > 0 || centroid_len_iv.hi < u16::MAX)
    {
        bump_rewrite(rewrites);
        kept_exprs.push(FilterExpr::Pred(FieldPredicate::CentroidLen(
            interval_to_u16_pred(centroid_len_iv.lo, centroid_len_iv.hi),
        )));
    }

    let can_replace_cluster_size_with_single_iv = cluster_size_pred_count > 1
        && cluster_size_iv.not_eq.is_empty()
        && cluster_size_iv.not_between.is_empty()
        && kept_exprs.iter().all(|e| match e {
            FilterExpr::Pred(FieldPredicate::ClusterSize(np)) => matches!(
                np,
                NumericPredicate::Compare {
                    op: CompOp::Eq | CompOp::Lt | CompOp::Le | CompOp::Gt | CompOp::Ge,
                    ..
                } | NumericPredicate::Between {
                    polarity: PredicatePolarity::Positive,
                    ..
                }
            ),
            _ => true,
        });

    if can_replace_cluster_size_with_single_iv {
        bump_rewrite(rewrites);
        kept_exprs.retain(|e| !matches!(e, FilterExpr::Pred(FieldPredicate::ClusterSize(_))));
        kept_exprs.push(FilterExpr::Pred(FieldPredicate::ClusterSize(
            interval_to_u32_pred(cluster_size_iv.lo, cluster_size_iv.hi),
        )));
    }

    if seq_len_iv.lo > 0 || seq_len_iv.hi < u16::MAX {
        *out_len_bounds = Some((seq_len_iv.lo, seq_len_iv.hi));
    } else if centroid_len_iv.lo > 0 || centroid_len_iv.hi < u16::MAX {
        *out_len_bounds = Some((centroid_len_iv.lo, centroid_len_iv.hi));
    }

    match kept_exprs.len() {
        0 => FilterExpr::All,
        1 => kept_exprs.pop().unwrap_or(FilterExpr::All),
        _ => FilterExpr::And(kept_exprs),
    }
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

fn extract_branch_conjuncts(branch: &FilterExpr) -> Vec<FilterExpr> {
    match branch {
        FilterExpr::And(items) => items.clone(),
        other => vec![other.clone()],
    }
}

fn optimize_or(
    children: &[FilterExpr],
    mode: BiophysicsEvalMode,
    rewrites: &mut u16,
    out_len_bounds: &mut Option<(u16, u16)>,
) -> FilterExpr {
    let mut flat_raw = Vec::with_capacity(children.len());
    flatten_or_into(children, &mut flat_raw, rewrites);

    let mut branches = Vec::with_capacity(flat_raw.len());
    for c in flat_raw {
        let mut sub_bounds = None;
        let opt = optimize_node(&c, mode, rewrites, &mut sub_bounds);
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
        return branches.pop().unwrap_or(FilterExpr::Empty);
    }

    // Common-conjunct OR factoring: `(A AND B) OR (A AND C) -> A AND (B OR C)`
    let branch_conjuncts: Vec<Vec<FilterExpr>> =
        branches.iter().map(extract_branch_conjuncts).collect();
    if let Some(first_conjuncts) = branch_conjuncts.first() {
        let mut common = Vec::new();
        for cand in first_conjuncts {
            if branch_conjuncts[1..].iter().all(|b| b.contains(cand)) && !common.contains(cand) {
                common.push(cand.clone());
            }
        }
        if !common.is_empty() {
            bump_rewrite(rewrites);
            let mut stripped_branches = Vec::with_capacity(branch_conjuncts.len());
            for b in branch_conjuncts {
                let rem: Vec<FilterExpr> = b.into_iter().filter(|x| !common.contains(x)).collect();
                if rem.is_empty() {
                    // `(A) OR (A AND B) -> A`
                    return optimize_and(&common, mode, rewrites, out_len_bounds);
                }
                let rem_expr = if rem.len() == 1 {
                    rem.into_iter().next().unwrap_or(FilterExpr::All)
                } else {
                    FilterExpr::And(rem)
                };
                stripped_branches.push(rem_expr);
            }
            let factored_or = FilterExpr::Or(stripped_branches);
            common.push(factored_or);
            return optimize_and(&common, mode, rewrites, out_len_bounds);
        }
    }

    // Sort OR branches by ascending max_cost_tier so cheaper branches run first and populate
    // the residual candidate mask before expensive branches run.
    branches.sort_by_key(FilterExpr::max_cost_tier);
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
            "len <= 10 AND motif = 'C-x(2,4)-C-x(12)-H-x(3,5)-H'",
            "is_centroid = true AND pct_id < 90",
            "hinge_residues >= 5 AND conformations = 1",
            "hinge_rmsd >= 2.0 AND conformations < 2",
            "pi > 14.5",
            "gravy > 5.0",
            "seq_entropy > 4.5",
        ] {
            let expr = FilterExpr::parse(q).unwrap_or_else(|e| panic!("parse '{q}': {e}"));
            let plan = optimize_filter_expr(&expr, BiophysicsEvalMode::ExactMember);
            assert!(
                plan.short_circuited_empty && plan.expr.is_empty(),
                "expected '{q}' to optimize to Empty, got {:?}",
                plan.expr
            );
        }

        // Nullable/partial 3D metrics like `resolution >= 0.01` must NOT be elided to `has_3d = true`
        // because computational models in `.p3d` have `resolution_hundredths == 0` and return false.
        let res_expr = FilterExpr::parse("resolution >= 0.01").unwrap();
        let res_plan = optimize_filter_expr(&res_expr, BiophysicsEvalMode::ExactMember);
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
        let plan = optimize_filter_expr(&expr, BiophysicsEvalMode::ExactMember);
        assert!(!plan.short_circuited_empty);
        assert_eq!(plan.inferred_len_bounds, Some((200, 400)));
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
    fn test_optimizer_asymmetric_de_morgan_and_totality_guard() {
        // NOT (A OR B) -> (NOT A) AND (NOT B) with total leaf inversion on `len` and `has_3d`
        let expr = FilterExpr::parse("NOT (len < 100 OR has_3d = false)").unwrap();
        let plan = optimize_filter_expr(&expr, BiophysicsEvalMode::ExactMember);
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
        let plan_not_and = optimize_filter_expr(&expr_not_and, BiophysicsEvalMode::CentroidFast);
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
            let p = optimize_filter_expr(&e, BiophysicsEvalMode::ExactMember);
            assert!(
                matches!(p.expr, FilterExpr::Not(_)),
                "expected '{non_total}' to preserve outer FilterExpr::Not, got {:?}",
                p.expr
            );
        }
    }

    #[test]
    fn test_optimizer_mode_aware_mw_and_or_factoring() {
        let mw_expr = FilterExpr::parse("mw BETWEEN 20000 AND 30000").unwrap();
        let exact_plan = optimize_filter_expr(&mw_expr, BiophysicsEvalMode::ExactMember);
        let centroid_plan = optimize_filter_expr(&mw_expr, BiophysicsEvalMode::CentroidFast);

        // In ExactMember mode, `mw` injects `SeqLen`; in CentroidFast mode, `mw` injects `CentroidLen`.
        let FilterExpr::And(exact_items) = exact_plan.expr else {
            panic!("expected And in exact_plan");
        };
        assert!(
            exact_items
                .iter()
                .any(|e| matches!(e, FilterExpr::Pred(FieldPredicate::SeqLen(_))))
        );
        let FilterExpr::And(centroid_items) = centroid_plan.expr else {
            panic!("expected And in centroid_plan");
        };
        assert!(
            centroid_items
                .iter()
                .any(|e| matches!(e, FilterExpr::Pred(FieldPredicate::CentroidLen(_))))
        );

        // Common-conjunct OR factoring: `(tax_id = 9606 AND len >= 100) OR (tax_id = 9606 AND len <= 50)`
        let or_expr =
            FilterExpr::parse("(tax_id = 9606 AND len >= 100) OR (tax_id = 9606 AND len <= 50)")
                .unwrap();
        let factored = optimize_filter_expr(&or_expr, BiophysicsEvalMode::ExactMember);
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
    }
}
