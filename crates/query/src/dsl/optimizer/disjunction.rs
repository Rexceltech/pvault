//! Disjunctive (`OR`) flattening, common-conjunct factoring, and `IN`/interval coalescing.

use pvault_core::types::SeqLenInterval;

use super::conjunction::optimize_and;
use super::domains::{
    DiscreteInterval, interval_to_u16_pred, is_positive_interval_pred, tighten_interval,
};
use super::{OptimizerConfig, bump_rewrite, optimize_node};
use crate::dsl::ast::{
    BoundKind, CompOp, EffectiveF32Interval, ExactLiteral, FieldPredicate, FilterExpr,
    MAX_EXPR_NODES, NumericPredicate, PositiveCompOp, PositiveNumericPredicate, PredicatePolarity,
    RangeBound, StringMatchPredicate,
};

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
        // Scope-changing existential operators (`Chain`, `Protein`, `ClustersOf`) are strictly
        // opaque leaf atoms during OR common-conjunct extraction: never inspect or hoist inner
        // conjuncts across chain/protein/cluster scope boundaries (`INV-DSL-EXISTENTIAL-OPT-1`).
        FilterExpr::Chain(_) | FilterExpr::Protein(_) | FilterExpr::ClustersOf(_) => {
            out.push(branch.clone());
        }
        other => out.push(other.clone()),
    }
}

fn contains_scope_operator(expr: &FilterExpr) -> bool {
    match expr {
        FilterExpr::Chain(_) | FilterExpr::Protein(_) | FilterExpr::ClustersOf(_) => true,
        FilterExpr::Not(inner) => contains_scope_operator(inner),
        FilterExpr::And(items) | FilterExpr::Or(items) => items.iter().any(contains_scope_operator),
        _ => false,
    }
}

/// Closed 2-variant phase selector for [`try_factor_common_or_conjuncts`] preventing
/// post-optimization `mw -> len` synthesis/factoring ping-pong loops (`Option<OrFactorPhase>` == 1 B).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum OrFactorPhase {
    PreBranchOpt = 1,
    PostBranchOpt = 2,
}

const _: () = assert!(core::mem::size_of::<Option<OrFactorPhase>>() == 1);

fn combine_factored_common_and_or(
    common: &[FilterExpr],
    stripped_branches: Vec<FilterExpr>,
    cfg: OptimizerConfig,
    rewrites: &mut u16,
    out_len_bounds: &mut Option<SeqLenInterval>,
) -> FilterExpr {
    let common_opt = optimize_and(common, cfg, rewrites, out_len_bounds);
    let or_expr = FilterExpr::Or(stripped_branches);
    match common_opt {
        FilterExpr::Empty => FilterExpr::Empty,
        FilterExpr::All => or_expr,
        FilterExpr::And(mut items) => {
            items.push(or_expr);
            FilterExpr::And(items)
        }
        other => FilterExpr::And(vec![other, or_expr]),
    }
}

fn try_factor_common_or_conjuncts(
    branches: &[FilterExpr],
    phase: OrFactorPhase,
    cfg: OptimizerConfig,
    rewrites: &mut u16,
    out_len_bounds: &mut Option<SeqLenInterval>,
) -> Option<FilterExpr> {
    if branches.len() < 2 || branches.iter().any(contains_scope_operator) {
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
            return Some(optimize_and(&common, cfg, rewrites, out_len_bounds));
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
    if phase == OrFactorPhase::PostBranchOpt && stripped_branches.len() > 1 {
        coalesce_or_branches(&mut stripped_branches, rewrites);
    }
    if stripped_branches.len() == 1 {
        if let Some(only) = stripped_branches.pop() {
            common.push(only);
        }
        return Some(optimize_and(&common, cfg, rewrites, out_len_bounds));
    }
    if phase == OrFactorPhase::PostBranchOpt {
        // Post-optimization branches were already normalized; do NOT re-enter `optimize_or` on
        // `stripped_branches`, which would re-synthesize stripped cross-tier bounds (e.g. `mw -> len`)
        // and recurse infinitely.
        stripped_branches.sort_by_key(|b| (b.max_cost_tier(), b.contains_prosite_motif()));
        return Some(combine_factored_common_and_or(
            &common,
            stripped_branches,
            cfg,
            rewrites,
            out_len_bounds,
        ));
    }
    common.push(FilterExpr::Or(stripped_branches));
    Some(optimize_and(&common, cfg, rewrites, out_len_bounds))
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
struct CoalesceF32Entry {
    raw_lo: RangeBound<f32>,
    raw_hi: RangeBound<f32>,
    eff: EffectiveF32Interval,
}

impl CoalesceF32Entry {
    fn from_pred(np: &NumericPredicate<f32>) -> Option<Self> {
        if np.is_negated() {
            return None;
        }
        let eff = np.pred.effective_f32_interval()?;
        let (raw_lo, raw_hi) = match &np.pred {
            PositiveNumericPredicate::Compare { op, val } => match op {
                PositiveCompOp::Eq => (RangeBound::included(*val), RangeBound::included(*val)),
                PositiveCompOp::Ge => (
                    RangeBound::included(*val),
                    RangeBound::excluded(f32::INFINITY),
                ),
                PositiveCompOp::Gt => (
                    RangeBound::excluded(*val),
                    RangeBound::excluded(f32::INFINITY),
                ),
                PositiveCompOp::Le => (
                    RangeBound::excluded(f32::NEG_INFINITY),
                    RangeBound::included(*val),
                ),
                PositiveCompOp::Lt => (
                    RangeBound::excluded(f32::NEG_INFINITY),
                    RangeBound::excluded(*val),
                ),
            },
            PositiveNumericPredicate::Interval { lo, hi } => (*lo, *hi),
            PositiveNumericPredicate::InSet { .. } => return None,
        };
        Some(Self {
            raw_lo,
            raw_hi,
            eff,
        })
    }

    /// Merges two entries iff their [`EffectiveF32Interval`]s overlap/touch AND the reconstructed
    /// predicate produces a bit-exact identical [`EffectiveF32Interval`] (`INV-DSL-F32-EPS-UNIFIED-4`).
    fn try_merge(self, next: Self) -> Option<Self> {
        let eff_union = self.eff.union_if_contiguous(next.eff)?;
        let raw_lo = if next.eff.lo.value < self.eff.lo.value {
            next.raw_lo
        } else if next.eff.lo.value > self.eff.lo.value {
            self.raw_lo
        } else if self.raw_lo.is_included() || next.raw_lo.is_included() {
            if self.raw_lo.value <= next.raw_lo.value {
                RangeBound::included(self.raw_lo.value)
            } else {
                RangeBound::included(next.raw_lo.value)
            }
        } else if self.raw_lo.value <= next.raw_lo.value {
            self.raw_lo
        } else {
            next.raw_lo
        };
        let raw_hi = if next.eff.hi.value > self.eff.hi.value {
            next.raw_hi
        } else if next.eff.hi.value < self.eff.hi.value {
            self.raw_hi
        } else if self.raw_hi.is_included() || next.raw_hi.is_included() {
            if self.raw_hi.value >= next.raw_hi.value {
                RangeBound::included(self.raw_hi.value)
            } else {
                RangeBound::included(next.raw_hi.value)
            }
        } else if self.raw_hi.value >= next.raw_hi.value {
            self.raw_hi
        } else {
            next.raw_hi
        };
        let merged = Self {
            raw_lo,
            raw_hi,
            eff: eff_union,
        };
        let cand_pred = merged.to_pred()?;
        (cand_pred.pred.effective_f32_interval() == Some(eff_union)).then_some(merged)
    }

    fn to_pred(self) -> Option<NumericPredicate<f32>> {
        if self.raw_lo.value.is_infinite()
            && self.raw_lo.value.is_sign_negative()
            && self.raw_hi.value.is_finite()
        {
            return Some(NumericPredicate::positive(
                PositiveNumericPredicate::Compare {
                    op: if self.raw_hi.is_included() {
                        PositiveCompOp::Le
                    } else {
                        PositiveCompOp::Lt
                    },
                    val: self.raw_hi.value,
                },
            ));
        }
        if self.raw_hi.value.is_infinite()
            && self.raw_hi.value.is_sign_positive()
            && self.raw_lo.value.is_finite()
        {
            return Some(NumericPredicate::positive(
                PositiveNumericPredicate::Compare {
                    op: if self.raw_lo.is_included() {
                        PositiveCompOp::Ge
                    } else {
                        PositiveCompOp::Gt
                    },
                    val: self.raw_lo.value,
                },
            ));
        }
        if self.raw_lo.value.is_finite() && self.raw_hi.value.is_finite() {
            if matches!(
                self.raw_lo.value.partial_cmp(&self.raw_hi.value),
                Some(core::cmp::Ordering::Equal)
            ) && matches!(self.raw_lo.kind, BoundKind::Included)
                && matches!(self.raw_hi.kind, BoundKind::Included)
            {
                return Some(NumericPredicate::compare(CompOp::Eq, self.raw_lo.value));
            }
            return Some(NumericPredicate::interval(
                self.raw_lo,
                self.raw_hi,
                PredicatePolarity::Positive,
            ));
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
        if np.is_negated() {
            continue;
        }
        match &np.pred {
            PositiveNumericPredicate::Compare {
                op: PositiveCompOp::Eq,
                val,
            } => {
                indices.push(idx);
                vals.push(*val);
            }
            PositiveNumericPredicate::InSet { values } => {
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
        wrap(NumericPredicate::compare(CompOp::Eq, vals[0]))
    } else {
        wrap(NumericPredicate::in_set(vals, PredicatePolarity::Positive))
    };
    let first_idx = indices[0];
    items[first_idx] = replacement;
    for &idx in indices[1..].iter().rev() {
        items.remove(idx);
    }
}

fn coalesce_positive_string_set(
    items: &mut Vec<FilterExpr>,
    is_ec: bool,
    extract: impl Fn(&FilterExpr) -> Option<&StringMatchPredicate>,
    wrap: impl Fn(StringMatchPredicate) -> FilterExpr,
    rewrites: &mut u16,
) {
    let mut indices = Vec::new();
    let mut vals: Vec<ExactLiteral> = Vec::new();
    for (idx, expr) in items.iter().enumerate() {
        let Some(sp) = extract(expr) else {
            continue;
        };
        match sp {
            StringMatchPredicate::Exact {
                pattern,
                polarity: PredicatePolarity::Positive,
            } => {
                let lit_opt = if is_ec {
                    ExactLiteral::try_new_ec(pattern.clone())
                } else {
                    ExactLiteral::try_new(pattern.clone())
                };
                let Some(lit) = lit_opt else {
                    continue;
                };
                indices.push(idx);
                if !vals
                    .iter()
                    .any(|v| v.as_str().eq_ignore_ascii_case(lit.as_str()))
                {
                    vals.push(lit);
                }
            }
            StringMatchPredicate::InSet {
                values,
                polarity: PredicatePolarity::Positive,
            } => {
                indices.push(idx);
                for pat in values {
                    if !vals
                        .iter()
                        .any(|v| v.as_str().eq_ignore_ascii_case(pat.as_str()))
                    {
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
            pattern: vals
                .into_iter()
                .next()
                .map_or_else(String::new, ExactLiteral::into_inner),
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
    let mut ivs: Vec<CoalesceF32Entry> = Vec::new();
    for (idx, expr) in items.iter().enumerate() {
        if let Some(np) = extract(expr)
            && let Some(iv) = CoalesceF32Entry::from_pred(np)
        {
            indices.push(idx);
            ivs.push(iv);
        }
    }
    if indices.len() < 2 {
        return;
    }
    ivs.sort_by(|a, b| {
        a.eff
            .lo
            .value
            .total_cmp(&b.eff.lo.value)
            .then_with(|| b.eff.lo.is_included().cmp(&a.eff.lo.is_included()))
    });
    let mut merged: Vec<CoalesceF32Entry> = Vec::with_capacity(ivs.len());
    for iv in ivs {
        if let Some(last) = merged.last_mut()
            && let Some(combined) = last.try_merge(iv)
        {
            *last = combined;
            continue;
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
    coalesce_positive_string_set(
        branches,
        false,
        |e| match e {
            FilterExpr::Pred(FieldPredicate::Accession(sp)) => Some(sp),
            _ => None,
        },
        |sp| FilterExpr::Pred(FieldPredicate::Accession(sp)),
        rewrites,
    );
    coalesce_positive_string_set(
        branches,
        false,
        |e| match e {
            FilterExpr::Pred(FieldPredicate::FamilyName(sp)) => Some(sp),
            _ => None,
        },
        |sp| FilterExpr::Pred(FieldPredicate::FamilyName(sp)),
        rewrites,
    );
    coalesce_positive_string_set(
        branches,
        false,
        |e| match e {
            FilterExpr::Pred(FieldPredicate::Gene(sp)) => Some(sp),
            _ => None,
        },
        |sp| FilterExpr::Pred(FieldPredicate::Gene(sp)),
        rewrites,
    );
    coalesce_positive_string_set(
        branches,
        true,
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

fn try_hoist_or_seq_len_hull(
    branches: &mut Vec<FilterExpr>,
    rewrites: &mut u16,
    out_len_bounds: &mut Option<SeqLenInterval>,
) -> Option<FilterExpr> {
    if !branches
        .iter()
        .all(|b| branch_seq_len_interval(b).is_some())
    {
        return None;
    }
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
            let mut sorted_branches: Vec<FilterExpr> = branches
                .drain(..)
                .map(|b| strip_exact_conjunct_if_redundant(b, &hull_pred))
                .collect();
            sorted_branches.sort_by_key(|b| (b.max_cost_tier(), b.contains_prosite_motif()));
            return Some(FilterExpr::And(vec![
                hull_pred,
                FilterExpr::Or(sorted_branches),
            ]));
        }
    }
    None
}

pub(super) fn optimize_or(
    children: &[FilterExpr],
    cfg: OptimizerConfig,
    rewrites: &mut u16,
    out_len_bounds: &mut Option<SeqLenInterval>,
) -> FilterExpr {
    let mut flat_raw = Vec::with_capacity(children.len());
    flatten_or_into(children, &mut flat_raw, rewrites);

    // Pre-optimization common-conjunct OR factoring (`INV-OPT-OR-COMMON-FACTOR`):
    // Extracts identical conjuncts across OR branches before branch-local cross-tier absorption
    // (such as `mw -> len` interval tightening or `is_centroid -> pct_id` elision) mutates them.
    // Disabled under `ProteinScope` so OR factoring never alters chain-constant atom boundaries
    // (`INV-P3D-PROTEIN-AUTHORITY-6`).
    if !cfg.is_protein_scope()
        && let Some(factored) = try_factor_common_or_conjuncts(
            &flat_raw,
            OrFactorPhase::PreBranchOpt,
            cfg,
            rewrites,
            out_len_bounds,
        )
    {
        return factored;
    }

    let mut branches = Vec::with_capacity(flat_raw.len());
    for c in flat_raw {
        let mut sub_bounds = None;
        let opt = optimize_node(&c, cfg, rewrites, &mut sub_bounds);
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
        if !cfg.is_protein_scope() {
            *out_len_bounds = branch_seq_len_interval(&single);
        }
        return single;
    }

    // Post-optimization common-conjunct OR factoring: `(A AND B) OR (A AND C) -> A AND (B OR C)`
    // Catches conjuncts that became syntactically identical after branch-local normalization
    // (e.g., `has_3d = true` or merged `len BETWEEN lo AND hi`).
    if !cfg.is_protein_scope()
        && let Some(factored) = try_factor_common_or_conjuncts(
            &branches,
            OrFactorPhase::PostBranchOpt,
            cfg,
            rewrites,
            out_len_bounds,
        )
    {
        return factored;
    }

    // Disjunctive OR-to-IN and overlapping interval coalescing (`INV-OPT-OR-COALESCE-EQUIV`):
    coalesce_or_branches(&mut branches, rewrites);
    if branches.len() == 1 {
        let single = branches.pop().unwrap_or(FilterExpr::Empty);
        if !cfg.is_protein_scope() {
            *out_len_bounds = branch_seq_len_interval(&single);
        }
        return single;
    }

    // Disjunctive `SeqLenInterval` bounding-hull hoisting: when every OR branch constrains
    // `seq_len` to `[lo_i, hi_i]`, hoist the union hull `[min_i lo_i, max_i hi_i]` into an
    // outer `And` conjunct so `FusedAndPlan` Pass 0/Pass 2 prunes sequences outside the hull once.
    if !cfg.is_protein_scope()
        && let Some(hoisted) = try_hoist_or_seq_len_hull(&mut branches, rewrites, out_len_bounds)
    {
        return hoisted;
    }

    // Sort OR branches by ascending `(max_cost_tier, contains_prosite_motif)` so cheaper branches
    // run first and populate the residual candidate mask before expensive branches run.
    branches.sort_by_key(|b| (b.max_cost_tier(), b.contains_prosite_motif()));
    FilterExpr::Or(branches)
}
