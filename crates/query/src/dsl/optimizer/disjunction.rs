//! Disjunctive (`OR`) flattening, common-conjunct factoring, and `IN`/interval coalescing.

use pvault_core::types::SeqLenInterval;

use super::conjunction::optimize_and;
use super::domains::{
    DiscreteInterval, interval_to_u16_pred, is_positive_interval_pred, tighten_interval,
};
use super::{bump_rewrite, optimize_node};
use crate::dsl::ast::{
    CompOp, FieldPredicate, FilterExpr, MAX_EXPR_NODES, NumericPredicate, PredicatePolarity,
    StringMatchPredicate,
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

fn try_factor_common_or_conjuncts(
    branches: &[FilterExpr],
    curated_sp: bool,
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
            return Some(optimize_and(&common, curated_sp, rewrites, out_len_bounds));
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
    Some(optimize_and(&common, curated_sp, rewrites, out_len_bounds))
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

pub(super) fn optimize_or(
    children: &[FilterExpr],
    curated_sp: bool,
    rewrites: &mut u16,
    out_len_bounds: &mut Option<SeqLenInterval>,
) -> FilterExpr {
    let mut flat_raw = Vec::with_capacity(children.len());
    flatten_or_into(children, &mut flat_raw, rewrites);

    // Pre-optimization common-conjunct OR factoring (`INV-OPT-OR-COMMON-FACTOR`):
    // Extracts identical conjuncts across OR branches before branch-local cross-tier absorption
    // (such as `mw -> len` interval tightening or `is_centroid -> pct_id` elision) mutates them.
    if let Some(factored) =
        try_factor_common_or_conjuncts(&flat_raw, curated_sp, rewrites, out_len_bounds)
    {
        return factored;
    }

    let mut branches = Vec::with_capacity(flat_raw.len());
    for c in flat_raw {
        let mut sub_bounds = None;
        let opt = optimize_node(&c, curated_sp, rewrites, &mut sub_bounds);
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
    if let Some(factored) =
        try_factor_common_or_conjuncts(&branches, curated_sp, rewrites, out_len_bounds)
    {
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
