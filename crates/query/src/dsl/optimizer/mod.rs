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

mod conjunction;
mod disjunction;
pub(crate) mod domains;

#[cfg(test)]
mod tests;

use pvault_core::types::SeqLenInterval;

use super::ast::{FieldPredicate, FilterExpr};
use conjunction::optimize_and;
use disjunction::optimize_or;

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

/// Optimizes `expr` into an [`OptimizedFilterPlan`] using conservative vault-agnostic rules
/// (sound on both predicted and curated Swiss-Prot `FT SIGNAL` vaults).
#[must_use]
pub fn optimize_filter_expr(expr: &FilterExpr) -> OptimizedFilterPlan {
    optimize_filter_expr_with_curated_sp(expr, true)
}

/// Optimizes `expr` into an [`OptimizedFilterPlan`], parameterized by whether the target vault
/// carries curated Swiss-Prot `FT SIGNAL` annotations (`VAULT_FLAG_CURATED_SIGNAL_PEPTIDE`).
#[must_use]
pub fn optimize_filter_expr_with_curated_sp(
    expr: &FilterExpr,
    curated_sp: bool,
) -> OptimizedFilterPlan {
    let mut rewrites = 0u16;
    let mut top_len_bounds: Option<SeqLenInterval> = None;
    let optimized = optimize_node(expr, curated_sp, &mut rewrites, &mut top_len_bounds);
    let short_circuited_empty = optimized.is_empty();
    OptimizedFilterPlan {
        expr: optimized,
        short_circuited_empty,
        inferred_len_bounds: top_len_bounds,
        applied_rewrites: rewrites,
    }
}

pub(super) fn bump_rewrite(rewrites: &mut u16) {
    *rewrites = rewrites.saturating_add(1);
}

pub(super) fn optimize_node(
    expr: &FilterExpr,
    curated_sp: bool,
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
        FilterExpr::Pred(pred) => optimize_single_pred(pred, curated_sp, rewrites, out_len_bounds),
        FilterExpr::ClustersOf(inner) => {
            let mut inner_bounds = None;
            let opt_inner = optimize_node(inner, curated_sp, rewrites, &mut inner_bounds);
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
        FilterExpr::Chain(inner) => {
            // Existential over joined .p3d chains (`INV-DSL-EXISTENTIAL-OPT-1`):
            // never leak inner length/biophys bounds across scope, and `Chain(All)` == `has_3d = true` (NOT `All`).
            let mut inner_bounds = None;
            let opt_inner = optimize_node(inner, curated_sp, rewrites, &mut inner_bounds);
            match opt_inner {
                FilterExpr::Empty => {
                    bump_rewrite(rewrites);
                    FilterExpr::Empty
                }
                FilterExpr::All => {
                    bump_rewrite(rewrites);
                    FilterExpr::Pred(FieldPredicate::Has3d(
                        super::ast::ConformationFilter::With3dEnsemble,
                    ))
                }
                other => FilterExpr::Chain(Box::new(other)),
            }
        }
        FilterExpr::Protein(inner) => {
            // Existential over joined protein records (`INV-DSL-EXISTENTIAL-OPT-1`):
            // `Protein(All)` is false on unjoined orphan .p3d chains so it must NOT rewrite to `All`.
            let mut inner_bounds = None;
            let opt_inner = optimize_node(inner, curated_sp, rewrites, &mut inner_bounds);
            match opt_inner {
                FilterExpr::Empty => {
                    bump_rewrite(rewrites);
                    FilterExpr::Empty
                }
                other => FilterExpr::Protein(Box::new(other)),
            }
        }
        FilterExpr::Not(inner) => optimize_not(inner, curated_sp, rewrites, out_len_bounds),
        FilterExpr::And(children) => optimize_and(children, curated_sp, rewrites, out_len_bounds),
        FilterExpr::Or(children) => optimize_or(children, curated_sp, rewrites, out_len_bounds),
    }
}

fn optimize_not(
    inner: &FilterExpr,
    curated_sp: bool,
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
            optimize_node(double_inner, curated_sp, rewrites, out_len_bounds)
        }
        FilterExpr::Or(branches) => {
            // Asymmetric De Morgan: NOT (A OR B) -> (NOT A) AND (NOT B)
            bump_rewrite(rewrites);
            let negated_branches: Vec<FilterExpr> = branches
                .iter()
                .map(|b| FilterExpr::Not(Box::new(b.clone())))
                .collect();
            optimize_and(&negated_branches, curated_sp, rewrites, out_len_bounds)
        }
        FilterExpr::And(conjuncts) => {
            // Preserve multi-conjunct NOT (A AND B) so fused AND passes prune first!
            let mut inner_bounds = None;
            let opt_and = optimize_and(conjuncts, curated_sp, rewrites, &mut inner_bounds);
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
                        optimize_single_pred(&inv, curated_sp, rewrites, out_len_bounds)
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
                optimize_single_pred(&inv, curated_sp, rewrites, out_len_bounds)
            } else {
                let mut inner_bounds = None;
                let opt_p = optimize_single_pred(p, curated_sp, rewrites, &mut inner_bounds);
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
            let opt_inner = optimize_node(other, curated_sp, rewrites, &mut inner_bounds);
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
                        optimize_single_pred(&inv, curated_sp, rewrites, out_len_bounds)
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
    curated_sp: bool,
    rewrites: &mut u16,
    out_len_bounds: &mut Option<SeqLenInterval>,
) -> FilterExpr {
    // When evaluating a single standalone predicate, treat it as a 1-element AND group so all
    // domain bounds and tautology/contradiction rules apply uniformly.
    optimize_and(
        std::slice::from_ref(&FilterExpr::Pred(pred.clone())),
        curated_sp,
        rewrites,
        out_len_bounds,
    )
}
