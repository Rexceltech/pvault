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

pub(crate) mod abs;
mod conjunction;
mod disjunction;
pub(crate) mod domains;

#[cfg(test)]
mod tests;

use pvault_core::types::SeqLenInterval;

use super::ast::{FieldPredicate, FilterExpr, FilterFloatPrecision};
use conjunction::optimize_and;
use disjunction::optimize_or;

/// Evaluation universe scope for the algebraic optimizer (`Option<OptimizerUniverseScope>` is 1 byte,
/// `INV-P3D-CHAIN-EXPLAIN-AND-ARCH-5`, `INV-P3D-PROTEIN-AUTHORITY-6`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum OptimizerUniverseScope {
    /// Single `.pvault` sequence row universe where all fields are `1:1` per row.
    #[default]
    VaultSeq = 1,
    /// `.p3d` structural chain universe where relational `.pvault` fields join `1:N` across sibling rows.
    P3dChain = 2,
    /// Inside `FROM structures` `protein(...)` where the universe is strictly `full_length_scope`
    /// (`FullLengthProtein`-owned chains only, excluding orphans and `DomainSlice`-only chains),
    /// full-length rows may join chimeric `M:1`, and domain-layer fields are orthogonal/multi-valued.
    ProteinScope = 3,
    /// Strictly inside `chain(...)` where every candidate is a `.p3d` chain (`conformations >= 1`)
    /// and `has_3d` / relational vault fields are syntactically disallowed (`INV-DSL-SCOPE-STATIC-1`).
    ChainScope = 4,
}

const _: () = assert!(core::mem::size_of::<Option<OptimizerUniverseScope>>() == 1);

/// Cohesive `Copy` optimizer configuration parameter struct (`INV-P3D-CHAIN-EXPLAIN-AND-ARCH-5`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct OptimizerConfig {
    pub curated_sp: bool,
    pub float_precision: FilterFloatPrecision,
    pub scope: OptimizerUniverseScope,
}

impl OptimizerConfig {
    /// Conservative vault-agnostic default (`curated_sp = true`, `Quantized`, `VaultSeq`).
    #[inline]
    #[must_use]
    pub const fn vault_default() -> Self {
        Self {
            curated_sp: true,
            float_precision: FilterFloatPrecision::Quantized,
            scope: OptimizerUniverseScope::VaultSeq,
        }
    }

    /// Optimizer configuration for a `.pvault` sequence vault with explicit SP & float-precision flags.
    #[inline]
    #[must_use]
    pub const fn for_vault(curated_sp: bool, float_precision: FilterFloatPrecision) -> Self {
        Self {
            curated_sp,
            float_precision,
            scope: OptimizerUniverseScope::VaultSeq,
        }
    }

    /// Optimizer configuration for `FROM structures` (`.p3d` chain universe with `1:N` relational isolation).
    #[inline]
    #[must_use]
    pub const fn for_p3d_chain(float_precision: FilterFloatPrecision) -> Self {
        Self {
            curated_sp: true,
            float_precision,
            scope: OptimizerUniverseScope::P3dChain,
        }
    }

    /// Returns a copy with `scope` overridden.
    #[inline]
    #[must_use]
    pub const fn with_scope(mut self, scope: OptimizerUniverseScope) -> Self {
        self.scope = scope;
        self
    }

    #[inline]
    pub(super) const fn is_p3d_chain(self) -> bool {
        matches!(
            self.scope,
            OptimizerUniverseScope::P3dChain | OptimizerUniverseScope::ChainScope
        )
    }

    #[inline]
    pub(super) const fn is_protein_scope(self) -> bool {
        matches!(self.scope, OptimizerUniverseScope::ProteinScope)
    }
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

/// Optimizes `expr` into an [`OptimizedFilterPlan`] using conservative vault-agnostic rules
/// (sound on both predicted and curated Swiss-Prot `FT SIGNAL` vaults in default `Quantized` mode).
#[must_use]
pub fn optimize_filter_expr(expr: &FilterExpr) -> OptimizedFilterPlan {
    optimize_filter_expr_with_config(expr, OptimizerConfig::vault_default())
}

/// Optimizes `expr` into an [`OptimizedFilterPlan`] under an explicit [`OptimizerConfig`].
#[must_use]
pub fn optimize_filter_expr_with_config(
    expr: &FilterExpr,
    cfg: OptimizerConfig,
) -> OptimizedFilterPlan {
    let mut rewrites = 0u16;
    let mut top_len_bounds: Option<SeqLenInterval> = None;
    let optimized = optimize_node(expr, cfg, &mut rewrites, &mut top_len_bounds);
    let short_circuited_empty = optimized.is_empty();
    OptimizedFilterPlan {
        expr: optimized,
        short_circuited_empty,
        inferred_len_bounds: top_len_bounds,
        applied_rewrites: rewrites,
    }
}

/// Optimizes `expr` into an [`OptimizedFilterPlan`], parameterized by whether the target vault
/// carries curated Swiss-Prot `FT SIGNAL` annotations (`VAULT_FLAG_CURATED_SIGNAL_PEPTIDE`).
#[must_use]
pub fn optimize_filter_expr_with_curated_sp(
    expr: &FilterExpr,
    curated_sp: bool,
) -> OptimizedFilterPlan {
    optimize_filter_expr_with_config(
        expr,
        OptimizerConfig::for_vault(curated_sp, FilterFloatPrecision::Quantized),
    )
}

pub(super) fn bump_rewrite(rewrites: &mut u16) {
    *rewrites = rewrites.saturating_add(1);
}

#[inline]
fn try_invert_pred_in_cfg(pred: &FieldPredicate, cfg: OptimizerConfig) -> Option<FieldPredicate> {
    if cfg.is_protein_scope() {
        return None;
    }
    if cfg.is_p3d_chain() && !pred.is_p3d_chain_native_total() {
        return None;
    }
    pred.try_invert_total()
}

pub(super) fn optimize_node(
    expr: &FilterExpr,
    cfg: OptimizerConfig,
    rewrites: &mut u16,
    out_len_bounds: &mut Option<SeqLenInterval>,
) -> FilterExpr {
    match expr {
        FilterExpr::All => FilterExpr::All,
        FilterExpr::Empty => FilterExpr::Empty,
        FilterExpr::Handle(h) => FilterExpr::Handle(h.clone()),
        FilterExpr::Bitmap(sb) => {
            let safe_to_fold_empty = matches!(
                (cfg.scope, sb),
                (
                    OptimizerUniverseScope::VaultSeq,
                    super::ast::ScopedBitmap::VaultSeqs { vault: None, .. },
                ) | (
                    OptimizerUniverseScope::P3dChain | OptimizerUniverseScope::ChainScope,
                    super::ast::ScopedBitmap::P3dChains { .. },
                )
            );
            if sb.is_empty() && safe_to_fold_empty {
                bump_rewrite(rewrites);
                FilterExpr::Empty
            } else {
                FilterExpr::Bitmap(sb.clone())
            }
        }
        FilterExpr::Pred(pred) => optimize_single_pred(pred, cfg, rewrites, out_len_bounds),
        FilterExpr::Abs(abs) => {
            bump_rewrite(rewrites);
            let lowered = abs::lower_abs_predicate(abs, cfg.scope);
            optimize_node(&lowered, cfg, rewrites, out_len_bounds)
        }
        FilterExpr::ClustersOf(inner) => {
            let mut inner_bounds = None;
            let opt_inner = optimize_node(inner, cfg, rewrites, &mut inner_bounds);
            match opt_inner {
                FilterExpr::All if !cfg.is_p3d_chain() && !cfg.is_protein_scope() => {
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
            // Inside `chain(...)`, every predicate evaluates 1:1 on a single `.p3d` chain (`ChainScope`).
            let mut inner_bounds = None;
            let opt_inner = optimize_node(
                inner,
                cfg.with_scope(OptimizerUniverseScope::ChainScope),
                rewrites,
                &mut inner_bounds,
            );
            match opt_inner {
                FilterExpr::Empty => {
                    bump_rewrite(rewrites);
                    FilterExpr::Empty
                }
                FilterExpr::All => {
                    bump_rewrite(rewrites);
                    FilterExpr::Pred(FieldPredicate::Has3d(super::ast::Polarized::positive(
                        super::ast::ConformationFilter::With3dEnsemble,
                    )))
                }
                other => FilterExpr::Chain(Box::new(other)),
            }
        }
        FilterExpr::Protein(inner) => {
            // Existential over authoritative `FullLengthProtein` records (`INV-DSL-EXISTENTIAL-OPT-1`,
            // `INV-P3D-PROTEIN-AUTHORITY-6`): `Protein(All)` evaluates to `full_length_scope`
            // (excluding both orphan and `DomainSlice`-only chains), while chimeric M:1 rows and
            // orthogonal multi-valued domain-layer fields require `ProteinScope` guards.
            let mut inner_bounds = None;
            let opt_inner = optimize_node(
                inner,
                cfg.with_scope(OptimizerUniverseScope::ProteinScope),
                rewrites,
                &mut inner_bounds,
            );
            match opt_inner {
                FilterExpr::Empty => {
                    bump_rewrite(rewrites);
                    FilterExpr::Empty
                }
                other => FilterExpr::Protein(Box::new(other)),
            }
        }
        FilterExpr::Not(inner) => optimize_not(inner, cfg, rewrites, out_len_bounds),
        FilterExpr::And(children) => optimize_and(children, cfg, rewrites, out_len_bounds),
        FilterExpr::Or(children) => optimize_or(children, cfg, rewrites, out_len_bounds),
    }
}

fn finalize_negated_opt_expr(
    opt_inner: FilterExpr,
    cfg: OptimizerConfig,
    rewrites: &mut u16,
    out_len_bounds: &mut Option<SeqLenInterval>,
) -> FilterExpr {
    match opt_inner {
        FilterExpr::All => {
            bump_rewrite(rewrites);
            FilterExpr::Empty
        }
        FilterExpr::Empty => {
            bump_rewrite(rewrites);
            FilterExpr::All
        }
        FilterExpr::Not(double_inner) if !cfg.is_protein_scope() => {
            bump_rewrite(rewrites);
            *double_inner
        }
        FilterExpr::Pred(p) => {
            if let Some(inv) = try_invert_pred_in_cfg(&p, cfg) {
                bump_rewrite(rewrites);
                optimize_single_pred(&inv, cfg, rewrites, out_len_bounds)
            } else {
                FilterExpr::Not(Box::new(FilterExpr::Pred(p)))
            }
        }
        kept => FilterExpr::Not(Box::new(kept)),
    }
}

fn optimize_not(
    inner: &FilterExpr,
    cfg: OptimizerConfig,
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
            if cfg.is_protein_scope() {
                // Under `ProteinScope`, chain-level `Not(...)` carries an independent existential
                // quantifier over chimeric M:1 rows; collapsing `Not(Not(X)) -> X` would fuse `X`
                // into single-row `FullLengthCoupled` conjunctions (`INV-P3D-PROTEIN-AUTHORITY-6`).
                let mut inner_bounds = None;
                let opt_double = optimize_node(double_inner, cfg, rewrites, &mut inner_bounds);
                FilterExpr::Not(Box::new(FilterExpr::Not(Box::new(opt_double))))
            } else {
                bump_rewrite(rewrites);
                optimize_node(double_inner, cfg, rewrites, out_len_bounds)
            }
        }
        FilterExpr::Or(branches) => {
            // Asymmetric De Morgan: NOT (A OR B) -> (NOT A) AND (NOT B)
            bump_rewrite(rewrites);
            let negated_branches: Vec<FilterExpr> = branches
                .iter()
                .map(|b| FilterExpr::Not(Box::new(b.clone())))
                .collect();
            optimize_and(&negated_branches, cfg, rewrites, out_len_bounds)
        }
        FilterExpr::And(conjuncts) => {
            // Preserve multi-conjunct NOT (A AND B) so fused AND passes prune first!
            let mut inner_bounds = None;
            let opt_and = optimize_and(conjuncts, cfg, rewrites, &mut inner_bounds);
            finalize_negated_opt_expr(opt_and, cfg, rewrites, out_len_bounds)
        }
        FilterExpr::Abs(abs) => {
            bump_rewrite(rewrites);
            let lowered = abs::lower_abs_predicate(abs, cfg.scope);
            optimize_not(&lowered, cfg, rewrites, out_len_bounds)
        }
        FilterExpr::Pred(p) => {
            if let Some(inv) = try_invert_pred_in_cfg(p, cfg) {
                bump_rewrite(rewrites);
                optimize_single_pred(&inv, cfg, rewrites, out_len_bounds)
            } else {
                let mut inner_bounds = None;
                let opt_p = optimize_single_pred(p, cfg, rewrites, &mut inner_bounds);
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
            let opt_inner = optimize_node(other, cfg, rewrites, &mut inner_bounds);
            finalize_negated_opt_expr(opt_inner, cfg, rewrites, out_len_bounds)
        }
    }
}

/// Evaluates whether a single atomic [`FieldPredicate`] is statically unsatisfiable (`Empty`),
/// tautological (`All`), or implies tight domain constraints.
fn optimize_single_pred(
    pred: &FieldPredicate,
    cfg: OptimizerConfig,
    rewrites: &mut u16,
    out_len_bounds: &mut Option<SeqLenInterval>,
) -> FilterExpr {
    // When evaluating a single standalone predicate, treat it as a 1-element AND group so all
    // domain bounds and tautology/contradiction rules apply uniformly.
    optimize_and(
        std::slice::from_ref(&FilterExpr::Pred(pred.clone())),
        cfg,
        rewrites,
        out_len_bounds,
    )
}
