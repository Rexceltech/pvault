//! Recursive boolean filter AST (`FilterExpr`) and algebraic combinators.

use std::sync::Arc;

use pvault_core::predicates::CompOp;
use roaring::RoaringBitmap;

use super::fields::{CanonicalFilterField, EvalCostTier, FieldPredicate};

/// Explicitly namespaced `RoaringBitmap` payload for [`FilterExpr::Bitmap`] (`INV-WAVE2-3`),
/// preventing `.pvault` `SeqId` bitmaps from silently aliasing across vaults or against `.p3d`
/// `P3dChainId` bitmaps.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ScopedBitmap {
    /// `.pvault` sequence IDs (`SeqId`). When `vault` is `Some(name)`, binds strictly to that
    /// canonical vault stem; `vault = None` is permitted on single-vault `.pvault` queries and on
    /// `FROM structures` only when exactly one relational vault is attached.
    VaultSeqs {
        vault: Option<Arc<str>>,
        seq_ids: Arc<RoaringBitmap>,
    },
    /// `.p3d` structure chain IDs (`P3dChainId`), valid exclusively in `.p3d` chain space (`FROM structures`).
    P3dChains { chain_ids: Arc<RoaringBitmap> },
}

impl ScopedBitmap {
    /// Constructs a `.pvault` `SeqId`-scoped bitmap with optional canonical vault provenance.
    #[inline]
    #[must_use]
    pub fn vault_seqs(vault: Option<Arc<str>>, seq_ids: impl Into<Arc<RoaringBitmap>>) -> Self {
        Self::VaultSeqs {
            vault,
            seq_ids: seq_ids.into(),
        }
    }

    /// Constructs a `.p3d` `P3dChainId`-scoped bitmap for `FROM structures`.
    #[inline]
    #[must_use]
    pub fn p3d_chains(chain_ids: impl Into<Arc<RoaringBitmap>>) -> Self {
        Self::P3dChains {
            chain_ids: chain_ids.into(),
        }
    }

    /// Returns the cardinality of the underlying bitmap.
    #[inline]
    #[must_use]
    pub fn len(&self) -> u64 {
        self.as_roaring().len()
    }

    /// Returns `true` iff the underlying bitmap is empty.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.as_roaring().is_empty()
    }

    /// Borrows the raw underlying `RoaringBitmap` for cardinality estimation or formatting.
    #[inline]
    #[must_use]
    pub fn as_roaring(&self) -> &RoaringBitmap {
        match self {
            Self::VaultSeqs { seq_ids, .. } => seq_ids.as_ref(),
            Self::P3dChains { chain_ids } => chain_ids.as_ref(),
        }
    }
}

/// First-class `ABS(<field> - <target>) <op> <tol>` predicate node preserved verbatim until
/// scope-aware lowering in `pvault_query::dsl::optimizer::abs`.
#[derive(Clone, Debug, PartialEq)]
pub struct AbsPredicate {
    pub field: CanonicalFilterField,
    pub target: f64,
    pub tol: f64,
    pub op: CompOp,
    pub window_len: u8,
}

/// Closed Recursive Algebraic Data Type representing a parsed `WHERE` boolean filter expression.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum FilterExpr {
    /// Unconstrained universe (`0..num_seqs`).
    #[default]
    All,
    /// Statically unsatisfiable empty set (`\emptyset`), short-circuiting evaluation in $O(1)$ time.
    Empty,
    /// Atomic field predicate (Tiers 0–3B).
    Pred(FieldPredicate),
    /// First-class `ABS(<field> - <target>) <op> <tol>` numeric window predicate, lowered in
    /// `pvault_query::dsl::optimizer::abs` under the active [`crate::dsl::OptimizerUniverseScope`].
    Abs(Box<AbsPredicate>),
    /// Symbolic MCP session handle reference (`@h_0001`, stored normalized as `"h_0001"`).
    Handle(String),
    /// Resolved in-memory namespaced `RoaringBitmap` (substituted from `Handle` or programmatic pre-filtering).
    Bitmap(ScopedBitmap),
    /// Cluster-wide expansion operator `clusters_of(expr)`: expands the inner sequence bitmap
    /// to all complete clusters `[first_seq_id .. first_seq_id + member_count)` containing any match.
    ClustersOf(Box<FilterExpr>),
    /// Existential `.p3d` chain-scope subquery `chain(expr)`: matches any protein with at least one
    /// joined `.p3d` chain satisfying `expr` (`INV-DSL-SCOPE-STATIC-1`).
    Chain(Box<FilterExpr>),
    /// Existential protein/vault-scope subquery `protein(expr)`: from `.p3d` chain space, matches
    /// any chain whose joined protein sequence satisfies `expr` (`INV-DSL-SCOPE-STATIC-1`).
    Protein(Box<FilterExpr>),
    /// Sequence-level complement `NOT expr` (`universe - eval(expr)`).
    Not(Box<FilterExpr>),
    /// Conjunction `expr_1 AND expr_2 AND ...` (evaluated in ascending `EvalCostTier` order).
    And(Vec<FilterExpr>),
    /// Disjunction `expr_1 OR expr_2 OR ...`.
    Or(Vec<FilterExpr>),
}

impl FilterExpr {
    /// Returns `true` if this expression is the unconstrained [`FilterExpr::All`].
    #[inline]
    #[must_use]
    pub const fn is_all(&self) -> bool {
        matches!(self, Self::All)
    }

    /// Returns `true` if this expression is the statically unsatisfiable [`FilterExpr::Empty`].
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        matches!(self, Self::Empty)
    }

    /// Computes the maximum [`EvalCostTier`] required by this expression subtree.
    #[must_use]
    pub fn max_cost_tier(&self) -> EvalCostTier {
        match self {
            Self::All | Self::Empty | Self::Handle(_) | Self::Bitmap(_) => {
                EvalCostTier::Tier0IndexBitmap
            }
            Self::Pred(p) => p.cost_tier(),
            Self::Abs(abs) => abs.field.cost_tier(),
            Self::Chain(inner) => inner.max_cost_tier().max(EvalCostTier::Tier3BStructure3D),
            Self::ClustersOf(inner) | Self::Protein(inner) | Self::Not(inner) => {
                inner.max_cost_tier()
            }
            Self::And(children) | Self::Or(children) => children
                .iter()
                .map(Self::max_cost_tier)
                .max()
                .unwrap_or(EvalCostTier::Tier0IndexBitmap),
        }
    }

    /// Returns `true` iff this expression subtree contains at least one 3D `ConstellationSpec`
    /// (`triad`) predicate.
    #[must_use]
    pub(crate) fn contains_constellation(&self) -> bool {
        match self {
            Self::All | Self::Empty | Self::Abs(_) | Self::Handle(_) | Self::Bitmap(_) => false,
            Self::Pred(p) => matches!(p, FieldPredicate::StructureConstellation { .. }),
            Self::ClustersOf(inner)
            | Self::Chain(inner)
            | Self::Protein(inner)
            | Self::Not(inner) => inner.contains_constellation(),
            Self::And(children) | Self::Or(children) => {
                children.iter().any(Self::contains_constellation)
            }
        }
    }

    /// Combines `self` and `other` with logical `AND`, flattening nested `And` nodes and eliding `All`.
    #[must_use]
    pub fn and(self, other: Self) -> Self {
        match (self, other) {
            (Self::Empty, _) | (_, Self::Empty) => Self::Empty,
            (Self::All, rhs) => rhs,
            (lhs, Self::All) => lhs,
            (Self::And(mut a), Self::And(b)) => {
                a.extend(b);
                Self::And(a)
            }
            (Self::And(mut a), rhs) => {
                a.push(rhs);
                Self::And(a)
            }
            (lhs, Self::And(mut b)) => {
                b.insert(0, lhs);
                Self::And(b)
            }
            (lhs, rhs) => Self::And(vec![lhs, rhs]),
        }
    }

    /// Combines `self` and `other` with logical `OR`, flattening nested `Or` nodes.
    #[must_use]
    pub fn or(self, other: Self) -> Self {
        match (self, other) {
            (Self::All, _) | (_, Self::All) => Self::All,
            (Self::Empty, rhs) => rhs,
            (lhs, Self::Empty) => lhs,
            (Self::Or(mut a), Self::Or(b)) => {
                a.extend(b);
                Self::Or(a)
            }
            (Self::Or(mut a), rhs) => {
                a.push(rhs);
                Self::Or(a)
            }
            (lhs, Self::Or(mut b)) => {
                b.insert(0, lhs);
                Self::Or(b)
            }
            (lhs, rhs) => Self::Or(vec![lhs, rhs]),
        }
    }

    /// Negates `self` (`NOT self`).
    #[must_use]
    pub fn negated(self) -> Self {
        match self {
            Self::All => Self::Empty,
            Self::Empty => Self::All,
            Self::Not(inner) => *inner,
            other => Self::Not(Box::new(other)),
        }
    }

    /// Resolves all symbolic `@h_xxxx` [`FilterExpr::Handle`] nodes in the AST into [`FilterExpr::Bitmap`]
    /// using the supplied `resolver` closure prior to query evaluation.
    pub fn resolve_handles<F>(&self, resolver: &mut F) -> anyhow::Result<Self>
    where
        F: FnMut(&str) -> anyhow::Result<ScopedBitmap>,
    {
        match self {
            Self::All => Ok(Self::All),
            Self::Empty => Ok(Self::Empty),
            Self::Pred(p) => Ok(Self::Pred(p.clone())),
            Self::Abs(abs) => Ok(Self::Abs(abs.clone())),
            Self::Bitmap(bm) => Ok(Self::Bitmap(bm.clone())),
            Self::Handle(h) => {
                let bm = resolver(h)?;
                Ok(Self::Bitmap(bm))
            }
            Self::ClustersOf(inner) => {
                Ok(Self::ClustersOf(Box::new(inner.resolve_handles(resolver)?)))
            }
            Self::Chain(inner) => Ok(Self::Chain(Box::new(inner.resolve_handles(resolver)?))),
            Self::Protein(inner) => Ok(Self::Protein(Box::new(inner.resolve_handles(resolver)?))),
            Self::Not(inner) => Ok(Self::Not(Box::new(inner.resolve_handles(resolver)?))),
            Self::And(children) => {
                let mut resolved = Vec::with_capacity(children.len());
                for c in children {
                    resolved.push(c.resolve_handles(resolver)?);
                }
                Ok(Self::And(resolved))
            }
            Self::Or(children) => {
                let mut resolved = Vec::with_capacity(children.len());
                for c in children {
                    resolved.push(c.resolve_handles(resolver)?);
                }
                Ok(Self::Or(resolved))
            }
        }
    }
}
