//! Recursive boolean filter AST (`FilterExpr`) and algebraic combinators.

use core::borrow::Borrow;
use core::fmt;
use core::num::NonZeroU8;
use core::str::FromStr;
use std::sync::Arc;

use pvault_core::biophysics::{TerminalMetricKind, TerminusKind};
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

/// Error returned when constructing a [`HandleName`] from an empty or invalid handle token.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HandleNameParseError {
    input: String,
    reason: &'static str,
}

impl fmt::Display for HandleNameParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Invalid handle name '{}': {}", self.input, self.reason)
    }
}

impl std::error::Error for HandleNameParseError {}

/// Validated non-empty symbolic handle identifier (`@h_0001` stored normalized without `@`,
/// matching the DSL lexer `[A-Za-z0-9_:-]+` character class).
#[repr(transparent)]
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct HandleName(String);

impl HandleName {
    /// Validates and constructs a [`HandleName`] from a normalized handle token (without leading `@`).
    ///
    /// # Errors
    /// Returns [`HandleNameParseError`] if `raw` is empty or contains characters outside
    /// `[A-Za-z0-9_:-]`.
    pub fn new(raw: &str) -> Result<Self, HandleNameParseError> {
        if raw.is_empty() {
            return Err(HandleNameParseError {
                input: raw.to_owned(),
                reason: "handle name must not be empty",
            });
        }
        if raw.len() > 64 {
            return Err(HandleNameParseError {
                input: raw.to_owned(),
                reason: "handle name exceeds 64 bytes",
            });
        }
        if !raw
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b':'))
        {
            return Err(HandleNameParseError {
                input: raw.to_owned(),
                reason: "handle name must contain only ASCII alphanumeric characters, '_', '-', or ':'",
            });
        }
        Ok(Self(raw.to_owned()))
    }

    /// Returns the normalized handle identifier as a `&str`.
    #[inline]
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Borrow<str> for HandleName {
    #[inline]
    fn borrow(&self) -> &str {
        &self.0
    }
}

impl AsRef<str> for HandleName {
    #[inline]
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for HandleName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl FromStr for HandleName {
    type Err = HandleNameParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::new(s)
    }
}

impl PartialEq<str> for HandleName {
    #[inline]
    fn eq(&self, other: &str) -> bool {
        self.0 == other
    }
}

impl PartialEq<&str> for HandleName {
    #[inline]
    fn eq(&self, other: &&str) -> bool {
        self.0 == *other
    }
}

/// Closed 2-variant target for `ABS(<subject> - <target>) <op> <tol>` predicates, making
/// `(NonTerminal, window_len > 0)` and `(Terminal, window_len == 0)` unrepresentable.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum AbsTarget {
    /// Non-terminal scalar numeric field (e.g., `pi`, `gravy`, `len`, `plddt`).
    Scalar(CanonicalFilterField),
    /// Terminal biophysical window metric (`n_term_gravy(W)`, `c_term_charge(W)`, etc.) with a
    /// guaranteed non-zero residue window length.
    Terminal {
        terminus: TerminusKind,
        metric: TerminalMetricKind,
        window_len: NonZeroU8,
    },
}

impl AbsTarget {
    /// Returns the [`CanonicalFilterField`] corresponding to this `ABS(...)` target.
    #[inline]
    #[must_use]
    pub const fn canonical_field(self) -> CanonicalFilterField {
        match self {
            Self::Scalar(field) => field,
            Self::Terminal {
                terminus: TerminusKind::NTerm,
                metric: TerminalMetricKind::Gravy,
                ..
            } => CanonicalFilterField::NTermGravy,
            Self::Terminal {
                terminus: TerminusKind::CTerm,
                metric: TerminalMetricKind::Gravy,
                ..
            } => CanonicalFilterField::CTermGravy,
            Self::Terminal {
                terminus: TerminusKind::NTerm,
                metric: TerminalMetricKind::NetChargePh74,
                ..
            } => CanonicalFilterField::NTermCharge,
            Self::Terminal {
                terminus: TerminusKind::CTerm,
                metric: TerminalMetricKind::NetChargePh74,
                ..
            } => CanonicalFilterField::CTermCharge,
        }
    }

    /// Returns the evaluation cost tier of the targeted field.
    #[inline]
    #[must_use]
    pub const fn cost_tier(self) -> EvalCostTier {
        self.canonical_field().cost_tier()
    }
}

/// First-class `ABS(<subject> - <target>) <op> <tol>` predicate node preserved verbatim until
/// scope-aware lowering in `pvault_query::dsl::optimizer::abs`.
#[derive(Clone, Debug, PartialEq)]
pub struct AbsPredicate {
    pub subject: AbsTarget,
    pub target: f64,
    pub tol: f64,
    pub op: CompOp,
}

impl AbsPredicate {
    /// Returns the canonical filter field targeted by this `ABS(...)` predicate.
    #[inline]
    #[must_use]
    pub const fn canonical_field(&self) -> CanonicalFilterField {
        self.subject.canonical_field()
    }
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
    /// Symbolic MCP session handle reference (`@h_0001`, stored normalized as [`HandleName`]).
    Handle(HandleName),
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
            Self::Abs(abs) => abs.subject.cost_tier(),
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
                let bm = resolver(h.as_str())?;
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

    /// Returns the first positive-polarity canonical 5-digit Pfam family accession (`PF\d{5}`,
    /// normalized to uppercase without version suffix) referenced on `family` at even `NOT`
    /// nesting depth, or `None` if absent.
    #[must_use]
    pub fn first_positive_pfam_pf5_family_literal(&self) -> Option<String> {
        self.extract_pfam_pf5_family_literal(false)
    }

    fn extract_pfam_pf5_family_literal(&self, negated: bool) -> Option<String> {
        match self {
            Self::Pred(FieldPredicate::FamilyName(sp)) => {
                extract_pfam_pf5_from_string_pred(sp, negated)
            }
            Self::Not(inner) => inner.extract_pfam_pf5_family_literal(!negated),
            Self::ClustersOf(inner) | Self::Chain(inner) | Self::Protein(inner) => {
                inner.extract_pfam_pf5_family_literal(negated)
            }
            Self::And(children) | Self::Or(children) => children
                .iter()
                .find_map(|c| c.extract_pfam_pf5_family_literal(negated)),
            Self::All
            | Self::Empty
            | Self::Handle(_)
            | Self::Bitmap(_)
            | Self::Abs(_)
            | Self::Pred(_) => None,
        }
    }
}

fn normalize_pfam_pf5_accession(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    let bytes = trimmed.as_bytes();
    if bytes.len() < 7 || !bytes[..2].eq_ignore_ascii_case(b"PF") {
        return None;
    }
    let rest = &trimmed[2..];
    let (digits, version) = match rest.split_once('.') {
        Some((d, v)) => (d, Some(v)),
        None => (rest, None),
    };
    if digits.len() == 5
        && digits.bytes().all(|b| b.is_ascii_digit())
        && version.is_none_or(|v| !v.is_empty() && v.bytes().all(|b| b.is_ascii_digit()))
    {
        Some(format!("PF{digits}"))
    } else {
        None
    }
}

fn extract_pfam_pf5_from_string_pred(
    sp: &super::fields::StringMatchPredicate,
    negated: bool,
) -> Option<String> {
    use super::fields::StringMatchPredicate;

    if sp.split_negation().1 != negated {
        return None;
    }
    match sp {
        StringMatchPredicate::Exact { pattern, .. } => normalize_pfam_pf5_accession(pattern),
        StringMatchPredicate::Prefix { prefix, .. } => normalize_pfam_pf5_accession(prefix),
        StringMatchPredicate::Contains { needle, .. } => normalize_pfam_pf5_accession(needle),
        StringMatchPredicate::Suffix { suffix, .. } => normalize_pfam_pf5_accession(suffix),
        StringMatchPredicate::InSet { values, .. } => values
            .iter()
            .find_map(|v| normalize_pfam_pf5_accession(v.as_str())),
        StringMatchPredicate::AnyNonEmpty { .. } => None,
    }
}
