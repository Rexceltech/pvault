//! Pure Relational Predicate Value Types & Biophysical Interval Compilers (`pvault_core::predicates`).
//!
//! Houses niche-optimized comparison operators (`CompOp`, `PositiveCompOp`), range/set polarities
//! (`PredicatePolarity`), explicit inclusive/exclusive interval bounds (`BoundKind`, `RangeBound<T>`),
//! positive-only numeric predicates (`PositiveNumericPredicate<T>`) paired with outer polarity
//! (`Polarized<P>` / `NumericPredicate<T>`), the strict zero-epsilon IEEE-754 total-order
//! [`EffectiveF32Interval`] single source of truth (`INV-DSL-F32-EXACT-ORDER-4`), 3D ensemble
//! presence filters (`ConformationFilter`), and terminal sub-window biophysical predicates
//! (`TerminalWindowPredicate`).

use crate::biophysics::{
    BiophysicsMetric, CompiledBiophysPredicate, MW_OVERFLOW_THRESHOLD_DA, TerminalBiophysMetrics,
    TerminalMetricKind, TerminusKind, eval_terminal_biophysics_packed,
    eval_terminal_biophysics_residues, mw_overflow_const_verdict,
};
use crate::types::{Percentage, Residue, SequenceTermini};
use serde::{Deserialize, Serialize};

/// Closed 2-variant filter for 3D conformational ensemble presence (`Option<ConformationFilter>` is 1 byte via niche optimization).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ConformationFilter {
    /// Retain only sequences that have $\ge 1$ stored 3D conformation.
    With3dEnsemble,
    /// Retain only sequences without stored 3D conformations.
    Without3dEnsemble,
}

impl ConformationFilter {
    #[inline]
    #[must_use]
    pub const fn from_bool(has_3d: bool) -> Self {
        if has_3d {
            Self::With3dEnsemble
        } else {
            Self::Without3dEnsemble
        }
    }

    #[inline]
    #[must_use]
    pub const fn matches(self, has_3d: bool) -> bool {
        matches!(
            (self, has_3d),
            (Self::With3dEnsemble, true) | (Self::Without3dEnsemble, false)
        )
    }

    #[inline]
    #[must_use]
    pub const fn invert(self) -> Self {
        match self {
            Self::With3dEnsemble => Self::Without3dEnsemble,
            Self::Without3dEnsemble => Self::With3dEnsemble,
        }
    }
}

const _: () = assert!(core::mem::size_of::<Option<ConformationFilter>>() == 1);

/// Closed 6-variant relational comparison operator used by the DSL lexer/parser (`Option<CompOp>` is 1 byte).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CompOp {
    Eq = 1,
    Ne = 2,
    Lt = 3,
    Le = 4,
    Gt = 5,
    Ge = 6,
}

const _: () = assert!(core::mem::size_of::<Option<CompOp>>() == 1);

impl CompOp {
    #[inline]
    #[must_use]
    pub const fn eval_ordering(self, ord: core::cmp::Ordering) -> bool {
        match self {
            Self::Eq => matches!(ord, core::cmp::Ordering::Equal),
            Self::Ne => !matches!(ord, core::cmp::Ordering::Equal),
            Self::Lt => matches!(ord, core::cmp::Ordering::Less),
            Self::Le => matches!(ord, core::cmp::Ordering::Less | core::cmp::Ordering::Equal),
            Self::Gt => matches!(ord, core::cmp::Ordering::Greater),
            Self::Ge => matches!(
                ord,
                core::cmp::Ordering::Greater | core::cmp::Ordering::Equal
            ),
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Eq => "=",
            Self::Ne => "!=",
            Self::Lt => "<",
            Self::Le => "<=",
            Self::Gt => ">",
            Self::Ge => ">=",
        }
    }

    #[inline]
    #[must_use]
    pub const fn invert(self) -> Self {
        match self {
            Self::Eq => Self::Ne,
            Self::Ne => Self::Eq,
            Self::Lt => Self::Ge,
            Self::Ge => Self::Lt,
            Self::Le => Self::Gt,
            Self::Gt => Self::Le,
        }
    }

    /// Splits a 6-variant parser operator into a strictly-positive [`PositiveCompOp`] and outer [`PredicatePolarity`].
    #[inline]
    #[must_use]
    pub const fn split_positive(self) -> (PositiveCompOp, PredicatePolarity) {
        match self {
            Self::Eq => (PositiveCompOp::Eq, PredicatePolarity::Positive),
            Self::Ne => (PositiveCompOp::Eq, PredicatePolarity::Negated),
            Self::Lt => (PositiveCompOp::Lt, PredicatePolarity::Positive),
            Self::Le => (PositiveCompOp::Le, PredicatePolarity::Positive),
            Self::Gt => (PositiveCompOp::Gt, PredicatePolarity::Positive),
            Self::Ge => (PositiveCompOp::Ge, PredicatePolarity::Positive),
        }
    }
}

/// Strictly-positive 5-variant relational comparison operator (`Option<PositiveCompOp>` is 1 byte,
/// `INV-DSL-POSITIVE-ATOMIC-1`). Deliberately omits `Ne` so negation is carried exclusively outside.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PositiveCompOp {
    Eq = 1,
    Lt = 2,
    Le = 3,
    Gt = 4,
    Ge = 5,
}

const _: () = assert!(core::mem::size_of::<Option<PositiveCompOp>>() == 1);

impl PositiveCompOp {
    #[inline]
    #[must_use]
    pub const fn eval_ordering(self, ord: core::cmp::Ordering) -> bool {
        match self {
            Self::Eq => matches!(ord, core::cmp::Ordering::Equal),
            Self::Lt => matches!(ord, core::cmp::Ordering::Less),
            Self::Le => matches!(ord, core::cmp::Ordering::Less | core::cmp::Ordering::Equal),
            Self::Gt => matches!(ord, core::cmp::Ordering::Greater),
            Self::Ge => matches!(
                ord,
                core::cmp::Ordering::Greater | core::cmp::Ordering::Equal
            ),
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Eq => "=",
            Self::Lt => "<",
            Self::Le => "<=",
            Self::Gt => ">",
            Self::Ge => ">=",
        }
    }

    #[inline]
    #[must_use]
    pub const fn to_comp_op(self, polarity: PredicatePolarity) -> Option<CompOp> {
        match (self, polarity) {
            (Self::Eq, PredicatePolarity::Positive) => Some(CompOp::Eq),
            (Self::Eq, PredicatePolarity::Negated) => Some(CompOp::Ne),
            (Self::Lt, PredicatePolarity::Positive) | (Self::Ge, PredicatePolarity::Negated) => {
                Some(CompOp::Lt)
            }
            (Self::Le, PredicatePolarity::Positive) | (Self::Gt, PredicatePolarity::Negated) => {
                Some(CompOp::Le)
            }
            (Self::Gt, PredicatePolarity::Positive) | (Self::Le, PredicatePolarity::Negated) => {
                Some(CompOp::Gt)
            }
            (Self::Ge, PredicatePolarity::Positive) | (Self::Lt, PredicatePolarity::Negated) => {
                Some(CompOp::Ge)
            }
        }
    }
}

/// Closed 2-variant polarity carried outside atomic positive predicates
/// (`Option<PredicatePolarity>` is 1 byte via niche optimization).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PredicatePolarity {
    Positive = 1,
    Negated = 2,
}

const _: () = assert!(core::mem::size_of::<Option<PredicatePolarity>>() == 1);

impl PredicatePolarity {
    #[inline]
    #[must_use]
    pub const fn apply(self, matched: bool) -> bool {
        match self {
            Self::Positive => matched,
            Self::Negated => !matched,
        }
    }

    #[inline]
    #[must_use]
    pub const fn invert(self) -> Self {
        match self {
            Self::Positive => Self::Negated,
            Self::Negated => Self::Positive,
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_positive(self) -> bool {
        matches!(self, Self::Positive)
    }

    #[inline]
    #[must_use]
    pub const fn is_negated(self) -> bool {
        matches!(self, Self::Negated)
    }
}

/// Explicit inclusive/exclusive endpoint classification (`Option<BoundKind>` is 1 byte via niche optimization).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BoundKind {
    Included = 1,
    Excluded = 2,
}

const _: () = assert!(core::mem::size_of::<Option<BoundKind>>() == 1);

/// Single typed interval endpoint pairing a scalar boundary `value` with [`BoundKind`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RangeBound<T> {
    pub value: T,
    pub kind: BoundKind,
}

impl<T> RangeBound<T> {
    #[inline]
    #[must_use]
    pub const fn included(value: T) -> Self {
        Self {
            value,
            kind: BoundKind::Included,
        }
    }

    #[inline]
    #[must_use]
    pub const fn excluded(value: T) -> Self {
        Self {
            value,
            kind: BoundKind::Excluded,
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_included(&self) -> bool {
        matches!(self.kind, BoundKind::Included)
    }
}

/// Strictly-positive generic numeric comparison, inclusive/exclusive/half-open interval, or discrete set predicate
/// (`INV-DSL-POSITIVE-ATOMIC-1`). Contains zero negation variants.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PositiveNumericPredicate<T> {
    Compare {
        op: PositiveCompOp,
        val: T,
    },
    Interval {
        lo: RangeBound<T>,
        hi: RangeBound<T>,
    },
    InSet {
        values: Vec<T>,
    },
}

/// Outer polarity wrapper pairing any positive atomic predicate `P` with [`PredicatePolarity`]
/// (`INV-DSL-POSITIVE-ATOMIC-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Polarized<P> {
    pub pred: P,
    pub polarity: PredicatePolarity,
}

impl<P> Polarized<P> {
    #[inline]
    #[must_use]
    pub const fn new(pred: P, polarity: PredicatePolarity) -> Self {
        Self { pred, polarity }
    }

    #[inline]
    #[must_use]
    pub const fn positive(pred: P) -> Self {
        Self {
            pred,
            polarity: PredicatePolarity::Positive,
        }
    }

    #[inline]
    #[must_use]
    pub const fn negated(pred: P) -> Self {
        Self {
            pred,
            polarity: PredicatePolarity::Negated,
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_positive(&self) -> bool {
        self.polarity.is_positive()
    }

    #[inline]
    #[must_use]
    pub const fn is_negated(&self) -> bool {
        self.polarity.is_negated()
    }

    /// Zero-clone view splitting outer polarity from the inner positive predicate.
    #[inline]
    #[must_use]
    pub const fn split_negation(&self) -> (&P, PredicatePolarity) {
        (&self.pred, self.polarity)
    }
}

/// Canonical polarized numeric predicate (`Polarized<PositiveNumericPredicate<T>>`).
pub type NumericPredicate<T> = Polarized<PositiveNumericPredicate<T>>;

/// Canonical polarized boolean predicate (`Polarized<bool>`, `INV-DSL-POSITIVE-ATOMIC-1`).
///
/// Preserves exact syntactic polarity (`f = false` -> `{ pred: false, polarity: Positive }`,
/// `f != true` -> `{ pred: true, polarity: Negated }`) so `eval(f != v) == eval(NOT (f = v))`
/// holds uniformly across single-vault queries, top-level `FROM structures`, and chimeric M:1
/// `protein(...)` scopes.
pub type BoolPredicate = Polarized<bool>;

const _: () = assert!(core::mem::size_of::<BoolPredicate>() == 2);
const _: () = assert!(core::mem::size_of::<Option<BoolPredicate>>() == 2);
const _: () = assert!(core::mem::size_of::<Polarized<ConformationFilter>>() == 2);
const _: () = assert!(core::mem::size_of::<Option<Polarized<ConformationFilter>>>() == 2);

impl BoolPredicate {
    /// Positive equality predicate (`field = want`).
    #[inline]
    #[must_use]
    pub const fn eq(want: bool) -> Self {
        Self::positive(want)
    }

    /// Negated equality predicate (`field != want`).
    #[inline]
    #[must_use]
    pub const fn ne(want: bool) -> Self {
        Self::negated(want)
    }

    /// Effective target boolean on any `1:1` total boolean column (`polarity.apply(pred)`).
    #[inline]
    #[must_use]
    pub const fn effective_value(self) -> bool {
        self.polarity.apply(self.pred)
    }

    /// Evaluates this polarized predicate against a single `1:1` boolean value.
    #[inline]
    #[must_use]
    pub const fn matches(self, val: bool) -> bool {
        self.polarity.apply(val == self.pred)
    }

    /// Total `1:1` inversion (`NOT (field = v)` / `NOT (field != v)` -> positive canonical dual).
    #[inline]
    #[must_use]
    pub const fn invert_total(self) -> Self {
        Self::positive(!self.effective_value())
    }
}

impl Polarized<ConformationFilter> {
    /// Constructs a polarized 3D conformation filter from a parsed [`BoolPredicate`].
    #[inline]
    #[must_use]
    pub const fn from_bool_predicate(bp: BoolPredicate) -> Self {
        Self::new(ConformationFilter::from_bool(bp.pred), bp.polarity)
    }

    /// Effective 3D conformation filter on any `1:1` total sequence or chain (`Positive -> pred`,
    /// `Negated -> pred.invert()`).
    #[inline]
    #[must_use]
    pub const fn effective_filter(self) -> ConformationFilter {
        match self.polarity {
            PredicatePolarity::Positive => self.pred,
            PredicatePolarity::Negated => self.pred.invert(),
        }
    }

    /// Evaluates this polarized filter against a single `1:1` `has_3d` boolean.
    #[inline]
    #[must_use]
    pub const fn matches(self, has_3d: bool) -> bool {
        self.polarity.apply(self.pred.matches(has_3d))
    }

    /// Total `1:1` inversion (`NOT has_3d ...` -> positive canonical dual).
    #[inline]
    #[must_use]
    pub const fn invert_total(self) -> Self {
        Self::positive(self.effective_filter().invert())
    }
}

impl<T> NumericPredicate<T> {
    #[inline]
    #[must_use]
    pub const fn compare(op: CompOp, val: T) -> Self {
        let (pos_op, polarity) = op.split_positive();
        Self {
            pred: PositiveNumericPredicate::Compare { op: pos_op, val },
            polarity,
        }
    }

    #[inline]
    #[must_use]
    pub const fn between(min: T, max: T, polarity: PredicatePolarity) -> Self {
        Self {
            pred: PositiveNumericPredicate::Interval {
                lo: RangeBound::included(min),
                hi: RangeBound::included(max),
            },
            polarity,
        }
    }

    #[inline]
    #[must_use]
    pub const fn open_interval(min: T, max: T, polarity: PredicatePolarity) -> Self {
        Self {
            pred: PositiveNumericPredicate::Interval {
                lo: RangeBound::excluded(min),
                hi: RangeBound::excluded(max),
            },
            polarity,
        }
    }

    #[inline]
    #[must_use]
    pub const fn interval(
        lo: RangeBound<T>,
        hi: RangeBound<T>,
        polarity: PredicatePolarity,
    ) -> Self {
        Self {
            pred: PositiveNumericPredicate::Interval { lo, hi },
            polarity,
        }
    }

    #[inline]
    #[must_use]
    pub const fn in_set(values: Vec<T>, polarity: PredicatePolarity) -> Self {
        Self {
            pred: PositiveNumericPredicate::InSet { values },
            polarity,
        }
    }
}

impl<T: Ord + Copy> PositiveNumericPredicate<T> {
    /// Evaluates this strictly-positive predicate against a discrete ordered value `v`.
    #[inline]
    #[must_use]
    pub fn matches_ord(&self, v: T) -> bool {
        match self {
            Self::Compare { op, val } => op.eval_ordering(v.cmp(val)),
            Self::Interval { lo, hi } => {
                let lo_ok = match lo.kind {
                    BoundKind::Included => v >= lo.value,
                    BoundKind::Excluded => v > lo.value,
                };
                let hi_ok = match hi.kind {
                    BoundKind::Included => v <= hi.value,
                    BoundKind::Excluded => v < hi.value,
                };
                lo_ok && hi_ok
            }
            Self::InSet { values } => values.contains(&v),
        }
    }
}

impl<T: Ord + Copy> NumericPredicate<T> {
    /// Evaluates this polarized predicate against a discrete ordered value `v`.
    #[inline]
    #[must_use]
    pub fn matches_ord(&self, v: T) -> bool {
        self.polarity.apply(self.pred.matches_ord(v))
    }

    /// Inverts this discrete ordered numeric predicate (`!(self.matches_ord(v))`), folding
    /// order comparisons (`<`/`<=`/`>`/`>=`) to their positive duals so downstream interval bounds
    /// remain contiguous.
    #[inline]
    #[must_use]
    pub fn invert_ord(&self) -> Self {
        match (&self.pred, self.polarity) {
            (PositiveNumericPredicate::Compare { op, val }, PredicatePolarity::Positive) => {
                match op {
                    PositiveCompOp::Eq => Self::negated(PositiveNumericPredicate::Compare {
                        op: PositiveCompOp::Eq,
                        val: *val,
                    }),
                    PositiveCompOp::Lt => Self::positive(PositiveNumericPredicate::Compare {
                        op: PositiveCompOp::Ge,
                        val: *val,
                    }),
                    PositiveCompOp::Le => Self::positive(PositiveNumericPredicate::Compare {
                        op: PositiveCompOp::Gt,
                        val: *val,
                    }),
                    PositiveCompOp::Gt => Self::positive(PositiveNumericPredicate::Compare {
                        op: PositiveCompOp::Le,
                        val: *val,
                    }),
                    PositiveCompOp::Ge => Self::positive(PositiveNumericPredicate::Compare {
                        op: PositiveCompOp::Lt,
                        val: *val,
                    }),
                }
            }
            (pred, pol) => Self {
                pred: pred.clone(),
                polarity: pol.invert(),
            },
        }
    }
}

/// Exact discrete integer interval classification for `NumericPredicate<u16>` and `NumericPredicate<u32>`
/// (`INV-FUSED-CLUSTER-BOUNDS-HOIST`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum DiscreteBounds<T> {
    /// The predicate is mathematically equivalent to the inclusive interval `[min, max]`.
    Interval { min: T, max: T },
    /// The predicate is unsatisfiable over `[domain_min, domain_max]` (e.g., `< 0` on unsigned).
    Empty,
    /// The predicate is non-contiguous (`!=`, `NOT IN`, or multi-value `IN`) and requires per-element evaluation.
    NonContiguous,
}

macro_rules! impl_exact_discrete_bounds {
    ($int_ty:ty) => {
        impl PositiveNumericPredicate<$int_ty> {
            /// Classifies this strictly-positive discrete integer predicate into an exact inclusive
            /// `[min, max]` interval, an empty set, or a non-contiguous predicate.
            #[inline]
            #[must_use]
            pub fn exact_discrete_bounds(
                &self,
                domain_min: $int_ty,
                domain_max: $int_ty,
            ) -> DiscreteBounds<$int_ty> {
                let raw_bounds = match self {
                    Self::Compare { op, val } => match op {
                        PositiveCompOp::Eq => Some((*val, *val)),
                        PositiveCompOp::Lt => match val.checked_sub(1) {
                            Some(hi) => Some((domain_min, hi)),
                            None => return DiscreteBounds::Empty,
                        },
                        PositiveCompOp::Le => Some((domain_min, *val)),
                        PositiveCompOp::Gt => match val.checked_add(1) {
                            Some(lo) => Some((lo, domain_max)),
                            None => return DiscreteBounds::Empty,
                        },
                        PositiveCompOp::Ge => Some((*val, domain_max)),
                    },
                    Self::Interval { lo, hi } => {
                        let lo_v = match lo.kind {
                            BoundKind::Included => lo.value,
                            BoundKind::Excluded => match lo.value.checked_add(1) {
                                Some(v) => v,
                                None => return DiscreteBounds::Empty,
                            },
                        };
                        let hi_v = match hi.kind {
                            BoundKind::Included => hi.value,
                            BoundKind::Excluded => match hi.value.checked_sub(1) {
                                Some(v) => v,
                                None => return DiscreteBounds::Empty,
                            },
                        };
                        Some((lo_v, hi_v))
                    }
                    Self::InSet { values } => match (values.iter().min(), values.iter().max()) {
                        (Some(&lo), Some(&hi)) if lo == hi => Some((lo, hi)),
                        (Some(_), Some(_)) => None,
                        _ => return DiscreteBounds::Empty,
                    },
                };
                let Some((lo, hi)) = raw_bounds else {
                    return DiscreteBounds::NonContiguous;
                };
                let clamped_lo = lo.max(domain_min);
                let clamped_hi = hi.min(domain_max);
                if clamped_lo <= clamped_hi {
                    DiscreteBounds::Interval {
                        min: clamped_lo,
                        max: clamped_hi,
                    }
                } else {
                    DiscreteBounds::Empty
                }
            }
        }

        impl NumericPredicate<$int_ty> {
            /// Classifies this polarized discrete integer predicate into an exact inclusive
            /// `[min, max]` interval, an empty set, or a non-contiguous predicate.
            #[inline]
            #[must_use]
            pub fn exact_discrete_bounds(
                &self,
                domain_min: $int_ty,
                domain_max: $int_ty,
            ) -> DiscreteBounds<$int_ty> {
                match self.polarity {
                    PredicatePolarity::Positive => {
                        self.pred.exact_discrete_bounds(domain_min, domain_max)
                    }
                    PredicatePolarity::Negated => {
                        match self.pred.exact_discrete_bounds(domain_min, domain_max) {
                            DiscreteBounds::Empty => DiscreteBounds::Interval {
                                min: domain_min,
                                max: domain_max,
                            },
                            DiscreteBounds::Interval { min, max }
                                if min == domain_min && max == domain_max =>
                            {
                                DiscreteBounds::Empty
                            }
                            _ => DiscreteBounds::NonContiguous,
                        }
                    }
                }
            }
        }
    };
}

impl_exact_discrete_bounds!(u8);
impl_exact_discrete_bounds!(u16);
impl_exact_discrete_bounds!(u32);

impl PositiveNumericPredicate<Percentage> {
    /// Classifies this strictly-positive `[0..=100]` percentage predicate into an exact inclusive `[min, max]` interval.
    #[inline]
    #[must_use]
    pub fn exact_discrete_bounds(&self) -> DiscreteBounds<u8> {
        let raw_bounds = match self {
            Self::Compare { op, val } => {
                let v = val.get();
                match op {
                    PositiveCompOp::Eq => Some((v, v)),
                    PositiveCompOp::Lt => match v.checked_sub(1) {
                        Some(hi) => Some((0, hi)),
                        None => return DiscreteBounds::Empty,
                    },
                    PositiveCompOp::Le => Some((0, v)),
                    PositiveCompOp::Gt => match v.checked_add(1) {
                        Some(lo) => Some((lo, 100)),
                        None => return DiscreteBounds::Empty,
                    },
                    PositiveCompOp::Ge => Some((v, 100)),
                }
            }
            Self::Interval { lo, hi } => {
                let lo_v = match lo.kind {
                    BoundKind::Included => lo.value.get(),
                    BoundKind::Excluded => match lo.value.get().checked_add(1) {
                        Some(v) => v,
                        None => return DiscreteBounds::Empty,
                    },
                };
                let hi_v = match hi.kind {
                    BoundKind::Included => hi.value.get(),
                    BoundKind::Excluded => match hi.value.get().checked_sub(1) {
                        Some(v) => v,
                        None => return DiscreteBounds::Empty,
                    },
                };
                Some((lo_v, hi_v))
            }
            Self::InSet { values } => match (values.iter().min(), values.iter().max()) {
                (Some(lo), Some(hi)) if lo == hi => Some((lo.get(), hi.get())),
                (Some(_), Some(_)) => None,
                _ => return DiscreteBounds::Empty,
            },
        };
        let Some((lo, hi)) = raw_bounds else {
            return DiscreteBounds::NonContiguous;
        };
        let clamped_hi = hi.min(100);
        if lo <= clamped_hi {
            DiscreteBounds::Interval {
                min: lo,
                max: clamped_hi,
            }
        } else {
            DiscreteBounds::Empty
        }
    }
}

impl NumericPredicate<Percentage> {
    /// Classifies this polarized `[0..=100]` percentage predicate into an exact inclusive `[min, max]` interval.
    #[inline]
    #[must_use]
    pub fn exact_discrete_bounds(&self) -> DiscreteBounds<u8> {
        match self.polarity {
            PredicatePolarity::Positive => self.pred.exact_discrete_bounds(),
            PredicatePolarity::Negated => match self.pred.exact_discrete_bounds() {
                DiscreteBounds::Empty => DiscreteBounds::Interval { min: 0, max: 100 },
                DiscreteBounds::Interval { min: 0, max: 100 } => DiscreteBounds::Empty,
                _ => DiscreteBounds::NonContiguous,
            },
        }
    }
}

/// Exact IEEE-754 real-line interval with zero endpoint widening (`INV-DSL-F32-EXACT-ORDER-4`).
///
/// Single source of truth shared across `matches_f32`, `cell_overlap`, `compile_u8_biophys_predicate`,
/// `compile_mw_*`, and `optimizer::{domains, conjunction, disjunction}`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct EffectiveF32Interval {
    pub lo: RangeBound<f32>,
    pub hi: RangeBound<f32>,
}

impl EffectiveF32Interval {
    /// Full closed finite domain `[domain_min, domain_max]`.
    #[inline]
    #[must_use]
    pub const fn full(domain_min: f32, domain_max: f32) -> Self {
        Self {
            lo: RangeBound::included(domain_min),
            hi: RangeBound::included(domain_max),
        }
    }

    /// All finite `f32` values `(-inf, +inf)`.
    #[inline]
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            lo: RangeBound::excluded(f32::NEG_INFINITY),
            hi: RangeBound::excluded(f32::INFINITY),
        }
    }

    /// Exact effective interval for `x = val`: `[val, val]` (`INV-DSL-F32-EXACT-ORDER-4`).
    #[inline]
    #[must_use]
    pub const fn from_eq(val: f32) -> Option<Self> {
        if !val.is_finite() {
            return None;
        }
        Some(Self {
            lo: RangeBound::included(val),
            hi: RangeBound::included(val),
        })
    }

    /// Converts a single-interval [`PositiveNumericPredicate<f32>`] (`Compare` or `Interval`) into
    /// its canonical [`EffectiveF32Interval`], returning `None` if statically empty (or `InSet`).
    #[inline]
    #[must_use]
    pub fn from_positive_pred(pred: &PositiveNumericPredicate<f32>) -> Option<Self> {
        match pred {
            PositiveNumericPredicate::Compare { op, val } => {
                if val.is_nan() {
                    return None;
                }
                match op {
                    PositiveCompOp::Eq => Self::from_eq(*val),
                    PositiveCompOp::Lt => {
                        if *val == f32::NEG_INFINITY {
                            None
                        } else {
                            Some(Self {
                                lo: RangeBound::excluded(f32::NEG_INFINITY),
                                hi: RangeBound::excluded(*val),
                            })
                        }
                    }
                    PositiveCompOp::Le => {
                        if *val == f32::NEG_INFINITY {
                            None
                        } else if *val == f32::INFINITY {
                            Some(Self::unbounded())
                        } else {
                            Some(Self {
                                lo: RangeBound::excluded(f32::NEG_INFINITY),
                                hi: RangeBound::included(*val),
                            })
                        }
                    }
                    PositiveCompOp::Gt => {
                        if *val == f32::INFINITY {
                            None
                        } else {
                            Some(Self {
                                lo: RangeBound::excluded(*val),
                                hi: RangeBound::excluded(f32::INFINITY),
                            })
                        }
                    }
                    PositiveCompOp::Ge => {
                        if *val == f32::INFINITY {
                            None
                        } else if *val == f32::NEG_INFINITY {
                            Some(Self::unbounded())
                        } else {
                            Some(Self {
                                lo: RangeBound::included(*val),
                                hi: RangeBound::excluded(f32::INFINITY),
                            })
                        }
                    }
                }
            }
            PositiveNumericPredicate::Interval { lo, hi } => {
                if lo.value.is_nan() || hi.value.is_nan() || lo.value > hi.value {
                    return None;
                }
                if matches!(
                    lo.value.partial_cmp(&hi.value),
                    Some(core::cmp::Ordering::Equal)
                ) && (matches!(lo.kind, BoundKind::Excluded)
                    || matches!(hi.kind, BoundKind::Excluded))
                {
                    return None;
                }
                let eff_lo = if lo.value == f32::INFINITY {
                    return None;
                } else if lo.value == f32::NEG_INFINITY {
                    RangeBound::excluded(f32::NEG_INFINITY)
                } else {
                    *lo
                };
                let eff_hi = if hi.value == f32::NEG_INFINITY {
                    return None;
                } else if hi.value == f32::INFINITY {
                    RangeBound::excluded(f32::INFINITY)
                } else {
                    *hi
                };
                Some(Self {
                    lo: eff_lo,
                    hi: eff_hi,
                })
            }
            PositiveNumericPredicate::InSet { .. } => None,
        }
    }

    #[inline]
    #[must_use]
    pub fn contains_f32(self, v: f32) -> bool {
        if !v.is_finite() {
            return false;
        }
        self.satisfies_lo(v) && self.satisfies_hi(v)
    }

    #[inline]
    #[must_use]
    pub fn satisfies_lo(self, v: f32) -> bool {
        match self.lo.kind {
            BoundKind::Included => v >= self.lo.value,
            BoundKind::Excluded => v > self.lo.value,
        }
    }

    #[inline]
    #[must_use]
    pub fn satisfies_hi(self, v: f32) -> bool {
        match self.hi.kind {
            BoundKind::Included => v <= self.hi.value,
            BoundKind::Excluded => v < self.hi.value,
        }
    }

    /// Evaluates `(possible, definite)` over a closed finite interval `[cell_lo, cell_hi]`.
    #[inline]
    #[must_use]
    pub fn overlaps_closed_cell(self, cell_lo: f32, cell_hi: f32) -> (bool, bool) {
        if cell_lo > cell_hi {
            return (false, false);
        }
        let possible = self.satisfies_lo(cell_hi) && self.satisfies_hi(cell_lo);
        let definite = self.satisfies_lo(cell_lo) && self.satisfies_hi(cell_hi);
        (possible, definite)
    }

    /// Returns `true` iff every value in `self` is strictly below `min_val`.
    #[inline]
    #[must_use]
    pub fn strictly_below(self, min_val: f32) -> bool {
        self.hi.value < min_val || (self.hi.value <= min_val && !self.hi.is_included())
    }

    /// Intersects two effective intervals, returning `None` if their intersection is empty.
    #[inline]
    #[must_use]
    pub fn intersect(self, other: Self) -> Option<Self> {
        let lo = if other.lo.value > self.lo.value {
            other.lo
        } else if other.lo.value < self.lo.value {
            self.lo
        } else if self.lo.is_included() && other.lo.is_included() {
            RangeBound::included(self.lo.value)
        } else {
            RangeBound::excluded(self.lo.value)
        };
        let hi = if other.hi.value < self.hi.value {
            other.hi
        } else if other.hi.value > self.hi.value {
            self.hi
        } else if self.hi.is_included() && other.hi.is_included() {
            RangeBound::included(self.hi.value)
        } else {
            RangeBound::excluded(self.hi.value)
        };
        if lo.value > hi.value
            || (matches!(
                lo.value.partial_cmp(&hi.value),
                Some(core::cmp::Ordering::Equal)
            ) && (!lo.is_included() || !hi.is_included()))
        {
            None
        } else {
            Some(Self { lo, hi })
        }
    }

    /// Returns `true` iff `self` and `other` (with `self.lo <= other.lo`) overlap or touch
    /// contiguously on the real line.
    #[inline]
    #[must_use]
    pub fn overlaps_or_adjacent(self, other: Self) -> bool {
        if other.lo.value < self.hi.value {
            true
        } else if other.lo.value > self.hi.value {
            false
        } else {
            self.hi.is_included() || other.lo.is_included()
        }
    }

    /// Computes the exact real-line union of two contiguous effective intervals (`self.lo <= other.lo`).
    #[inline]
    #[must_use]
    pub fn union_if_contiguous(self, other: Self) -> Option<Self> {
        if !self.overlaps_or_adjacent(other) {
            return None;
        }
        let lo = if other.lo.value < self.lo.value {
            other.lo
        } else if other.lo.value > self.lo.value {
            self.lo
        } else if self.lo.is_included() || other.lo.is_included() {
            RangeBound::included(self.lo.value)
        } else {
            RangeBound::excluded(self.lo.value)
        };
        let hi = if other.hi.value > self.hi.value {
            other.hi
        } else if other.hi.value < self.hi.value {
            self.hi
        } else if self.hi.is_included() || other.hi.is_included() {
            RangeBound::included(self.hi.value)
        } else {
            RangeBound::excluded(self.hi.value)
        };
        Some(Self { lo, hi })
    }

    /// Projects this effective interval onto exact integer `u32` Dalton bounds `[lo, hi]`.
    #[must_use]
    pub fn exact_u32_range(self) -> Option<(u32, u32)> {
        let lo_64 = f64::from(self.lo.value);
        let hi_64 = f64::from(self.hi.value);
        let lo = if self.lo.value.is_infinite() && self.lo.value.is_sign_negative() {
            0u32
        } else if lo_64 > f64::from(u32::MAX) {
            return None;
        } else if self.lo.is_included() {
            f64_to_u32_clamped(lo_64.ceil())
        } else {
            if lo_64 >= f64::from(u32::MAX) {
                return None;
            }
            if lo_64 < 0.0 {
                0u32
            } else {
                f64_to_u32_clamped(lo_64.floor() + 1.0)
            }
        };
        let hi = if self.hi.value.is_infinite() && self.hi.value.is_sign_positive() {
            u32::MAX
        } else if hi_64 < 0.0 {
            return None;
        } else if self.hi.is_included() {
            f64_to_u32_clamped(hi_64.floor())
        } else {
            if hi_64 <= 0.0 {
                return None;
            }
            if hi_64 > f64::from(u32::MAX) {
                u32::MAX
            } else {
                f64_to_u32_clamped(hi_64.ceil() - 1.0)
            }
        };
        (lo <= hi).then_some((lo, hi))
    }

    /// Projects this effective interval onto exact integer `u16` bounds inside `[sent_min, sent_max]`
    /// and returns `(possible, definite)`.
    #[must_use]
    pub fn discrete_u16_overlap(self, sent_min: u16, sent_max: u16) -> (bool, bool) {
        let Some((lo_u32, hi_u32)) = self.exact_u32_range() else {
            return (false, false);
        };
        let lo = lo_u32.max(u32::from(sent_min));
        let hi = hi_u32.min(u32::from(sent_max));
        (
            lo <= hi,
            lo <= u32::from(sent_min) && hi >= u32::from(sent_max),
        )
    }
}

impl PositiveNumericPredicate<f32> {
    /// Returns the single [`EffectiveF32Interval`] for `Compare` and `Interval` variants.
    #[inline]
    #[must_use]
    pub fn effective_f32_interval(&self) -> Option<EffectiveF32Interval> {
        EffectiveF32Interval::from_positive_pred(self)
    }

    /// Evaluates this strictly-positive predicate against an `f32` metric using exact
    /// IEEE-754 total-order [`EffectiveF32Interval`] (`INV-DSL-F32-EXACT-ORDER-4`).
    #[inline]
    #[must_use]
    pub fn matches_f32(&self, v: f32) -> bool {
        if !v.is_finite() {
            return false;
        }
        match self {
            Self::InSet { values } => values
                .iter()
                .any(|&x| EffectiveF32Interval::from_eq(x).is_some_and(|iv| iv.contains_f32(v))),
            _ => self
                .effective_f32_interval()
                .is_some_and(|iv| iv.contains_f32(v)),
        }
    }

    /// Returns inclusive `(min_bound, max_bound)` bounding hull if this positive `f32` predicate is non-empty.
    #[must_use]
    pub fn positive_bounds_f32(&self, absolute_min: f32, absolute_max: f32) -> Option<(f32, f32)> {
        if let Self::InSet { values } = self {
            let mut lo = f32::INFINITY;
            let mut hi = f32::NEG_INFINITY;
            for &v in values {
                if let Some(iv) = EffectiveF32Interval::from_eq(v) {
                    lo = lo.min(iv.lo.value);
                    hi = hi.max(iv.hi.value);
                }
            }
            (lo <= hi).then_some((lo.max(absolute_min), hi.min(absolute_max)))
        } else {
            let iv = self.effective_f32_interval()?;
            let lo = if iv.lo.value.is_infinite() && iv.lo.value.is_sign_negative() {
                absolute_min
            } else {
                iv.lo.value.max(absolute_min)
            };
            let hi = if iv.hi.value.is_infinite() && iv.hi.value.is_sign_positive() {
                absolute_max
            } else {
                iv.hi.value.min(absolute_max)
            };
            Some((lo, hi))
        }
    }

    /// Evaluates `(possible, definite)` over a closed exact real interval `[lo, hi]` (`lo <= hi`).
    #[must_use]
    pub fn cell_overlap(&self, lo: f32, hi: f32) -> (bool, bool) {
        if lo > hi {
            return (false, false);
        }
        match self {
            Self::InSet { values } => in_set_cell_overlap(values, lo, hi),
            _ => self
                .effective_f32_interval()
                .map_or((false, false), |iv| iv.overlaps_closed_cell(lo, hi)),
        }
    }

    fn compile_mw_deca_positive(&self) -> Vec<(u16, u16)> {
        match self {
            Self::InSet { values } => compile_mw_in_set_positive(values),
            _ => self
                .effective_f32_interval()
                .and_then(|iv| {
                    mw_deca_single_interval(|v| iv.satisfies_lo(v), |v| iv.satisfies_hi(v))
                })
                .into_iter()
                .collect(),
        }
    }

    fn compile_mw_exact_da_positive(&self) -> Vec<(u32, u32)> {
        match self {
            Self::InSet { values } => compile_mw_exact_da_in_set_positive(values),
            _ => self
                .effective_f32_interval()
                .and_then(EffectiveF32Interval::exact_u32_range)
                .into_iter()
                .collect(),
        }
    }
}

impl NumericPredicate<f32> {
    /// Evaluates this polarized predicate against an `f32` metric using exact IEEE-754 total order
    /// (`INV-DSL-F32-EXACT-ORDER-4`).
    #[inline]
    #[must_use]
    pub fn matches_f32(&self, v: f32) -> bool {
        if !v.is_finite() {
            return false;
        }
        self.polarity.apply(self.pred.matches_f32(v))
    }

    /// Returns inclusive `(min_bound, max_bound)` if this predicate is positive and restricts values to a bounded hull.
    #[must_use]
    pub fn positive_bounds_f32(&self, absolute_min: f32, absolute_max: f32) -> Option<(f32, f32)> {
        self.polarity
            .is_positive()
            .then(|| self.pred.positive_bounds_f32(absolute_min, absolute_max))
            .flatten()
    }

    /// Compiles this `f32` predicate into a quantized [`CompiledBiophysPredicate`] for `metric`.
    #[must_use]
    pub fn compile_biophys_predicate(&self, metric: BiophysicsMetric) -> CompiledBiophysPredicate {
        if metric != BiophysicsMetric::MolecularWeightDa {
            return self.compile_u8_biophys_predicate(metric);
        }
        let ivs = self.compile_mw_deca_intervals();
        let exact_da_ivs = self.compile_mw_exact_da_intervals();
        let overflow_const_verdict = mw_overflow_const_verdict(&exact_da_ivs);
        CompiledBiophysPredicate::from_mw_intervals_with_exact(
            ivs,
            exact_da_ivs,
            overflow_const_verdict,
        )
    }

    fn compile_mw_deca_intervals(&self) -> Vec<(u16, u16)> {
        let pos_iv = self.pred.compile_mw_deca_positive();
        match self.polarity {
            PredicatePolarity::Positive => pos_iv,
            PredicatePolarity::Negated => complement_mw_intervals(&pos_iv),
        }
    }

    /// Compiles this `f32` predicate into sorted, disjoint exact Dalton (`u32`) intervals over
    /// `0..=u32::MAX` for two-way `PVOVF1::MwDa` evaluation (`INV-DSL-OVF-MW-TWOWAY-3`).
    #[must_use]
    pub fn compile_mw_exact_da_intervals(&self) -> Vec<(u32, u32)> {
        let pos_iv = self.pred.compile_mw_exact_da_positive();
        match self.polarity {
            PredicatePolarity::Positive => pos_iv,
            PredicatePolarity::Negated => complement_u32_intervals(&pos_iv),
        }
    }

    /// Evaluates `(possible, definite)` over a closed exact real interval `[lo, hi]` (`lo <= hi`),
    /// matching [`Self::matches_f32`] tolerances exactly.
    #[must_use]
    pub fn cell_overlap(&self, lo: f32, hi: f32) -> (bool, bool) {
        if lo > hi {
            return (false, false);
        }
        let (pos_p, pos_d) = self.pred.cell_overlap(lo, hi);
        match self.polarity {
            PredicatePolarity::Positive => (pos_p, pos_d),
            PredicatePolarity::Negated => (!pos_d, !pos_p),
        }
    }

    /// Compiles this `f32` predicate into a [`CompiledBiophysHybrid`] bundle carrying quantized,
    /// sentinel-preserving quantized, sound asymmetric-cell superset (`possible`), `definite_lut`,
    /// saturation sentinel classification (`SentinelOverlap`), and sub-bin narrowness
    /// (`INV-DSL-OVF-ZERO-IO-1`, `INV-DSL-FLOAT-HYBRID-6`).
    #[must_use]
    pub fn compile_biophys_hybrid(&self, metric: BiophysicsMetric) -> CompiledBiophysHybrid {
        if metric == BiophysicsMetric::MolecularWeightDa {
            return self.compile_mw_hybrid();
        }
        let quantized = self.compile_u8_biophys_predicate(metric);
        let col_id = CompiledBiophysPredicate::u8_column_id(metric);
        let (idx_lo, idx_hi) = col_id.valid_raw_u8_domain();
        let mut possible_lut = [0u64; 4];
        let mut definite_lut = [0u64; 4];
        let is_discrete_count = matches!(
            metric,
            BiophysicsMetric::CysCount | BiophysicsMetric::ProCount | BiophysicsMetric::TrpTyrCount
        );
        for idx in idx_lo..=idx_hi {
            let (p, d) = if is_discrete_count && idx == u8::MAX {
                discrete_sentinel_u16_overlap(self, 255, u16::MAX)
            } else {
                let (lo, hi) = quantized_byte_cell_bounds(metric, idx);
                self.cell_overlap(lo, hi)
            };
            if p {
                possible_lut[(idx >> 6) as usize] |= 1u64 << (idx & 63);
            }
            if d {
                definite_lut[(idx >> 6) as usize] |= 1u64 << (idx & 63);
            }
        }
        let possible = CompiledBiophysPredicate::from_u8_lut(metric, possible_lut);
        let (sentinel_overlap, charge_sentinel_side, sent_mask) =
            classify_u8_sentinel_overlap(metric, possible_lut, definite_lut);
        let quantized_with_sentinels = if sent_mask == [0u64; 4] {
            quantized.clone()
        } else {
            let q_lut = quantized.lut256().unwrap_or([0u64; 4]);
            let merged = [
                q_lut[0] | (possible_lut[0] & sent_mask[0]),
                q_lut[1] | (possible_lut[1] & sent_mask[1]),
                q_lut[2] | (possible_lut[2] & sent_mask[2]),
                q_lut[3] | (possible_lut[3] & sent_mask[3]),
            ];
            CompiledBiophysPredicate::from_u8_lut(metric, merged)
        };
        let is_narrow_sub_bin = is_continuous_float_metric(metric)
            && self.is_sub_bin_narrow(
                metric,
                quantized.is_always_false(),
                !possible.is_always_false(),
            );
        CompiledBiophysHybrid {
            quantized,
            quantized_with_sentinels,
            possible,
            definite_lut,
            sentinel_overlap,
            charge_sentinel_side,
            is_narrow_sub_bin,
        }
    }

    fn compile_mw_hybrid(&self) -> CompiledBiophysHybrid {
        let deca_ivs = self.compile_mw_deca_intervals();
        let exact_da_ivs = self.compile_mw_exact_da_intervals();
        let overflow_const_verdict = mw_overflow_const_verdict(&exact_da_ivs);
        let any_lt_thresh = exact_da_ivs
            .iter()
            .any(|&(lo, hi)| lo <= hi && lo < MW_OVERFLOW_THRESHOLD_DA);
        let any_ge_thresh = exact_da_ivs
            .iter()
            .any(|&(lo, hi)| lo <= hi && hi >= MW_OVERFLOW_THRESHOLD_DA);
        let sentinel_overlap = if overflow_const_verdict.is_some() {
            SentinelOverlap::None
        } else if !any_lt_thresh && any_ge_thresh {
            SentinelOverlap::SentinelOnly
        } else {
            SentinelOverlap::Mixed
        };
        let quantized = CompiledBiophysPredicate::from_mw_intervals_with_exact(
            deca_ivs.clone(),
            exact_da_ivs.clone(),
            overflow_const_verdict,
        );
        let superset_deca_ivs = if overflow_const_verdict != Some(false)
            && !deca_ivs.iter().any(|&(_, hi)| hi == u16::MAX)
        {
            let mut v = deca_ivs;
            v.push((u16::MAX, u16::MAX));
            v
        } else {
            deca_ivs
        };
        let possible = if superset_deca_ivs.is_empty()
            && exact_da_ivs.is_empty()
            && self.cell_overlap(0.0, crate::biophysics::MAX_SEQ_MW_DA).0
        {
            let max_mw = crate::biophysics::MAX_SEQ_MW_DA;
            let (p_lo_da, p_hi_da) = self
                .positive_bounds_f32(0.0, max_mw)
                .map_or((0u32, u32::MAX), |(lo, hi)| {
                    #[expect(
                        clippy::cast_possible_truncation,
                        clippy::cast_sign_loss,
                        reason = "lo and hi are clamped to finite [0.0, MAX_SEQ_MW_DA] (<= 16.0M < u32::MAX) before casting to u32"
                    )]
                    let lo_u32 = lo.floor().clamp(0.0, max_mw) as u32;
                    #[expect(
                        clippy::cast_possible_truncation,
                        clippy::cast_sign_loss,
                        reason = "lo and hi are clamped to finite [0.0, MAX_SEQ_MW_DA] (<= 16.0M < u32::MAX) before casting to u32"
                    )]
                    let hi_u32 = hi.ceil().clamp(0.0, max_mw) as u32;
                    (lo_u32, hi_u32.max(lo_u32))
                });
            let p_lo_deca = u16::try_from(p_lo_da / 10).unwrap_or(u16::MAX);
            let p_hi_deca = u16::try_from(p_hi_da.div_ceil(10)).unwrap_or(u16::MAX);
            CompiledBiophysPredicate::from_mw_intervals_with_exact(
                vec![(p_lo_deca, p_hi_deca.max(p_lo_deca))],
                vec![(p_lo_da, p_hi_da)],
                None,
            )
        } else {
            CompiledBiophysPredicate::from_mw_intervals_with_exact(
                superset_deca_ivs.clone(),
                exact_da_ivs.clone(),
                overflow_const_verdict,
            )
        };
        let quantized_with_sentinels = CompiledBiophysPredicate::from_mw_intervals_with_exact(
            superset_deca_ivs,
            exact_da_ivs,
            overflow_const_verdict,
        );
        CompiledBiophysHybrid {
            quantized,
            quantized_with_sentinels,
            possible,
            definite_lut: [0u64; 4],
            sentinel_overlap,
            charge_sentinel_side: ChargeSentinelSide::Neither,
            is_narrow_sub_bin: false,
        }
    }

    fn is_sub_bin_narrow(
        &self,
        metric: BiophysicsMetric,
        quantized_empty: bool,
        possible_non_empty: bool,
    ) -> bool {
        if quantized_empty && possible_non_empty {
            return true;
        }
        if self.polarity.is_negated() {
            return false;
        }
        let step = biophys_metric_bin_step(metric);
        match &self.pred {
            PositiveNumericPredicate::Compare {
                op: PositiveCompOp::Eq,
                ..
            }
            | PositiveNumericPredicate::InSet { .. } => true,
            PositiveNumericPredicate::Interval { lo, hi } => {
                lo.value.is_finite()
                    && hi.value.is_finite()
                    && hi.value >= lo.value
                    && (hi.value - lo.value) < step
            }
            PositiveNumericPredicate::Compare { .. } => false,
        }
    }

    fn compile_u8_biophys_predicate(&self, metric: BiophysicsMetric) -> CompiledBiophysPredicate {
        if matches!(self.pred, PositiveNumericPredicate::InSet { .. }) {
            CompiledBiophysPredicate::from_predicate(metric, |v| self.matches_f32(v))
        } else {
            let pos_iv = self.pred.effective_f32_interval().and_then(|iv| {
                u8_biophys_single_interval(metric, |v| iv.satisfies_lo(v), |v| iv.satisfies_hi(v))
            });
            CompiledBiophysPredicate::from_u8_interval(metric, pos_iv, self.polarity.is_negated())
        }
    }
}

/// Binary-searches the monotonic domain `idx in idx_lo..=idx_hi` for `metric` in $2 \times 8$
/// steps to find the inclusive `(lo_idx, hi_idx)` interval where `lo_cond(v) && hi_cond(v)` holds.
#[inline]
fn u8_biophys_single_interval<L, H>(
    metric: BiophysicsMetric,
    lo_cond: L,
    hi_cond: H,
) -> Option<(u8, u8)>
where
    L: Fn(f32) -> bool,
    H: Fn(f32) -> bool,
{
    let (idx_lo, idx_hi) = CompiledBiophysPredicate::u8_column_id(metric).valid_raw_u8_domain();
    if !lo_cond(CompiledBiophysPredicate::dequantize_byte_idx(
        metric, idx_hi,
    )) {
        return None;
    }
    let mut lo = u16::from(idx_lo);
    let mut hi = u16::from(idx_hi);
    while lo < hi {
        let mid = u16::midpoint(lo, hi);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "mid is bounded within idx_lo..=idx_hi (0..=255)"
        )]
        let mid_u8 = mid as u8;
        if lo_cond(CompiledBiophysPredicate::dequantize_byte_idx(
            metric, mid_u8,
        )) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "lo is bounded within idx_lo..=idx_hi (0..=255)"
    )]
    let first_idx = lo as u8;
    if !hi_cond(CompiledBiophysPredicate::dequantize_byte_idx(
        metric, first_idx,
    )) {
        return None;
    }

    let mut r_lo = u16::from(first_idx);
    let mut r_hi = u16::from(idx_hi);
    while r_lo < r_hi {
        let mid = (r_lo + r_hi).div_ceil(2);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "mid is bounded within idx_lo..=idx_hi (0..=255)"
        )]
        let mid_u8 = mid as u8;
        if hi_cond(CompiledBiophysPredicate::dequantize_byte_idx(
            metric, mid_u8,
        )) {
            r_lo = mid;
        } else {
            r_hi = mid - 1;
        }
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "r_lo is bounded within idx_lo..=idx_hi (0..=255)"
    )]
    let last_idx = r_lo as u8;
    Some((first_idx, last_idx))
}

fn compile_mw_in_set_positive(values: &[f32]) -> Vec<(u16, u16)> {
    let mut pos_ivs = Vec::with_capacity(values.len());
    for &x in values {
        if let Some(iv) = EffectiveF32Interval::from_eq(x)
            && let Some(deca) =
                mw_deca_single_interval(|v| iv.satisfies_lo(v), |v| iv.satisfies_hi(v))
        {
            pos_ivs.push(deca);
        }
    }
    pos_ivs.sort_unstable_by_key(|&(lo, _)| lo);
    let mut merged: Vec<(u16, u16)> = Vec::with_capacity(pos_ivs.len());
    for (lo, hi) in pos_ivs {
        if let Some(last) = merged.last_mut()
            && lo <= last.1.saturating_add(1)
        {
            last.1 = last.1.max(hi);
        } else {
            merged.push((lo, hi));
        }
    }
    merged
}

/// Binary-searches the monotonic domain `q in 0..=65535` (`f32::from(q) * 10.0`) in $2 \times 16$
/// steps to find the inclusive `(lo_q, hi_q)` interval where `lo_cond(da) && hi_cond(da)` holds.
#[inline]
fn mw_deca_single_interval<L, H>(lo_cond: L, hi_cond: H) -> Option<(u16, u16)>
where
    L: Fn(f32) -> bool,
    H: Fn(f32) -> bool,
{
    if !lo_cond(f32::from(u16::MAX) * 10.0) {
        return None;
    }
    let mut lo = 0u32;
    let mut hi = u32::from(u16::MAX);
    while lo < hi {
        let mid = u32::midpoint(lo, hi);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "mid is bounded within 0..=65535"
        )]
        let mid_u16 = mid as u16;
        if lo_cond(f32::from(mid_u16) * 10.0) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "lo is bounded within 0..=65535"
    )]
    let first_q = lo as u16;
    if !hi_cond(f32::from(first_q) * 10.0) {
        return None;
    }

    let mut r_lo = u32::from(first_q);
    let mut r_hi = u32::from(u16::MAX);
    while r_lo < r_hi {
        let mid = (r_lo + r_hi).div_ceil(2);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "mid is bounded within 0..=65535"
        )]
        let mid_u16 = mid as u16;
        if hi_cond(f32::from(mid_u16) * 10.0) {
            r_lo = mid;
        } else {
            r_hi = mid - 1;
        }
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "r_lo is bounded within 0..=65535"
    )]
    let last_q = r_lo as u16;
    Some((first_q, last_q))
}

/// Computes the exact complement of sorted, disjoint, coalesced `(lo, hi)` intervals in `0..=u16::MAX`.
fn complement_mw_intervals(pos_ivs: &[(u16, u16)]) -> Vec<(u16, u16)> {
    if pos_ivs.is_empty() {
        return vec![(0, u16::MAX)];
    }
    let mut out = Vec::with_capacity(pos_ivs.len() + 1);
    let mut next_lo = 0u32;
    for &(lo, hi) in pos_ivs {
        let lo_u32 = u32::from(lo);
        if next_lo < lo_u32 {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "next_lo and lo_u32 - 1 are bounded within 0..=65535"
            )]
            out.push((next_lo as u16, (lo_u32 - 1) as u16));
        }
        next_lo = u32::from(hi) + 1;
    }
    if let Ok(next_u16) = u16::try_from(next_lo) {
        out.push((next_u16, u16::MAX));
    }
    out
}

/// Saturation sentinel interaction classification for a capped 1D biophysical predicate
/// (`Option<SentinelOverlap>` is 1 byte via niche optimization, `INV-DSL-OVF-DIRECT-SCAN-2`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SentinelOverlap {
    /// Predicate truth value is constant on every saturation sentinel domain and already exact in `SoA`.
    None = 1,
    /// `possible` matches zero non-sentinel bins and the predicate matches one or more sentinel values.
    SentinelOnly = 2,
    /// `possible` matches one or more non-sentinel bins and is non-constant on at least one sentinel domain.
    Mixed = 3,
}

const _: () = assert!(core::mem::size_of::<Option<SentinelOverlap>>() == 1);

/// Which saturation sentinel side(s) of `NetChargePh74` (`charge_q == ±127`, `|charge| >= 63.25`)
/// require exact overflow evaluation (`Option<ChargeSentinelSide>` is 1 byte).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ChargeSentinelSide {
    Neither = 1,
    NegOnly = 2,
    PosOnly = 3,
    Both = 4,
}

const _: () = assert!(core::mem::size_of::<Option<ChargeSentinelSide>>() == 1);

impl ChargeSentinelSide {
    #[inline]
    #[must_use]
    pub const fn includes_neg(self) -> bool {
        matches!(self, Self::NegOnly | Self::Both)
    }

    #[inline]
    #[must_use]
    pub const fn includes_pos(self) -> bool {
        matches!(self, Self::PosOnly | Self::Both)
    }
}

/// Cohesive hybrid compilation bundle for a `(BiophysicsMetric, NumericPredicate<f32>)` pair
/// (`INV-DSL-OVF-ZERO-IO-1`, `INV-DSL-OVF-MIXED-ADAPTIVE-4`, `INV-DSL-FLOAT-HYBRID-6`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledBiophysHybrid {
    /// Bit-exact bin-center quantized predicate.
    pub quantized: CompiledBiophysPredicate,
    /// `quantized` with every active saturation sentinel bin from `possible` OR'd in.
    pub quantized_with_sentinels: CompiledBiophysPredicate,
    /// Sound superset using exact asymmetric quantized cell preimages + active saturation sentinels.
    pub possible: CompiledBiophysPredicate,
    /// Raw `u8` bins where every exact value in the cell satisfies the predicate (`0` refinement needed).
    pub definite_lut: [u64; 4],
    /// Saturation sentinel interaction classification.
    pub sentinel_overlap: SentinelOverlap,
    /// Active saturation sentinel side(s) for `NetChargePh74`.
    pub charge_sentinel_side: ChargeSentinelSide,
    /// Whether this continuous float predicate is exact `=` / positive `InSet` / sub-bin narrow.
    pub is_narrow_sub_bin: bool,
}

/// Returns `true` iff `metric` is a continuous quantized `1 B/seq` float column participating in
/// hybrid boundary precision (`INV-DSL-FLOAT-HYBRID-6`).
#[inline]
#[must_use]
pub const fn is_continuous_float_metric(metric: BiophysicsMetric) -> bool {
    matches!(
        metric,
        BiophysicsMetric::IsoelectricPoint
            | BiophysicsMetric::Gravy
            | BiophysicsMetric::MaxHydropathyWindow19
            | BiophysicsMetric::AliphaticIndex
            | BiophysicsMetric::ShannonEntropyBits
            | BiophysicsMetric::FractionChargedResidues
            | BiophysicsMetric::AromaticPct
            | BiophysicsMetric::CysPct
            | BiophysicsMetric::ProPct
            | BiophysicsMetric::Uv280Extinction
            | BiophysicsMetric::NetChargePh74
    )
}

/// Quantization bin step $\Delta$ for `metric`.
#[inline]
#[must_use]
pub const fn biophys_metric_bin_step(metric: BiophysicsMetric) -> f32 {
    match metric {
        BiophysicsMetric::IsoelectricPoint => 0.05,
        BiophysicsMetric::Gravy | BiophysicsMetric::MaxHydropathyWindow19 => 0.04,
        BiophysicsMetric::NetChargePh74
        | BiophysicsMetric::CysPct
        | BiophysicsMetric::ProPct
        | BiophysicsMetric::AromaticPct => 0.5,
        BiophysicsMetric::ShannonEntropyBits | BiophysicsMetric::Uv280Extinction => 0.02,
        BiophysicsMetric::AliphaticIndex => 2.0,
        BiophysicsMetric::FractionChargedResidues => 0.005,
        BiophysicsMetric::MolecularWeightDa => 10.0,
        BiophysicsMetric::CysCount
        | BiophysicsMetric::ProCount
        | BiophysicsMetric::TrpTyrCount
        | BiophysicsMetric::Topology
        | BiophysicsMetric::LongestIdr => 1.0,
    }
}

/// Returns the exact asymmetric preimage interval `[lo, hi]` (`lo <= hi`) of canonical
/// `BiophysicsSummaryDto` display-rounded values that can quantize to raw `u8` byte `idx`
/// for `metric`, computed in `f64` integer-numerator arithmetic before narrowing to `f32`
/// (`INV-DSL-FLOAT-HYBRID-6`, `INV-DSL-F32-EXACT-ORDER-4`).
#[must_use]
pub fn quantized_byte_cell_bounds(metric: BiophysicsMetric, idx: u8) -> (f32, f32) {
    match metric {
        BiophysicsMetric::IsoelectricPoint => {
            // 12-step Henderson-Hasselbalch bisection half-width (14/8192) + 2-decimal display half-step (0.005)
            const PI_EXTRA: f64 = 0.005 + (14.0 / 8192.0) + 1e-4;
            const PI_MARGIN: f64 = 0.025 + PI_EXTRA;
            if idx == 0 {
                f64_cell_to_f32(0.0, 2.025 + PI_EXTRA, 0.0, 14.0)
            } else {
                let c = f64::from(200u16 + 5u16 * u16::from(idx)) / 100.0;
                f64_cell_to_f32(c - PI_MARGIN, c + PI_MARGIN, 0.0, 14.0)
            }
        }
        BiophysicsMetric::Gravy | BiophysicsMetric::MaxHydropathyWindow19 => {
            signed_sign_preserving_cell(idx, 40.0 / 1000.0, 0.0005, 4.5, None)
        }
        BiophysicsMetric::NetChargePh74 => {
            signed_sign_preserving_cell(idx, 0.5, 0.005, 65_536.0, Some(63.25))
        }
        BiophysicsMetric::AliphaticIndex => {
            unsigned_sign_preserving_cell(idx, 2.0, 0.005, 195, 390.0, None)
        }
        BiophysicsMetric::ShannonEntropyBits => {
            unsigned_sign_preserving_cell(idx, 20.0 / 1000.0, 0.0005, 216, 4.322, None)
        }
        BiophysicsMetric::FractionChargedResidues => {
            unsigned_sign_preserving_cell(idx, 5.0 / 1000.0, 0.0005, 200, 1.0, None)
        }
        BiophysicsMetric::AromaticPct | BiophysicsMetric::CysPct | BiophysicsMetric::ProPct => {
            unsigned_sign_preserving_cell(idx, 0.5, 0.005, 200, 100.0, None)
        }
        BiophysicsMetric::Uv280Extinction => {
            unsigned_sign_preserving_cell(idx, 20.0 / 1000.0, 0.0005, 255, 30.0, Some(5.09))
        }
        BiophysicsMetric::CysCount | BiophysicsMetric::ProCount | BiophysicsMetric::TrpTyrCount => {
            if idx == u8::MAX {
                (255.0, f32::from(u16::MAX))
            } else {
                let v = f32::from(idx);
                (v, v)
            }
        }
        BiophysicsMetric::Topology
        | BiophysicsMetric::LongestIdr
        | BiophysicsMetric::MolecularWeightDa => {
            let v = f32::from(idx);
            (v, v)
        }
    }
}

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "lo and hi are finite biophysical domain values clamped to [dom_min, dom_max] within [-65536.0, 65536.0]"
)]
fn f64_cell_to_f32(lo: f64, hi: f64, dom_min: f64, dom_max: f64) -> (f32, f32) {
    (
        lo.clamp(dom_min, dom_max) as f32,
        hi.clamp(dom_min, dom_max) as f32,
    )
}

#[inline]
fn unsigned_sign_preserving_cell(
    idx: u8,
    step: f64,
    display_half: f64,
    max_q: u8,
    dom_max: f64,
    sentinel_lo: Option<f64>,
) -> (f32, f32) {
    let extra = display_half + 1e-4;
    if idx == 0 {
        return (0.0, 0.0);
    }
    if idx == 1 {
        return f64_cell_to_f32(0.0, 1.5 * step + extra, 0.0, dom_max);
    }
    let margin = 0.5 * step + extra;
    if idx >= max_q {
        let lo = sentinel_lo.map_or_else(|| f64::from(max_q) * step - margin, |s| s - extra);
        return f64_cell_to_f32(lo, dom_max, 0.0, dom_max);
    }
    let c = f64::from(idx) * step;
    f64_cell_to_f32(c - margin, c + margin, 0.0, dom_max)
}

#[inline]
fn signed_sign_preserving_cell(
    idx: u8,
    step: f64,
    display_half: f64,
    dom_abs: f64,
    sentinel_abs: Option<f64>,
) -> (f32, f32) {
    let extra = display_half + 1e-4;
    let q = i16::from(idx) - 128;
    if q == 0 {
        return (0.0, 0.0);
    }
    if q == 1 {
        return f64_cell_to_f32(0.0, 1.5 * step + extra, -dom_abs, dom_abs);
    }
    if q == -1 {
        return f64_cell_to_f32(-(1.5 * step + extra), 0.0, -dom_abs, dom_abs);
    }
    if let Some(sat) = sentinel_abs {
        if q <= -127 {
            return f64_cell_to_f32(-dom_abs, (-sat + extra).min(0.0), -dom_abs, dom_abs);
        }
        if q >= 127 {
            return f64_cell_to_f32((sat - extra).max(0.0), dom_abs, -dom_abs, dom_abs);
        }
    }
    let margin = 0.5 * step + extra;
    let c = f64::from(q) * step;
    f64_cell_to_f32(c - margin, c + margin, -dom_abs, dom_abs)
}

fn in_set_cell_overlap(values: &[f32], lo: f32, hi: f32) -> (bool, bool) {
    let mut intervals: Vec<(f32, f32)> = values
        .iter()
        .filter_map(|&v| EffectiveF32Interval::from_eq(v).map(|iv| (iv.lo.value, iv.hi.value)))
        .collect();
    if intervals.is_empty() {
        return (false, false);
    }
    let pos_p = intervals.iter().any(|&(a, b)| hi >= a && lo <= b);
    if !pos_p {
        return (false, false);
    }
    intervals.sort_unstable_by(|x, y| x.0.total_cmp(&y.0));
    let mut merged_lo = intervals[0].0;
    let mut merged_hi = intervals[0].1;
    let mut pos_d = false;
    for &(a, b) in &intervals[1..] {
        if a <= merged_hi {
            merged_hi = merged_hi.max(b);
        } else {
            if lo >= merged_lo && hi <= merged_hi {
                pos_d = true;
                break;
            }
            merged_lo = a;
            merged_hi = b;
        }
    }
    if lo >= merged_lo && hi <= merged_hi {
        pos_d = true;
    }
    (pos_p, pos_d)
}

fn discrete_sentinel_u16_overlap(
    pred: &NumericPredicate<f32>,
    sent_min: u16,
    sent_max: u16,
) -> (bool, bool) {
    let (pos_p, pos_d) = match &pred.pred {
        PositiveNumericPredicate::InSet { values } => {
            let mut matched = false;
            for &v in values {
                if let Some(iv) = EffectiveF32Interval::from_eq(v)
                    && iv.discrete_u16_overlap(sent_min, sent_max).0
                {
                    matched = true;
                    break;
                }
            }
            (matched, false)
        }
        other => other.effective_f32_interval().map_or((false, false), |iv| {
            iv.discrete_u16_overlap(sent_min, sent_max)
        }),
    };
    match pred.polarity {
        PredicatePolarity::Positive => (pos_p, pos_d),
        PredicatePolarity::Negated => (!pos_d, !pos_p),
    }
}

fn classify_u8_sentinel_overlap(
    metric: BiophysicsMetric,
    possible_lut: [u64; 4],
    definite_lut: [u64; 4],
) -> (SentinelOverlap, ChargeSentinelSide, [u64; 4]) {
    match metric {
        BiophysicsMetric::CysCount
        | BiophysicsMetric::ProCount
        | BiophysicsMetric::TrpTyrCount
        | BiophysicsMetric::Uv280Extinction => {
            const BIT_255: u64 = 1u64 << 63;
            let sent_p = (possible_lut[3] & BIT_255) != 0;
            let sent_d = (definite_lut[3] & BIT_255) != 0;
            let non_sent_p = (possible_lut[0]
                | possible_lut[1]
                | possible_lut[2]
                | (possible_lut[3] & !BIT_255))
                != 0;
            if sent_p == sent_d {
                (SentinelOverlap::None, ChargeSentinelSide::Neither, [0; 4])
            } else if !non_sent_p {
                (
                    SentinelOverlap::SentinelOnly,
                    ChargeSentinelSide::Neither,
                    [0, 0, 0, BIT_255],
                )
            } else {
                (
                    SentinelOverlap::Mixed,
                    ChargeSentinelSide::Neither,
                    [0, 0, 0, BIT_255],
                )
            }
        }
        BiophysicsMetric::NetChargePh74 => {
            const BIT_1: u64 = 1u64 << 1;
            const BIT_255: u64 = 1u64 << 63;
            let neg_p = (possible_lut[0] & BIT_1) != 0;
            let neg_d = (definite_lut[0] & BIT_1) != 0;
            let pos_p = (possible_lut[3] & BIT_255) != 0;
            let pos_d = (definite_lut[3] & BIT_255) != 0;
            let neg_mixed = neg_p && !neg_d;
            let pos_mixed = pos_p && !pos_d;
            let non_sent_p = ((possible_lut[0] & !BIT_1)
                | possible_lut[1]
                | possible_lut[2]
                | (possible_lut[3] & !BIT_255))
                != 0;
            let side = match (neg_mixed, pos_mixed) {
                (false, false) => ChargeSentinelSide::Neither,
                (true, false) => ChargeSentinelSide::NegOnly,
                (false, true) => ChargeSentinelSide::PosOnly,
                (true, true) => ChargeSentinelSide::Both,
            };
            if side == ChargeSentinelSide::Neither {
                (SentinelOverlap::None, side, [0; 4])
            } else {
                let mut sm = [0u64; 4];
                if neg_mixed {
                    sm[0] |= BIT_1;
                }
                if pos_mixed {
                    sm[3] |= BIT_255;
                }
                let overlap = if non_sent_p {
                    SentinelOverlap::Mixed
                } else {
                    SentinelOverlap::SentinelOnly
                };
                (overlap, side, sm)
            }
        }
        _ => (SentinelOverlap::None, ChargeSentinelSide::Neither, [0; 4]),
    }
}

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "clamped onto finite [0.0, u32::MAX] in f64 before casting to u32"
)]
fn f64_to_u32_clamped(v: f64) -> u32 {
    v.clamp(0.0, f64::from(u32::MAX)) as u32
}

fn compile_mw_exact_da_in_set_positive(values: &[f32]) -> Vec<(u32, u32)> {
    let mut pos_ivs: Vec<(u32, u32)> = values
        .iter()
        .filter_map(|&x| {
            EffectiveF32Interval::from_eq(x).and_then(EffectiveF32Interval::exact_u32_range)
        })
        .collect();
    pos_ivs.sort_unstable_by_key(|&(lo, _)| lo);
    let mut merged: Vec<(u32, u32)> = Vec::with_capacity(pos_ivs.len());
    for (lo, hi) in pos_ivs {
        if let Some(last) = merged.last_mut()
            && lo <= last.1.saturating_add(1)
        {
            last.1 = last.1.max(hi);
        } else {
            merged.push((lo, hi));
        }
    }
    merged
}

fn complement_u32_intervals(pos_ivs: &[(u32, u32)]) -> Vec<(u32, u32)> {
    if pos_ivs.is_empty() {
        return vec![(0, u32::MAX)];
    }
    let mut out = Vec::with_capacity(pos_ivs.len() + 1);
    let mut next_lo = 0u64;
    for &(lo, hi) in pos_ivs {
        let lo_64 = u64::from(lo);
        if next_lo < lo_64 {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "next_lo and lo_64 - 1 are bounded within 0..=u32::MAX"
            )]
            out.push((next_lo as u32, (lo_64 - 1) as u32));
        }
        next_lo = u64::from(hi) + 1;
    }
    if let Ok(next_u32) = u32::try_from(next_lo) {
        out.push((next_u32, u32::MAX));
    }
    out
}

/// Cohesive N/C-terminal polypeptide sub-window biophysical predicate with strictly-positive
/// inner bounds and outer [`PredicatePolarity`] (`INV-SWAR-TERMINAL-BIOPHYS-1`, `INV-TERMINUS-POLARITY-OUTER-2`).
///
/// Biological [`SequenceTermini`] intactness is gated strictly inside the positive match before
/// `polarity` inversion, preserving `eval(n_term_gravy(w) != x) == eval(NOT (n_term_gravy(w) = x))`
/// on truncated fragments.
#[derive(Clone, Debug, PartialEq)]
pub struct TerminalWindowPredicate {
    pub terminus: TerminusKind,
    pub metric: TerminalMetricKind,
    pub window_len: u8,
    pub bounds: PositiveNumericPredicate<f32>,
    pub polarity: PredicatePolarity,
}

impl TerminalWindowPredicate {
    /// Constructs a [`TerminalWindowPredicate`] from a polarized [`NumericPredicate<f32>`].
    #[inline]
    #[must_use]
    pub fn from_polarized(
        terminus: TerminusKind,
        metric: TerminalMetricKind,
        window_len: u8,
        polarized: NumericPredicate<f32>,
    ) -> Self {
        Self {
            terminus,
            metric,
            window_len,
            bounds: polarized.pred,
            polarity: polarized.polarity,
        }
    }

    /// Evaluates the inner strictly-positive bounds against precomputed [`TerminalBiophysMetrics`].
    #[inline]
    #[must_use]
    pub fn matches_metrics_positive(&self, m: TerminalBiophysMetrics) -> bool {
        self.bounds.matches_f32(m.metric_value(self.metric))
    }

    /// Evaluates this predicate (with polarity) against precomputed [`TerminalBiophysMetrics`]
    /// assuming the terminus is intact.
    #[inline]
    #[must_use]
    pub fn matches_metrics(&self, m: TerminalBiophysMetrics) -> bool {
        self.polarity.apply(self.matches_metrics_positive(m))
    }

    /// Evaluates the inner strictly-positive predicate on a 5-bit packed sequence slice (`0` heap allocations).
    #[inline]
    #[must_use]
    pub fn matches_packed_positive(
        &self,
        packed_seq: &[u8],
        seq_len: usize,
        termini: SequenceTermini,
    ) -> bool {
        let m = eval_terminal_biophysics_packed(
            packed_seq,
            seq_len,
            self.terminus,
            self.window_len,
            termini,
        );
        self.matches_metrics_positive(m)
    }

    /// Evaluates this predicate directly on a 5-bit packed sequence slice assuming both termini are intact.
    #[inline]
    #[must_use]
    pub fn matches_packed(&self, packed_seq: &[u8], seq_len: usize) -> bool {
        self.polarity.apply(self.matches_packed_positive(
            packed_seq,
            seq_len,
            SequenceTermini::BOTH_INTACT,
        ))
    }

    /// Evaluates the inner strictly-positive predicate on an unpacked `&[Residue]` slice.
    #[inline]
    #[must_use]
    pub fn matches_residues_positive(&self, seq: &[Residue], termini: SequenceTermini) -> bool {
        let m = eval_terminal_biophysics_residues(seq, self.terminus, self.window_len, termini);
        self.matches_metrics_positive(m)
    }

    /// Evaluates this predicate on an unpacked `&[Residue]` slice assuming both termini are intact.
    #[inline]
    #[must_use]
    pub fn matches_residues(&self, seq: &[Residue]) -> bool {
        self.polarity
            .apply(self.matches_residues_positive(seq, SequenceTermini::BOTH_INTACT))
    }

    /// Evaluates this predicate directly on a 5-bit packed sequence slice gated by biological
    /// [`SequenceTermini`] intactness strictly **before** outer polarity inversion
    /// (`INV-TERMINUS-POLARITY-OUTER-2`).
    #[inline]
    #[must_use]
    pub fn matches_packed_with_termini(
        &self,
        packed_seq: &[u8],
        seq_len: usize,
        termini: SequenceTermini,
    ) -> bool {
        let raw_hit = self.terminus.is_intact_in(termini)
            && self.matches_packed_positive(packed_seq, seq_len, termini);
        self.polarity.apply(raw_hit)
    }

    /// Evaluates this predicate on an unpacked `&[Residue]` sequence slice gated by biological
    /// [`SequenceTermini`] intactness strictly **before** outer polarity inversion
    /// (`INV-TERMINUS-POLARITY-OUTER-2`).
    #[inline]
    #[must_use]
    pub fn matches_residues_with_termini(&self, seq: &[Residue], termini: SequenceTermini) -> bool {
        let raw_hit =
            self.terminus.is_intact_in(termini) && self.matches_residues_positive(seq, termini);
        self.polarity.apply(raw_hit)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn effective_f32_interval_strict_ieee754_total_order_and_trichotomy() {
        let c = 6.509_95_f32;
        let lt = PositiveNumericPredicate::Compare {
            op: PositiveCompOp::Lt,
            val: c,
        };
        let eq = PositiveNumericPredicate::Compare {
            op: PositiveCompOp::Eq,
            val: c,
        };
        let le = PositiveNumericPredicate::Compare {
            op: PositiveCompOp::Le,
            val: c,
        };
        let ge = PositiveNumericPredicate::Compare {
            op: PositiveCompOp::Ge,
            val: c,
        };
        let gt = PositiveNumericPredicate::Compare {
            op: PositiveCompOp::Gt,
            val: c,
        };
        let iv_lt = lt.effective_f32_interval().expect("lt interval");
        let iv_eq = eq.effective_f32_interval().expect("eq interval");
        let iv_le = le.effective_f32_interval().expect("le interval");
        let iv_ge = ge.effective_f32_interval().expect("ge interval");
        let iv_gt = gt.effective_f32_interval().expect("gt interval");

        // Exact union closure and strict trichotomy (zero epsilon bleed).
        assert_eq!(iv_lt.union_if_contiguous(iv_eq), Some(iv_le));
        assert_eq!(iv_eq.union_if_contiguous(iv_gt), Some(iv_ge));
        assert!(iv_lt.intersect(iv_ge).is_none());
        assert!(iv_lt.intersect(iv_eq).is_none());
        assert!(iv_le.intersect(iv_gt).is_none());

        // Strict single-ULP discrimination: even 5e-6 away must NOT match `=`, `<=`, or `>=`.
        assert!(eq.matches_f32(c));
        assert!(le.matches_f32(c));
        assert!(ge.matches_f32(c));
        assert!(!lt.matches_f32(c));
        assert!(!gt.matches_f32(c));
        assert!(!eq.matches_f32(6.509_955_f32));
        assert!(!le.matches_f32(6.509_955_f32));
        assert!(!ge.matches_f32(6.509_945_f32));

        // Negation duality and -0.0 == 0.0 / NaN / Inf handling.
        for v in [
            0.0_f32,
            -0.0_f32,
            0.000_005_f32,
            0.877_005_f32,
            c,
            f32::from_bits(c.to_bits() - 1),
            f32::from_bits(c.to_bits() + 1),
        ] {
            assert_eq!(!lt.matches_f32(v), ge.matches_f32(v));
            assert_eq!(!gt.matches_f32(v), le.matches_f32(v));
            assert_eq!(lt.matches_f32(v) || eq.matches_f32(v), le.matches_f32(v));
        }
        let eq_zero = PositiveNumericPredicate::Compare {
            op: PositiveCompOp::Eq,
            val: 0.0_f32,
        };
        assert!(eq_zero.matches_f32(-0.0_f32));
        for non_finite in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(!eq.matches_f32(non_finite));
            assert!(!le.matches_f32(non_finite));
            assert!(!ge.matches_f32(non_finite));
        }

        // Open interval strictly contained inside closed interval.
        let open = PositiveNumericPredicate::Interval {
            lo: RangeBound::excluded(2.0_f32),
            hi: RangeBound::excluded(3.0_f32),
        };
        let closed = PositiveNumericPredicate::Interval {
            lo: RangeBound::included(2.0_f32),
            hi: RangeBound::included(3.0_f32),
        };
        assert!(!open.matches_f32(2.0));
        assert!(!open.matches_f32(3.0));
        assert!(open.matches_f32(2.5));
        assert!(closed.matches_f32(2.0));
        assert!(closed.matches_f32(3.0));
        assert!(
            PositiveNumericPredicate::Interval {
                lo: RangeBound::excluded(2.0_f32),
                hi: RangeBound::excluded(2.0_f32),
            }
            .effective_f32_interval()
            .is_none()
        );
    }

    #[test]
    fn quantized_dequantize_matches_biophysics_summary_dto_bit_exact_across_all_256_bins() {
        use crate::biophysics::{BiophysicsSummaryDto, i8_to_u8_biased};
        use crate::types::RawSeqBiophys;

        for idx in 0..=255u8 {
            let signed_q = (idx ^ 0x80).cast_signed();
            let raw = RawSeqBiophys {
                pi_q: idx,
                charge_q: signed_q,
                gravy_q: signed_q,
                cys: idx,
                aromatic_pct_q: idx.min(200),
                trp_tyr: idx,
                entropy_q: idx.min(216),
                ai_q: idx.min(195),
                pro: idx,
                a280_q: idx,
                fcr_q: idx.min(200),
                max_hydro_19_q: signed_q,
                topology_q: 0,
                longest_idr: idx,
            };
            let dto = BiophysicsSummaryDto::from_raw_seq_biophys_quantized(raw, 100, 110, 100);
            assert_eq!(
                CompiledBiophysPredicate::dequantize_byte_idx(
                    BiophysicsMetric::IsoelectricPoint,
                    idx
                )
                .to_bits(),
                dto.pi.to_bits()
            );
            if signed_q != i8::MIN {
                let biased = i8_to_u8_biased(signed_q);
                assert_eq!(
                    CompiledBiophysPredicate::dequantize_byte_idx(BiophysicsMetric::Gravy, biased)
                        .to_bits(),
                    dto.gravy.to_bits()
                );
                assert_eq!(
                    CompiledBiophysPredicate::dequantize_byte_idx(
                        BiophysicsMetric::MaxHydropathyWindow19,
                        biased
                    )
                    .to_bits(),
                    dto.max_hydro_19.to_bits()
                );
            }
            assert_eq!(
                CompiledBiophysPredicate::dequantize_byte_idx(
                    BiophysicsMetric::ShannonEntropyBits,
                    raw.entropy_q
                )
                .to_bits(),
                dto.seq_entropy.to_bits()
            );
            assert_eq!(
                CompiledBiophysPredicate::dequantize_byte_idx(
                    BiophysicsMetric::Uv280Extinction,
                    raw.a280_q
                )
                .to_bits(),
                dto.a280_01pct.to_bits()
            );
            assert_eq!(
                CompiledBiophysPredicate::dequantize_byte_idx(
                    BiophysicsMetric::FractionChargedResidues,
                    raw.fcr_q
                )
                .to_bits(),
                dto.fcr.to_bits()
            );
        }

        // Exact decimal queries match their quantized bins with zero epsilon widening.
        for (metric, target, expected_idx) in [
            (BiophysicsMetric::IsoelectricPoint, 7.15_f32, 103u8),
            (BiophysicsMetric::Gravy, -0.48_f32, 116u8),
            (BiophysicsMetric::FractionChargedResidues, 0.145_f32, 29u8),
            (BiophysicsMetric::ShannonEntropyBits, 3.16_f32, 158u8),
        ] {
            let np = NumericPredicate::compare(CompOp::Eq, target);
            let fast = np.compile_biophys_predicate(metric);
            let scan = CompiledBiophysPredicate::from_predicate(metric, |v| np.matches_f32(v));
            assert_eq!(fast, scan, "fast vs scan parity for {metric:?} = {target}");
            assert_eq!(fast.active_quantized_bins(), 1);
            assert_eq!(fast.min_active_u8_bin(), Some(expected_idx));
            let hybrid = np.compile_biophys_hybrid(metric);
            let (lo, hi) = quantized_byte_cell_bounds(metric, expected_idx);
            assert!(lo <= target && target <= hi);
            assert!(
                (hybrid.possible.lut256().expect("lut")[(expected_idx >> 6) as usize]
                    & (1u64 << (expected_idx & 63)))
                    != 0
            );
        }
    }

    #[test]
    fn terminal_window_predicate_gates_termini_before_polarity() {
        let seq = vec![Residue::A; 24];
        let intact = SequenceTermini::from_flags(true, true);
        let trunc_n = SequenceTermini::from_flags(false, true);

        let eq_zero = TerminalWindowPredicate {
            terminus: TerminusKind::NTerm,
            metric: TerminalMetricKind::Gravy,
            window_len: 20,
            bounds: PositiveNumericPredicate::Compare {
                op: PositiveCompOp::Eq,
                val: 1.8,
            },
            polarity: PredicatePolarity::Positive,
        };
        let ne_zero = TerminalWindowPredicate {
            polarity: PredicatePolarity::Negated,
            ..eq_zero.clone()
        };

        // On intact N-term poly-Ala (GRAVY == 1.8): `= 1.8` is true, `!= 1.8` is false.
        assert!(eq_zero.matches_residues_with_termini(&seq, intact));
        assert!(!ne_zero.matches_residues_with_termini(&seq, intact));

        // On truncated N-term: `= 1.8` is false, `!= 1.8` is true == `NOT (= 1.8)`.
        assert!(!eq_zero.matches_residues_with_termini(&seq, trunc_n));
        assert!(ne_zero.matches_residues_with_termini(&seq, trunc_n));
    }

    #[test]
    fn bool_and_conformation_polarized_predicates_preserve_polarity() {
        assert!(BoolPredicate::eq(true).effective_value());
        assert!(!BoolPredicate::eq(false).effective_value());
        assert!(!BoolPredicate::ne(true).effective_value());
        assert!(BoolPredicate::ne(false).effective_value());
        assert!(BoolPredicate::eq(false).is_positive());
        assert!(BoolPredicate::ne(true).is_negated());
        assert_ne!(BoolPredicate::eq(false), BoolPredicate::ne(true));

        for bp in [
            BoolPredicate::eq(true),
            BoolPredicate::eq(false),
            BoolPredicate::ne(true),
            BoolPredicate::ne(false),
        ] {
            for val in [false, true] {
                assert_eq!(bp.matches(val), val == bp.effective_value());
                assert_eq!(bp.invert_total().matches(val), !bp.matches(val));
            }
            let cf = Polarized::<ConformationFilter>::from_bool_predicate(bp);
            for has_3d in [false, true] {
                assert_eq!(cf.matches(has_3d), cf.effective_filter().matches(has_3d));
                assert_eq!(cf.invert_total().matches(has_3d), !cf.matches(has_3d));
            }
        }
    }
}
