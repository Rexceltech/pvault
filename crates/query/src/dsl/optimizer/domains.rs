//! Discrete integer and floating-point domain interval algebra for AST optimization.

use crate::dsl::ast::{
    BoundKind, CompOp, EffectiveF32Interval, NumericPredicate, PositiveCompOp,
    PositiveNumericPredicate, PredicatePolarity, RangeBound,
};

/// Exact 256-bit value set covering the full `u8` domain (`0..=255`) for discrete count columns
/// (`tm_helices`, `coiled_coils`) without artificially capping at `64`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) struct U8Bitset256(pub(super) [u64; 4]);

impl U8Bitset256 {
    pub(super) const ALL: Self = Self([u64::MAX; 4]);
    pub(super) const ONLY_ZERO: Self = Self([1, 0, 0, 0]);

    pub(super) fn from_predicate(np: &NumericPredicate<u8>) -> Self {
        let mut bits = [0u64; 4];
        for k in 0..=u8::MAX {
            if np.matches_ord(k) {
                bits[usize::from(k >> 6)] |= 1u64 << (k & 63);
            }
        }
        Self(bits)
    }

    #[inline]
    pub(super) fn intersect(&mut self, other: Self) {
        for (dst, src) in self.0.iter_mut().zip(other.0) {
            *dst &= src;
        }
    }

    #[inline]
    pub(super) const fn is_empty(self) -> bool {
        (self.0[0] | self.0[1] | self.0[2] | self.0[3]) == 0
    }

    #[inline]
    pub(super) const fn is_all(self) -> bool {
        (self.0[0] & self.0[1] & self.0[2] & self.0[3]) == u64::MAX
    }

    #[inline]
    pub(super) const fn is_only_zero(self) -> bool {
        self.0[0] == Self::ONLY_ZERO.0[0] && self.0[1] == 0 && self.0[2] == 0 && self.0[3] == 0
    }

    #[inline]
    pub(super) fn min_value(self) -> Option<u8> {
        for (w, &word) in self.0.iter().enumerate() {
            if word != 0 {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "w in 0..4 and trailing_zeros in 0..64 so w*64 + bit is in 0..=255"
                )]
                return Some((w * 64 + word.trailing_zeros() as usize) as u8);
            }
        }
        None
    }
}

/// Sound exact `f32` interval tracker backed exclusively by [`EffectiveF32Interval`]
/// (`INV-DSL-F32-EPS-UNIFIED-4`) so contradictory continuous-float conjunctions fold to `Empty`
/// while valid narrow sub-bin conjunctions remain satisfiable.
#[derive(Copy, Clone, Debug)]
pub(crate) struct ExactF32Interval(Option<EffectiveF32Interval>);

impl ExactF32Interval {
    #[inline]
    pub(crate) const fn full(domain_min: f32, domain_max: f32) -> Self {
        Self(Some(EffectiveF32Interval::full(domain_min, domain_max)))
    }

    #[inline]
    pub(crate) fn strictly_below(self, min_val: f32) -> bool {
        self.0.is_none_or(|iv| iv.strictly_below(min_val))
    }

    pub(crate) fn tighten(&mut self, np: &NumericPredicate<f32>) {
        if np.is_negated() {
            return;
        }
        let Some(cur) = self.0 else {
            return;
        };
        let next_iv = match &np.pred {
            PositiveNumericPredicate::InSet { values } => {
                let mut hull: Option<(f32, f32)> = None;
                for &v in values {
                    if let Some(eq_iv) = EffectiveF32Interval::from_eq(v) {
                        hull = Some(match hull {
                            Some((lo, hi)) => (lo.min(eq_iv.lo.value), hi.max(eq_iv.hi.value)),
                            None => (eq_iv.lo.value, eq_iv.hi.value),
                        });
                    }
                }
                hull.map(|(lo, hi)| EffectiveF32Interval::full(lo, hi))
            }
            other => other.effective_f32_interval(),
        };
        self.0 = next_iv.and_then(|iv| cur.intersect(iv));
    }

    #[inline]
    pub(super) const fn is_empty(self) -> bool {
        self.0.is_none()
    }
}

pub(super) trait DiscreteDomainVal: Copy + Ord + Eq {
    fn checked_increment(self) -> Option<Self>;
    fn checked_decrement(self) -> Option<Self>;
}

impl DiscreteDomainVal for u8 {
    #[inline]
    fn checked_increment(self) -> Option<Self> {
        self.checked_add(1)
    }

    #[inline]
    fn checked_decrement(self) -> Option<Self> {
        self.checked_sub(1)
    }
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
pub(super) struct DiscreteInterval<T: Copy + Ord> {
    pub(super) lo: T,
    pub(super) hi: T,
    excluded: bool,
    pub(super) not_eq: Vec<T>,
    pub(super) not_between: Vec<(T, T)>,
}

impl<T: Copy + Ord> DiscreteInterval<T> {
    pub(super) const fn full(min_val: T, max_val: T) -> Self {
        Self {
            lo: min_val,
            hi: max_val,
            excluded: false,
            not_eq: Vec::new(),
            not_between: Vec::new(),
        }
    }

    pub(super) fn tighten_lo(&mut self, new_lo: T) -> bool {
        if new_lo > self.lo {
            self.lo = new_lo;
            true
        } else {
            false
        }
    }

    pub(super) fn tighten_hi(&mut self, new_hi: T) -> bool {
        if new_hi < self.hi {
            self.hi = new_hi;
            true
        } else {
            false
        }
    }

    pub(super) fn is_contradictory(&self) -> bool {
        self.excluded || self.lo > self.hi
    }

    pub(super) fn record_ne(&mut self, val: T) {
        if !self.not_eq.contains(&val) {
            self.not_eq.push(val);
        }
    }

    pub(super) fn record_not_between(&mut self, min: T, max: T) {
        if !self.not_between.contains(&(min, max)) {
            self.not_between.push((min, max));
        }
    }
}

pub(super) fn trim_interval_exclusions<T: DiscreteDomainVal>(iv: &mut DiscreteInterval<T>) -> bool {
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

fn resolve_discrete_bounds<T: DiscreteDomainVal>(
    lo: RangeBound<T>,
    hi: RangeBound<T>,
) -> Option<(T, T)> {
    let min = match lo.kind {
        BoundKind::Included => lo.value,
        BoundKind::Excluded => lo.value.checked_increment()?,
    };
    let max = match hi.kind {
        BoundKind::Included => hi.value,
        BoundKind::Excluded => hi.value.checked_decrement()?,
    };
    (min <= max).then_some((min, max))
}

pub(super) fn tighten_interval<T: DiscreteDomainVal>(
    iv: &mut DiscreteInterval<T>,
    np: &NumericPredicate<T>,
) -> bool {
    let mut changed = false;
    match (&np.pred, np.polarity) {
        (PositiveNumericPredicate::Compare { op, val }, PredicatePolarity::Positive) => match op {
            PositiveCompOp::Eq => {
                changed |= iv.tighten_lo(*val);
                changed |= iv.tighten_hi(*val);
            }
            PositiveCompOp::Lt => {
                if let Some(prev) = val.checked_decrement() {
                    changed |= iv.tighten_hi(prev);
                } else {
                    iv.excluded = true;
                    changed = true;
                }
            }
            PositiveCompOp::Le => {
                changed |= iv.tighten_hi(*val);
            }
            PositiveCompOp::Gt => {
                if let Some(next) = val.checked_increment() {
                    changed |= iv.tighten_lo(next);
                } else {
                    iv.excluded = true;
                    changed = true;
                }
            }
            PositiveCompOp::Ge => {
                changed |= iv.tighten_lo(*val);
            }
        },
        (PositiveNumericPredicate::Compare { op, val }, PredicatePolarity::Negated) => match op {
            PositiveCompOp::Eq => {
                iv.record_ne(*val);
            }
            PositiveCompOp::Lt => {
                changed |= iv.tighten_lo(*val);
            }
            PositiveCompOp::Le => {
                if let Some(next) = val.checked_increment() {
                    changed |= iv.tighten_lo(next);
                } else {
                    iv.excluded = true;
                    changed = true;
                }
            }
            PositiveCompOp::Gt => {
                changed |= iv.tighten_hi(*val);
            }
            PositiveCompOp::Ge => {
                if let Some(prev) = val.checked_decrement() {
                    changed |= iv.tighten_hi(prev);
                } else {
                    iv.excluded = true;
                    changed = true;
                }
            }
        },
        (PositiveNumericPredicate::Interval { lo, hi }, PredicatePolarity::Positive) => {
            if let Some((min, max)) = resolve_discrete_bounds(*lo, *hi) {
                changed |= iv.tighten_lo(min);
                changed |= iv.tighten_hi(max);
            } else {
                iv.excluded = true;
                changed = true;
            }
        }
        (PositiveNumericPredicate::Interval { lo, hi }, PredicatePolarity::Negated) => {
            if let Some((min, max)) = resolve_discrete_bounds(*lo, *hi) {
                iv.record_not_between(min, max);
            }
        }
        (PositiveNumericPredicate::InSet { values }, PredicatePolarity::Positive) => {
            if let (Some(&lo), Some(&hi)) = (values.iter().min(), values.iter().max()) {
                changed |= iv.tighten_lo(lo);
                changed |= iv.tighten_hi(hi);
            } else {
                iv.excluded = true;
                changed = true;
            }
        }
        (PositiveNumericPredicate::InSet { values }, PredicatePolarity::Negated) => {
            for &v in values {
                iv.record_ne(v);
            }
        }
    }
    changed |= trim_interval_exclusions(iv);
    changed
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum DomainVerdict {
    Keep,
    AlwaysTrue,
    AlwaysFalse,
}

/// Checks if an `f32` predicate is statically impossible or tautological over `[domain_min, domain_max]`
/// via the unified [`EffectiveF32Interval`] / `cell_overlap` single source of truth (`INV-DSL-F32-EPS-UNIFIED-4`).
pub(super) fn check_f32_domain_bounds(
    np: &NumericPredicate<f32>,
    domain_min: f32,
    domain_max: f32,
) -> DomainVerdict {
    let (possible, definite) = np.cell_overlap(domain_min, domain_max);
    if !possible {
        DomainVerdict::AlwaysFalse
    } else if definite {
        DomainVerdict::AlwaysTrue
    } else {
        DomainVerdict::Keep
    }
}

/// Returns `true` iff `np` is a negated discrete interval (`NOT IN (lo..hi)`) whose positive inner
/// interval contains zero values in `[dom_lo, dom_hi]`, making `np` a discrete domain tautology.
#[inline]
pub(super) fn is_negated_empty_discrete_interval<T: DiscreteDomainVal>(
    np: &NumericPredicate<T>,
    dom_lo: T,
    dom_hi: T,
) -> bool {
    if !np.is_negated() {
        return false;
    }
    let PositiveNumericPredicate::Interval { lo, hi } = &np.pred else {
        return false;
    };
    resolve_discrete_bounds(*lo, *hi).is_none_or(|(min, max)| min > dom_hi || max < dom_lo)
}

pub(super) fn map_numeric_to_u8<T: Copy>(
    np: &NumericPredicate<T>,
    to_u8: impl Fn(T) -> u8,
) -> NumericPredicate<u8> {
    let inner = match &np.pred {
        PositiveNumericPredicate::Compare { op, val } => PositiveNumericPredicate::Compare {
            op: *op,
            val: to_u8(*val),
        },
        PositiveNumericPredicate::Interval { lo, hi } => PositiveNumericPredicate::Interval {
            lo: RangeBound {
                value: to_u8(lo.value),
                kind: lo.kind,
            },
            hi: RangeBound {
                value: to_u8(hi.value),
                kind: hi.kind,
            },
        },
        PositiveNumericPredicate::InSet { values } => PositiveNumericPredicate::InSet {
            values: values.iter().copied().map(to_u8).collect(),
        },
    };
    NumericPredicate::new(inner, np.polarity)
}

pub(super) fn map_numeric_to_u32<T: Copy>(
    np: &NumericPredicate<T>,
    to_u32: impl Fn(T) -> u32,
) -> NumericPredicate<u32> {
    let inner = match &np.pred {
        PositiveNumericPredicate::Compare { op, val } => PositiveNumericPredicate::Compare {
            op: *op,
            val: to_u32(*val),
        },
        PositiveNumericPredicate::Interval { lo, hi } => PositiveNumericPredicate::Interval {
            lo: RangeBound {
                value: to_u32(lo.value),
                kind: lo.kind,
            },
            hi: RangeBound {
                value: to_u32(hi.value),
                kind: hi.kind,
            },
        },
        PositiveNumericPredicate::InSet { values } => PositiveNumericPredicate::InSet {
            values: values.iter().copied().map(to_u32).collect(),
        },
    };
    NumericPredicate::new(inner, np.polarity)
}

/// Outcome of projecting a `NumericPredicate<f32>` onto an integer domain `[dom_min, dom_max]`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum PositiveIntegerBounds {
    /// Predicate is negated and cannot tighten positive integer interval bounds.
    NotApplicable,
    /// Positive predicate has zero satisfying integer values within `[dom_min, dom_max]`.
    Empty,
    /// Positive predicate is satisfied only by integers within inclusive `[lo, hi]`.
    Range(u32, u32),
}

/// Computes the exact integer bounding interval `[lo, hi]` within `[dom_min, dom_max]` for a
/// positive `NumericPredicate<f32>` via [`EffectiveF32Interval::exact_u32_range`] (`INV-DSL-F32-EPS-UNIFIED-4`).
pub(super) fn positive_f32_integer_bounds(
    np: &NumericPredicate<f32>,
    dom_min: u32,
    dom_max: u32,
) -> PositiveIntegerBounds {
    if np.is_negated() {
        return PositiveIntegerBounds::NotApplicable;
    }
    let raw = match &np.pred {
        PositiveNumericPredicate::InSet { values } => {
            let mut hull: Option<(u32, u32)> = None;
            for &v in values {
                if let Some((a, b)) =
                    EffectiveF32Interval::from_eq(v).and_then(EffectiveF32Interval::exact_u32_range)
                {
                    hull = Some(match hull {
                        Some((lo, hi)) => (lo.min(a), hi.max(b)),
                        None => (a, b),
                    });
                }
            }
            hull
        }
        other => other
            .effective_f32_interval()
            .and_then(EffectiveF32Interval::exact_u32_range),
    };
    let Some((lo, hi)) = raw else {
        return PositiveIntegerBounds::Empty;
    };
    let c_lo = lo.max(dom_min);
    let c_hi = hi.min(dom_max);
    if c_lo <= c_hi {
        PositiveIntegerBounds::Range(c_lo, c_hi)
    } else {
        PositiveIntegerBounds::Empty
    }
}

pub(super) fn update_residue_count_bound(
    np: &NumericPredicate<f32>,
    min_bound: &mut u16,
    max_bound: &mut u16,
) -> DomainVerdict {
    if np.is_negated() {
        let pos_only = NumericPredicate::positive(np.pred.clone());
        if matches!(
            positive_f32_integer_bounds(&pos_only, 0, u32::from(u16::MAX)),
            PositiveIntegerBounds::Empty
        ) {
            return DomainVerdict::AlwaysTrue;
        }
    }
    match positive_f32_integer_bounds(np, 0, u32::from(u16::MAX)) {
        PositiveIntegerBounds::NotApplicable => {}
        PositiveIntegerBounds::Empty => return DomainVerdict::AlwaysFalse,
        PositiveIntegerBounds::Range(lo_u32, hi_u32) => {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "lo_u32 and hi_u32 are clamped to 0..=u16::MAX by positive_f32_integer_bounds"
            )]
            let (lo_u16, hi_u16) = (lo_u32 as u16, hi_u32 as u16);
            *min_bound = (*min_bound).max(lo_u16);
            *max_bound = (*max_bound).min(hi_u16);
            if *min_bound > *max_bound {
                return DomainVerdict::AlwaysFalse;
            }
        }
    }
    check_f32_domain_bounds(np, 0.0, 65535.0)
}

pub(super) fn is_positive_interval_pred<T>(np: &NumericPredicate<T>) -> bool {
    np.is_positive()
        && matches!(
            np.pred,
            PositiveNumericPredicate::Compare { .. } | PositiveNumericPredicate::Interval { .. }
        )
}

pub(super) fn interval_to_u16_pred(lo: u16, hi: u16) -> NumericPredicate<u16> {
    if lo == hi {
        NumericPredicate::compare(CompOp::Eq, lo)
    } else if lo == 0 {
        NumericPredicate::compare(CompOp::Le, hi)
    } else if hi == u16::MAX {
        NumericPredicate::compare(CompOp::Ge, lo)
    } else {
        NumericPredicate::between(lo, hi, PredicatePolarity::Positive)
    }
}

pub(super) fn interval_to_u32_pred(lo: u32, hi: u32) -> NumericPredicate<u32> {
    if lo == hi {
        NumericPredicate::compare(CompOp::Eq, lo)
    } else if lo <= 1 {
        NumericPredicate::compare(CompOp::Le, hi)
    } else if hi == u32::MAX {
        NumericPredicate::compare(CompOp::Ge, lo)
    } else {
        NumericPredicate::between(lo, hi, PredicatePolarity::Positive)
    }
}
