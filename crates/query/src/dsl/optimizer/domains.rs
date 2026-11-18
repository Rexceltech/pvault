//! Discrete integer and floating-point domain interval algebra for AST optimization.

use crate::dsl::ast::{CompOp, NumericPredicate, PredicatePolarity};

pub(super) trait DiscreteDomainVal: Copy + Ord + Eq {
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

pub(super) fn tighten_interval<T: DiscreteDomainVal>(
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
pub(super) enum DomainVerdict {
    Keep,
    AlwaysTrue,
    AlwaysFalse,
}

/// Checks if an `f32` predicate is statically impossible or tautological over `[domain_min, domain_max]`.
pub(super) fn check_f32_domain_bounds(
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

pub(super) fn map_numeric_to_u32<T: Copy>(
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

pub(super) fn update_residue_count_bound(
    np: &NumericPredicate<f32>,
    max_bound: &mut u16,
) -> DomainVerdict {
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

pub(super) fn is_positive_interval_pred<T>(np: &NumericPredicate<T>) -> bool {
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

pub(super) fn interval_to_u16_pred(lo: u16, hi: u16) -> NumericPredicate<u16> {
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

pub(super) fn interval_to_u32_pred(lo: u32, hi: u32) -> NumericPredicate<u32> {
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
