//! Discrete integer and floating-point domain interval algebra for AST optimization.

use crate::dsl::ast::{CompOp, NumericPredicate, PredicatePolarity};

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

/// Sound exact `f32` interval tracker honoring [`NumericPredicate::matches_f32`] tolerances
/// (`1e-4` for `Eq`/`InSet`, `1e-5` for `Le`/`Ge`/`Between`) so contradictory continuous-float
/// conjunctions fold to `Empty` while valid narrow sub-bin conjunctions remain satisfiable.
#[derive(Copy, Clone, Debug)]
pub(crate) struct ExactF32Interval {
    lo: f32,
    lo_incl: bool,
    hi: f32,
    hi_incl: bool,
    empty: bool,
}

impl ExactF32Interval {
    #[inline]
    pub(crate) const fn full(domain_min: f32, domain_max: f32) -> Self {
        Self {
            lo: domain_min,
            lo_incl: true,
            hi: domain_max,
            hi_incl: true,
            empty: false,
        }
    }

    #[inline]
    pub(crate) const fn for_biophys_metric(
        metric: pvault_core::biophysics::BiophysicsMetric,
    ) -> Self {
        use pvault_core::biophysics::BiophysicsMetric as Bm;
        let (lo, hi) = match metric {
            Bm::IsoelectricPoint => (0.0, 14.0),
            Bm::Gravy | Bm::MaxHydropathyWindow19 => (-4.5, 4.5),
            Bm::NetChargePh74 => (-65_536.0, 65_536.0),
            Bm::CysPct | Bm::ProPct | Bm::AromaticPct => (0.0, 100.0),
            Bm::ShannonEntropyBits => (0.0, 4.322),
            Bm::AliphaticIndex => (0.0, 390.0),
            Bm::Uv280Extinction => (0.0, 30.0),
            Bm::FractionChargedResidues => (0.0, 1.0),
            Bm::MolecularWeightDa => (0.0, 12_500_000.0),
            Bm::CysCount | Bm::ProCount | Bm::TrpTyrCount | Bm::LongestIdr => (0.0, 65_535.0),
            Bm::Topology => (0.0, 255.0),
        };
        Self::full(lo, hi)
    }

    #[inline]
    pub(crate) fn strictly_below(self, min_val: f32) -> bool {
        self.empty || self.hi < min_val || (self.hi <= min_val && !self.hi_incl)
    }

    #[inline]
    pub(crate) fn finite_width(self) -> Option<f32> {
        if self.empty || !self.lo.is_finite() || !self.hi.is_finite() || self.hi < self.lo {
            None
        } else {
            Some(self.hi - self.lo)
        }
    }

    #[inline]
    fn tighten_lo(&mut self, val: f32, incl: bool) {
        if val > self.lo {
            self.lo = val;
            self.lo_incl = incl;
        } else if (val - self.lo).abs() == 0.0 && !incl {
            self.lo_incl = false;
        }
    }

    #[inline]
    fn tighten_hi(&mut self, val: f32, incl: bool) {
        if val < self.hi {
            self.hi = val;
            self.hi_incl = incl;
        } else if (val - self.hi).abs() == 0.0 && !incl {
            self.hi_incl = false;
        }
    }

    pub(crate) fn tighten(&mut self, np: &NumericPredicate<f32>) {
        match np {
            NumericPredicate::Compare { op, val } => {
                if val.is_nan() {
                    if !matches!(op, CompOp::Ne) {
                        self.empty = true;
                    }
                    return;
                }
                match op {
                    CompOp::Eq => {
                        self.tighten_lo(*val - 1e-4, true);
                        self.tighten_hi(*val + 1e-4, true);
                    }
                    CompOp::Ne => {}
                    CompOp::Lt => self.tighten_hi(*val, false),
                    CompOp::Le => self.tighten_hi(*val + 1e-5, true),
                    CompOp::Gt => self.tighten_lo(*val, false),
                    CompOp::Ge => self.tighten_lo(*val - 1e-5, true),
                }
            }
            NumericPredicate::Between {
                min,
                max,
                polarity: PredicatePolarity::Positive,
            } => {
                if min.is_nan() || max.is_nan() || min > max {
                    self.empty = true;
                    return;
                }
                self.tighten_lo(*min - 1e-5, true);
                self.tighten_hi(*max + 1e-5, true);
            }
            NumericPredicate::InSet {
                values,
                polarity: PredicatePolarity::Positive,
            } => {
                let mut min_v = f32::INFINITY;
                let mut max_v = f32::NEG_INFINITY;
                for &v in values {
                    if !v.is_nan() {
                        min_v = min_v.min(v);
                        max_v = max_v.max(v);
                    }
                }
                if min_v > max_v {
                    self.empty = true;
                } else {
                    self.tighten_lo(min_v - 1e-4, true);
                    self.tighten_hi(max_v + 1e-4, true);
                }
            }
            NumericPredicate::Between {
                polarity: PredicatePolarity::Negated,
                ..
            }
            | NumericPredicate::InSet {
                polarity: PredicatePolarity::Negated,
                ..
            } => {}
        }
    }

    #[inline]
    pub(super) fn is_empty(self) -> bool {
        self.empty
            || self.lo > self.hi
            || ((self.lo - self.hi).abs() == 0.0 && !(self.lo_incl && self.hi_incl))
    }
}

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
    min_bound: &mut u16,
    max_bound: &mut u16,
) -> DomainVerdict {
    if let Some((lo, hi)) = np.positive_bounds_f32(0.0, 65535.0) {
        let lo_int = match np {
            NumericPredicate::Compare {
                op: CompOp::Gt,
                val,
            } if val.is_finite() => (val.floor() + 1.0).max(0.0),
            NumericPredicate::Compare {
                op: CompOp::Ge,
                val,
            } if val.is_finite() => (*val - 1e-5).ceil().max(0.0),
            NumericPredicate::Compare {
                op: CompOp::Eq,
                val,
            } if val.is_finite() => (*val - 1e-4).ceil().max(0.0),
            NumericPredicate::Between {
                min,
                polarity: PredicatePolarity::Positive,
                ..
            } if min.is_finite() => (*min - 1e-5).ceil().max(0.0),
            _ => lo.ceil(),
        };
        let hi_int = match np {
            NumericPredicate::Compare {
                op: CompOp::Lt,
                val,
            } if val.is_finite() => val.ceil() - 1.0,
            NumericPredicate::Compare {
                op: CompOp::Le,
                val,
            } if val.is_finite() => (*val + 1e-5).floor(),
            NumericPredicate::Compare {
                op: CompOp::Eq,
                val,
            } if val.is_finite() => (*val + 1e-4).floor(),
            NumericPredicate::Between {
                max,
                polarity: PredicatePolarity::Positive,
                ..
            } if max.is_finite() => (*max + 1e-5).floor(),
            _ => hi.floor(),
        };
        if lo_int > hi_int || hi_int < 0.0 || lo_int > 65535.0 {
            return DomainVerdict::AlwaysFalse;
        }
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "lo_int and hi_int are verified within [0.0, 65535.0] before casting to u16"
        )]
        let (lo_u16, hi_u16) = (
            lo_int.clamp(0.0, 65535.0) as u16,
            hi_int.clamp(0.0, 65535.0) as u16,
        );
        *min_bound = (*min_bound).max(lo_u16);
        *max_bound = (*max_bound).min(hi_u16);
        if *min_bound > *max_bound {
            return DomainVerdict::AlwaysFalse;
        }
        check_f32_domain_bounds(np, 0.0, 65535.0)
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
