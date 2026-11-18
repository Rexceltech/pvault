//! Pure Relational Predicate Value Types & Biophysical Interval Compilers (`pvault_core::predicates`).
//!
//! Houses niche-optimized comparison operators (`CompOp`), range/set polarities
//! (`PredicatePolarity`), generic numeric predicates (`NumericPredicate<T>`),
//! 3D ensemble presence filters (`ConformationFilter`), and terminal sub-window
//! biophysical predicates (`TerminalWindowPredicate`) as a shared dependency-free leaf
//! below `prosite`, `dsl`, and `service`.

use crate::biophysics::{
    BiophysicsMetric, CompiledBiophysPredicate, TerminalBiophysMetrics, TerminalMetricKind,
    TerminusKind, eval_terminal_biophysics_packed, eval_terminal_biophysics_residues,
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
}

const _: () = assert!(core::mem::size_of::<Option<ConformationFilter>>() == 1);

/// Closed 6-variant relational comparison operator (`Option<CompOp>` is 1 byte via niche optimization).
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
}

/// Closed 2-variant polarity for range (`IN a..b` / `NOT IN a..b`) and set (`IN (...)` / `NOT IN (...)`) predicates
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
}

/// Generic strongly-typed numeric comparison, inclusive range (`min..=max`), or discrete set predicate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NumericPredicate<T> {
    Compare {
        op: CompOp,
        val: T,
    },
    Between {
        min: T,
        max: T,
        polarity: PredicatePolarity,
    },
    InSet {
        values: Vec<T>,
        polarity: PredicatePolarity,
    },
}

impl<T: Ord + Copy> NumericPredicate<T> {
    /// Evaluates this predicate against a discrete ordered value `v`.
    #[inline]
    #[must_use]
    pub fn matches_ord(&self, v: T) -> bool {
        match self {
            Self::Compare { op, val } => op.eval_ordering(v.cmp(val)),
            Self::Between { min, max, polarity } => polarity.apply(v >= *min && v <= *max),
            Self::InSet { values, polarity } => polarity.apply(values.contains(&v)),
        }
    }

    /// Inverts this discrete ordered numeric predicate (`!(self.matches_ord(v))`).
    #[inline]
    #[must_use]
    pub fn invert_ord(&self) -> Self {
        match self {
            Self::Compare { op, val } => Self::Compare {
                op: op.invert(),
                val: *val,
            },
            Self::Between { min, max, polarity } => Self::Between {
                min: *min,
                max: *max,
                polarity: polarity.invert(),
            },
            Self::InSet { values, polarity } => Self::InSet {
                values: values.clone(),
                polarity: polarity.invert(),
            },
        }
    }
}

impl<T: Copy> NumericPredicate<T> {
    /// Splits inline negation (`!=`, `NOT BETWEEN`, `NOT IN`) into `(positive_predicate, is_negated)`.
    #[inline]
    #[must_use]
    pub fn split_negation(&self) -> (Self, bool) {
        match self {
            Self::Compare {
                op: CompOp::Ne,
                val,
            } => (
                Self::Compare {
                    op: CompOp::Eq,
                    val: *val,
                },
                true,
            ),
            Self::Between {
                min,
                max,
                polarity: PredicatePolarity::Negated,
            } => (
                Self::Between {
                    min: *min,
                    max: *max,
                    polarity: PredicatePolarity::Positive,
                },
                true,
            ),
            Self::InSet {
                values,
                polarity: PredicatePolarity::Negated,
            } => (
                Self::InSet {
                    values: values.clone(),
                    polarity: PredicatePolarity::Positive,
                },
                true,
            ),
            other => (other.clone(), false),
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
        impl NumericPredicate<$int_ty> {
            /// Classifies this discrete integer predicate into an exact inclusive `[min, max]` interval,
            /// an empty (contradictory) set, or a non-contiguous predicate requiring residual evaluation.
            #[inline]
            #[must_use]
            pub fn exact_discrete_bounds(
                &self,
                domain_min: $int_ty,
                domain_max: $int_ty,
            ) -> DiscreteBounds<$int_ty> {
                let raw_bounds = match self {
                    Self::Compare { op, val } => match op {
                        CompOp::Eq => Some((*val, *val)),
                        CompOp::Lt => match val.checked_sub(1) {
                            Some(hi) => Some((domain_min, hi)),
                            None => return DiscreteBounds::Empty,
                        },
                        CompOp::Le => Some((domain_min, *val)),
                        CompOp::Gt => match val.checked_add(1) {
                            Some(lo) => Some((lo, domain_max)),
                            None => return DiscreteBounds::Empty,
                        },
                        CompOp::Ge => Some((*val, domain_max)),
                        CompOp::Ne => None,
                    },
                    Self::Between {
                        min,
                        max,
                        polarity: PredicatePolarity::Positive,
                    } => Some((*min, *max)),
                    Self::InSet {
                        values,
                        polarity: PredicatePolarity::Positive,
                    } => match (values.iter().min(), values.iter().max()) {
                        (Some(&lo), Some(&hi)) if lo == hi => Some((lo, hi)),
                        (Some(_), Some(_)) => None,
                        _ => return DiscreteBounds::Empty,
                    },
                    _ => None,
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
    };
}

impl_exact_discrete_bounds!(u8);
impl_exact_discrete_bounds!(u16);
impl_exact_discrete_bounds!(u32);

impl NumericPredicate<Percentage> {
    /// Classifies this `[0..=100]` percentage predicate into an exact inclusive `[min, max]` interval,
    /// an empty (contradictory) set, or a non-contiguous predicate requiring residual evaluation.
    #[inline]
    #[must_use]
    pub fn exact_discrete_bounds(&self) -> DiscreteBounds<u8> {
        let raw_bounds = match self {
            Self::Compare { op, val } => {
                let v = val.get();
                match op {
                    CompOp::Eq => Some((v, v)),
                    CompOp::Lt => match v.checked_sub(1) {
                        Some(hi) => Some((0, hi)),
                        None => return DiscreteBounds::Empty,
                    },
                    CompOp::Le => Some((0, v)),
                    CompOp::Gt => match v.checked_add(1) {
                        Some(lo) => Some((lo, 100)),
                        None => return DiscreteBounds::Empty,
                    },
                    CompOp::Ge => Some((v, 100)),
                    CompOp::Ne => None,
                }
            }
            Self::Between {
                min,
                max,
                polarity: PredicatePolarity::Positive,
            } => Some((min.get(), max.get())),
            Self::InSet {
                values,
                polarity: PredicatePolarity::Positive,
            } => match (values.iter().min(), values.iter().max()) {
                (Some(lo), Some(hi)) if lo == hi => Some((lo.get(), hi.get())),
                (Some(_), Some(_)) => None,
                _ => return DiscreteBounds::Empty,
            },
            _ => None,
        };
        let Some((lo, hi)) = raw_bounds else {
            return DiscreteBounds::NonContiguous;
        };
        let clamped_lo = lo;
        let clamped_hi = hi.min(100);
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

impl NumericPredicate<f32> {
    /// Evaluates this predicate against an `f32` metric (using `1e-4` tolerance on `=` / `!=`).
    #[inline]
    #[must_use]
    pub fn matches_f32(&self, v: f32) -> bool {
        if !v.is_finite() {
            return false;
        }
        match self {
            Self::Compare { op, val } => match op {
                CompOp::Eq => (v - *val).abs() <= 1e-4,
                CompOp::Ne => (v - *val).abs() > 1e-4,
                CompOp::Lt => v < *val,
                CompOp::Le => v <= *val + 1e-5,
                CompOp::Gt => v > *val,
                CompOp::Ge => v >= *val - 1e-5,
            },
            Self::Between { min, max, polarity } => {
                polarity.apply(v >= *min - 1e-5 && v <= *max + 1e-5)
            }
            Self::InSet { values, polarity } => {
                let hit = values.iter().any(|x| (v - *x).abs() <= 1e-4);
                polarity.apply(hit)
            }
        }
    }

    /// Returns inclusive `(min_bound, max_bound)` if this `f32` predicate restricts values to a positive interval.
    #[must_use]
    pub fn positive_bounds_f32(&self, absolute_min: f32, absolute_max: f32) -> Option<(f32, f32)> {
        match self {
            Self::Compare { op, val } => match op {
                CompOp::Eq => Some((*val - 1e-4, *val + 1e-4)),
                CompOp::Lt | CompOp::Le => Some((absolute_min, *val + 1e-5)),
                CompOp::Gt | CompOp::Ge => Some((*val - 1e-5, absolute_max)),
                CompOp::Ne => None,
            },
            Self::Between {
                min,
                max,
                polarity: PredicatePolarity::Positive,
            } => Some((*min - 1e-5, *max + 1e-5)),
            Self::InSet {
                values,
                polarity: PredicatePolarity::Positive,
            } => {
                if values.is_empty() {
                    return None;
                }
                let mut lo = f32::INFINITY;
                let mut hi = f32::NEG_INFINITY;
                for &v in values {
                    lo = lo.min(v - 1e-4);
                    hi = hi.max(v + 1e-4);
                }
                Some((lo, hi))
            }
            _ => None,
        }
    }

    /// Compiles this `f32` predicate into a quantized [`CompiledBiophysPredicate`] for `metric`.
    ///
    /// - For [`BiophysicsMetric::MolecularWeightDa`] (`u16` deca-Dalton units `0..=65535`), exploits
    ///   the strict monotonicity of `f32::from(q) * 10.0` via a 16-step binary search per interval
    ///   instead of scanning all $65,536$ values linearly.
    /// - For all 13 `1 B/seq` metrics (`INV-U8-BIOPHYS-MONOTONIC-COMPILE`), exploits the strict
    ///   monotonicity of [`CompiledBiophysPredicate::dequantize_byte_idx`] via an 8-step binary
    ///   search over `valid_raw_u8_domain()` and $O(1)$ 256-bit mask construction for `Compare`
    ///   and `Between`, preserving 100% bit-exact IEEE-754 equivalence with [`Self::matches_f32`].
    #[must_use]
    pub fn compile_biophys_predicate(&self, metric: BiophysicsMetric) -> CompiledBiophysPredicate {
        if metric != BiophysicsMetric::MolecularWeightDa {
            return self.compile_u8_biophys_predicate(metric);
        }
        let ivs = match self {
            Self::Compare { op, val } => compile_mw_compare(*op, *val),
            Self::Between { min, max, polarity } => {
                let pos_iv: Vec<(u16, u16)> = if min.is_nan() || max.is_nan() {
                    Vec::new()
                } else {
                    mw_deca_single_interval(|v| v >= *min - 1e-5, |v| v <= *max + 1e-5)
                        .into_iter()
                        .collect()
                };
                match polarity {
                    PredicatePolarity::Positive => pos_iv,
                    PredicatePolarity::Negated => complement_mw_intervals(&pos_iv),
                }
            }
            Self::InSet { values, polarity } => compile_mw_in_set(values, *polarity),
        };
        CompiledBiophysPredicate::from_mw_deca_intervals(ivs)
    }

    fn compile_u8_biophys_predicate(&self, metric: BiophysicsMetric) -> CompiledBiophysPredicate {
        match self {
            Self::Compare { op, val } => compile_u8_compare(metric, *op, *val),
            Self::Between { min, max, polarity } => {
                let pos_iv = if min.is_nan() || max.is_nan() {
                    None
                } else {
                    u8_biophys_single_interval(metric, |v| v >= *min - 1e-5, |v| v <= *max + 1e-5)
                };
                CompiledBiophysPredicate::from_u8_interval(
                    metric,
                    pos_iv,
                    *polarity == PredicatePolarity::Negated,
                )
            }
            Self::InSet { .. } => {
                CompiledBiophysPredicate::from_predicate(metric, |v| self.matches_f32(v))
            }
        }
    }
}

fn compile_u8_compare(metric: BiophysicsMetric, op: CompOp, val: f32) -> CompiledBiophysPredicate {
    match op {
        CompOp::Eq => {
            let iv = if val.is_finite() {
                u8_biophys_single_interval(metric, |v| v - val >= -1e-4, |v| v - val <= 1e-4)
            } else {
                None
            };
            CompiledBiophysPredicate::from_u8_interval(metric, iv, false)
        }
        CompOp::Ne => {
            if val.is_nan() {
                CompiledBiophysPredicate::from_u8_interval(metric, None, false)
            } else if !val.is_finite() {
                CompiledBiophysPredicate::from_u8_interval(metric, None, true)
            } else {
                let eq_iv =
                    u8_biophys_single_interval(metric, |v| v - val >= -1e-4, |v| v - val <= 1e-4);
                CompiledBiophysPredicate::from_u8_interval(metric, eq_iv, true)
            }
        }
        CompOp::Lt => {
            let iv = if val.is_nan() {
                None
            } else {
                u8_biophys_single_interval(metric, |_| true, |v| v < val)
            };
            CompiledBiophysPredicate::from_u8_interval(metric, iv, false)
        }
        CompOp::Le => {
            let iv = if val.is_nan() {
                None
            } else {
                u8_biophys_single_interval(metric, |_| true, |v| v <= val + 1e-5)
            };
            CompiledBiophysPredicate::from_u8_interval(metric, iv, false)
        }
        CompOp::Gt => {
            let iv = if val.is_nan() {
                None
            } else {
                u8_biophys_single_interval(metric, |v| v > val, |_| true)
            };
            CompiledBiophysPredicate::from_u8_interval(metric, iv, false)
        }
        CompOp::Ge => {
            let iv = if val.is_nan() {
                None
            } else {
                u8_biophys_single_interval(metric, |v| v >= val - 1e-5, |_| true)
            };
            CompiledBiophysPredicate::from_u8_interval(metric, iv, false)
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

fn compile_mw_compare(op: CompOp, val: f32) -> Vec<(u16, u16)> {
    match op {
        CompOp::Eq => {
            if val.is_finite() {
                mw_deca_single_interval(|v| v - val >= -1e-4, |v| v - val <= 1e-4)
                    .into_iter()
                    .collect()
            } else {
                Vec::new()
            }
        }
        CompOp::Ne => {
            if val.is_nan() {
                Vec::new()
            } else if !val.is_finite() {
                vec![(0, u16::MAX)]
            } else {
                let eq_iv = mw_deca_single_interval(|v| v - val >= -1e-4, |v| v - val <= 1e-4)
                    .into_iter()
                    .collect::<Vec<_>>();
                complement_mw_intervals(&eq_iv)
            }
        }
        CompOp::Lt => {
            if val.is_nan() {
                Vec::new()
            } else {
                mw_deca_single_interval(|_| true, |v| v < val)
                    .into_iter()
                    .collect()
            }
        }
        CompOp::Le => {
            if val.is_nan() {
                Vec::new()
            } else {
                mw_deca_single_interval(|_| true, |v| v <= val + 1e-5)
                    .into_iter()
                    .collect()
            }
        }
        CompOp::Gt => {
            if val.is_nan() {
                Vec::new()
            } else {
                mw_deca_single_interval(|v| v > val, |_| true)
                    .into_iter()
                    .collect()
            }
        }
        CompOp::Ge => {
            if val.is_nan() {
                Vec::new()
            } else {
                mw_deca_single_interval(|v| v >= val - 1e-5, |_| true)
                    .into_iter()
                    .collect()
            }
        }
    }
}

fn compile_mw_in_set(values: &[f32], polarity: PredicatePolarity) -> Vec<(u16, u16)> {
    let mut pos_ivs = Vec::with_capacity(values.len());
    for &x in values {
        if x.is_finite()
            && let Some(iv) = mw_deca_single_interval(|v| v - x >= -1e-4, |v| v - x <= 1e-4)
        {
            pos_ivs.push(iv);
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
    match polarity {
        PredicatePolarity::Positive => merged,
        PredicatePolarity::Negated => complement_mw_intervals(&merged),
    }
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

/// Cohesive N/C-terminal polypeptide sub-window biophysical predicate (`INV-SWAR-TERMINAL-BIOPHYS-1`).
#[derive(Clone, Debug, PartialEq)]
pub struct TerminalWindowPredicate {
    pub terminus: TerminusKind,
    pub metric: TerminalMetricKind,
    pub window_len: u8,
    pub bounds: NumericPredicate<f32>,
}

impl TerminalWindowPredicate {
    /// Evaluates this predicate against precomputed [`TerminalBiophysMetrics`].
    #[inline]
    #[must_use]
    pub fn matches_metrics(&self, m: TerminalBiophysMetrics) -> bool {
        self.bounds.matches_f32(m.metric_value(self.metric))
    }

    /// Evaluates this predicate directly on a 5-bit packed sequence slice of length `seq_len` (`0` heap allocations).
    #[inline]
    #[must_use]
    pub fn matches_packed(&self, packed_seq: &[u8], seq_len: usize) -> bool {
        let m =
            eval_terminal_biophysics_packed(packed_seq, seq_len, self.terminus, self.window_len);
        self.matches_metrics(m)
    }

    /// Evaluates this predicate on an unpacked `&[Residue]` sequence slice.
    #[inline]
    #[must_use]
    pub fn matches_residues(&self, seq: &[Residue]) -> bool {
        let m = eval_terminal_biophysics_residues(seq, self.terminus, self.window_len);
        self.matches_metrics(m)
    }

    /// Evaluates this predicate directly on a 5-bit packed sequence slice gated by biological
    /// [`SequenceTermini`] intactness (`INV-TERMINUS-PREDICATE-GUARD-1`).
    ///
    /// When `!termini.has_terminus(self.terminus)`, raw `self` evaluates to `false` prior to any
    /// outer `NOT (...)` boolean negation (`A OR NOT A == U`).
    #[inline]
    #[must_use]
    pub fn matches_packed_with_termini(
        &self,
        packed_seq: &[u8],
        seq_len: usize,
        termini: SequenceTermini,
    ) -> bool {
        self.terminus.is_intact_in(termini) && self.matches_packed(packed_seq, seq_len)
    }

    /// Evaluates this predicate on an unpacked `&[Residue]` sequence slice gated
    /// by biological [`SequenceTermini`] intactness (`INV-TERMINUS-PREDICATE-GUARD-1`).
    #[inline]
    #[must_use]
    pub fn matches_residues_with_termini(&self, seq: &[Residue], termini: SequenceTermini) -> bool {
        self.terminus.is_intact_in(termini) && self.matches_residues(seq)
    }
}
