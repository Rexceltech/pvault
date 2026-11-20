//! Pure Relational Predicate Value Types & Biophysical Interval Compilers (`pvault_core::predicates`).
//!
//! Houses niche-optimized comparison operators (`CompOp`), range/set polarities
//! (`PredicatePolarity`), generic numeric predicates (`NumericPredicate<T>`),
//! 3D ensemble presence filters (`ConformationFilter`), and terminal sub-window
//! biophysical predicates (`TerminalWindowPredicate`) as a shared dependency-free leaf
//! below `prosite`, `dsl`, and `service`.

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
    ///   instead of scanning all $65,536$ values linearly, paired with exact unclamped `u32` Dalton
    ///   intervals for two-way `PVOVF1::MwDa` evaluation (`INV-DSL-OVF-MW-TWOWAY-3`).
    /// - For all 13 `1 B/seq` metrics (`INV-U8-BIOPHYS-MONOTONIC-COMPILE`), exploits the strict
    ///   monotonicity of [`CompiledBiophysPredicate::dequantize_byte_idx`] via an 8-step binary
    ///   search over `valid_raw_u8_domain()` and $O(1)$ 256-bit mask construction for `Compare`
    ///   and `Between`, preserving 100% bit-exact IEEE-754 equivalence with [`Self::matches_f32`].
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
        match self {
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
        }
    }

    /// Compiles this `f32` predicate into sorted, disjoint exact Dalton (`u32`) intervals over
    /// `0..=u32::MAX` for two-way `PVOVF1::MwDa` evaluation (`INV-DSL-OVF-MW-TWOWAY-3`).
    #[must_use]
    pub fn compile_mw_exact_da_intervals(&self) -> Vec<(u32, u32)> {
        match self {
            Self::Compare { op, val } => compile_mw_exact_da_compare(*op, *val),
            Self::Between { min, max, polarity } => {
                let pos_iv: Vec<(u32, u32)> = if min.is_nan() || max.is_nan() || min > max {
                    Vec::new()
                } else {
                    mw_exact_da_range(*min - 1e-5, *max + 1e-5)
                        .into_iter()
                        .collect()
                };
                match polarity {
                    PredicatePolarity::Positive => pos_iv,
                    PredicatePolarity::Negated => complement_u32_intervals(&pos_iv),
                }
            }
            Self::InSet { values, polarity } => compile_mw_exact_da_in_set(values, *polarity),
        }
    }

    /// Evaluates `(possible, definite)` over a closed exact real interval `[lo, hi]` (`lo <= hi`),
    /// matching [`Self::matches_f32`] tolerances exactly.
    #[must_use]
    pub fn cell_overlap(&self, lo: f32, hi: f32) -> (bool, bool) {
        if lo > hi {
            return (false, false);
        }
        match self {
            Self::Compare { op, val } => compare_cell_overlap(*op, *val, lo, hi),
            Self::Between { min, max, polarity } => {
                let (pos_p, pos_d) = if min.is_nan() || max.is_nan() || min > max {
                    (false, false)
                } else {
                    let a = *min - 1e-5;
                    let b = *max + 1e-5;
                    (hi >= a && lo <= b, lo >= a && hi <= b)
                };
                match polarity {
                    PredicatePolarity::Positive => (pos_p, pos_d),
                    PredicatePolarity::Negated => (!pos_d, !pos_p),
                }
            }
            Self::InSet { values, polarity } => {
                let (pos_p, pos_d) = in_set_cell_overlap(values, lo, hi);
                match polarity {
                    PredicatePolarity::Positive => (pos_p, pos_d),
                    PredicatePolarity::Negated => (!pos_d, !pos_p),
                }
            }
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
        let possible = CompiledBiophysPredicate::from_mw_intervals_with_exact(
            superset_deca_ivs,
            exact_da_ivs,
            overflow_const_verdict,
        );
        CompiledBiophysHybrid {
            quantized,
            quantized_with_sentinels: possible.clone(),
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
        let step = biophys_metric_bin_step(metric);
        match self {
            Self::Compare { op: CompOp::Eq, .. }
            | Self::InSet {
                polarity: PredicatePolarity::Positive,
                ..
            } => true,
            Self::Between {
                min,
                max,
                polarity: PredicatePolarity::Positive,
            } => min.is_finite() && max.is_finite() && *max >= *min && (*max - *min) < step,
            _ => false,
        }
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
/// for `metric` (`INV-DSL-FLOAT-HYBRID-6`).
#[must_use]
pub fn quantized_byte_cell_bounds(metric: BiophysicsMetric, idx: u8) -> (f32, f32) {
    match metric {
        BiophysicsMetric::IsoelectricPoint => {
            // 12-step Henderson-Hasselbalch bisection half-width (14/8192) + 2-decimal display half-step (0.005)
            const PI_EXTRA: f32 = 0.005 + (14.0 / 8192.0) + 1e-4;
            const PI_MARGIN: f32 = 0.025 + PI_EXTRA;
            if idx == 0 {
                (0.0, 2.025 + PI_EXTRA)
            } else {
                let c = 2.0 + 0.05 * f32::from(idx);
                (
                    (c - PI_MARGIN).clamp(0.0, 14.0),
                    (c + PI_MARGIN).clamp(0.0, 14.0),
                )
            }
        }
        BiophysicsMetric::Gravy | BiophysicsMetric::MaxHydropathyWindow19 => {
            signed_sign_preserving_cell(idx, 0.04, 0.0005, 4.5, None)
        }
        BiophysicsMetric::NetChargePh74 => {
            signed_sign_preserving_cell(idx, 0.5, 0.005, 65_536.0, Some(63.25))
        }
        BiophysicsMetric::AliphaticIndex => {
            unsigned_sign_preserving_cell(idx, 2.0, 0.005, 195, 390.0, None)
        }
        BiophysicsMetric::ShannonEntropyBits => {
            unsigned_sign_preserving_cell(idx, 0.02, 0.0005, 216, 4.322, None)
        }
        BiophysicsMetric::FractionChargedResidues => {
            unsigned_sign_preserving_cell(idx, 0.005, 0.0005, 200, 1.0, None)
        }
        BiophysicsMetric::AromaticPct | BiophysicsMetric::CysPct | BiophysicsMetric::ProPct => {
            unsigned_sign_preserving_cell(idx, 0.5, 0.005, 200, 100.0, None)
        }
        BiophysicsMetric::Uv280Extinction => {
            unsigned_sign_preserving_cell(idx, 0.02, 0.0005, 255, 30.0, Some(5.09))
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
fn unsigned_sign_preserving_cell(
    idx: u8,
    step: f32,
    display_half: f32,
    max_q: u8,
    dom_max: f32,
    sentinel_lo: Option<f32>,
) -> (f32, f32) {
    let extra = display_half + 1e-4;
    if idx == 0 {
        return (0.0, 0.0);
    }
    if idx == 1 {
        // `quantize_u8_sign_preserving` maps strictly positive values to `idx >= 1` (`0` is exact zero).
        // `2e-4` lies strictly above `Eq 0.0`'s `1e-4` tolerance and below every nonzero display-rounded
        // value (`>= 0.001`), keeping `metric = 0` / `metric > 0` exact on the `SoA` byte.
        return (2e-4, (1.5 * step + extra).min(dom_max));
    }
    let margin = 0.5 * step + extra;
    if idx >= max_q {
        let lo = sentinel_lo.map_or_else(
            || (f32::from(max_q) * step - margin).max(0.0),
            |s| (s - extra).max(0.0),
        );
        return (lo.min(dom_max), dom_max);
    }
    let c = f32::from(idx) * step;
    ((c - margin).max(0.0), (c + margin).min(dom_max))
}

#[inline]
fn signed_sign_preserving_cell(
    idx: u8,
    step: f32,
    display_half: f32,
    dom_abs: f32,
    sentinel_abs: Option<f32>,
) -> (f32, f32) {
    let extra = display_half + 1e-4;
    let q = i16::from(idx) - 128;
    if q == 0 {
        return (0.0, 0.0);
    }
    if q == 1 {
        return (2e-4, (1.5 * step + extra).min(dom_abs));
    }
    if q == -1 {
        return (-(1.5 * step + extra).min(dom_abs), -2e-4);
    }
    if let Some(sat) = sentinel_abs {
        if q <= -127 {
            return (-dom_abs, (-sat + extra).min(0.0));
        }
        if q >= 127 {
            return ((sat - extra).max(0.0), dom_abs);
        }
    }
    let margin = 0.5 * step + extra;
    let c = f32::from(q) * step;
    (
        (c - margin).clamp(-dom_abs, dom_abs),
        (c + margin).clamp(-dom_abs, dom_abs),
    )
}

#[inline]
fn compare_cell_overlap(op: CompOp, val: f32, lo: f32, hi: f32) -> (bool, bool) {
    if val.is_nan() {
        return (false, false);
    }
    if !val.is_finite() {
        let pos_inf = val.is_sign_positive();
        let hit = match op {
            CompOp::Eq => false,
            CompOp::Ne => true,
            CompOp::Lt | CompOp::Le => pos_inf,
            CompOp::Gt | CompOp::Ge => !pos_inf,
        };
        return (hit, hit);
    }
    match op {
        CompOp::Eq => (
            hi >= val - 1e-4 && lo <= val + 1e-4,
            lo >= val - 1e-4 && hi <= val + 1e-4,
        ),
        CompOp::Ne => (
            lo < val - 1e-4 || hi > val + 1e-4,
            hi < val - 1e-4 || lo > val + 1e-4,
        ),
        CompOp::Lt => (lo < val, hi < val),
        CompOp::Le => (lo <= val + 1e-5, hi <= val + 1e-5),
        CompOp::Gt => (hi > val, lo > val),
        CompOp::Ge => (hi >= val - 1e-5, lo >= val - 1e-5),
    }
}

fn in_set_cell_overlap(values: &[f32], lo: f32, hi: f32) -> (bool, bool) {
    let mut intervals: Vec<(f32, f32)> = values
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .map(|v| (v - 1e-4, v + 1e-4))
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
    let min_f = f32::from(sent_min);
    let max_f = f32::from(sent_max);
    match pred {
        NumericPredicate::Compare { op, val } => {
            if val.is_nan() {
                return (false, false);
            }
            if !val.is_finite() {
                return compare_cell_overlap(*op, *val, min_f, max_f);
            }
            match op {
                CompOp::Eq => {
                    let k = val.round();
                    let any = (min_f..=max_f).contains(&k) && (k - *val).abs() <= 1e-4;
                    (any, false)
                }
                CompOp::Ne => {
                    let k = val.round();
                    let eq_any = (min_f..=max_f).contains(&k) && (k - *val).abs() <= 1e-4;
                    (true, !eq_any)
                }
                CompOp::Lt => (min_f < *val, max_f < *val),
                CompOp::Le => (min_f <= *val + 1e-5, max_f <= *val + 1e-5),
                CompOp::Gt => (max_f > *val, min_f > *val),
                CompOp::Ge => (max_f >= *val - 1e-5, min_f >= *val - 1e-5),
            }
        }
        NumericPredicate::Between { min, max, polarity } => {
            let (pos_p, pos_d) = if min.is_nan() || max.is_nan() || min > max {
                (false, false)
            } else {
                let lo_int = (*min - 1e-5).ceil().max(min_f);
                let hi_int = (*max + 1e-5).floor().min(max_f);
                (lo_int <= hi_int, lo_int <= min_f && hi_int >= max_f)
            };
            match polarity {
                PredicatePolarity::Positive => (pos_p, pos_d),
                PredicatePolarity::Negated => (!pos_d, !pos_p),
            }
        }
        NumericPredicate::InSet { values, polarity } => {
            let mut matched = 0usize;
            for &v in values {
                if v.is_finite() {
                    let k = v.round();
                    if (min_f..=max_f).contains(&k) && (k - v).abs() <= 1e-4 {
                        matched += 1;
                    }
                }
            }
            let pos_p = matched > 0;
            let pos_d = false;
            match polarity {
                PredicatePolarity::Positive => (pos_p, pos_d),
                PredicatePolarity::Negated => (!pos_d, !pos_p),
            }
        }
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

#[inline]
fn mw_exact_da_range(lo_f: f32, hi_f: f32) -> Option<(u32, u32)> {
    if lo_f.is_nan() || hi_f.is_nan() || lo_f > hi_f || hi_f < 0.0 {
        return None;
    }
    let lo_64 = f64::from(lo_f);
    let hi_64 = f64::from(hi_f);
    if lo_64 > f64::from(u32::MAX) {
        return None;
    }
    let lo = f64_to_u32_clamped(lo_64.ceil());
    let hi = f64_to_u32_clamped(hi_64.floor());
    (lo <= hi).then_some((lo, hi))
}

fn compile_mw_exact_da_compare(op: CompOp, val: f32) -> Vec<(u32, u32)> {
    if val.is_nan() {
        return Vec::new();
    }
    if !val.is_finite() {
        let pos_inf = val.is_sign_positive();
        return match op {
            CompOp::Eq => Vec::new(),
            CompOp::Ne => vec![(0, u32::MAX)],
            CompOp::Lt | CompOp::Le => {
                if pos_inf {
                    vec![(0, u32::MAX)]
                } else {
                    Vec::new()
                }
            }
            CompOp::Gt | CompOp::Ge => {
                if pos_inf {
                    Vec::new()
                } else {
                    vec![(0, u32::MAX)]
                }
            }
        };
    }
    let v64 = f64::from(val);
    match op {
        CompOp::Eq => mw_exact_da_range(val - 1e-4, val + 1e-4)
            .into_iter()
            .collect(),
        CompOp::Ne => {
            let eq: Vec<(u32, u32)> = mw_exact_da_range(val - 1e-4, val + 1e-4)
                .into_iter()
                .collect();
            complement_u32_intervals(&eq)
        }
        CompOp::Lt => {
            if v64 <= 0.0 {
                Vec::new()
            } else if v64 > f64::from(u32::MAX) {
                vec![(0, u32::MAX)]
            } else {
                let hi = f64_to_u32_clamped(v64.ceil() - 1.0);
                vec![(0, hi)]
            }
        }
        CompOp::Le => mw_exact_da_range(0.0, val + 1e-5).into_iter().collect(),
        CompOp::Gt => {
            if v64 >= f64::from(u32::MAX) {
                Vec::new()
            } else if v64 < 0.0 {
                vec![(0, u32::MAX)]
            } else {
                let lo = f64_to_u32_clamped(v64.floor() + 1.0);
                vec![(lo, u32::MAX)]
            }
        }
        CompOp::Ge => mw_exact_da_range(val - 1e-5, f32::INFINITY)
            .into_iter()
            .collect(),
    }
}

fn compile_mw_exact_da_in_set(values: &[f32], polarity: PredicatePolarity) -> Vec<(u32, u32)> {
    let mut pos_ivs: Vec<(u32, u32)> = values
        .iter()
        .filter_map(|&x| {
            x.is_finite()
                .then(|| mw_exact_da_range(x - 1e-4, x + 1e-4))
                .flatten()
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
    match polarity {
        PredicatePolarity::Positive => merged,
        PredicatePolarity::Negated => complement_u32_intervals(&merged),
    }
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
