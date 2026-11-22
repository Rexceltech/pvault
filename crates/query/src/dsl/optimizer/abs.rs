//! Context-Aware `ABS(<field> - <target>) <op> <tol>` Lowering (`pvault_query::dsl::optimizer::abs`).
//!
//! Moves all Knuth `TwoSum` single-rounding, physical/parser domain clamping, and scope-exact
//! tautology lowering (`VaultSeq` | `P3dChain` | `ChainScope` | `ProteinScope`) into the algebraic
//! optimizer driven by [`FieldCapabilities::p3d_presence`] (`INV-DSL-F32-EXACT-ORDER-4`,
//! `INV-DSL-POSITIVE-ATOMIC-1`, `INV-P3D-HINGE-NULL-PARITY-7`, `INV-P3D-PROTEIN-AUTHORITY-6`).

use pvault_core::biophysics::{BiophysicsMetric, TerminalMetricKind, TerminusKind};
use pvault_core::types::Percentage;

use super::OptimizerUniverseScope;
use crate::dsl::ast::{
    AbsPredicate, BoolPredicate, BoundKind, CanonicalFilterField, CompOp, ConformationFilter,
    FieldPredicate, FilterExpr, NumericPredicate, P3dPresenceKind, Polarized,
    PositiveNumericPredicate, PredicatePolarity, RangeBound, Structure3dMetric,
    TerminalWindowPredicate,
};

#[derive(Copy, Clone, Debug, PartialEq)]
struct AbsFloatDomain {
    lo: Option<RangeBound<f32>>,
    hi: Option<RangeBound<f32>>,
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum OuterArmVerdict {
    Empty = 0,
    Bounded = 1,
    Tautology = 2,
}

impl AbsFloatDomain {
    const UNBOUNDED: Self = Self { lo: None, hi: None };

    #[inline]
    const fn closed(lo: f32, hi: f32) -> Self {
        Self {
            lo: Some(RangeBound::included(lo)),
            hi: Some(RangeBound::included(hi)),
        }
    }

    #[inline]
    const fn closed_lo(lo: f32) -> Self {
        Self {
            lo: Some(RangeBound::included(lo)),
            hi: None,
        }
    }

    #[inline]
    const fn open_lo(lo: f32) -> Self {
        Self {
            lo: Some(RangeBound::excluded(lo)),
            hi: None,
        }
    }

    #[inline]
    fn contains(self, v: f32) -> bool {
        let lo_ok = match self.lo {
            None => true,
            Some(RangeBound {
                value,
                kind: BoundKind::Included,
            }) => v >= value,
            Some(RangeBound {
                value,
                kind: BoundKind::Excluded,
            }) => v > value,
        };
        let hi_ok = match self.hi {
            None => true,
            Some(RangeBound {
                value,
                kind: BoundKind::Included,
            }) => v <= value,
            Some(RangeBound {
                value,
                kind: BoundKind::Excluded,
            }) => v < value,
        };
        lo_ok && hi_ok
    }

    #[inline]
    fn intersect_lo(self, bound: RangeBound<f32>) -> RangeBound<f32> {
        let Some(dlo) = self.lo else {
            return bound;
        };
        if bound.value < dlo.value {
            dlo
        } else if bound.value.total_cmp(&dlo.value).is_eq() {
            let kind = if bound.kind == BoundKind::Excluded || dlo.kind == BoundKind::Excluded {
                BoundKind::Excluded
            } else {
                BoundKind::Included
            };
            RangeBound {
                value: dlo.value,
                kind,
            }
        } else {
            bound
        }
    }

    #[inline]
    fn intersect_hi(self, bound: RangeBound<f32>) -> RangeBound<f32> {
        let Some(dhi) = self.hi else {
            return bound;
        };
        if bound.value > dhi.value {
            dhi
        } else if bound.value.total_cmp(&dhi.value).is_eq() {
            let kind = if bound.kind == BoundKind::Excluded || dhi.kind == BoundKind::Excluded {
                BoundKind::Excluded
            } else {
                BoundKind::Included
            };
            RangeBound {
                value: dhi.value,
                kind,
            }
        } else {
            bound
        }
    }

    /// Classifies an outer left comparison (`x < lo` if `strict`, else `x <= lo`) against both
    /// domain bounds (`INV-SPOT-1`).
    #[inline]
    fn classify_left_arm(self, lo: f32, strict: bool) -> OuterArmVerdict {
        if let Some(dlo) = self.lo
            && (lo < dlo.value
                || (lo.total_cmp(&dlo.value).is_eq()
                    && (strict || dlo.kind == BoundKind::Excluded)))
        {
            return OuterArmVerdict::Empty;
        }
        if let Some(dhi) = self.hi
            && (lo > dhi.value
                || (lo.total_cmp(&dhi.value).is_eq()
                    && (!strict || dhi.kind == BoundKind::Excluded)))
        {
            return OuterArmVerdict::Tautology;
        }
        OuterArmVerdict::Bounded
    }

    /// Classifies an outer right comparison (`x > hi` if `strict`, else `x >= hi`) against both
    /// domain bounds (`INV-SPOT-1`).
    #[inline]
    fn classify_right_arm(self, hi: f32, strict: bool) -> OuterArmVerdict {
        if let Some(dhi) = self.hi
            && (hi > dhi.value
                || (hi.total_cmp(&dhi.value).is_eq()
                    && (strict || dhi.kind == BoundKind::Excluded)))
        {
            return OuterArmVerdict::Empty;
        }
        if let Some(dlo) = self.lo
            && (hi < dlo.value
                || (hi.total_cmp(&dlo.value).is_eq()
                    && (!strict || dlo.kind == BoundKind::Excluded)))
        {
            return OuterArmVerdict::Tautology;
        }
        OuterArmVerdict::Bounded
    }
}

const fn abs_float_domain(field: CanonicalFilterField) -> AbsFloatDomain {
    use CanonicalFilterField as F;
    match field {
        F::Plddt
        | F::MinPlddt
        | F::HelixPct
        | F::SheetPct
        | F::CoilPct
        | F::CysPct
        | F::AromaticPct
        | F::ProPct
        | F::ConservedPct => AbsFloatDomain::closed(0.0, 100.0),
        F::Fcr => AbsFloatDomain::closed(0.0, 1.0),
        F::BFactor | F::MaxBFactor => AbsFloatDomain::closed(0.5, 127.5),
        F::Resolution => AbsFloatDomain::open_lo(0.0),
        F::HingeResidues
        | F::HingeRmsd
        | F::Cys
        | F::Pro
        | F::TrpTyr
        | F::A280
        | F::Pi
        | F::Mw
        | F::AliphaticIndex
        | F::SeqEntropy => AbsFloatDomain::closed_lo(0.0),
        _ => AbsFloatDomain::UNBOUNDED,
    }
}

const fn abs_biophysics_1d_spec(field: CanonicalFilterField) -> Option<BiophysicsMetric> {
    use BiophysicsMetric as Bm;
    use CanonicalFilterField as F;
    Some(match field {
        F::Pi => Bm::IsoelectricPoint,
        F::Charge => Bm::NetChargePh74,
        F::Gravy => Bm::Gravy,
        F::Cys => Bm::CysCount,
        F::CysPct => Bm::CysPct,
        F::AromaticPct => Bm::AromaticPct,
        F::TrpTyr => Bm::TrpTyrCount,
        F::SeqEntropy => Bm::ShannonEntropyBits,
        F::Mw => Bm::MolecularWeightDa,
        F::AliphaticIndex => Bm::AliphaticIndex,
        F::Pro => Bm::ProCount,
        F::ProPct => Bm::ProPct,
        F::A280 => Bm::Uv280Extinction,
        F::Fcr => Bm::FractionChargedResidues,
        F::MaxHydro19 => Bm::MaxHydropathyWindow19,
        _ => return None,
    })
}

const fn abs_structure_3d_spec(field: CanonicalFilterField) -> Option<Structure3dMetric> {
    use CanonicalFilterField as F;
    use Structure3dMetric as Sm;
    Some(match field {
        F::Plddt => Sm::Plddt,
        F::MinPlddt => Sm::MinPlddt,
        F::BFactor => Sm::BFactor,
        F::MaxBFactor => Sm::MaxBFactor,
        F::Resolution => Sm::Resolution,
        F::HelixPct => Sm::HelixPct,
        F::SheetPct => Sm::SheetPct,
        F::CoilPct => Sm::CoilPct,
        F::HingeResidues => Sm::HingeResidues,
        F::HingeRmsd => Sm::HingeRmsd,
        _ => return None,
    })
}

fn relational_presence_tautology(
    field: CanonicalFilterField,
    scope: OptimizerUniverseScope,
) -> FilterExpr {
    use CanonicalFilterField as F;
    if field == F::ConservedPct {
        return FilterExpr::Pred(FieldPredicate::ConservedPct(NumericPredicate::between(
            0.0,
            100.0,
            PredicatePolarity::Positive,
        )));
    }
    match scope {
        OptimizerUniverseScope::P3dChain | OptimizerUniverseScope::ChainScope => match field {
            F::ClusterSize => FilterExpr::Pred(FieldPredicate::ClusterSize(
                NumericPredicate::compare(CompOp::Ge, 0),
            )),
            F::CentroidLen => FilterExpr::Pred(FieldPredicate::CentroidLen(
                NumericPredicate::compare(CompOp::Ge, 0),
            )),
            F::PctId => FilterExpr::Pred(FieldPredicate::PctId(NumericPredicate::compare(
                CompOp::Ge,
                Percentage::ZERO,
            ))),
            F::Cov => FilterExpr::Pred(FieldPredicate::Cov(NumericPredicate::compare(
                CompOp::Ge,
                Percentage::ZERO,
            ))),
            _ => FilterExpr::Empty,
        },
        OptimizerUniverseScope::ProteinScope => FilterExpr::Pred(FieldPredicate::SeqLen(
            NumericPredicate::compare(CompOp::Ge, 0),
        )),
        OptimizerUniverseScope::VaultSeq => FilterExpr::All,
    }
}

fn modality_guarded_tautology(field: CanonicalFilterField) -> FilterExpr {
    use CanonicalFilterField as F;
    use Structure3dMetric as Sm;
    match field {
        F::Plddt => FilterExpr::Pred(FieldPredicate::Structure3d {
            metric: Sm::Plddt,
            pred: NumericPredicate::between(0.0, 100.0, PredicatePolarity::Positive),
        }),
        F::MinPlddt => FilterExpr::Pred(FieldPredicate::Structure3d {
            metric: Sm::MinPlddt,
            pred: NumericPredicate::between(0.0, 100.0, PredicatePolarity::Positive),
        }),
        F::BFactor => FilterExpr::Pred(FieldPredicate::Structure3d {
            metric: Sm::BFactor,
            pred: NumericPredicate::between(0.5, 127.5, PredicatePolarity::Positive),
        }),
        F::MaxBFactor => FilterExpr::Pred(FieldPredicate::Structure3d {
            metric: Sm::MaxBFactor,
            pred: NumericPredicate::between(0.5, 127.5, PredicatePolarity::Positive),
        }),
        F::Resolution => FilterExpr::Pred(FieldPredicate::Structure3d {
            metric: Sm::Resolution,
            pred: NumericPredicate::compare(CompOp::Ge, 0.01),
        }),
        F::HingeResidues | F::HingeRmsd => FilterExpr::Pred(FieldPredicate::Structure3d {
            metric: Sm::Conformations,
            pred: NumericPredicate::compare(CompOp::Ge, 2.0),
        }),
        F::HelixPct => FilterExpr::Pred(FieldPredicate::Structure3d {
            metric: Sm::HelixPct,
            pred: NumericPredicate::between(0.0, 100.0, PredicatePolarity::Positive),
        }),
        F::SheetPct => FilterExpr::Pred(FieldPredicate::Structure3d {
            metric: Sm::SheetPct,
            pred: NumericPredicate::between(0.0, 100.0, PredicatePolarity::Positive),
        }),
        F::CoilPct => FilterExpr::Pred(FieldPredicate::Structure3d {
            metric: Sm::CoilPct,
            pred: NumericPredicate::between(0.0, 100.0, PredicatePolarity::Positive),
        }),
        _ => FilterExpr::Empty,
    }
}

/// Returns the scope-, modality-, DSSP-, terminus-, and orphan-preserving tautology expression for
/// `field` under `scope`, driven by [`FieldCapabilities::p3d_presence`].
fn abs_tautology_expr(field: CanonicalFilterField, scope: OptimizerUniverseScope) -> FilterExpr {
    use CanonicalFilterField as F;
    match field.capabilities().p3d_presence {
        P3dPresenceKind::ModalityGuarded => modality_guarded_tautology(field),
        P3dPresenceKind::ConformationsPresence => match scope {
            OptimizerUniverseScope::ChainScope => FilterExpr::All,
            OptimizerUniverseScope::VaultSeq
            | OptimizerUniverseScope::P3dChain
            | OptimizerUniverseScope::ProteinScope => FilterExpr::Pred(FieldPredicate::Has3d(
                Polarized::positive(ConformationFilter::With3dEnsemble),
            )),
        },
        P3dPresenceKind::TerminusGuarded => match field {
            F::NTermGravy | F::NTermCharge => {
                FilterExpr::Pred(FieldPredicate::HasIntactNTerm(BoolPredicate::eq(true)))
            }
            F::CTermGravy | F::CTermCharge => {
                FilterExpr::Pred(FieldPredicate::HasIntactCTerm(BoolPredicate::eq(true)))
            }
            _ => FilterExpr::Empty,
        },
        P3dPresenceKind::PeNullable => FilterExpr::Pred(FieldPredicate::Pe(
            NumericPredicate::between(0, 5, PredicatePolarity::Positive),
        )),
        P3dPresenceKind::RelationalRequired => relational_presence_tautology(field, scope),
        P3dPresenceKind::ChainNativeTotal => match scope {
            OptimizerUniverseScope::ProteinScope => FilterExpr::Pred(FieldPredicate::SeqLen(
                NumericPredicate::compare(CompOp::Ge, 0),
            )),
            OptimizerUniverseScope::VaultSeq
            | OptimizerUniverseScope::P3dChain
            | OptimizerUniverseScope::ChainScope => FilterExpr::All,
        },
        P3dPresenceKind::DualSourceExistential => FilterExpr::Empty,
    }
}

/// Error-free Knuth `TwoSum` (`s + err == a + b` exact in real arithmetic for all finite `f64`).
#[inline]
fn two_sum_f64(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    let err = (a - (s - bb)) + (b - bb);
    (s, err)
}

#[inline]
fn normalize_zero_f32(v: f32) -> f32 {
    if v == 0.0 { 0.0 } else { v }
}

/// Exact classification of the real sum `a + b` against the finite IEEE-754 `binary32` lattice
/// (`INV-DSL-F32-EXACT-ORDER-4`).
#[derive(Copy, Clone, Debug, PartialEq)]
enum SumF32 {
    NegOverflow,
    Exact(f32),
    /// Strictly `f64::from(floor) < a + b < f64::from(ceil)` for adjacent finite `f32` ULPs.
    Between {
        floor: f32,
        ceil: f32,
    },
    PosOverflow,
}

/// Directed endpoint bound produced by rounding a real `SumF32` inward or outward onto `f32`.
#[derive(Copy, Clone, Debug, PartialEq)]
enum DirectedBound {
    AlwaysFalse,
    Unbounded,
    Bound(RangeBound<f32>),
}

/// Compares the exact finite real sum `s + err` against a finite `target`.
#[inline]
fn cmp_two_sum(s: f64, err: f64, target: f64) -> std::cmp::Ordering {
    match s.partial_cmp(&target) {
        Some(std::cmp::Ordering::Equal) => {
            err.partial_cmp(&0.0).unwrap_or(std::cmp::Ordering::Equal)
        }
        Some(ord) => ord,
        None => std::cmp::Ordering::Equal,
    }
}

/// Classifies the exact real sum `a + b` via error-free Knuth `TwoSum` against finite `f32` ULPs
/// (`INV-DSL-F32-EXACT-ORDER-4`).
#[inline]
fn classify_sum_f32(a: f64, b: f64) -> SumF32 {
    let (s, err) = two_sum_f64(a, b);
    if !s.is_finite() {
        return if s.is_sign_positive() {
            SumF32::PosOverflow
        } else {
            SumF32::NegOverflow
        };
    }
    let max_f64 = f64::from(f32::MAX);
    if cmp_two_sum(s, err, max_f64) == std::cmp::Ordering::Greater {
        return SumF32::PosOverflow;
    }
    if cmp_two_sum(s, err, -max_f64) == std::cmp::Ordering::Less {
        return SumF32::NegOverflow;
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "|s| <= f64::from(f32::MAX) guarantees finite f32 conversion"
    )]
    let f = normalize_zero_f32(s as f32);
    let vf = f64::from(f);
    match cmp_two_sum(s, err, vf) {
        std::cmp::Ordering::Equal => SumF32::Exact(f),
        std::cmp::Ordering::Greater => SumF32::Between {
            floor: f,
            ceil: normalize_zero_f32(f.next_up()),
        },
        std::cmp::Ordering::Less => SumF32::Between {
            floor: normalize_zero_f32(f.next_down()),
            ceil: f,
        },
    }
}

/// Returns `true` iff the exact real sum `a + b` overflows the finite `f32` range.
#[inline]
pub(crate) fn abs_sum_overflows_f32(a: f64, b: f64) -> bool {
    matches!(
        classify_sum_f32(a, b),
        SumF32::NegOverflow | SumF32::PosOverflow
    )
}

/// Directed lower bound on `f32` `x` satisfying `x > sum` (if `strict`) or `x >= sum`.
#[inline]
const fn lower_bound_ge_or_gt(sum: SumF32, strict: bool) -> DirectedBound {
    match sum {
        SumF32::NegOverflow => DirectedBound::Unbounded,
        SumF32::PosOverflow => DirectedBound::AlwaysFalse,
        SumF32::Exact(v) => DirectedBound::Bound(if strict {
            RangeBound::excluded(v)
        } else {
            RangeBound::included(v)
        }),
        SumF32::Between { ceil, .. } => DirectedBound::Bound(RangeBound::included(ceil)),
    }
}

/// Directed upper bound on `f32` `x` satisfying `x < sum` (if `strict`) or `x <= sum`.
#[inline]
const fn upper_bound_le_or_lt(sum: SumF32, strict: bool) -> DirectedBound {
    match sum {
        SumF32::PosOverflow => DirectedBound::Unbounded,
        SumF32::NegOverflow => DirectedBound::AlwaysFalse,
        SumF32::Exact(v) => DirectedBound::Bound(if strict {
            RangeBound::excluded(v)
        } else {
            RangeBound::included(v)
        }),
        SumF32::Between { floor, .. } => DirectedBound::Bound(RangeBound::included(floor)),
    }
}

/// Lowers `ABS(<f32_field> - c) <op> d` using exact Knuth `TwoSum` directed `f32` bounds
/// intersected with the field's physical/parser domain (`INV-DSL-F32-EXACT-ORDER-4`,
/// `INV-DSL-POSITIVE-ATOMIC-1`).
fn lower_abs_float_expr<W>(abs: &AbsPredicate, scope: OptimizerUniverseScope, wrap: W) -> FilterExpr
where
    W: Fn(NumericPredicate<f32>) -> FieldPredicate,
{
    let domain = abs_float_domain(abs.field);
    let taut = || abs_tautology_expr(abs.field, scope);
    let c = abs.target;
    let d = abs.tol;
    if d < 0.0 {
        return match abs.op {
            CompOp::Le | CompOp::Lt | CompOp::Eq => FilterExpr::Empty,
            CompOp::Ge | CompOp::Gt => taut(),
            CompOp::Ne => FilterExpr::All,
        };
    }

    let (lo_s, hi_s) = if d == 0.0 {
        if abs.op == CompOp::Lt {
            return FilterExpr::Empty;
        }
        if abs.op == CompOp::Ge {
            return taut();
        }
        let c_s = classify_sum_f32(c, 0.0);
        (c_s, c_s)
    } else {
        (classify_sum_f32(c, -d), classify_sum_f32(c, d))
    };

    match abs.op {
        CompOp::Le | CompOp::Lt => {
            lower_abs_float_inner(lo_s, hi_s, abs.op == CompOp::Lt, domain, taut, wrap)
        }
        CompOp::Ge | CompOp::Gt => {
            lower_abs_float_outer(lo_s, hi_s, abs.op == CompOp::Gt, domain, taut, wrap)
        }
        CompOp::Eq => lower_abs_float_eq(lo_s, hi_s, domain, wrap),
        CompOp::Ne => match lower_abs_float_eq(lo_s, hi_s, domain, wrap) {
            FilterExpr::Empty => FilterExpr::All,
            eq_expr => FilterExpr::Not(Box::new(eq_expr)),
        },
    }
}

fn lower_abs_float_inner<Taut, W>(
    lo_s: SumF32,
    hi_s: SumF32,
    strict: bool,
    domain: AbsFloatDomain,
    taut: Taut,
    wrap: W,
) -> FilterExpr
where
    Taut: FnOnce() -> FilterExpr,
    W: Fn(NumericPredicate<f32>) -> FieldPredicate,
{
    let eff_lo = match lower_bound_ge_or_gt(lo_s, strict) {
        DirectedBound::AlwaysFalse => return FilterExpr::Empty,
        DirectedBound::Unbounded => domain.lo,
        DirectedBound::Bound(b) => Some(domain.intersect_lo(b)),
    };
    let eff_hi = match upper_bound_le_or_lt(hi_s, strict) {
        DirectedBound::AlwaysFalse => return FilterExpr::Empty,
        DirectedBound::Unbounded => domain.hi,
        DirectedBound::Bound(b) => Some(domain.intersect_hi(b)),
    };

    if eff_lo == domain.lo && eff_hi == domain.hi {
        return taut();
    }

    match (eff_lo, eff_hi) {
        (None, None) => taut(),
        (Some(lo), None) => {
            let op = if lo.kind == BoundKind::Excluded {
                CompOp::Gt
            } else {
                CompOp::Ge
            };
            FilterExpr::Pred(wrap(NumericPredicate::compare(op, lo.value)))
        }
        (None, Some(hi)) => {
            let op = if hi.kind == BoundKind::Excluded {
                CompOp::Lt
            } else {
                CompOp::Le
            };
            FilterExpr::Pred(wrap(NumericPredicate::compare(op, hi.value)))
        }
        (Some(lo), Some(hi)) => {
            let is_empty_open_adjacent = lo.kind == BoundKind::Excluded
                && hi.kind == BoundKind::Excluded
                && normalize_zero_f32(lo.value.next_up())
                    .total_cmp(&hi.value)
                    .is_eq();
            if lo.value > hi.value
                || (lo.value.total_cmp(&hi.value).is_eq()
                    && (lo.kind == BoundKind::Excluded || hi.kind == BoundKind::Excluded))
                || is_empty_open_adjacent
            {
                return FilterExpr::Empty;
            }
            if domain.lo.is_some_and(|dlo| {
                dlo.kind == BoundKind::Excluded
                    && lo.value.total_cmp(&dlo.value).is_eq()
                    && lo.kind == dlo.kind
            }) {
                let hi_op = if hi.kind == BoundKind::Excluded {
                    CompOp::Lt
                } else {
                    CompOp::Le
                };
                return FilterExpr::Pred(wrap(NumericPredicate::compare(hi_op, hi.value)));
            }
            if lo.value.total_cmp(&hi.value).is_eq() {
                return FilterExpr::Pred(wrap(NumericPredicate::compare(CompOp::Eq, lo.value)));
            }
            FilterExpr::Pred(wrap(NumericPredicate::interval(
                lo,
                hi,
                PredicatePolarity::Positive,
            )))
        }
    }
}

fn lower_abs_float_outer<Taut, W>(
    lo_s: SumF32,
    hi_s: SumF32,
    strict: bool,
    domain: AbsFloatDomain,
    taut: Taut,
    wrap: W,
) -> FilterExpr
where
    Taut: FnOnce() -> FilterExpr,
    W: Fn(NumericPredicate<f32>) -> FieldPredicate,
{
    let (left_v, left_b) = match upper_bound_le_or_lt(lo_s, strict) {
        DirectedBound::AlwaysFalse => (OuterArmVerdict::Empty, None),
        DirectedBound::Unbounded => (OuterArmVerdict::Tautology, None),
        DirectedBound::Bound(b) => (
            domain.classify_left_arm(b.value, b.kind == BoundKind::Excluded),
            Some(b),
        ),
    };
    let (right_v, right_b) = match lower_bound_ge_or_gt(hi_s, strict) {
        DirectedBound::AlwaysFalse => (OuterArmVerdict::Empty, None),
        DirectedBound::Unbounded => (OuterArmVerdict::Tautology, None),
        DirectedBound::Bound(b) => (
            domain.classify_right_arm(b.value, b.kind == BoundKind::Excluded),
            Some(b),
        ),
    };
    if left_v == OuterArmVerdict::Tautology || right_v == OuterArmVerdict::Tautology {
        return taut();
    }
    match (left_v, left_b, right_v, right_b) {
        (OuterArmVerdict::Empty, _, OuterArmVerdict::Empty, _) => FilterExpr::Empty,
        (OuterArmVerdict::Bounded, Some(lb), OuterArmVerdict::Empty, _) => {
            let op = if lb.kind == BoundKind::Excluded {
                CompOp::Lt
            } else {
                CompOp::Le
            };
            FilterExpr::Pred(wrap(NumericPredicate::compare(op, lb.value)))
        }
        (OuterArmVerdict::Empty, _, OuterArmVerdict::Bounded, Some(rb)) => {
            let op = if rb.kind == BoundKind::Excluded {
                CompOp::Gt
            } else {
                CompOp::Ge
            };
            FilterExpr::Pred(wrap(NumericPredicate::compare(op, rb.value)))
        }
        (OuterArmVerdict::Bounded, Some(lb), OuterArmVerdict::Bounded, Some(rb)) => {
            let covers_all_f32 = lb.value > rb.value
                || (lb.value.total_cmp(&rb.value).is_eq()
                    && !(lb.kind == BoundKind::Excluded && rb.kind == BoundKind::Excluded))
                || (lb.kind == BoundKind::Included
                    && rb.kind == BoundKind::Included
                    && normalize_zero_f32(lb.value.next_up())
                        .total_cmp(&rb.value)
                        .is_eq());
            if covers_all_f32 {
                return taut();
            }
            let left_op = if lb.kind == BoundKind::Excluded {
                CompOp::Lt
            } else {
                CompOp::Le
            };
            let right_op = if rb.kind == BoundKind::Excluded {
                CompOp::Gt
            } else {
                CompOp::Ge
            };
            FilterExpr::Or(vec![
                FilterExpr::Pred(wrap(NumericPredicate::compare(left_op, lb.value))),
                FilterExpr::Pred(wrap(NumericPredicate::compare(right_op, rb.value))),
            ])
        }
        _ => taut(),
    }
}

fn lower_abs_float_eq<W>(lo_s: SumF32, hi_s: SumF32, domain: AbsFloatDomain, wrap: W) -> FilterExpr
where
    W: Fn(NumericPredicate<f32>) -> FieldPredicate,
{
    let lo_opt = match lo_s {
        SumF32::Exact(v) if domain.contains(v) => Some(v),
        _ => None,
    };
    let hi_opt = match hi_s {
        SumF32::Exact(v) if domain.contains(v) => Some(v),
        _ => None,
    };
    match (lo_opt, hi_opt) {
        (None, None) => FilterExpr::Empty,
        (Some(v), None) | (None, Some(v)) => {
            FilterExpr::Pred(wrap(NumericPredicate::compare(CompOp::Eq, v)))
        }
        (Some(lo), Some(hi)) if lo.total_cmp(&hi).is_eq() => {
            FilterExpr::Pred(wrap(NumericPredicate::compare(CompOp::Eq, lo)))
        }
        (Some(lo), Some(hi)) => FilterExpr::Or(vec![
            FilterExpr::Pred(wrap(NumericPredicate::compare(CompOp::Eq, lo))),
            FilterExpr::Pred(wrap(NumericPredicate::compare(CompOp::Eq, hi))),
        ]),
    }
}

#[inline]
fn f64_to_i64_saturating(v: f64) -> i64 {
    if v <= -9_000_000_000_000_000.0 {
        i64::MIN / 2
    } else if v >= 9_000_000_000_000_000.0 {
        i64::MAX / 2
    } else {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "v is bounded to [-9e15, 9e15], exact integer range inside i64"
        )]
        {
            v as i64
        }
    }
}

#[inline]
fn exact_int_in_domain(v: f64, dom_lo: i64, dom_hi: i64) -> Option<u32> {
    if v.fract() != 0.0 || v < 0.0 || v > f64::from(u32::MAX) {
        return None;
    }
    let k = f64_to_i64_saturating(v);
    if (dom_lo..=dom_hi).contains(&k) {
        u32::try_from(k).ok()
    } else {
        None
    }
}

#[inline]
fn two_sum_floor_i64(a: f64, b: f64) -> i64 {
    let (s, err) = two_sum_f64(a, b);
    let mut k = f64_to_i64_saturating(s.floor());
    if s.fract() == 0.0 && err < 0.0 {
        k = k.saturating_sub(1);
    }
    k
}

#[inline]
fn two_sum_ceil_i64(a: f64, b: f64) -> i64 {
    let (s, err) = two_sum_f64(a, b);
    let mut k = f64_to_i64_saturating(s.ceil());
    if s.fract() == 0.0 && err > 0.0 {
        k = k.saturating_add(1);
    }
    k
}

#[inline]
fn two_sum_exact_int_in_domain(a: f64, b: f64, dom_lo: i64, dom_hi: i64) -> Option<u32> {
    let (s, err) = two_sum_f64(a, b);
    if err != 0.0 {
        return None;
    }
    exact_int_in_domain(s, dom_lo, dom_hi)
}

struct AbsIntBounds {
    c: f64,
    d: f64,
    dom_lo: i64,
    dom_hi: i64,
}

fn lower_abs_int_expr<W>(
    abs: &AbsPredicate,
    scope: OptimizerUniverseScope,
    dom_lo: i64,
    dom_hi: i64,
    wrap: W,
) -> FilterExpr
where
    W: Fn(NumericPredicate<u32>) -> FieldPredicate,
{
    let taut = || abs_tautology_expr(abs.field, scope);
    let c = abs.target;
    let d = abs.tol;
    if d < 0.0 {
        return match abs.op {
            CompOp::Le | CompOp::Lt | CompOp::Eq => FilterExpr::Empty,
            CompOp::Ge | CompOp::Gt => taut(),
            CompOp::Ne => FilterExpr::All,
        };
    }
    let b = AbsIntBounds {
        c,
        d,
        dom_lo,
        dom_hi,
    };
    match abs.op {
        CompOp::Le | CompOp::Lt => lower_abs_int_inner(&b, abs.op, wrap),
        CompOp::Ge | CompOp::Gt => lower_abs_int_outer(&b, abs.op, taut, wrap),
        CompOp::Eq => lower_abs_int_eq(&b, wrap),
        CompOp::Ne => match lower_abs_int_eq(&b, wrap) {
            FilterExpr::Empty => FilterExpr::All,
            eq_expr => FilterExpr::Not(Box::new(eq_expr)),
        },
    }
}

fn lower_abs_int_inner<W>(b: &AbsIntBounds, op: CompOp, wrap: W) -> FilterExpr
where
    W: Fn(NumericPredicate<u32>) -> FieldPredicate,
{
    let (k_lo, k_hi) = match op {
        CompOp::Le => (two_sum_ceil_i64(b.c, -b.d), two_sum_floor_i64(b.c, b.d)),
        CompOp::Lt => {
            if b.d == 0.0 {
                return FilterExpr::Empty;
            }
            (
                two_sum_floor_i64(b.c, -b.d).saturating_add(1),
                two_sum_ceil_i64(b.c, b.d).saturating_sub(1),
            )
        }
        _ => return FilterExpr::Empty,
    };
    if k_lo > k_hi || k_hi < b.dom_lo || k_lo > b.dom_hi {
        FilterExpr::Empty
    } else {
        FilterExpr::Pred(wrap(NumericPredicate::between(
            u32::try_from(k_lo.max(b.dom_lo)).unwrap_or(0),
            u32::try_from(k_hi.min(b.dom_hi)).unwrap_or(u32::MAX),
            PredicatePolarity::Positive,
        )))
    }
}

/// Lowers integer `ABS(k - c) >= d` and `ABS(k - c) > d` strictly into positive order comparisons
/// (never emitting `PredicatePolarity::Negated`, `INV-DSL-F32-EXACT-ORDER-4`).
fn lower_abs_int_outer<Taut, W>(b: &AbsIntBounds, op: CompOp, taut: Taut, wrap: W) -> FilterExpr
where
    Taut: FnOnce() -> FilterExpr,
    W: Fn(NumericPredicate<u32>) -> FieldPredicate,
{
    let (left, right) = match op {
        CompOp::Ge => {
            if b.d == 0.0 {
                return taut();
            }
            (two_sum_floor_i64(b.c, -b.d), two_sum_ceil_i64(b.c, b.d))
        }
        CompOp::Gt => (
            two_sum_ceil_i64(b.c, -b.d).saturating_sub(1),
            two_sum_floor_i64(b.c, b.d).saturating_add(1),
        ),
        _ => return taut(),
    };
    if left.saturating_add(1) >= right || left >= b.dom_hi || right <= b.dom_lo {
        return taut();
    }
    let left_ok = left >= b.dom_lo;
    let right_ok = right <= b.dom_hi;
    match (left_ok, right_ok) {
        (false, false) => FilterExpr::Empty,
        (true, false) => FilterExpr::Pred(wrap(NumericPredicate::compare(
            CompOp::Le,
            u32::try_from(left).unwrap_or(u32::MAX),
        ))),
        (false, true) => FilterExpr::Pred(wrap(NumericPredicate::compare(
            CompOp::Ge,
            u32::try_from(right).unwrap_or(0),
        ))),
        (true, true) => FilterExpr::Or(vec![
            FilterExpr::Pred(wrap(NumericPredicate::compare(
                CompOp::Le,
                u32::try_from(left).unwrap_or(u32::MAX),
            ))),
            FilterExpr::Pred(wrap(NumericPredicate::compare(
                CompOp::Ge,
                u32::try_from(right).unwrap_or(0),
            ))),
        ]),
    }
}

fn lower_abs_int_eq<W>(b: &AbsIntBounds, wrap: W) -> FilterExpr
where
    W: Fn(NumericPredicate<u32>) -> FieldPredicate,
{
    if b.d == 0.0 {
        return match exact_int_in_domain(b.c, b.dom_lo, b.dom_hi) {
            Some(k) => FilterExpr::Pred(wrap(NumericPredicate::compare(CompOp::Eq, k))),
            None => FilterExpr::Empty,
        };
    }
    match (
        two_sum_exact_int_in_domain(b.c, -b.d, b.dom_lo, b.dom_hi),
        two_sum_exact_int_in_domain(b.c, b.d, b.dom_lo, b.dom_hi),
    ) {
        (None, None) => FilterExpr::Empty,
        (Some(k), None) | (None, Some(k)) => {
            FilterExpr::Pred(wrap(NumericPredicate::compare(CompOp::Eq, k)))
        }
        (Some(k1), Some(k2)) => FilterExpr::Or(vec![
            FilterExpr::Pred(wrap(NumericPredicate::compare(CompOp::Eq, k1))),
            FilterExpr::Pred(wrap(NumericPredicate::compare(CompOp::Eq, k2))),
        ]),
    }
}

fn map_u32_pred<T, F>(pred: NumericPredicate<u32>, f: F) -> NumericPredicate<T>
where
    T: Copy,
    F: Fn(u32) -> T,
{
    let inner = match pred.pred {
        PositiveNumericPredicate::Compare { op, val } => {
            PositiveNumericPredicate::Compare { op, val: f(val) }
        }
        PositiveNumericPredicate::Interval { lo, hi } => PositiveNumericPredicate::Interval {
            lo: RangeBound {
                value: f(lo.value),
                kind: lo.kind,
            },
            hi: RangeBound {
                value: f(hi.value),
                kind: hi.kind,
            },
        },
        PositiveNumericPredicate::InSet { values } => PositiveNumericPredicate::InSet {
            values: values.into_iter().map(f).collect(),
        },
    };
    NumericPredicate::new(inner, pred.polarity)
}

fn lower_abs_integer_predicate(abs: &AbsPredicate, scope: OptimizerUniverseScope) -> FilterExpr {
    use CanonicalFilterField as F;

    let to_u16 = |v: u32| u16::try_from(v).unwrap_or(u16::MAX);
    let to_u8 = |v: u32| u8::try_from(v).unwrap_or(u8::MAX);
    let to_pct = |v: u32| {
        Percentage::new(u8::try_from(v).unwrap_or(100).min(100)).unwrap_or(Percentage::FULL)
    };

    match abs.field {
        F::Len => lower_abs_int_expr(abs, scope, 0, i64::from(u16::MAX), |p| {
            FieldPredicate::SeqLen(map_u32_pred(p, to_u16))
        }),
        F::CentroidLen => lower_abs_int_expr(abs, scope, 0, i64::from(u16::MAX), |p| {
            FieldPredicate::CentroidLen(map_u32_pred(p, to_u16))
        }),
        F::LongestIdr => lower_abs_int_expr(abs, scope, 0, i64::from(u16::MAX), |p| {
            FieldPredicate::LongestIdr(map_u32_pred(p, to_u16))
        }),
        F::ClusterSize => lower_abs_int_expr(
            abs,
            scope,
            0,
            i64::from(u32::MAX),
            FieldPredicate::ClusterSize,
        ),
        F::ChainCount => lower_abs_int_expr(
            abs,
            scope,
            0,
            i64::from(u32::MAX),
            FieldPredicate::ChainCount,
        ),
        F::TmHelices => lower_abs_int_expr(abs, scope, 0, i64::from(u8::MAX), |p| {
            FieldPredicate::TmHelices(map_u32_pred(p, to_u8))
        }),
        F::CoiledCoils => lower_abs_int_expr(abs, scope, 0, i64::from(u8::MAX), |p| {
            FieldPredicate::CoiledCoils(map_u32_pred(p, to_u8))
        }),
        F::Pe => lower_abs_int_expr(abs, scope, 0, 5, |p| {
            FieldPredicate::Pe(map_u32_pred(p, |v| u8::try_from(v).unwrap_or(5).min(5)))
        }),
        F::PctId => lower_abs_int_expr(abs, scope, 0, 100, |p| {
            FieldPredicate::PctId(map_u32_pred(p, to_pct))
        }),
        F::Cov => lower_abs_int_expr(abs, scope, 0, 100, |p| {
            FieldPredicate::Cov(map_u32_pred(p, to_pct))
        }),
        F::Conformations => lower_abs_int_expr(abs, scope, 1, i64::from(u16::MAX), |p| {
            FieldPredicate::Structure3d {
                metric: Structure3dMetric::Conformations,
                pred: map_u32_pred(p, |v| f32::from(to_u16(v))),
            }
        }),
        _ => FilterExpr::Empty,
    }
}

/// Lowers a first-class [`AbsPredicate`] into canonical [`FilterExpr`] nodes under `scope`
/// (`VaultSeq`, `P3dChain`, `ChainScope`, or `ProteinScope`).
///
/// Guarantees single-step termination: the returned [`FilterExpr`] never contains [`FilterExpr::Abs`].
/// Any programmatically constructed unsupported field or non-finite `target`/`tol` fails safe to
/// [`FilterExpr::Empty`].
#[must_use]
pub(crate) fn lower_abs_predicate(abs: &AbsPredicate, scope: OptimizerUniverseScope) -> FilterExpr {
    use CanonicalFilterField as F;
    use TerminalMetricKind as Tmk;
    use TerminusKind as Tk;

    if !abs.field.supports_abs() || !abs.target.is_finite() || !abs.tol.is_finite() {
        return FilterExpr::Empty;
    }

    if let Some(metric) = abs_biophysics_1d_spec(abs.field) {
        return lower_abs_float_expr(abs, scope, |pred| FieldPredicate::Biophysics1d {
            metric,
            pred,
        });
    }
    if let Some(metric) = abs_structure_3d_spec(abs.field) {
        return lower_abs_float_expr(abs, scope, |pred| FieldPredicate::Structure3d {
            metric,
            pred,
        });
    }
    let win = abs.window_len;
    match abs.field {
        F::ConservedPct => lower_abs_float_expr(abs, scope, FieldPredicate::ConservedPct),
        F::NTermGravy => lower_abs_float_expr(abs, scope, |polarized| {
            FieldPredicate::TerminalBiophysics(TerminalWindowPredicate::from_polarized(
                Tk::NTerm,
                Tmk::Gravy,
                win,
                polarized,
            ))
        }),
        F::CTermGravy => lower_abs_float_expr(abs, scope, |polarized| {
            FieldPredicate::TerminalBiophysics(TerminalWindowPredicate::from_polarized(
                Tk::CTerm,
                Tmk::Gravy,
                win,
                polarized,
            ))
        }),
        F::NTermCharge => lower_abs_float_expr(abs, scope, |polarized| {
            FieldPredicate::TerminalBiophysics(TerminalWindowPredicate::from_polarized(
                Tk::NTerm,
                Tmk::NetChargePh74,
                win,
                polarized,
            ))
        }),
        F::CTermCharge => lower_abs_float_expr(abs, scope, |polarized| {
            FieldPredicate::TerminalBiophysics(TerminalWindowPredicate::from_polarized(
                Tk::CTerm,
                Tmk::NetChargePh74,
                win,
                polarized,
            ))
        }),
        _ => lower_abs_integer_predicate(abs, scope),
    }
}
