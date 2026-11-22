//! Context-Aware `ABS(<field> - <target>) <op> <tol>` Lowering (`pvault_query::dsl::optimizer::abs`).
//!
//! Moves all nearest-`f32` single-rounding (and integer Knuth `TwoSum`), `FloatDomainSpec` physical
//! & parser domain clamping (`INV-SPOT-1`), and scope-exact tautology lowering
//! (`VaultSeq` | `P3dChain` | `ChainScope` | `ProteinScope`) into the algebraic optimizer driven
//! by [`FieldCapabilities::float_domain`] and [`FieldCapabilities::p3d_presence`]
//! (`INV-DSL-F32-EXACT-ORDER-4`, `INV-DSL-POSITIVE-ATOMIC-1`, `INV-P3D-HINGE-NULL-PARITY-7`,
//! `INV-P3D-PROTEIN-AUTHORITY-6`).

use pvault_core::biophysics::{BiophysicsMetric, TerminalMetricKind, TerminusKind};
use pvault_core::types::Percentage;

use super::OptimizerUniverseScope;
use crate::dsl::ast::{
    AbsPredicate, BoolPredicate, BoundKind, CanonicalFilterField, CompOp, ConformationFilter,
    FieldPredicate, FilterExpr, FloatDomainSpec, NumericPredicate, P3dPresenceKind, Polarized,
    PositiveNumericPredicate, PredicatePolarity, RangeBound, Structure3dMetric,
    TerminalWindowPredicate,
};

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum OuterArmVerdict {
    Empty = 0,
    Bounded = 1,
    Tautology = 2,
}

/// Classifies an outer left comparison (`x < lo` if `strict`, else `x <= lo`) against both
/// [`FloatDomainSpec`] bounds and finite `f32` extrema (`INV-SPOT-1`).
#[inline]
fn classify_left_arm(domain: FloatDomainSpec, lo: f32, strict: bool) -> OuterArmVerdict {
    if strict && lo.total_cmp(&-f32::MAX).is_eq() {
        return OuterArmVerdict::Empty;
    }
    if let Some(dlo) = domain.lower_bound()
        && (lo < dlo.value
            || (lo.total_cmp(&dlo.value).is_eq() && (strict || dlo.kind == BoundKind::Excluded)))
    {
        return OuterArmVerdict::Empty;
    }
    if !strict && lo.total_cmp(&f32::MAX).is_eq() {
        return OuterArmVerdict::Tautology;
    }
    if let Some(dhi) = domain.upper_bound()
        && (lo > dhi.value
            || (lo.total_cmp(&dhi.value).is_eq() && (!strict || dhi.kind == BoundKind::Excluded)))
    {
        return OuterArmVerdict::Tautology;
    }
    OuterArmVerdict::Bounded
}

/// Classifies an outer right comparison (`x > hi` if `strict`, else `x >= hi`) against both
/// [`FloatDomainSpec`] bounds and finite `f32` extrema (`INV-SPOT-1`).
#[inline]
fn classify_right_arm(domain: FloatDomainSpec, hi: f32, strict: bool) -> OuterArmVerdict {
    if strict && hi.total_cmp(&f32::MAX).is_eq() {
        return OuterArmVerdict::Empty;
    }
    if let Some(dhi) = domain.upper_bound()
        && (hi > dhi.value
            || (hi.total_cmp(&dhi.value).is_eq() && (strict || dhi.kind == BoundKind::Excluded)))
    {
        return OuterArmVerdict::Empty;
    }
    if !strict && hi.total_cmp(&-f32::MAX).is_eq() {
        return OuterArmVerdict::Tautology;
    }
    if let Some(dlo) = domain.lower_bound()
        && (hi < dlo.value
            || (hi.total_cmp(&dlo.value).is_eq() && (!strict || dlo.kind == BoundKind::Excluded)))
    {
        return OuterArmVerdict::Tautology;
    }
    OuterArmVerdict::Bounded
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

/// Single-rounded nearest-`f32` classification of an `f64` endpoint (`INV-DSL-F32-EXACT-ORDER-4`).
#[derive(Copy, Clone, Debug, PartialEq)]
enum NearestF32 {
    NegOverflow,
    Finite(f32),
    PosOverflow,
}

/// Exact sub-ULP / asymmetric-ULP collapse state of `[c - d, c + d]` relative to `c_f32`
/// (`INV-DSL-F32-EXACT-ORDER-4`).
#[derive(Copy, Clone, Debug, PartialEq)]
enum FloatWindowCollapse {
    /// Both `lo < c_f` and `hi > c_f`, or `c_f` overflowed finite `f32`.
    Neither,
    /// Both `lo == Finite(c32)` and `hi == Finite(c32)` (symmetric sub-half-ULP tolerance).
    Both(f32),
    /// Only `lo == Finite(c32)` while `hi > Finite(c32)` (asymmetric ULP boundary).
    LeftOnly { c32: f32, hi: NearestF32 },
    /// Only `hi == Finite(c32)` while `lo < Finite(c32)` (asymmetric ULP boundary).
    RightOnly { lo: NearestF32, c32: f32 },
}

/// Cohesive nearest-`f32` window for `ABS(x - c) <op> d` (`d > 0.0`).
#[derive(Copy, Clone, Debug, PartialEq)]
struct FloatAbsWindow {
    lo: NearestF32,
    hi: NearestF32,
    collapse: FloatWindowCollapse,
}

/// Directed endpoint bound produced by mapping a [`NearestF32`] onto `f32`.
#[derive(Copy, Clone, Debug, PartialEq)]
enum DirectedBound {
    AlwaysFalse,
    Unbounded,
    Bound(RangeBound<f32>),
}

/// Classifies an `f64` value onto the finite IEEE-754 `binary32` lattice using single-rounded
/// nearest-`f32` conversion (`-0.0 -> +0.0`, `INV-DSL-F32-EXACT-ORDER-4`).
#[inline]
fn classify_nearest_f32(v: f64) -> NearestF32 {
    if !v.is_finite() {
        return if v.is_sign_positive() {
            NearestF32::PosOverflow
        } else {
            NearestF32::NegOverflow
        };
    }
    let max_f64 = f64::from(f32::MAX);
    if v > max_f64 {
        return NearestF32::PosOverflow;
    }
    if v < -max_f64 {
        return NearestF32::NegOverflow;
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "|v| <= f64::from(f32::MAX) guarantees finite f32 conversion"
    )]
    NearestF32::Finite(normalize_zero_f32(v as f32))
}

/// Returns `true` iff the `f64` sum `a + b` overflows the finite `f32` range.
#[inline]
pub(crate) fn abs_sum_overflows_f32(a: f64, b: f64) -> bool {
    matches!(
        classify_nearest_f32(a + b),
        NearestF32::NegOverflow | NearestF32::PosOverflow
    )
}

/// Directed lower bound on `f32` `x` satisfying `x > bound` (if `strict`) or `x >= bound`.
#[inline]
const fn lower_bound_ge_or_gt(bound: NearestF32, strict: bool) -> DirectedBound {
    match bound {
        NearestF32::NegOverflow => DirectedBound::Unbounded,
        NearestF32::PosOverflow => DirectedBound::AlwaysFalse,
        NearestF32::Finite(v) => DirectedBound::Bound(if strict {
            RangeBound::excluded(v)
        } else {
            RangeBound::included(v)
        }),
    }
}

/// Directed upper bound on `f32` `x` satisfying `x < bound` (if `strict`) or `x <= bound`.
#[inline]
const fn upper_bound_le_or_lt(bound: NearestF32, strict: bool) -> DirectedBound {
    match bound {
        NearestF32::PosOverflow => DirectedBound::Unbounded,
        NearestF32::NegOverflow => DirectedBound::AlwaysFalse,
        NearestF32::Finite(v) => DirectedBound::Bound(if strict {
            RangeBound::excluded(v)
        } else {
            RangeBound::included(v)
        }),
    }
}

impl FloatAbsWindow {
    #[inline]
    fn from_positive_tol(c: f64, d: f64) -> Self {
        let c_f = classify_nearest_f32(c);
        let lo = classify_nearest_f32(c - d);
        let hi = classify_nearest_f32(c + d);
        let collapse = match c_f {
            NearestF32::Finite(c32) => {
                let left_same = matches!(lo, NearestF32::Finite(v) if v.total_cmp(&c32).is_eq());
                let right_same = matches!(hi, NearestF32::Finite(v) if v.total_cmp(&c32).is_eq());
                match (left_same, right_same) {
                    (true, true) => FloatWindowCollapse::Both(c32),
                    (true, false) => FloatWindowCollapse::LeftOnly { c32, hi },
                    (false, true) => FloatWindowCollapse::RightOnly { lo, c32 },
                    (false, false) => FloatWindowCollapse::Neither,
                }
            }
            NearestF32::NegOverflow | NearestF32::PosOverflow => FloatWindowCollapse::Neither,
        };
        Self { lo, hi, collapse }
    }

    #[inline]
    const fn inner_bounds(self, strict: bool) -> (DirectedBound, DirectedBound) {
        match self.collapse {
            FloatWindowCollapse::Both(c32) => (
                DirectedBound::Bound(RangeBound::included(c32)),
                DirectedBound::Bound(RangeBound::included(c32)),
            ),
            FloatWindowCollapse::LeftOnly { c32, hi } => (
                DirectedBound::Bound(RangeBound::included(c32)),
                upper_bound_le_or_lt(hi, strict),
            ),
            FloatWindowCollapse::RightOnly { lo, c32 } => (
                lower_bound_ge_or_gt(lo, strict),
                DirectedBound::Bound(RangeBound::included(c32)),
            ),
            FloatWindowCollapse::Neither => (
                lower_bound_ge_or_gt(self.lo, strict),
                upper_bound_le_or_lt(self.hi, strict),
            ),
        }
    }

    #[inline]
    const fn outer_bounds(self, strict: bool) -> (DirectedBound, DirectedBound) {
        match self.collapse {
            FloatWindowCollapse::Both(c32) => (
                DirectedBound::Bound(RangeBound::excluded(c32)),
                DirectedBound::Bound(RangeBound::excluded(c32)),
            ),
            FloatWindowCollapse::LeftOnly { c32, hi } => (
                DirectedBound::Bound(RangeBound::excluded(c32)),
                lower_bound_ge_or_gt(hi, strict),
            ),
            FloatWindowCollapse::RightOnly { lo, c32 } => (
                upper_bound_le_or_lt(lo, strict),
                DirectedBound::Bound(RangeBound::excluded(c32)),
            ),
            FloatWindowCollapse::Neither => (
                upper_bound_le_or_lt(self.lo, strict),
                lower_bound_ge_or_gt(self.hi, strict),
            ),
        }
    }

    #[inline]
    fn eq_endpoints(self, domain: FloatDomainSpec) -> (Option<f32>, Option<f32>) {
        let in_dom = |nf: NearestF32| match nf {
            NearestF32::Finite(v) if domain.contains(v) => Some(v),
            _ => None,
        };
        match self.collapse {
            FloatWindowCollapse::Both(_) => (None, None),
            FloatWindowCollapse::LeftOnly { hi, .. } => (None, in_dom(hi)),
            FloatWindowCollapse::RightOnly { lo, .. } => (in_dom(lo), None),
            FloatWindowCollapse::Neither => (in_dom(self.lo), in_dom(self.hi)),
        }
    }
}

/// Lowers `ABS(<f32_field> - c) <op> d` using single-rounded nearest-`f32` endpoints with exact
/// sub-ULP center preservation, intersected with [`FieldCapabilities::float_domain`]
/// (`INV-DSL-F32-EXACT-ORDER-4`, `INV-SPOT-1`, `INV-DSL-POSITIVE-ATOMIC-1`).
fn lower_abs_float_expr<W>(abs: &AbsPredicate, scope: OptimizerUniverseScope, wrap: W) -> FilterExpr
where
    W: Fn(NumericPredicate<f32>) -> FieldPredicate,
{
    let domain = abs.field.capabilities().float_domain;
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
    if d == 0.0 {
        return lower_abs_float_zero_tol(c, abs.op, domain, taut, wrap);
    }

    let window = FloatAbsWindow::from_positive_tol(c, d);
    match abs.op {
        CompOp::Le | CompOp::Lt => {
            let (lo_b, hi_b) = window.inner_bounds(abs.op == CompOp::Lt);
            lower_abs_float_inner_bounds(lo_b, hi_b, domain, taut, wrap)
        }
        CompOp::Ge | CompOp::Gt => {
            let (left_b, right_b) = window.outer_bounds(abs.op == CompOp::Gt);
            lower_abs_float_outer_bounds(left_b, right_b, domain, taut, wrap)
        }
        CompOp::Eq => lower_abs_float_eq(window, domain, wrap),
        CompOp::Ne => match lower_abs_float_eq(window, domain, wrap) {
            FilterExpr::Empty => FilterExpr::All,
            eq_expr => FilterExpr::Not(Box::new(eq_expr)),
        },
    }
}

fn lower_abs_float_zero_tol<Taut, W>(
    c: f64,
    op: CompOp,
    domain: FloatDomainSpec,
    taut: Taut,
    wrap: W,
) -> FilterExpr
where
    Taut: FnOnce() -> FilterExpr,
    W: Fn(NumericPredicate<f32>) -> FieldPredicate,
{
    let c_f = classify_nearest_f32(c);
    match op {
        CompOp::Lt => FilterExpr::Empty,
        CompOp::Ge => taut(),
        CompOp::Le | CompOp::Eq => match c_f {
            NearestF32::Finite(c32) if domain.contains(c32) => {
                FilterExpr::Pred(wrap(NumericPredicate::compare(CompOp::Eq, c32)))
            }
            _ => FilterExpr::Empty,
        },
        CompOp::Ne => match c_f {
            NearestF32::Finite(c32) if domain.contains(c32) => FilterExpr::Not(Box::new(
                FilterExpr::Pred(wrap(NumericPredicate::compare(CompOp::Eq, c32))),
            )),
            _ => FilterExpr::All,
        },
        CompOp::Gt => match c_f {
            NearestF32::Finite(c32) => lower_abs_float_outer_bounds(
                DirectedBound::Bound(RangeBound::excluded(c32)),
                DirectedBound::Bound(RangeBound::excluded(c32)),
                domain,
                taut,
                wrap,
            ),
            NearestF32::NegOverflow | NearestF32::PosOverflow => taut(),
        },
    }
}

fn lower_abs_float_inner_bounds<Taut, W>(
    lo_b: DirectedBound,
    hi_b: DirectedBound,
    domain: FloatDomainSpec,
    taut: Taut,
    wrap: W,
) -> FilterExpr
where
    Taut: FnOnce() -> FilterExpr,
    W: Fn(NumericPredicate<f32>) -> FieldPredicate,
{
    let dlo = domain.lower_bound();
    let dhi = domain.upper_bound();
    let mut eff_lo = match lo_b {
        DirectedBound::AlwaysFalse => return FilterExpr::Empty,
        DirectedBound::Unbounded => dlo,
        DirectedBound::Bound(b) => Some(domain.intersect_lo(b)),
    };
    let mut eff_hi = match hi_b {
        DirectedBound::AlwaysFalse => return FilterExpr::Empty,
        DirectedBound::Unbounded => dhi,
        DirectedBound::Bound(b) => Some(domain.intersect_hi(b)),
    };

    if dlo.is_none()
        && eff_lo
            .is_some_and(|b| b.kind == BoundKind::Included && b.value.total_cmp(&-f32::MAX).is_eq())
    {
        eff_lo = None;
    }
    if dhi.is_none()
        && eff_hi
            .is_some_and(|b| b.kind == BoundKind::Included && b.value.total_cmp(&f32::MAX).is_eq())
    {
        eff_hi = None;
    }

    if eff_lo == dlo && eff_hi == dhi {
        return taut();
    }

    match (eff_lo, eff_hi) {
        (None, None) => taut(),
        (Some(lo), None) => {
            if lo.kind == BoundKind::Excluded && lo.value.total_cmp(&f32::MAX).is_eq() {
                return FilterExpr::Empty;
            }
            let op = if lo.kind == BoundKind::Excluded {
                CompOp::Gt
            } else {
                CompOp::Ge
            };
            FilterExpr::Pred(wrap(NumericPredicate::compare(op, lo.value)))
        }
        (None, Some(hi)) => {
            if hi.kind == BoundKind::Excluded && hi.value.total_cmp(&-f32::MAX).is_eq() {
                return FilterExpr::Empty;
            }
            let op = if hi.kind == BoundKind::Excluded {
                CompOp::Lt
            } else {
                CompOp::Le
            };
            FilterExpr::Pred(wrap(NumericPredicate::compare(op, hi.value)))
        }
        (Some(lo), Some(hi)) => lower_abs_float_bounded_pair(lo, hi, dlo, wrap),
    }
}

fn lower_abs_float_bounded_pair<W>(
    lo: RangeBound<f32>,
    hi: RangeBound<f32>,
    dlo: Option<RangeBound<f32>>,
    wrap: W,
) -> FilterExpr
where
    W: Fn(NumericPredicate<f32>) -> FieldPredicate,
{
    if lo.value > hi.value
        || (lo.value.total_cmp(&hi.value).is_eq()
            && (lo.kind == BoundKind::Excluded || hi.kind == BoundKind::Excluded))
    {
        return FilterExpr::Empty;
    }
    if lo.value.total_cmp(&hi.value).is_eq() {
        return FilterExpr::Pred(wrap(NumericPredicate::compare(CompOp::Eq, lo.value)));
    }
    if normalize_zero_f32(lo.value.next_up())
        .total_cmp(&hi.value)
        .is_eq()
    {
        match (lo.kind, hi.kind) {
            (BoundKind::Excluded, BoundKind::Excluded) => return FilterExpr::Empty,
            (BoundKind::Excluded, BoundKind::Included) => {
                return FilterExpr::Pred(wrap(NumericPredicate::compare(CompOp::Eq, hi.value)));
            }
            (BoundKind::Included, BoundKind::Excluded) => {
                return FilterExpr::Pred(wrap(NumericPredicate::compare(CompOp::Eq, lo.value)));
            }
            (BoundKind::Included, BoundKind::Included) => {}
        }
    }
    if dlo.is_some_and(|dom_lo| {
        dom_lo.kind == BoundKind::Excluded
            && lo.value.total_cmp(&dom_lo.value).is_eq()
            && lo.kind == dom_lo.kind
    }) {
        let hi_op = if hi.kind == BoundKind::Excluded {
            CompOp::Lt
        } else {
            CompOp::Le
        };
        return FilterExpr::Pred(wrap(NumericPredicate::compare(hi_op, hi.value)));
    }
    FilterExpr::Pred(wrap(NumericPredicate::interval(
        lo,
        hi,
        PredicatePolarity::Positive,
    )))
}

fn lower_abs_float_outer_bounds<Taut, W>(
    left_dir: DirectedBound,
    right_dir: DirectedBound,
    domain: FloatDomainSpec,
    taut: Taut,
    wrap: W,
) -> FilterExpr
where
    Taut: FnOnce() -> FilterExpr,
    W: Fn(NumericPredicate<f32>) -> FieldPredicate,
{
    let (left_v, left_b) = match left_dir {
        DirectedBound::AlwaysFalse => (OuterArmVerdict::Empty, None),
        DirectedBound::Unbounded => (OuterArmVerdict::Tautology, None),
        DirectedBound::Bound(b) => (
            classify_left_arm(domain, b.value, b.kind == BoundKind::Excluded),
            Some(b),
        ),
    };
    let (right_v, right_b) = match right_dir {
        DirectedBound::AlwaysFalse => (OuterArmVerdict::Empty, None),
        DirectedBound::Unbounded => (OuterArmVerdict::Tautology, None),
        DirectedBound::Bound(b) => (
            classify_right_arm(domain, b.value, b.kind == BoundKind::Excluded),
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

fn lower_abs_float_eq<W>(window: FloatAbsWindow, domain: FloatDomainSpec, wrap: W) -> FilterExpr
where
    W: Fn(NumericPredicate<f32>) -> FieldPredicate,
{
    match window.eq_endpoints(domain) {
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
