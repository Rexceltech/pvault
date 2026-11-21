//! Vectorized 3D `SoA` column predicates and `ChainPassBitset` evaluation (`pvault_query::dsl::eval::p3d_bridge::bitset`).

use std::borrow::Cow;

use pvault_core::column_stats::{CardinalityEstimate, P3dColumnStats};
use pvault_core::types::{
    CofactorCode, CofactorSubArenaView, CompiledStructure3dPredicate, LicenseKind, P3dChainId,
    P3dQualityModality, SoaStructure3dView, Structure3dColumnId, StructureSource,
};
use pvault_storage::p3d::P3dPinnedIndexView;
use rayon::prelude::*;

use crate::dsl::ast::{FieldPredicate, NumericPredicate, PredicatePolarity, Structure3dMetric};
use crate::p3d_join::{RawSlice3dSummary, SLICE_FLAG_HAS_DSSP, SLICE_FLAG_HAS_QUALITY};

use super::P3dCandidateScope;

/// Polarity classification of a bare `.p3d` predicate under strict per-protein Boolean algebra
/// (`INV-DSL-CHAIN-SCOPE-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum BareP3dPolarity {
    /// Positive existential over joined chains/slices (`\exists e \in E(s): P_pos(e)`).
    Positive = 0,
    /// Inline negation (`!=`, `NOT IN`, `NOT BETWEEN`) evaluated as exact protein-universe
    /// complement (`base - eval(P_pos, base)` == `NOT (P_pos)`).
    NegatedComplement = 1,
}

const _: () = assert!(core::mem::size_of::<Option<BareP3dPolarity>>() == 1);

/// Decomposes any `.p3d` [`FieldPredicate`] into its positive form and [`BareP3dPolarity`].
#[must_use]
pub(crate) fn split_bare_p3d_predicate_negation(
    pred: &FieldPredicate,
) -> (Cow<'_, FieldPredicate>, BareP3dPolarity) {
    match pred {
        FieldPredicate::StructureSource {
            sources,
            polarity: PredicatePolarity::Negated,
        } => (
            Cow::Owned(FieldPredicate::StructureSource {
                sources: sources.clone(),
                polarity: PredicatePolarity::Positive,
            }),
            BareP3dPolarity::NegatedComplement,
        ),
        FieldPredicate::StructureLicense {
            licenses,
            polarity: PredicatePolarity::Negated,
        } => (
            Cow::Owned(FieldPredicate::StructureLicense {
                licenses: licenses.clone(),
                polarity: PredicatePolarity::Positive,
            }),
            BareP3dPolarity::NegatedComplement,
        ),
        FieldPredicate::StructureCofactor {
            cofactors,
            wildcard_any,
            polarity: PredicatePolarity::Negated,
        } => (
            Cow::Owned(FieldPredicate::StructureCofactor {
                cofactors: cofactors.clone(),
                wildcard_any: *wildcard_any,
                polarity: PredicatePolarity::Positive,
            }),
            BareP3dPolarity::NegatedComplement,
        ),
        FieldPredicate::Structure3diMotif {
            raw,
            pattern,
            polarity: PredicatePolarity::Negated,
        } => (
            Cow::Owned(FieldPredicate::Structure3diMotif {
                raw: raw.clone(),
                pattern: pattern.clone(),
                polarity: PredicatePolarity::Positive,
            }),
            BareP3dPolarity::NegatedComplement,
        ),
        FieldPredicate::Structure3d { metric, pred: np } => {
            let (pos_pred, polarity) = np.split_negation();
            if polarity.is_negated() {
                (
                    Cow::Owned(FieldPredicate::Structure3d {
                        metric: *metric,
                        pred: NumericPredicate::positive(pos_pred.clone()),
                    }),
                    BareP3dPolarity::NegatedComplement,
                )
            } else {
                (Cow::Borrowed(pred), BareP3dPolarity::Positive)
            }
        }
        _ => (Cow::Borrowed(pred), BareP3dPolarity::Positive),
    }
}

/// Identifies the 7 `RawSlice3dSummary` metrics evaluated directly on `.p3djoin` v9 `DomainSlice`
/// entries (`INV-DOMAIN-SLICE-SUMMARY-LOCALITY-4`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Slice3dSummaryMetric {
    HelixPct = 0,
    SheetPct = 1,
    CoilPct = 2,
    Plddt = 3,
    MinPlddt = 4,
    BFactor = 5,
    MaxBFactor = 6,
}

const _: () = assert!(core::mem::size_of::<Option<Slice3dSummaryMetric>>() == 1);

/// 32-byte stack-allocated 256-bit branchless LUT for evaluating a positive bare `.p3d` numeric
/// predicate against [`RawSlice3dSummary`] (`INV-DOMAIN-SLICE-SUMMARY-LOCALITY-4`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) struct SliceSummaryPredicateLut {
    metric: Slice3dSummaryMetric,
    required_flag: u8,
    words: [u64; 4],
}

impl SliceSummaryPredicateLut {
    /// Compiles a positive [`FieldPredicate::Structure3d`] into a [`SliceSummaryPredicateLut`]
    /// if its metric is stored in [`RawSlice3dSummary`].
    #[must_use]
    pub(super) fn try_compile(pred: &FieldPredicate) -> Option<Self> {
        let FieldPredicate::Structure3d { metric, pred: np } = pred else {
            return None;
        };
        let (slice_metric, required_flag, min_q, max_q, scale) = match metric {
            Structure3dMetric::HelixPct => (
                Slice3dSummaryMetric::HelixPct,
                SLICE_FLAG_HAS_DSSP,
                0u8,
                200u8,
                0.5f32,
            ),
            Structure3dMetric::SheetPct => (
                Slice3dSummaryMetric::SheetPct,
                SLICE_FLAG_HAS_DSSP,
                0u8,
                200u8,
                0.5f32,
            ),
            Structure3dMetric::CoilPct => (
                Slice3dSummaryMetric::CoilPct,
                SLICE_FLAG_HAS_DSSP,
                0u8,
                200u8,
                0.5f32,
            ),
            Structure3dMetric::Plddt => (
                Slice3dSummaryMetric::Plddt,
                SLICE_FLAG_HAS_QUALITY,
                0u8,
                100u8,
                1.0f32,
            ),
            Structure3dMetric::MinPlddt => (
                Slice3dSummaryMetric::MinPlddt,
                SLICE_FLAG_HAS_QUALITY,
                0u8,
                100u8,
                1.0f32,
            ),
            Structure3dMetric::BFactor => (
                Slice3dSummaryMetric::BFactor,
                SLICE_FLAG_HAS_QUALITY,
                1u8,
                255u8,
                0.5f32,
            ),
            Structure3dMetric::MaxBFactor => (
                Slice3dSummaryMetric::MaxBFactor,
                SLICE_FLAG_HAS_QUALITY,
                1u8,
                255u8,
                0.5f32,
            ),
            Structure3dMetric::Resolution
            | Structure3dMetric::Conformations
            | Structure3dMetric::HingeResidues
            | Structure3dMetric::HingeRmsd => return None,
        };
        let mut words = [0u64; 4];
        for q in min_q..=max_q {
            if np.matches_f32(f32::from(q) * scale) {
                let idx = usize::from(q);
                words[idx >> 6] |= 1u64 << (idx & 63);
            }
        }
        Some(Self {
            metric: slice_metric,
            required_flag,
            words,
        })
    }

    #[inline]
    #[must_use]
    pub(super) const fn is_always_false(self) -> bool {
        (self.words[0] | self.words[1] | self.words[2] | self.words[3]) == 0
    }

    #[inline]
    #[must_use]
    pub(super) const fn matches(self, summary: RawSlice3dSummary) -> bool {
        if (summary.flags & self.required_flag) == 0 {
            return false;
        }
        let q = match self.metric {
            Slice3dSummaryMetric::HelixPct => summary.helix_pct_q,
            Slice3dSummaryMetric::SheetPct => summary.sheet_pct_q,
            Slice3dSummaryMetric::CoilPct => summary.coil_pct_q,
            Slice3dSummaryMetric::Plddt => summary.mean_plddt_u8,
            Slice3dSummaryMetric::MinPlddt => summary.min_plddt_u8,
            Slice3dSummaryMetric::BFactor => summary.mean_bfactor_half_u8,
            Slice3dSummaryMetric::MaxBFactor => summary.max_bfactor_half_u8,
        };
        let idx = q as usize;
        ((self.words[idx >> 6] >> (idx & 63)) & 1) != 0
    }
}

/// Pre-evaluated matcher for a single positive bare `.p3d` predicate inside the single-pass bulk
/// `.p3djoin` run evaluator (`INV-P3D-SINGLE-PASS-RUN-EVAL-2`).
pub(super) enum PreEvaluatedEntryMatcher {
    ChainBitset(ChainPassBitset),
    SliceSummary(SliceSummaryPredicateLut),
}

impl PreEvaluatedEntryMatcher {
    #[inline]
    pub(super) fn matches_entry(
        &self,
        cid: P3dChainId,
        entry_idx: usize,
        summaries: Option<&[RawSlice3dSummary]>,
    ) -> bool {
        match self {
            Self::ChainBitset(bs) => bs.test_pre_evaluated(cid),
            Self::SliceSummary(lut) => summaries
                .and_then(|s| s.get(entry_idx))
                .is_some_and(|&raw| lut.matches(raw)),
        }
    }
}

/// On-demand per-entry matcher for selective `ConstrainedWith3d` galloping below the
/// `INV-P3D-BIDIRECTIONAL-CROSSOVER` threshold (zero `ChainPassBitset` full-chain scan).
pub(super) enum OnDemandEntryMatcher<'a> {
    SoaHot(CompiledStructure3dPredicate),
    Cofactor {
        cofactors: &'a [CofactorCode],
        wildcard_any: bool,
    },
    SliceSummary(SliceSummaryPredicateLut),
}

impl<'a> OnDemandEntryMatcher<'a> {
    pub(super) fn compile_positive(
        pred: &'a FieldPredicate,
        use_slice_summaries: bool,
    ) -> Option<Self> {
        if use_slice_summaries && let Some(lut) = SliceSummaryPredicateLut::try_compile(pred) {
            return Some(Self::SliceSummary(lut));
        }
        match pred {
            FieldPredicate::StructureCofactor {
                cofactors,
                wildcard_any,
                ..
            } => Some(Self::Cofactor {
                cofactors: cofactors.as_slice(),
                wildcard_any: *wildcard_any,
            }),
            FieldPredicate::Structure3diMotif { .. }
            | FieldPredicate::Structure3d {
                metric: Structure3dMetric::HingeResidues | Structure3dMetric::HingeRmsd,
                ..
            } => None,
            _ => Some(Self::SoaHot(compile_p3d_hot_predicate(pred))),
        }
    }

    #[inline]
    pub(super) fn is_always_false(&self) -> bool {
        match self {
            Self::SoaHot(cp) => cp.is_always_false(),
            Self::Cofactor {
                cofactors,
                wildcard_any,
            } => {
                !wildcard_any
                    && !cofactors
                        .iter()
                        .any(|c| !c.is_crystallographic_solvent_or_buffer())
            }
            Self::SliceSummary(lut) => lut.is_always_false(),
        }
    }

    #[inline]
    pub(super) fn matches_entry(
        &self,
        soa: &SoaStructure3dView<'_>,
        cid: P3dChainId,
        entry_idx: usize,
        summaries: Option<&[RawSlice3dSummary]>,
    ) -> bool {
        match self {
            Self::SoaHot(cp) => {
                let c_idx = cid.get() as usize;
                c_idx < soa.num_chains() && cp.evaluate_chain(soa, c_idx)
            }
            Self::Cofactor {
                cofactors,
                wildcard_any,
            } => {
                let c_idx = cid.get() as usize;
                c_idx < soa.num_chains()
                    && matches_chain_cofactors(
                        soa,
                        c_idx,
                        cofactors,
                        *wildcard_any,
                        PredicatePolarity::Positive,
                    )
            }
            Self::SliceSummary(lut) => summaries
                .and_then(|s| s.get(entry_idx))
                .is_some_and(|&raw| lut.matches(raw)),
        }
    }
}

#[derive(Copy, Clone, Default)]
pub(super) enum CachedMetric<T: Copy> {
    #[default]
    Uncomputed,
    Missing,
    Present(T),
}

#[derive(Copy, Clone, Default)]
pub(super) struct ChainEvalCache {
    pub(super) hinge_residues: CachedMetric<u32>,
    pub(super) hinge_rmsd: CachedMetric<f32>,
}

/// Empirical chain-space survival summary for a `.p3d` predicate conjunction (`INV-P3D-BIDIRECTIONAL-CROSSOVER`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(in crate::dsl) struct P3dSurvivalEstimate {
    /// Hot `SoaStructure3dView` + `PV3DCOF1` cofactor survival in permille (`0..=1000`).
    pub(in crate::dsl) est_hot_survival_permille: u16,
    /// Overall `.p3d` survival in permille (`0..=1000`), incorporating conservative `500‰` per cold predicate.
    pub(in crate::dsl) est_total_survival_permille: u16,
    /// Estimated surviving `.p3d` chains (`num_chains * est_total_survival_permille / 1000`).
    pub(in crate::dsl) est_survivor_chains: u64,
    /// `true` iff a positive `PV3DCOF1` cofactor posting list can short-circuit `ChainPassBitset`.
    pub(in crate::dsl) has_positive_cofactor_index: bool,
    /// `true` iff `cold_ss_preds` (`Structure3diMotif`, `HingeResidues`, `HingeRmsd`) is non-empty.
    pub(in crate::dsl) has_cold_chain_preds: bool,
}

/// Partition of `.p3d` predicates into hot-mmap `SoaStructure3dArena` predicates (`StructureSource`,
/// `Plddt`, `MinPlddt`, `Conformations`, `Resolution`, `HelixPct`, `SheetPct`, `CoilPct`, plus Priority-0
/// `conf_count < 2` checks for `HingeResidues` / `HingeRmsd`) and cold/arena per-chain predicates
/// (`Structure3diMotif`, `HingeResidues`, `HingeRmsd`).
pub(crate) struct P3dPredicateSplit<'a> {
    pub(super) all_preds: &'a [&'a FieldPredicate],
    pub(super) compiled_hot: Vec<CompiledStructure3dPredicate>,
    pub(super) cofactor_preds: Vec<(&'a [CofactorCode], bool, PredicatePolarity)>,
    pub(super) cold_ss_preds: Vec<&'a FieldPredicate>,
}

fn compile_u16_intervals(
    min_q: u16,
    max_q: u16,
    mut matches: impl FnMut(u16) -> bool,
) -> Vec<(u16, u16)> {
    let mut ivs = Vec::new();
    let mut cur_lo: Option<u16> = None;
    for q in min_q..=max_q {
        if matches(q) {
            if cur_lo.is_none() {
                cur_lo = Some(q);
            }
        } else if let Some(lo) = cur_lo.take() {
            ivs.push((lo, q - 1));
        }
    }
    if let Some(lo) = cur_lo {
        ivs.push((lo, max_q));
    }
    ivs
}

fn compile_u16_scaled_metric_predicate(
    np: &NumericPredicate<f32>,
    min_f32: f32,
    max_f32: f32,
    scale: f32,
    on_range: fn(u16, u16) -> CompiledStructure3dPredicate,
    on_intervals: fn(Vec<(u16, u16)>) -> CompiledStructure3dPredicate,
) -> CompiledStructure3dPredicate {
    if np.is_positive()
        && np.pred.effective_f32_interval().is_some()
        && let Some((lo_f, hi_f)) = np.positive_bounds_f32(min_f32, max_f32)
    {
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "lo_f * scale and hi_f * scale are clamped to 1..=65535"
        )]
        let min_q = ((lo_f * scale).floor() as i32).clamp(1, 65535) as u16;
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "lo_f * scale and hi_f * scale are clamped to 1..=65535"
        )]
        let max_q = ((hi_f * scale).ceil() as i32).clamp(1, 65535) as u16;
        let mut lo = min_q;
        while lo <= max_q && !np.matches_f32(f32::from(lo) / scale) {
            if lo == u16::MAX {
                return CompiledStructure3dPredicate::AlwaysFalse;
            }
            lo += 1;
        }
        if lo > max_q {
            return CompiledStructure3dPredicate::AlwaysFalse;
        }
        let mut hi = max_q;
        while hi > lo && !np.matches_f32(f32::from(hi) / scale) {
            hi -= 1;
        }
        return on_range(lo, hi);
    }
    let ivs = compile_u16_intervals(1, u16::MAX, |q| np.matches_f32(f32::from(q) / scale));
    match ivs.as_slice() {
        [] => CompiledStructure3dPredicate::AlwaysFalse,
        &[(lo, hi)] => on_range(lo, hi),
        _ => on_intervals(ivs),
    }
}

pub(super) fn compile_p3d_hot_predicate(pred: &FieldPredicate) -> CompiledStructure3dPredicate {
    match pred {
        FieldPredicate::StructureSource { sources, polarity } => {
            CompiledStructure3dPredicate::from_u8_domain(
                Structure3dColumnId::SourceKind,
                254,
                |q| {
                    StructureSource::from_u8(q)
                        .is_some_and(|src| polarity.apply(sources.contains(&src)))
                },
            )
        }
        FieldPredicate::StructureLicense { licenses, polarity } => {
            CompiledStructure3dPredicate::from_u8_domain(
                Structure3dColumnId::LicenseKind,
                255,
                |q| {
                    LicenseKind::from_raw(q)
                        .is_some_and(|lic| polarity.apply(licenses.contains(&lic)))
                },
            )
        }
        FieldPredicate::Structure3d { metric, pred: np } => match metric {
            Structure3dMetric::Plddt => CompiledStructure3dPredicate::from_u8_domain_with_modality(
                Structure3dColumnId::MeanPlddt,
                P3dQualityModality::PredictedOnly,
                0,
                100,
                |q| np.matches_f32(f32::from(q)),
            ),
            Structure3dMetric::MinPlddt => {
                CompiledStructure3dPredicate::from_u8_domain_with_modality(
                    Structure3dColumnId::MinPlddt,
                    P3dQualityModality::PredictedOnly,
                    0,
                    100,
                    |q| np.matches_f32(f32::from(q)),
                )
            }
            Structure3dMetric::BFactor => {
                CompiledStructure3dPredicate::from_u8_domain_with_modality(
                    Structure3dColumnId::MeanPlddt,
                    P3dQualityModality::ExperimentalNonZero,
                    1,
                    255,
                    |q| np.matches_f32(f32::from(q) * 0.5),
                )
            }
            Structure3dMetric::MaxBFactor => {
                CompiledStructure3dPredicate::from_u8_domain_with_modality(
                    Structure3dColumnId::MinPlddt,
                    P3dQualityModality::ExperimentalNonZero,
                    1,
                    255,
                    |q| np.matches_f32(f32::from(q) * 0.5),
                )
            }
            Structure3dMetric::HelixPct => CompiledStructure3dPredicate::from_u8_domain(
                Structure3dColumnId::HelixPct,
                200,
                |q| np.matches_f32(f32::from(q) * 0.5),
            ),
            Structure3dMetric::SheetPct => CompiledStructure3dPredicate::from_u8_domain(
                Structure3dColumnId::SheetPct,
                200,
                |q| np.matches_f32(f32::from(q) * 0.5),
            ),
            Structure3dMetric::CoilPct => CompiledStructure3dPredicate::from_u8_domain(
                Structure3dColumnId::CoilPct,
                200,
                |q| np.matches_f32(f32::from(q) * 0.5),
            ),
            Structure3dMetric::Resolution => compile_u16_scaled_metric_predicate(
                np,
                0.01,
                655.35,
                100.0,
                |lo, hi| CompiledStructure3dPredicate::ResolutionRange {
                    lo_hundredths: lo,
                    hi_hundredths: hi,
                },
                CompiledStructure3dPredicate::ResolutionIntervals,
            ),
            Structure3dMetric::Conformations => compile_u16_scaled_metric_predicate(
                np,
                1.0,
                65535.0,
                1.0,
                |lo, hi| CompiledStructure3dPredicate::ConfCountRange { lo, hi },
                CompiledStructure3dPredicate::ConfCountIntervals,
            ),
            Structure3dMetric::HingeResidues | Structure3dMetric::HingeRmsd => {
                CompiledStructure3dPredicate::AlwaysFalse
            }
        },
        _ => CompiledStructure3dPredicate::AlwaysFalse,
    }
}

impl<'a> P3dPredicateSplit<'a> {
    /// Returns `true` iff `pred` requires cold `.p3d` per-chain evaluation (`Structure3diMotif`,
    /// `HingeResidues`, `HingeRmsd`).
    #[inline]
    #[must_use]
    pub(super) const fn is_cold_p3d_predicate(pred: &FieldPredicate) -> bool {
        matches!(
            pred,
            FieldPredicate::Structure3diMotif { .. }
                | FieldPredicate::Structure3d {
                    metric: Structure3dMetric::HingeResidues | Structure3dMetric::HingeRmsd,
                    ..
                }
        )
    }

    /// Returns `true` iff `pred` is one of the 5 `.p3d` chain-attribute predicate variants
    /// (`StructureSource`, `StructureLicense`, `StructureCofactor`, `Structure3diMotif`, `Structure3d`)
    /// evaluated by [`P3dPredicateSplit`] / `eval_fused_p3d_predicates`.
    #[inline]
    #[must_use]
    pub(crate) const fn is_p3d_field_predicate(pred: &FieldPredicate) -> bool {
        matches!(
            pred,
            FieldPredicate::StructureSource { .. }
                | FieldPredicate::StructureLicense { .. }
                | FieldPredicate::StructureCofactor { .. }
                | FieldPredicate::Structure3diMotif { .. }
                | FieldPredicate::Structure3d { .. }
        )
    }

    /// Partitions `all_preds` into hot `SoA`, cofactor, and cold predicates, ordering hot predicates by
    /// ascending empirical chain survival from `stats` when available (`INV-HIST-PRED-ORDER-2`).
    pub(in crate::dsl) fn from_slice(
        all_preds: &'a [&'a FieldPredicate],
        stats: Option<&P3dColumnStats>,
    ) -> Self {
        let mut compiled_hot = Vec::with_capacity(all_preds.len() + 1);
        let mut cofactor_preds = Vec::new();
        let mut cold_ss_preds = Vec::new();
        let mut requires_multi_conf = false;

        for &pred in all_preds {
            match pred {
                FieldPredicate::StructureCofactor {
                    cofactors,
                    wildcard_any,
                    polarity,
                } => {
                    cofactor_preds.push((cofactors.as_slice(), *wildcard_any, *polarity));
                }
                FieldPredicate::Structure3diMotif { .. } => {
                    cold_ss_preds.push(pred);
                }
                FieldPredicate::Structure3d {
                    metric: Structure3dMetric::HingeResidues | Structure3dMetric::HingeRmsd,
                    pred: np,
                } => {
                    // Single-conformer chains (`conf_count < 2`) have `NULL` hinge metrics, so
                    // every positive hinge predicate requires `conf_count >= 2`
                    // (`INV-P3D-HINGE-NULL-PARITY-7`).
                    if !np.is_negated() {
                        requires_multi_conf = true;
                    }
                    cold_ss_preds.push(pred);
                }
                _ => {
                    compiled_hot.push(compile_p3d_hot_predicate(pred));
                }
            }
        }
        if requires_multi_conf {
            compiled_hot.push(CompiledStructure3dPredicate::ConfCountRange {
                lo: 2,
                hi: u16::MAX,
            });
        }
        compiled_hot.sort_by_cached_key(|cp| cp.est_survival_permille(stats));

        Self {
            all_preds,
            compiled_hot,
            cofactor_preds,
            cold_ss_preds,
        }
    }

    fn estimate_cofactor_clause_permille(
        cofactors: &[CofactorCode],
        wildcard_any: bool,
        polarity: PredicatePolarity,
        cofactor_view: Option<CofactorSubArenaView<'_>>,
        num_chains: u64,
    ) -> u16 {
        let Some(view) = cofactor_view.filter(CofactorSubArenaView::is_present) else {
            return match polarity {
                PredicatePolarity::Positive => {
                    if wildcard_any {
                        150
                    } else if cofactors.is_empty() {
                        0
                    } else {
                        50
                    }
                }
                PredicatePolarity::Negated => {
                    if wildcard_any {
                        850
                    } else {
                        950
                    }
                }
            };
        };
        if num_chains == 0 {
            return 500;
        }
        let pos_est = if wildcard_any {
            CardinalityEstimate::exact(view.count_biological_contact_chains().min(num_chains))
        } else {
            let bio_codes: Vec<CofactorCode> = cofactors
                .iter()
                .copied()
                .filter(|c| !c.is_crystallographic_solvent_or_buffer())
                .collect();
            if bio_codes.is_empty() {
                CardinalityEstimate::exact(0)
            } else if bio_codes.len() == 1 {
                match view.cofactor_chain_cardinality(bio_codes[0]) {
                    Some(cnt) => CardinalityEstimate::exact(cnt.min(num_chains)),
                    None => CardinalityEstimate::heuristic((num_chains / 20).max(1)),
                }
            } else {
                let mut sum = 0u64;
                for code in bio_codes {
                    sum = sum.saturating_add(view.cofactor_chain_cardinality(code).unwrap_or(0));
                }
                if sum == 0 {
                    CardinalityEstimate::exact(0)
                } else {
                    CardinalityEstimate::heuristic(sum.min(num_chains))
                }
            }
        };
        let eff = match polarity {
            PredicatePolarity::Positive => pos_est,
            PredicatePolarity::Negated => pos_est.complement(num_chains),
        };
        eff.to_survival_permille(num_chains)
    }

    /// Estimates empirical chain survival (`P3dSurvivalEstimate`) across hot `SoA`, `PV3DCOF1`
    /// cofactor postings, and cold 3Di/hinge predicates (`INV-P3D-BIDIRECTIONAL-CROSSOVER`).
    #[must_use]
    pub(in crate::dsl) fn estimate_survival(
        &self,
        stats: Option<&P3dColumnStats>,
        cofactor_view: Option<CofactorSubArenaView<'_>>,
        num_chains: u64,
    ) -> P3dSurvivalEstimate {
        let has_cold_chain_preds = !self.cold_ss_preds.is_empty();
        let has_positive_cofactor_index = cofactor_view.is_some_and(|ca| ca.is_present())
            && self
                .cofactor_preds
                .iter()
                .any(|&(_, _, pol)| pol == PredicatePolarity::Positive);

        let mut hot_pm: u64 = 1000;
        for cp in &self.compiled_hot {
            let pm = u64::from(cp.est_survival_permille(stats));
            if pm == 0 {
                return P3dSurvivalEstimate {
                    est_hot_survival_permille: 0,
                    est_total_survival_permille: 0,
                    est_survivor_chains: 0,
                    has_positive_cofactor_index,
                    has_cold_chain_preds,
                };
            }
            hot_pm = ((hot_pm * pm) / 1000).max(1);
        }
        for &(cofs, wildcard_any, pol) in &self.cofactor_preds {
            let pm = u64::from(Self::estimate_cofactor_clause_permille(
                cofs,
                wildcard_any,
                pol,
                cofactor_view,
                num_chains,
            ));
            if pm == 0 {
                return P3dSurvivalEstimate {
                    est_hot_survival_permille: 0,
                    est_total_survival_permille: 0,
                    est_survivor_chains: 0,
                    has_positive_cofactor_index,
                    has_cold_chain_preds,
                };
            }
            hot_pm = ((hot_pm * pm) / 1000).max(1);
        }

        let mut total_pm = hot_pm;
        for _ in &self.cold_ss_preds {
            total_pm = (total_pm / 2).max(1);
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "hot_pm and total_pm are bounded within 1..=1000"
        )]
        let (est_hot_survival_permille, est_total_survival_permille) =
            (hot_pm as u16, total_pm as u16);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "est_total_survival_permille <= 1000 guarantees quotient <= num_chains"
        )]
        let est_survivor_chains = if num_chains == 0 || est_total_survival_permille == 0 {
            0
        } else {
            (((u128::from(num_chains) * u128::from(est_total_survival_permille)) / 1000) as u64)
                .max(1)
        };

        P3dSurvivalEstimate {
            est_hot_survival_permille,
            est_total_survival_permille,
            est_survivor_chains,
            has_positive_cofactor_index,
            has_cold_chain_preds,
        }
    }

    /// Computes estimated `64B` cache-line touches (`C_ondemand`) for galloping + random `.p3d`
    /// chain probes across `k` 3D-bearing candidate sequences.
    #[inline]
    #[must_use]
    pub(in crate::dsl) fn ondemand_probe_cache_lines(
        join_idx: &crate::p3d_join::P3dJoinIndex,
        k: u64,
        is_all_acc_matches: bool,
    ) -> u64 {
        const RANDOM_VS_SEQ_WEIGHT: u64 = 8;
        if k == 0 {
            return 0;
        }
        let m = u64::try_from(join_idx.seq_to_chain.len()).unwrap_or(u64::MAX);
        let a = join_idx.acc_matches.len().max(1);
        let gallop_steps = if is_all_acc_matches || k >= a {
            0
        } else {
            u64::from((m / k.max(1) + 2).ilog2()) + 1
        };
        k.saturating_mul(gallop_steps)
            .saturating_add(k.saturating_mul(RANDOM_VS_SEQ_WEIGHT * m) / a)
    }

    /// Returns `true` iff `est_seq_candidates` (`k`) reaches or exceeds the linear `ChainPassBitset`
    /// cache-line crossover (`C_ondemand(k) >= num_chains.div_ceil(2)`).
    #[inline]
    #[must_use]
    pub(in crate::dsl) fn would_pre_evaluate_for_seq_count(
        &self,
        num_chains: u64,
        join_idx: &crate::p3d_join::P3dJoinIndex,
        est_seq_candidates: u64,
    ) -> bool {
        if self.all_preds.is_empty() || num_chains == 0 || est_seq_candidates == 0 {
            return false;
        }
        let is_all = est_seq_candidates >= join_idx.acc_matches.len();
        let c_ondemand = Self::ondemand_probe_cache_lines(join_idx, est_seq_candidates, is_all);
        c_ondemand >= num_chains.div_ceil(2)
    }

    /// Algorithmic cache-line cost comparison deciding whether a linear sequential pre-evaluation pass
    /// over `0..num_chains` (`C_linear`) beats on-demand galloping + random chain probes (`C_ondemand`).
    #[inline]
    pub(super) fn should_pre_evaluate_bitset(
        &self,
        num_chains: u64,
        join_idx: &crate::p3d_join::P3dJoinIndex,
        scope: &P3dCandidateScope<'_>,
    ) -> bool {
        if self.all_preds.is_empty() || num_chains == 0 {
            return false;
        }
        let k = scope.candidate_count(join_idx);
        if k == 0 {
            return false;
        }
        let is_all = matches!(scope, P3dCandidateScope::AllAccMatches);
        Self::ondemand_probe_cache_lines(join_idx, k, is_all) >= num_chains.div_ceil(2)
    }

    #[inline]
    pub(super) fn matches_hot_and_hinge_short_circuit(
        &self,
        _p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
        soa: &SoaStructure3dView<'_>,
        cid: P3dChainId,
    ) -> bool {
        let c_idx = cid.get() as usize;
        if c_idx >= soa.num_chains() {
            return false;
        }
        self.compiled_hot
            .iter()
            .all(|cp| cp.evaluate_chain(soa, c_idx))
            && self
                .cofactor_preds
                .iter()
                .all(|&(cofs, wildcard_any, pol)| {
                    matches_chain_cofactors(soa, c_idx, cofs, wildcard_any, pol)
                })
    }

    #[inline]
    pub(super) fn matches_cold_only(
        &self,
        p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
        p3d_view: &P3dPinnedIndexView<'_>,
        soa: &SoaStructure3dView<'_>,
        cid: P3dChainId,
    ) -> bool {
        if self.cold_ss_preds.is_empty() {
            return true;
        }
        let mut cache = ChainEvalCache::default();
        self.cold_ss_preds
            .iter()
            .all(|pred| matches_p3d_chain_predicate(p3d, p3d_view, soa, cid, pred, &mut cache))
    }

    #[inline]
    pub(super) fn matches_single_chain(
        &self,
        p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
        p3d_view: &P3dPinnedIndexView<'_>,
        soa: &SoaStructure3dView<'_>,
        cid: P3dChainId,
    ) -> bool {
        self.matches_hot_and_hinge_short_circuit(p3d, soa, cid)
            && self.matches_cold_only(p3d, p3d_view, soa, cid)
    }

    #[inline]
    pub(super) fn matches_single_chain_with_memo(
        &self,
        p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
        p3d_view: &P3dPinnedIndexView<'_>,
        soa: &SoaStructure3dView<'_>,
        cid: P3dChainId,
        cold_memo: &mut Option<ColdChainMemo>,
    ) -> bool {
        if !self.matches_hot_and_hinge_short_circuit(p3d, soa, cid) {
            return false;
        }
        if self.cold_ss_preds.is_empty() {
            return true;
        }
        if let Some(memo) = cold_memo.as_mut() {
            memo.test_or_eval(p3d, p3d_view, soa, self, cid)
        } else {
            self.matches_cold_only(p3d, p3d_view, soa, cid)
        }
    }

    /// Evaluates `matched_chains` for a single sequence while enforcing coupled per-chain existential
    /// semantics (`INV-P3D-JOIN-COUPLED`: $\exists \text{cid} \in \text{matched\_chains}, \forall p \in \text{p3d\_preds}: p(\text{cid})$)
    /// with zero per-chain heap allocations.
    #[inline]
    pub(super) fn matches_chain_ids<I>(
        &self,
        p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
        p3d_view: &P3dPinnedIndexView<'_>,
        soa: &SoaStructure3dView<'_>,
        matched_chains: I,
        bitset: &mut Option<ChainPassBitset>,
        cold_memo: &mut Option<ColdChainMemo>,
    ) -> bool
    where
        I: IntoIterator<Item = P3dChainId>,
    {
        if let Some(bs) = bitset.as_mut() {
            matched_chains
                .into_iter()
                .any(|cid| bs.test(p3d, p3d_view, soa, self, cid))
        } else {
            matched_chains
                .into_iter()
                .any(|cid| self.matches_single_chain_with_memo(p3d, p3d_view, soa, cid, cold_memo))
        }
    }
}

/// 2 KiB L1-resident direct-mapped memoization cache (`256` slots) for cold secondary-structure /
/// conformational hinge predicates on selective 1D+3D joins (`INV-P3D-JOIN-STACK-COLD-MEMO-15`).
///
/// Each slot packs `((u64::from(cid.get()) + 1) << 1) | u64::from(matched)`. A value of `0` denotes
/// an empty slot. Probed strictly after a chain passes `matches_hot_and_hinge_short_circuit`.
pub(super) struct ColdChainMemo {
    slots: [u64; 256],
}

impl ColdChainMemo {
    #[inline]
    pub(super) const fn new() -> Self {
        Self { slots: [0u64; 256] }
    }

    #[inline]
    pub(super) fn test_or_eval(
        &mut self,
        p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
        p3d_view: &P3dPinnedIndexView<'_>,
        soa: &SoaStructure3dView<'_>,
        split: &P3dPredicateSplit<'_>,
        cid: P3dChainId,
    ) -> bool {
        let raw = cid.get();
        let slot_idx = (raw as usize) & 255;
        let tag = (u64::from(raw) + 1) << 1;
        let cur = self.slots[slot_idx];
        if (cur & !1u64) == tag {
            return (cur & 1u64) != 0;
        }
        let matched = split.matches_cold_only(p3d, p3d_view, soa, cid);
        self.slots[slot_idx] = tag | u64::from(matched);
        matched
    }
}

const MAX_RETAINED_CHAIN_BITSET_WORDS: usize = 16_384;

std::thread_local! {
    static TLS_CHAIN_BITSET_WORDS: std::cell::RefCell<[Option<Vec<u64>>; 2]> =
        const { std::cell::RefCell::new([None, None]) };
}

#[inline]
fn acquire_tls_bitset_words(word_len: usize, fill: u64) -> Vec<u64> {
    let mut words = TLS_CHAIN_BITSET_WORDS
        .with(|cell| {
            let mut slots = cell.borrow_mut();
            slots[0].take().or_else(|| slots[1].take())
        })
        .unwrap_or_else(|| Vec::with_capacity(word_len));
    words.clear();
    words.resize(word_len, fill);
    words
}

#[inline]
fn release_tls_bitset_words(mut words: Vec<u64>) {
    if words.capacity() == 0 {
        return;
    }
    words.clear();
    if words.capacity() > MAX_RETAINED_CHAIN_BITSET_WORDS {
        words.shrink_to(MAX_RETAINED_CHAIN_BITSET_WORDS);
    }
    TLS_CHAIN_BITSET_WORDS.with(|cell| {
        let mut slots = cell.borrow_mut();
        if slots[0].is_none() {
            slots[0] = Some(words);
        } else if slots[1].is_none() {
            slots[1] = Some(words);
        }
    });
}

/// L1/L2-resident dense bitset (`68.8 KiB` for `550,122` chains, plus an optional `68.8 KiB`
/// `cold_evaluated` memoization bitset when `cold_ss_preds` is non-empty and deferred)
/// recording which `P3dChainId`s satisfy all `.p3d` predicates (`hot_preds` + `cold_ss_preds`)
/// simultaneously (`INV-OPT-P3D-BITSET-UNIFIED`).
pub(super) struct ChainPassBitset {
    pub(super) words: Vec<u64>,
    cold_evaluated: Vec<u64>,
}

impl Drop for ChainPassBitset {
    #[inline]
    fn drop(&mut self) {
        release_tls_bitset_words(std::mem::take(&mut self.words));
        release_tls_bitset_words(std::mem::take(&mut self.cold_evaluated));
    }
}

enum CofactorWordMask {
    Unconstrained,
    Empty,
    Active(Vec<u64>),
}

impl ChainPassBitset {
    fn build_cofactor_word_mask(
        p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
        split: &P3dPredicateSplit<'_>,
        num_chains: usize,
        word_len: usize,
    ) -> CofactorWordMask {
        if split.cofactor_preds.is_empty() {
            return CofactorWordMask::Unconstrained;
        }
        let mut mask = vec![u64::MAX; word_len];
        for &(cofs, wildcard_any, pol) in &split.cofactor_preds {
            if wildcard_any {
                let cof_view = p3d.index_view().soa_3d().cofactor_sub_arena();
                match pol {
                    PredicatePolarity::Positive => {
                        let mut pos_words = vec![0u64; word_len];
                        let mut any_bio = false;
                        cof_view.for_each_biological_contact_chain_id(|cid| {
                            let idx = cid as usize;
                            if idx < num_chains {
                                pos_words[idx >> 6] |= 1u64 << (idx & 63);
                                any_bio = true;
                            }
                        });
                        if !any_bio {
                            return CofactorWordMask::Empty;
                        }
                        for (m, &p) in mask.iter_mut().zip(pos_words.iter()) {
                            *m &= p;
                        }
                    }
                    PredicatePolarity::Negated => {
                        cof_view.for_each_biological_contact_chain_id(|cid| {
                            let idx = cid as usize;
                            if idx < num_chains {
                                mask[idx >> 6] &= !(1u64 << (idx & 63));
                            }
                        });
                    }
                }
                continue;
            }
            let mut union_bm = roaring::RoaringBitmap::new();
            for &want in cofs {
                if want.is_crystallographic_solvent_or_buffer() {
                    continue;
                }
                if let Some(sub_bm) = p3d.cofactor_bitmap(want) {
                    union_bm |= sub_bm;
                }
            }
            match pol {
                PredicatePolarity::Positive => {
                    if union_bm.is_empty() {
                        return CofactorWordMask::Empty;
                    }
                    let mut pos_words = vec![0u64; word_len];
                    for cid in union_bm {
                        let idx = cid as usize;
                        if idx < num_chains {
                            pos_words[idx >> 6] |= 1u64 << (idx & 63);
                        }
                    }
                    for (m, &p) in mask.iter_mut().zip(pos_words.iter()) {
                        *m &= p;
                    }
                }
                PredicatePolarity::Negated => {
                    for cid in union_bm {
                        let idx = cid as usize;
                        if idx < num_chains {
                            mask[idx >> 6] &= !(1u64 << (idx & 63));
                        }
                    }
                }
            }
        }
        CofactorWordMask::Active(mask)
    }

    fn intersect_3di_syncmer_word_mask(
        p3d_view: &P3dPinnedIndexView<'_>,
        split: &P3dPredicateSplit<'_>,
        num_chains: usize,
        word_len: usize,
        base_mask: CofactorWordMask,
    ) -> CofactorWordMask {
        if matches!(base_mask, CofactorWordMask::Empty) || split.cold_ss_preds.is_empty() {
            return base_mask;
        }
        let Some(syncmer_idx) = p3d_view.syncmer_3di_index() else {
            return base_mask;
        };
        Self::intersect_3di_syncmer_index_word_mask(
            syncmer_idx,
            split,
            num_chains,
            word_len,
            base_mask,
        )
    }

    fn or_syncmer_bucket_into_words(words: &[u16], num_chains: usize, dst: &mut [u64]) {
        let mut pos = 0usize;
        while let Some((shard_u16, count, payload_pos)) =
            pvault_storage::syncmer_index::decode_syncmer_run_header(words, pos)
        {
            let shard_id = shard_u16 as usize;
            let next_pos = payload_pos.saturating_add(count);
            if next_pos > words.len() {
                break;
            }
            let shard_base = shard_id.saturating_mul(pvault_core::types::SYNCMER_SHARD_CLUSTERS);
            for &local_id in &words[payload_pos..next_pos] {
                let chain_idx = shard_base + (local_id as usize);
                if chain_idx < num_chains {
                    dst[chain_idx >> 6] |= 1u64 << (chain_idx & 63);
                }
            }
            pos = next_pos;
        }
    }

    fn intersect_bitset_words(active: &mut Option<Vec<u64>>, words_buf: &mut Vec<u64>) -> bool {
        if let Some(mask) = active {
            let mut any_non_zero = false;
            for (m, &a) in mask.iter_mut().zip(words_buf.iter()) {
                *m &= a;
                any_non_zero |= *m != 0;
            }
            any_non_zero
        } else if words_buf.iter().any(|&w| w != 0) {
            *active = Some(core::mem::take(words_buf));
            true
        } else {
            false
        }
    }

    fn eval_single_branch_3di_syncmer_words(
        syncmer_idx: pvault_storage::syncmer_index::SyncmerIndexView<'_>,
        branch: &pvault_core::prosite::PrositeBranch,
        num_chains: usize,
        word_len: usize,
        scratch: &mut Vec<u64>,
    ) -> Option<Vec<u64>> {
        match branch.syncmer_plan() {
            pvault_core::prosite::BranchSyncmerPlan::None => None,
            pvault_core::prosite::BranchSyncmerPlan::Conjunctive(anchors) => {
                let mut branch_mask: Option<Vec<u64>> = None;
                for &anchor in anchors {
                    let words = syncmer_idx.bucket_words(anchor);
                    if words.is_empty() {
                        return Some(Vec::new());
                    }
                    if scratch.is_empty() {
                        scratch.resize(word_len, 0u64);
                    } else {
                        scratch.fill(0u64);
                    }
                    Self::or_syncmer_bucket_into_words(words, num_chains, scratch);
                    if !Self::intersect_bitset_words(&mut branch_mask, scratch) {
                        return Some(Vec::new());
                    }
                }
                branch_mask
            }
            pvault_core::prosite::BranchSyncmerPlan::Disjunctive(anchors) => {
                let mut branch_words = vec![0u64; word_len];
                let mut any = false;
                for &anchor in anchors {
                    let words = syncmer_idx.bucket_words(anchor);
                    if !words.is_empty() {
                        Self::or_syncmer_bucket_into_words(words, num_chains, &mut branch_words);
                        any = true;
                    }
                }
                if any {
                    Some(branch_words)
                } else {
                    Some(Vec::new())
                }
            }
        }
    }

    fn intersect_3di_syncmer_index_word_mask(
        syncmer_idx: pvault_storage::syncmer_index::SyncmerIndexView<'_>,
        split: &P3dPredicateSplit<'_>,
        num_chains: usize,
        word_len: usize,
        base_mask: CofactorWordMask,
    ) -> CofactorWordMask {
        let mut active_mask = match base_mask {
            CofactorWordMask::Empty => return CofactorWordMask::Empty,
            CofactorWordMask::Unconstrained => None,
            CofactorWordMask::Active(m) => Some(m),
        };
        let mut scratch = Vec::new();
        let mut union_words = Vec::new();
        'pred_loop: for &pred in &split.cold_ss_preds {
            if let FieldPredicate::Structure3diMotif {
                pattern,
                polarity: PredicatePolarity::Positive,
                ..
            } = pred
            {
                // Multi-branch soundness (`INV-3DI-MOTIF-ALPHABET-AND-BRANCH-PARITY-1`):
                // bypass syncmer pruning unless every alternation branch has a syncmer plan.
                if !pattern.has_all_branches_syncmer_plan() {
                    continue;
                }
                if union_words.is_empty() {
                    union_words.resize(word_len, 0u64);
                } else {
                    union_words.fill(0u64);
                }
                let mut any_branch_hit = false;
                for branch in pattern.branches() {
                    let Some(branch_mask) = Self::eval_single_branch_3di_syncmer_words(
                        syncmer_idx,
                        branch,
                        num_chains,
                        word_len,
                        &mut scratch,
                    ) else {
                        continue 'pred_loop;
                    };
                    if !branch_mask.is_empty() {
                        for (dst, &src) in union_words.iter_mut().zip(branch_mask.iter()) {
                            *dst |= src;
                        }
                        any_branch_hit = true;
                    }
                }
                if !any_branch_hit {
                    return CofactorWordMask::Empty;
                }
                if !Self::intersect_bitset_words(&mut active_mask, &mut union_words) {
                    return CofactorWordMask::Empty;
                }
            }
        }
        match active_mask {
            Some(mask) => CofactorWordMask::Active(mask),
            None => CofactorWordMask::Unconstrained,
        }
    }

    pub(super) fn from_split(
        p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
        p3d_view: &P3dPinnedIndexView<'_>,
        soa: &SoaStructure3dView<'_>,
        split: &P3dPredicateSplit<'_>,
        eager_cold: bool,
    ) -> Self {
        let num_chains = soa.num_chains();
        let word_len = num_chains.div_ceil(64);
        let mut words = acquire_tls_bitset_words(word_len, 0);

        if split
            .compiled_hot
            .iter()
            .any(CompiledStructure3dPredicate::is_always_false)
        {
            return Self {
                words,
                cold_evaluated: Vec::new(),
            };
        }

        let base_mask = Self::build_cofactor_word_mask(p3d, split, num_chains, word_len);
        let cofactor_mask = match Self::intersect_3di_syncmer_word_mask(
            p3d_view, split, num_chains, word_len, base_mask,
        ) {
            CofactorWordMask::Empty => {
                return Self {
                    words,
                    cold_evaluated: Vec::new(),
                };
            }
            CofactorWordMask::Unconstrained => None,
            CofactorWordMask::Active(mask) => Some(mask),
        };

        let eval_cold_now = eager_cold && !split.cold_ss_preds.is_empty();
        let cold_evaluated = if split.cold_ss_preds.is_empty() || eval_cold_now {
            Vec::new()
        } else {
            acquire_tls_bitset_words(word_len, 0)
        };

        let eval_word = |(w_idx, slot): (usize, &mut u64)| {
            let cof_w = cofactor_mask
                .as_ref()
                .map_or(u64::MAX, |m| m.get(w_idx).copied().unwrap_or(0));
            if cof_w == 0 {
                *slot = 0;
                return;
            }
            let base_cid = w_idx * 64;
            let count = num_chains.saturating_sub(base_cid).min(64);
            let mut w = cof_w & soa.evaluate_chunk64(&split.compiled_hot, base_cid, count);
            if eval_cold_now && w != 0 {
                let mut rem = w;
                while rem != 0 {
                    let bit = rem.trailing_zeros() as usize;
                    rem &= rem - 1;
                    let raw_cid = base_cid + bit;
                    if let Ok(cid_u32) = u32::try_from(raw_cid)
                        && let Some(cid) = P3dChainId::new(cid_u32)
                        && !split.matches_cold_only(p3d, p3d_view, soa, cid)
                    {
                        w &= !(1u64 << bit);
                    }
                }
            }
            *slot = w;
        };

        if word_len >= 64 {
            words.par_iter_mut().enumerate().for_each(eval_word);
        } else {
            words.iter_mut().enumerate().for_each(eval_word);
        }

        Self {
            words,
            cold_evaluated,
        }
    }

    /// Constructs a fully pre-evaluated `ChainPassBitset` directly from a `RoaringBitmap` of
    /// `P3dChainId`s (reusing TLS word buffers) for $O(1)$-lookup parallel `.p3djoin` projection.
    pub(super) fn from_roaring_bitmap(bm: &roaring::RoaringBitmap, num_chains: usize) -> Self {
        let word_len = num_chains.div_ceil(64);
        let mut words = acquire_tls_bitset_words(word_len, 0);
        for raw_cid in bm {
            let idx = raw_cid as usize;
            if idx < num_chains {
                words[idx >> 6] |= 1u64 << (idx & 63);
            }
        }
        Self {
            words,
            cold_evaluated: Vec::new(),
        }
    }

    /// Returns `true` iff zero bits are set in `self.words`.
    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.words.iter().all(|&w| w == 0)
    }

    /// Returns `true` iff every bit in `words` is already fully evaluated (no deferred on-demand
    /// `cold_evaluated` state).
    #[inline]
    pub(super) const fn is_fully_pre_evaluated(&self) -> bool {
        self.cold_evaluated.is_empty()
    }

    /// Lock-free immutable bit test for a `ChainPassBitset` satisfying [`Self::is_fully_pre_evaluated`].
    #[inline]
    pub(super) fn test_pre_evaluated(&self, cid: P3dChainId) -> bool {
        let idx = cid.get() as usize;
        let word_idx = idx >> 6;
        let bit_mask = 1u64 << (idx & 63);
        self.words
            .get(word_idx)
            .is_some_and(|&w| (w & bit_mask) != 0)
    }

    #[inline]
    pub(super) fn test(
        &mut self,
        p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
        p3d_view: &P3dPinnedIndexView<'_>,
        soa: &SoaStructure3dView<'_>,
        split: &P3dPredicateSplit<'_>,
        cid: P3dChainId,
    ) -> bool {
        let idx = cid.get() as usize;
        let word_idx = idx >> 6;
        let bit_mask = 1u64 << (idx & 63);
        let Some(&w) = self.words.get(word_idx) else {
            return false;
        };
        if (w & bit_mask) == 0 {
            return false;
        }
        if self.cold_evaluated.is_empty() {
            return true;
        }
        if (self.cold_evaluated[word_idx] & bit_mask) != 0 {
            return true;
        }
        self.cold_evaluated[word_idx] |= bit_mask;
        if split.matches_cold_only(p3d, p3d_view, soa, cid) {
            true
        } else {
            self.words[word_idx] &= !bit_mask;
            false
        }
    }

    /// Materializes `self` into a `RoaringBitmap` by slicing `self.words` into 1,024-word
    /// (`65,536`-bit) 16-bit Roaring container blocks, trimming zero margins `[dirty_min..=dirty_max]`,
    /// converting each non-zero block via `RoaringBitmap::from_lsb0_bytes`, and merging disjoint
    /// container fragments via `roaring::MultiOps::symmetric_difference` (`INV-ROARING-BITSET-CONTAINER-BRIDGE-1`).
    pub(super) fn into_roaring_bitmap(mut self, num_chains: usize) -> roaring::RoaringBitmap {
        use roaring::{MultiOps, RoaringBitmap};

        let word_len = num_chains.div_ceil(64).min(self.words.len());
        if word_len == 0 {
            return RoaringBitmap::new();
        }
        let rem_bits = num_chains & 63;
        if rem_bits != 0
            && let Some(tail) = self.words.get_mut(num_chains >> 6)
        {
            *tail &= (1u64 << rem_bits) - 1;
        }
        let active_words = &self.words[..word_len];
        let mut fragments = Vec::with_capacity(active_words.len().div_ceil(1024));
        for (block_idx, block) in active_words.chunks(1024).enumerate() {
            let Some(min_w) = block.iter().position(|&w| w != 0) else {
                continue;
            };
            let max_w = block.iter().rposition(|&w| w != 0).unwrap_or(min_w);
            let Ok(base_seq) = u32::try_from((block_idx << 16) + (min_w * 64)) else {
                break;
            };
            let bytes: &[u8] = bytemuck::cast_slice(&block[min_w..=max_w]);
            let bm = RoaringBitmap::from_lsb0_bytes(base_seq, bytes);
            if !bm.is_empty() {
                fragments.push(bm);
            }
        }
        match fragments.len() {
            0 => RoaringBitmap::new(),
            1 => fragments.pop().unwrap_or_default(),
            _ => fragments.symmetric_difference(),
        }
    }
}

#[inline]
fn matches_chain_cofactors(
    soa: &SoaStructure3dView<'_>,
    c_idx: usize,
    cofactors: &[CofactorCode],
    wildcard_any: bool,
    polarity: PredicatePolarity,
) -> bool {
    let chain_cofs = soa.chain_cofactors(c_idx);
    let matched = if wildcard_any {
        chain_cofs
            .iter()
            .any(|c| !c.is_crystallographic_solvent_or_buffer())
    } else {
        cofactors
            .iter()
            .any(|want| !want.is_crystallographic_solvent_or_buffer() && chain_cofs.contains(want))
    };
    polarity.apply(matched)
}

#[inline]
pub(super) fn matches_p3d_chain_predicate(
    p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
    p3d_view: &P3dPinnedIndexView<'_>,
    soa: &SoaStructure3dView<'_>,
    cid: P3dChainId,
    pred: &FieldPredicate,
    cache: &mut ChainEvalCache,
) -> bool {
    let c_idx = cid.get() as usize;
    if c_idx >= soa.num_chains() {
        return false;
    }
    match pred {
        FieldPredicate::StructureCofactor {
            cofactors,
            wildcard_any,
            polarity,
        } => matches_chain_cofactors(soa, c_idx, cofactors, *wildcard_any, *polarity),
        FieldPredicate::Structure3diMotif {
            pattern, polarity, ..
        } => {
            let Ok((packed_3di, len)) = p3d_view.chain_3di_packed(cid) else {
                return polarity.apply(false);
            };
            polarity.apply(pattern.is_match_packed_3di(packed_3di, len))
        }
        FieldPredicate::Structure3d {
            metric: Structure3dMetric::HingeResidues,
            pred: num_pred,
        } => {
            if soa.conf_count(c_idx) < 2 {
                return num_pred.polarity.apply(false);
            }
            let count = match cache.hinge_residues {
                CachedMetric::Present(c) => c,
                CachedMetric::Missing => return num_pred.polarity.apply(false),
                CachedMetric::Uncomputed => {
                    if let Ok(c) = p3d.chain_active_hinge_residues_with_view(p3d_view, cid) {
                        cache.hinge_residues = CachedMetric::Present(c);
                        c
                    } else {
                        cache.hinge_residues = CachedMetric::Missing;
                        return num_pred.polarity.apply(false);
                    }
                }
            };
            #[expect(
                clippy::cast_precision_loss,
                reason = "Active hinge residue count is bounded by chain length (<= 65535), which is exact in f32"
            )]
            num_pred.matches_f32(count as f32)
        }
        FieldPredicate::Structure3d {
            metric: Structure3dMetric::HingeRmsd,
            pred: num_pred,
        } => {
            if soa.conf_count(c_idx) < 2 {
                return num_pred.polarity.apply(false);
            }
            let rmsd = match cache.hinge_rmsd {
                CachedMetric::Present(r) => r,
                CachedMetric::Missing => return num_pred.polarity.apply(false),
                CachedMetric::Uncomputed => {
                    if let Ok(r) = p3d.chain_hinge_backbone_rmsd_with_view(p3d_view, cid) {
                        cache.hinge_rmsd = CachedMetric::Present(r);
                        r
                    } else {
                        cache.hinge_rmsd = CachedMetric::Missing;
                        return num_pred.polarity.apply(false);
                    }
                }
            };
            num_pred.matches_f32(rmsd)
        }
        FieldPredicate::StructureSource { .. }
        | FieldPredicate::StructureLicense { .. }
        | FieldPredicate::Structure3d { .. } => {
            compile_p3d_hot_predicate(pred).evaluate_chain(soa, c_idx)
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chain_pass_bitset_into_roaring_bitmap_multi_container_and_tail_mask() {
        let num_chains = 135_019usize;
        let word_len = num_chains.div_ceil(64);
        let mut words = vec![0u64; word_len];
        let mut expected = roaring::RoaringBitmap::new();

        for id in [
            0u32, 1, 63, 64, 1_024, 65_535, 65_536, 65_537, 90_000, 131_071, 131_072, 135_018,
        ] {
            let w_idx = (id as usize) >> 6;
            let bit = (id as usize) & 63;
            words[w_idx] |= 1u64 << bit;
            expected.insert(id);
        }
        // Set out-of-bounds trailing bits in the final word to verify masking at `num_chains`.
        words[word_len - 1] |= u64::MAX << (num_chains & 63);

        let bs = ChainPassBitset {
            words,
            cold_evaluated: Vec::new(),
        };
        let actual = bs.into_roaring_bitmap(num_chains);
        assert_eq!(actual, expected);
    }

    #[test]
    fn prosite_3di_strict_syncmer_anchor_extraction_and_word_mask_pruning() {
        use pvault_core::search::extract_open_syncmers_3di;
        use pvault_core::types::State3Di;
        use pvault_storage::spool::SectionPayload;
        use pvault_storage::syncmer_index::{SyncmerIndexSink, SyncmerIndexView};

        let pat = crate::prosite::PrositePattern::compile_3di("A-B-C-D-E-F-G-H-I-J-K-L-M-N")
            .expect("valid 14-state 3Di motif");
        assert!(
            !pat.strict_syncmer_anchors().is_empty(),
            "14-state literal 3Di motif must emit >= 1 strict 3Di Open Syncmer anchor"
        );

        let chain0: Vec<State3Di> = b"AAAAAAAAAAAAAAAAAAAA"
            .iter()
            .filter_map(|&b| State3Di::from_u8(b - b'A'))
            .collect();
        let chain1: Vec<State3Di> = b"TTTABCDEFGHIJKLMNTTT"
            .iter()
            .filter_map(|&b| State3Di::from_u8(b - b'A'))
            .collect();
        let chain2: Vec<State3Di> = b"TTTTTTTTTTTTTTTTTTTT"
            .iter()
            .filter_map(|&b| State3Di::from_u8(b - b'A'))
            .collect();
        assert!(pat.is_match_3di(&chain1));

        let mut sink = SyncmerIndexSink::new();
        let mut buckets = Vec::new();
        for (idx, seq) in [&chain0, &chain1, &chain2].into_iter().enumerate() {
            extract_open_syncmers_3di(seq, &mut buckets);
            sink.append_cluster(
                u32::try_from(idx).expect("fits"),
                u16::try_from(seq.len()).expect("fits"),
                &buckets,
                None,
            )
            .expect("append_cluster");
        }
        sink.finalize_section(None).expect("finalize_section");
        let SectionPayload::Slice(raw_bytes) = sink.as_payload() else {
            panic!("Expected in-memory SyncmerIndex payload");
        };
        let syncmer_view = SyncmerIndexView::parse_and_validate(raw_bytes, 3)
            .expect("valid SyncmerIndex")
            .expect("non-empty SyncmerIndex");

        let pred = FieldPredicate::Structure3diMotif {
            raw: "A-B-C-D-E-F-G-H-I-J-K-L-M-N".to_string(),
            pattern: Box::new(pat),
            polarity: PredicatePolarity::Positive,
        };
        let preds = [&pred];
        let split = P3dPredicateSplit::from_slice(&preds, None);
        let mask = ChainPassBitset::intersect_3di_syncmer_index_word_mask(
            syncmer_view,
            &split,
            3,
            1,
            CofactorWordMask::Unconstrained,
        );
        match mask {
            CofactorWordMask::Active(words) => {
                assert_eq!(words, vec![1u64 << 1]);
            }
            _ => panic!("Expected Active word mask selecting only chain 1"),
        }
    }

    #[test]
    fn test_u16_scaled_metric_inset_disjoint_and_de_morgan() {
        let res_in = compile_p3d_hot_predicate(&FieldPredicate::Structure3d {
            metric: Structure3dMetric::Resolution,
            pred: NumericPredicate::in_set(vec![1.5, 3.0], PredicatePolarity::Positive),
        });
        let res_not_in = compile_p3d_hot_predicate(&FieldPredicate::Structure3d {
            metric: Structure3dMetric::Resolution,
            pred: NumericPredicate::in_set(vec![1.5, 3.0], PredicatePolarity::Negated),
        });
        let CompiledStructure3dPredicate::ResolutionIntervals(in_ivs) = res_in else {
            panic!(
                "positive multi-value resolution IN must compile to disjoint ResolutionIntervals, got {res_in:?}"
            );
        };
        let CompiledStructure3dPredicate::ResolutionIntervals(not_in_ivs) = res_not_in else {
            panic!(
                "negated multi-value resolution NOT IN must compile to ResolutionIntervals, got {res_not_in:?}"
            );
        };
        let in_contains = |q: u16| in_ivs.iter().any(|&(lo, hi)| q >= lo && q <= hi);
        let not_in_contains = |q: u16| not_in_ivs.iter().any(|&(lo, hi)| q >= lo && q <= hi);
        assert!(in_contains(150));
        assert!(in_contains(300));
        assert!(
            !in_contains(200),
            "interior 2.0 A must NOT match IN (1.5, 3.0)"
        );
        for q in [100u16, 150, 200, 250, 300, 400] {
            assert_ne!(
                in_contains(q),
                not_in_contains(q),
                "De Morgan complement violated at resolution hundredths={q}"
            );
        }

        let conf_in = compile_p3d_hot_predicate(&FieldPredicate::Structure3d {
            metric: Structure3dMetric::Conformations,
            pred: NumericPredicate::in_set(vec![2.0, 5.0], PredicatePolarity::Positive),
        });
        let CompiledStructure3dPredicate::ConfCountIntervals(conf_ivs) = conf_in else {
            panic!(
                "positive multi-value conformations IN must compile to ConfCountIntervals, got {conf_in:?}"
            );
        };
        let conf_contains = |q: u16| conf_ivs.iter().any(|&(lo, hi)| q >= lo && q <= hi);
        assert!(conf_contains(2));
        assert!(conf_contains(5));
        assert!(
            !conf_contains(3),
            "interior 3 must NOT match conformations IN (2, 5)"
        );
        assert!(
            !conf_contains(4),
            "interior 4 must NOT match conformations IN (2, 5)"
        );
    }
}
