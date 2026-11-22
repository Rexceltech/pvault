//! Exhaustive Evaluation Outcome ADTs (`pvault_audit::chain_eval::outcomes`).
//!
//! Replaces flat `Option`/`Vec` bags in `ChainEvolutionaryAnd3dExtras` and `ChainDiagnosticsInput`
//! with closed, exhaustive ADTs that make contradictory audit states unrepresentable at compile
//! time (`INV-W0-3`, `INV-W0-4`):
//! - [`FitnessEvalOutcome`]
//! - [`CladeEvalOutcome`]
//! - [`RescueTrackOutcome`]
//! - [`SurfaceCysEval`]
//! - [`LinkerEvalOutcome`]

use crate::dto::{
    ChainSurfaceAuditDto, CofactorAnnotationDto, ConstructColumnViolationDto,
    ConstructDomainSpanDto,
};
use crate::multimer_novelty::is_o2_labile_fes_hint;
use pvault_core::biophysics::{
    ConstructCompartmentIntent, InterDomainLinkerAuditDto, NDegronAuditDto,
};
use pvault_core::epistasis::ConstructFitnessSummary;
use pvault_core::types::{CofactorClass, ConstructSpan1};
use pvault_query::service::ConstructRescueReportDto;

/// Exhaustive outcome of evolutionary mutational `ΔE` fitness evaluation.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) enum FitnessEvalOutcome {
    Scored(ConstructFitnessSummary),
    AbstainedLowIdentity {
        aligned_pct_id: f32,
        centroid_acc: Option<String>,
    },
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "Wave 1 Lane 1C mature-cargo coverage gating variant"
        )
    )]
    AbstainedLowCoverage {
        aligned_cov_pct: f32,
        centroid_acc: Option<String>,
    },
    AbstainedShallowClade {
        neff: f32,
    },
    #[default]
    NotApplicable,
}

impl FitnessEvalOutcome {
    #[inline]
    #[must_use]
    pub(crate) const fn scored(&self) -> Option<&ConstructFitnessSummary> {
        match self {
            Self::Scored(summary) => Some(summary),
            Self::AbstainedLowIdentity { .. }
            | Self::AbstainedLowCoverage { .. }
            | Self::AbstainedShallowClade { .. }
            | Self::NotApplicable => None,
        }
    }
}

/// Fail-closed, mutually exclusive clade conservation & epistasis outcome (`INV-W0-3`,
/// `INV-SCI-EXTERNAL-ORACLE-1`).
///
/// Violations and scored fitness can exist strictly under [`Self::Evaluated`], making
/// `UnalignedMismatch` + `ULTRACONSERVED_VIOLATION` unrepresentable at compile time.
#[derive(Clone, Debug, Default)]
pub(crate) enum CladeEvalOutcome {
    #[default]
    NoCluster,
    EmptyWhereFilter,
    UnalignedMismatch {
        aligned_cols: usize,
        aligned_pct_id: f32,
    },
    ShallowClade {
        cluster_homologs: usize,
        aligned_homologs: usize,
        aligned_neff: f32,
    },
    Evaluated {
        cluster_homologs: usize,
        aligned_homologs: usize,
        aligned_neff: f32,
        violations: Vec<ConstructColumnViolationDto>,
        fitness: FitnessEvalOutcome,
    },
}

/// Alignment and clade-depth summary passed into [`CladeEvalOutcome::from_alignment`].
#[derive(Copy, Clone, Debug)]
pub(crate) struct CladeAlignmentStats {
    pub(crate) aligned_cols: usize,
    pub(crate) aligned_pct_id: f32,
    pub(crate) cluster_homologs: usize,
    pub(crate) aligned_homologs: usize,
    pub(crate) aligned_neff: f32,
}

impl CladeEvalOutcome {
    pub(crate) const MIN_ALIGNED_IDENTITY_PCT: f32 = 15.0;

    /// Builds [`Self`] from alignment statistics, discarding any raw violations or fitness
    /// whenever the chain fails the `15.0%` identity / non-empty alignment gate (`UnalignedMismatch`)
    /// or is a singleton (`aligned_homologs < 2`).
    ///
    /// For multi-sequence low-diversity clusters (`aligned_homologs >= 2`, `aligned_neff <= 1.5`),
    /// zero-violation queries fail closed into [`Self::ShallowClade`] (never emitting a false-green
    /// `CLADE_CONSERVATION_PASS`), while explicit conserved-column violations stay [`Self::Evaluated`]
    /// with `fitness` forced to [`FitnessEvalOutcome::AbstainedShallowClade`].
    #[must_use]
    pub(crate) fn from_alignment(
        stats: CladeAlignmentStats,
        violations: Vec<ConstructColumnViolationDto>,
        fitness: FitnessEvalOutcome,
    ) -> Self {
        if stats.aligned_cols == 0
            || !stats.aligned_pct_id.is_finite()
            || stats.aligned_pct_id < Self::MIN_ALIGNED_IDENTITY_PCT
        {
            Self::UnalignedMismatch {
                aligned_cols: stats.aligned_cols,
                aligned_pct_id: if stats.aligned_pct_id.is_finite() {
                    stats.aligned_pct_id
                } else {
                    0.0
                },
            }
        } else if stats.aligned_homologs < 2
            || !stats.aligned_neff.is_finite()
            || (stats.aligned_neff <= 1.5 && violations.is_empty())
        {
            Self::ShallowClade {
                cluster_homologs: stats.cluster_homologs.max(stats.aligned_homologs),
                aligned_homologs: stats.aligned_homologs,
                aligned_neff: if stats.aligned_neff.is_finite() {
                    stats.aligned_neff
                } else {
                    1.0
                },
            }
        } else {
            let effective_fitness = if stats.aligned_neff <= 1.5 {
                FitnessEvalOutcome::AbstainedShallowClade {
                    neff: stats.aligned_neff,
                }
            } else {
                fitness
            };
            Self::Evaluated {
                cluster_homologs: stats.cluster_homologs.max(stats.aligned_homologs),
                aligned_homologs: stats.aligned_homologs,
                aligned_neff: stats.aligned_neff,
                violations,
                fitness: effective_fitness,
            }
        }
    }

    /// Reconciles `cluster_homologs` against the chain's vault-wide `homolog_count`
    /// computed across matched clusters so `CLADE_CONSERVATION_SKIPPED` (including after a
    /// `CroppedCore` downgrade from low-diversity `Evaluated` to `ShallowClade`) never
    /// contradicts `ChainViabilityDto.homolog_count`.
    pub(crate) fn reconcile_vault_homolog_count(&mut self, vault_homolog_count: usize) {
        match self {
            Self::ShallowClade {
                cluster_homologs, ..
            }
            | Self::Evaluated {
                cluster_homologs, ..
            } => {
                *cluster_homologs = (*cluster_homologs).max(vault_homolog_count);
            }
            Self::NoCluster | Self::EmptyWhereFilter | Self::UnalignedMismatch { .. } => {}
        }
    }

    #[must_use]
    pub(crate) fn violations(&self) -> &[ConstructColumnViolationDto] {
        match self {
            Self::Evaluated { violations, .. } => violations.as_slice(),
            Self::NoCluster
            | Self::EmptyWhereFilter
            | Self::UnalignedMismatch { .. }
            | Self::ShallowClade { .. } => &[],
        }
    }

    #[must_use]
    pub(crate) fn scored_fitness(&self) -> Option<&ConstructFitnessSummary> {
        match self {
            Self::Evaluated { fitness, .. } => fitness.scored(),
            Self::NoCluster
            | Self::EmptyWhereFilter
            | Self::UnalignedMismatch { .. }
            | Self::ShallowClade { .. } => None,
        }
    }

    /// Projects [`Self`] onto a `CroppedCore` span, filtering `Evaluated.violations` to `span`.
    /// If cropping removes all violations from a low-diversity (`aligned_neff <= 1.5`) cluster,
    /// degrades to [`Self::ShallowClade`] so `CroppedCore` never emits a false-green PASS.
    #[must_use]
    pub(crate) fn for_cropped_span(&self, span: ConstructSpan1) -> Self {
        let cs = span.start_1based();
        let ce = span.end_1based();
        match self {
            Self::Evaluated {
                cluster_homologs,
                aligned_homologs,
                aligned_neff,
                violations,
                fitness,
            } => {
                let cropped_violations: Vec<_> = violations
                    .iter()
                    .filter(|v| {
                        v.query_pos_1based
                            .is_none_or(|p| p.get() >= cs && p.get() <= ce)
                    })
                    .cloned()
                    .collect();
                if (!aligned_neff.is_finite() || *aligned_neff <= 1.5)
                    && cropped_violations.is_empty()
                {
                    Self::ShallowClade {
                        cluster_homologs: (*cluster_homologs).max(*aligned_homologs),
                        aligned_homologs: *aligned_homologs,
                        aligned_neff: if aligned_neff.is_finite() {
                            *aligned_neff
                        } else {
                            1.0
                        },
                    }
                } else {
                    Self::Evaluated {
                        cluster_homologs: *cluster_homologs,
                        aligned_homologs: *aligned_homologs,
                        aligned_neff: *aligned_neff,
                        violations: cropped_violations,
                        fitness: fitness.clone(),
                    }
                }
            }
            other => other.clone(),
        }
    }
}

/// Closed outcome ADT for a single mutagenic rescue track (`PROSS` or `SERp`).
///
/// Enforces the non-empty [`Self::Proposed`] invariant through [`Self::from_proposals`] and
/// [`Self::from_optional_abstention`] so silent empty rescue vectors cannot occur (`INV-W0-3`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) enum RescueTrackOutcome<T, R> {
    #[default]
    NotRequested,
    Skipped(R),
    NoneNeeded,
    Proposed(Vec<T>),
}

impl<T, R> RescueTrackOutcome<T, R> {
    /// Maps an empty proposal list to [`Self::NoneNeeded`] and a non-empty list to
    /// [`Self::Proposed`].
    #[must_use]
    pub(crate) fn from_proposals(items: Vec<T>) -> Self {
        if items.is_empty() {
            Self::NoneNeeded
        } else {
            Self::Proposed(items)
        }
    }

    /// Resolves an optional abstention reason first; otherwise delegates to [`Self::from_proposals`].
    #[must_use]
    pub(crate) fn from_optional_abstention(items: Vec<T>, abstention: Option<R>) -> Self {
        match abstention {
            Some(reason) => Self::Skipped(reason),
            None => Self::from_proposals(items),
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn is_skipped(&self) -> bool {
        matches!(self, Self::Skipped(_))
    }

    #[inline]
    #[must_use]
    pub(crate) fn proposals(&self) -> &[T] {
        match self {
            Self::Proposed(items) => items.as_slice(),
            Self::NotRequested | Self::Skipped(_) | Self::NoneNeeded => &[],
        }
    }
}

/// Companion non-mutagenic metadata carried alongside `pross_outcome` and `serp_outcome` so
/// `ConstructRescueReportDto` is materialized from a single source of truth.
#[derive(Clone, Debug)]
pub(crate) struct RescueReportMeta {
    pub(crate) n_degron_audit: NDegronAuditDto,
    pub(crate) rescue_note: Option<String>,
}

/// Materializes the wire [`ConstructRescueReportDto`] directly from `pross_outcome`,
/// `serp_outcome`, and `meta`.
#[must_use]
pub(crate) fn materialize_construct_rescue_dto(
    pross_outcome: &RescueTrackOutcome<
        pvault_3d::ProssRescueMutationDto,
        crate::surface_and_rescue::ProssRescueAbstention,
    >,
    serp_outcome: &RescueTrackOutcome<
        pvault_3d::SerpPatchDto,
        crate::surface_and_rescue::SerpRescueAbstention,
    >,
    meta: Option<&RescueReportMeta>,
) -> Option<ConstructRescueReportDto> {
    let meta = meta?;
    Some(ConstructRescueReportDto {
        n_degron_audit: meta.n_degron_audit.clone(),
        pross_rescue_mutations: pross_outcome.proposals().to_vec(),
        serp_patches: serp_outcome.proposals().to_vec(),
        rescue_note: meta.rescue_note.clone(),
    })
}

/// Single-authority 3D surface & cysteine redox evaluation outcome (`INV-W0-4`,
/// `INV-D2-DISULFIDE-METAL-PRECEDENCE-1`).
///
/// Separates actionable exposed free cysteines from membrane/intent-suppressed exposed free
/// cysteines and precomputes cytosolic disulfide actionability outside `diagnostics/`.
#[derive(Clone, Debug, Default)]
pub(crate) enum SurfaceCysEval {
    #[default]
    Skipped,
    Audited {
        actionable_exposed_free_cys: Vec<pvault_3d::ExposedFreeCysDto>,
        actionable_exposed_free_cys_total_count: u16,
        suppressed_exposed_free_cys_count: u16,
        disulfide_pairs_total_count: u16,
        interchain_disulfide_cys_count: u16,
        metal_coordinated_cys_count: u16,
        buried_free_cys_count: u16,
        disulfide_in_cytosolic_actionable: bool,
    },
}

/// Exempts soft $d^{10}$ `Zn`/`Cd`/`Cu` and mononuclear `Fe`-thiolate cages from oxidizing
/// `SHuffle`/`Origami` recommendations (`INV-D2-DISULFIDE-METAL-PRECEDENCE-1`).
fn has_soft_thiolate_metal_cage(
    cofactors: &[CofactorAnnotationDto],
    surf: &ChainSurfaceAuditDto,
) -> bool {
    if surf.metal_coordinated_cysteines_count >= 3 {
        return true;
    }
    surf.metal_coordinated_cysteines_count >= 2
        && cofactors.iter().any(|cf| {
            if cf.cofactor_class != CofactorClass::ProstheticMetalOrRedox {
                return false;
            }
            let trimmed = cf.label.trim();
            if matches!(trimmed, "ZN" | "CD" | "CU" | "CU1" | "CUA" | "FE" | "FE2") {
                return true;
            }
            let lower = trimmed.to_ascii_lowercase();
            matches!(
                lower.as_str(),
                "zn" | "cd" | "cu" | "cu1" | "cua" | "fe" | "fe2"
            ) || lower.contains("zn2+")
                || lower.contains("zn(2+)")
                || lower.contains("zinc")
                || lower.contains("cd2+")
                || lower.contains("cadmium")
                || lower.contains("cu2+")
                || lower.contains("cu+")
                || lower.contains("copper")
                || lower.contains("fe2+")
                || lower.contains("fe3+")
                || lower.contains("fe(2+)")
                || lower.contains("rubredoxin")
        })
}

impl SurfaceCysEval {
    /// Derives [`Self`] in expressed coordinates from the active `surface_audit`, compartment
    /// `intent`, and resolved `cofactors`.
    #[must_use]
    pub(crate) fn from_surface_audit(
        surf: Option<&ChainSurfaceAuditDto>,
        intent: ConstructCompartmentIntent,
        cofactors: &[CofactorAnnotationDto],
    ) -> Self {
        let Some(s) = surf else {
            return Self::Skipped;
        };
        let total_exposed = s
            .exposed_free_cysteines_total_count
            .max(u16::try_from(s.exposed_free_cysteines.len()).unwrap_or(u16::MAX));
        let (
            actionable_exposed_free_cys,
            actionable_exposed_free_cys_total_count,
            suppressed_exposed_free_cys_count,
        ) = if intent == ConstructCompartmentIntent::Membrane {
            (Vec::new(), 0, total_exposed)
        } else {
            (s.exposed_free_cysteines.clone(), total_exposed, 0)
        };
        let disulfide_pairs_total_count = s
            .disulfide_pairs_total_count
            .max(u16::try_from(s.disulfide_pairs.len()).unwrap_or(u16::MAX));
        let interchain_disulfide_cys_count = s.interchain_disulfide_cysteines_count;
        let has_fes = cofactors.iter().any(|cf| is_o2_labile_fes_hint(&cf.label));
        let disulfide_in_cytosolic_actionable = (disulfide_pairs_total_count > 0
            || interchain_disulfide_cys_count > 0)
            && intent == ConstructCompartmentIntent::Cytosolic
            && !has_fes
            && !has_soft_thiolate_metal_cage(cofactors, s);
        Self::Audited {
            actionable_exposed_free_cys,
            actionable_exposed_free_cys_total_count,
            suppressed_exposed_free_cys_count,
            disulfide_pairs_total_count,
            interchain_disulfide_cys_count,
            metal_coordinated_cys_count: s.metal_coordinated_cysteines_count,
            buried_free_cys_count: s.buried_free_cysteines_count,
            disulfide_in_cytosolic_actionable,
        }
    }
}

/// Exhaustive outcome ADT for inter-domain linker auditing (`INV-W0-4`).
///
/// Distinguishes adjacent/overlapping domain pairs (`max_gap_aa < 4`) from multi-domain chains
/// that have a gap `>= 4 aa` whose candidate linkers were filtered out by target-core/3D boundary
/// or length (`4..=60 aa`) rules.
#[derive(Clone, Debug, Default)]
pub(crate) enum LinkerEvalOutcome {
    #[default]
    Unannotated,
    SingleDomain {
        label: String,
        span: ConstructSpan1,
    },
    AdjacentOrOverlapping {
        domain_count: usize,
    },
    FilteredOut {
        domain_count: usize,
        max_gap_aa: u16,
    },
    Audited(Vec<InterDomainLinkerAuditDto>),
}

impl LinkerEvalOutcome {
    const MIN_INTER_DOMAIN_GAP_AA: u16 = 4;

    /// Builds [`Self`] from resolved domains and surviving inter-domain linkers using
    /// permutation-invariant sorted span gap calculation.
    #[must_use]
    pub(crate) fn from_domains_and_linkers(
        domains: &[ConstructDomainSpanDto],
        linkers: Vec<InterDomainLinkerAuditDto>,
    ) -> Self {
        if !linkers.is_empty() {
            return Self::Audited(linkers);
        }
        match domains {
            [] => Self::Unannotated,
            [single] => Self::SingleDomain {
                label: single.label.clone(),
                span: single.span,
            },
            many => {
                let mut spans: Vec<ConstructSpan1> = many.iter().map(|d| d.span).collect();
                spans.sort_unstable_by_key(|s| (s.start_1based(), s.end_1based()));
                let mut running_max_end = spans[0].end_1based();
                let mut max_gap_aa = 0u16;
                for span in &spans[1..] {
                    let gap = span
                        .start_1based()
                        .saturating_sub(running_max_end.saturating_add(1));
                    max_gap_aa = max_gap_aa.max(gap);
                    running_max_end = running_max_end.max(span.end_1based());
                }
                if max_gap_aa >= Self::MIN_INTER_DOMAIN_GAP_AA {
                    Self::FilteredOut {
                        domain_count: many.len(),
                        max_gap_aa,
                    }
                } else {
                    Self::AdjacentOrOverlapping {
                        domain_count: many.len(),
                    }
                }
            }
        }
    }
}
