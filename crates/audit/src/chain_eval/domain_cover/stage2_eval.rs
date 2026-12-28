//! Single-Chain & Multi-Domain Stage-2 Homology, Clade Conservation & Mutational Fitness
//! Orchestration (`pvault_audit::chain_eval::domain_cover::stage2_eval`).

use super::fitness_guards::{
    ExplicitFitnessGuard, FitnessAnchoringMode, FitnessViolationSeverityCap,
    InternalConservationDefect, apply_clade_violation_cap_to_fitness_outcome,
    has_high_confidence_core_deletion, sort_defects_by_priority,
};
use super::intervals::{
    ChainDomainArchitecture, ClusterParentMatch, ClusterParentMatchSpec, DomainCoverSegment,
    aligned_identity_pct_from_counts, aligned_intervals_from_cols,
    aligned_intervals_from_cols_with_map,
    compute_aligned_span_and_unaudited_segments_with_topology,
    compute_window_aligned_identity_counts, expand_window_cols_to_construct,
    is_segment_non_globular_idr_or_sp_overhang, mature_overlap_len,
};
use super::parent_scope::{
    DomainScopedFitnessGuards, FitnessScopeCandidate, InitiatorMet1Exemption,
    ParentDomainScopeInput, align_query_slice_to_explicit_parent, aligned_coverage_pct,
    apply_parent_domain_scope_to_summary, detect_synthetic_initiator_m1_vs_ref,
    has_well_covered_annotated_domain, resolve_explicit_parent_fitness_scope,
    resolve_fitness_scope_or_abstain, resolve_mature_scored_span_and_count_with_centroid,
    round_pct_1dp,
};
use super::{
    MIN_DOMAIN_SCOPED_SPAN_AA, MIN_PARENT_FITNESS_IDENTITY_PCT, MIN_UNCOVERED_DOMAIN_SEGMENT_LEN,
};
use crate::chain_eval::frames::{ExpressedPolypeptide, TargetCoreView};
use crate::chain_eval::outcomes::{
    CladeAlignmentStats, CladeEvalOutcome, DeepCladeEvidence, ExplicitParentGlocalCrop,
    ExpressedLeaderContext, FitnessEvalOutcome, GlobalIndelEditStats, ReferenceAnchor,
    ResolvedClusterAnchor, ResolvedClusterAnchorSpec, ShallowCladeReason,
};
use crate::chain_eval::pvvep::{
    ExplicitParentSliceBoundsInput, resolve_explicit_parent_n_term_bounds,
};
use crate::chain_eval::{
    ChainBiologyStage1, ChainHomologyStage2, SingleChainAuditInput, Stage1ClusterMetadata,
};
use crate::dto::{ConstructAuditQuery, ResolvedParentChain};
use crate::structural_model::DomainResidueMap;
use pvault_core::biophysics::TopologySpanDto;
use pvault_core::epistasis::{
    ApcMiInitMode, ColumnEpistasisReport, ConstructFitnessSummary,
    DEFAULT_EPISTASIS_CONTACT_CUTOFF_A, EpistasisGatingMode, FitnessScope, HoistedColumn3dContacts,
    MutationalEffectClass, PottsColumnScope, PottsSolvePolicy,
    compute_pairwise_indel_consistent_identity,
};
use pvault_core::types::{CentroidCol0, ClusterId, ConstructSpan1, Residue, SeqId};
use pvault_query::colabfold::ParsedFastaChain;
use pvault_query::reader::{
    CladeConservationProfile, HoistedClusterEpistasisTable, HoistedTableBuildPolicies,
    HoistedTableBuildSpec, PrecomputedPrimarySearchHits, VaultConservationExt, VaultEpistasisExt,
    VaultIdentityFingerprint, VaultViewportExt,
};
use pvault_query::service::discovery::{
    HoistedEpistasisBuildOptions, PrecomputedCluster3d, resolve_aligned_ca_coords_from_p3d,
};
use pvault_query::service::{EpistasisPoolPass2Policy, GemmeBuildPolicy};
use pvault_storage::backend::VaultStorage;

/// Applies the uniform `DeepCladeEvidence` gate (`INV-W4A-7`) and projects `top_couplings` onto
/// `1-based` construct coordinates whenever `aligned_query_cols` is present (`INV-W4A-8`).
fn finalize_chain_epistasis_report(
    clade_profile: &CladeConservationProfile,
    hoisted: &HoistedClusterEpistasisTable,
    aligned_query_cols: Option<&[Option<CentroidCol0>]>,
) -> ColumnEpistasisReport {
    let mut report = hoisted.epistasis_report.clone();
    if DeepCladeEvidence::try_new(clade_profile.neff, usize::from(hoisted.sampled_rows)).is_none() {
        report.top_couplings.clear();
    }
    if let Some(cols) = aligned_query_cols {
        report.project_to_construct_1based(hoisted.centroid_residues.len(), cols, 0)
    } else {
        report
    }
}

#[inline]
fn target_core_bounds_0based(target_core: Option<TargetCoreView<'_>>) -> Option<(usize, usize)> {
    let view = target_core?;
    let (s0, e0) = view.bounds_0based();
    (e0 > s0).then_some((s0, e0))
}

/// Closed 1-byte role indicating whether a hoisted epistasis table can be handed off as
/// `primary_hoisted` to Stage-4 batch construct ranking / windowed DMS (`INV-GEMME-LAZY-GATE-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum HoistedStage4HandoffRole {
    /// Chain `0` primary domain: may be retained as `primary_hoisted` for Stage-4 batch/DMS.
    PrimaryStage4Eligible = 1,
    /// Non-primary chain (`idx > 0`) or non-primary multi-domain segment: dropped before Stage 4.
    Stage2Only = 2,
}

impl HoistedStage4HandoffRole {
    #[inline]
    #[must_use]
    pub(crate) const fn from_positions(is_primary_chain: bool, is_primary_domain: bool) -> Self {
        if is_primary_chain && is_primary_domain {
            Self::PrimaryStage4Eligible
        } else {
            Self::Stage2Only
        }
    }
}

/// Resolves the [`GemmeBuildPolicy`] for a Construct Audit hoisted table (`INV-GEMME-LAZY-GATE-1`).
///
/// Computes canonical GEMME (`FromFlatMsaAlignedDomain`) whenever GEMME-mutated fields
/// (`fitness_model`, `dms_delta_e`, `dms_delta_e_epistatic`, `col_t_jet`) can possibly be read
/// downstream (Stage-2 anchored fitness evaluation or Stage-4 primary batch/DMS fallback); skips
/// GEMME (`GemmeBuildPolicy::Skip`) strictly when provably unread for 100% bit-identical outputs.
#[inline]
#[must_use]
pub(crate) const fn initial_gemme_build_policy(
    query: &ConstructAuditQuery<'_>,
    explicit_parent: Option<&ResolvedParentChain>,
    stage4_role: HoistedStage4HandoffRole,
) -> GemmeBuildPolicy {
    let stage2_fitness_enabled = explicit_parent.is_some() || query.cluster_selector.is_some();
    let stage4_batch_or_dms_eligible =
        matches!(stage4_role, HoistedStage4HandoffRole::PrimaryStage4Eligible)
            && (query.batch_construct_seqs.is_some() || query.dms_span.is_some());
    if stage2_fitness_enabled || stage4_batch_or_dms_eligible {
        GemmeBuildPolicy::FromFlatMsaAlignedDomain
    } else {
        GemmeBuildPolicy::Skip
    }
}

#[cfg(test)]
thread_local! {
    static FORCE_FULL_GEMME_FOR_PARITY_TEST: core::cell::RefCell<
        Option<std::sync::Arc<core::sync::atomic::AtomicUsize>>,
    > = const { core::cell::RefCell::new(None) };
}

/// Captures the active test-only forced-GEMME override counter on the calling thread so Rayon
/// `par_iter()` multimer workers inherit the exact per-test scope without cross-test global state
/// (`INV-GEMME-BIT-IDENTICAL-AUDIT-2`).
#[cfg(test)]
pub(crate) fn forced_full_gemme_counter_snapshot()
-> Option<std::sync::Arc<core::sync::atomic::AtomicUsize>> {
    FORCE_FULL_GEMME_FOR_PARITY_TEST.with(|slot| slot.borrow().clone())
}

/// Installs `counter` on the current thread for the duration of `f`, restoring the previous value
/// via RAII drop guard (safe across panics and Rayon caller-thread work stealing).
#[cfg(test)]
pub(crate) fn with_forced_full_gemme_counter<T>(
    counter: Option<std::sync::Arc<core::sync::atomic::AtomicUsize>>,
    f: impl FnOnce() -> T,
) -> T {
    struct ResetGuard(Option<std::sync::Arc<core::sync::atomic::AtomicUsize>>);
    impl Drop for ResetGuard {
        fn drop(&mut self) {
            let prev = self.0.take();
            FORCE_FULL_GEMME_FOR_PARITY_TEST.with(|slot| {
                slot.replace(prev);
            });
        }
    }
    let prev = FORCE_FULL_GEMME_FOR_PARITY_TEST.with(|slot| slot.replace(counter));
    let _guard = ResetGuard(prev);
    f()
}

/// Test-only scoped helper forcing [`GemmeBuildPolicy::FromFlatMsaAlignedDomain`] across all
/// Construct Audit Stage-2 hoisted table builds (including Rayon multimer workers), returning
/// `(result, skip_overrides_count)` so vacuous parity checks are structurally impossible
/// (`INV-GEMME-BIT-IDENTICAL-AUDIT-2`).
#[cfg(test)]
pub(crate) fn with_forced_full_gemme<T>(f: impl FnOnce() -> T) -> (T, usize) {
    let counter = std::sync::Arc::new(core::sync::atomic::AtomicUsize::new(0));
    let out = with_forced_full_gemme_counter(Some(std::sync::Arc::clone(&counter)), f);
    let overrides = counter.load(core::sync::atomic::Ordering::Relaxed);
    (out, overrides)
}

#[inline]
fn resolve_audit_gemme_build_policy(
    query: &ConstructAuditQuery<'_>,
    explicit_parent: Option<&ResolvedParentChain>,
    stage4_role: HoistedStage4HandoffRole,
) -> GemmeBuildPolicy {
    let base = initial_gemme_build_policy(query, explicit_parent, stage4_role);
    #[cfg(test)]
    if matches!(base, GemmeBuildPolicy::Skip)
        && FORCE_FULL_GEMME_FOR_PARITY_TEST.with(|slot| {
            if let Some(counter) = slot.borrow().as_ref() {
                counter.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
                true
            } else {
                false
            }
        })
    {
        return GemmeBuildPolicy::FromFlatMsaAlignedDomain;
    }
    base
}

/// Resolves the [`PottsSolvePolicy`] for a chain or domain (`INV-PLMDCA-LAZY-GATE-1`).
///
/// Only primary domains requesting direct-contact co-evolution (`include_epistasis`) or windowed
/// DMS (`dms_span`) solve fast closed-form `ContactMfDcaOnly`; all fitness-only, rescue, batch,
/// and non-primary domain paths use `Skip`.
#[inline]
pub(crate) const fn initial_potts_solve_policy(
    query: &ConstructAuditQuery<'_>,
    is_primary_domain: bool,
) -> PottsSolvePolicy {
    if is_primary_domain && (query.include_epistasis || query.dms_span.is_some()) {
        PottsSolvePolicy::ContactMfDcaOnly
    } else {
        PottsSolvePolicy::Skip
    }
}

/// Resolves the [`EpistasisPoolPass2Policy`] for a primary chain or single-chain audit
/// (`INV-POOL-PASS2-POLICY-1`, `INV-CORE-UNIFIED-PIPELINE-7`, `INV-F2-EXPLICIT-CLUSTER-PIN-1`):
/// explicit-cluster pins strictly enforce `Pass1Only` (zero cross-cluster pooling); explicit
/// `include_epistasis` and mutated-vs-parent queries execute `FullAdaptive` MSA pooling; WT audits
/// (whether standalone or accompanied by `mutations`/`batch_construct_seqs`/`dms_span`) execute
/// `AdaptiveShallow20` so WT `homolog_count`/`neff`/`evidence_coverage.homology` are strictly
/// invariant to whether `mutations` or `dms_span` are supplied (while Stage-4 `PVVEP08` batch/DMS
/// independently runs `FullAdaptive`).
#[inline]
const fn query_requests_full_epistasis_pool(query: &ConstructAuditQuery<'_>) -> bool {
    query.cluster_selector.is_none() && query.include_epistasis
}

/// Returns `true` iff `explicit_parent` differs from tag-stripped `cargo_residues` by at least
/// one substitution or indel (excluding exact full-length matches and exact unmutated mature/domain
/// sub-slices of `explicit_parent`; `INV-W14B-MSA-POOL-PARITY-2`).
#[inline]
#[must_use]
fn explicit_parent_differs_from_cargo(
    explicit_parent: Option<&ResolvedParentChain>,
    cargo_residues: &[Residue],
) -> bool {
    let Some(parent) = explicit_parent else {
        return false;
    };
    if cargo_residues.is_empty() || parent.residues.is_empty() {
        return false;
    }
    if cargo_residues == parent.residues.as_slice() {
        return false;
    }
    if cargo_residues.len() < parent.residues.len()
        && parent
            .residues
            .windows(cargo_residues.len())
            .any(|w| w == cargo_residues)
    {
        return false;
    }
    true
}

/// Shared single-authority predicate governing `FullAdaptive` MSA pooling across both primary and
/// multi-domain segment builders (`INV-POOL-PASS2-POLICY-1`, `INV-W14B-MSA-POOL-PARITY-2`).
#[inline]
#[must_use]
fn requires_full_epistasis_pool(
    query: &ConstructAuditQuery<'_>,
    explicit_parent: Option<&ResolvedParentChain>,
    cargo_residues: &[Residue],
) -> bool {
    query_requests_full_epistasis_pool(query)
        || explicit_parent_differs_from_cargo(explicit_parent, cargo_residues)
}

#[inline]
pub(crate) fn initial_primary_pool_pass2_policy(
    query: &ConstructAuditQuery<'_>,
    explicit_parent: Option<&ResolvedParentChain>,
    cargo_residues: &[Residue],
) -> EpistasisPoolPass2Policy {
    if query.cluster_selector.is_some() {
        EpistasisPoolPass2Policy::Pass1Only
    } else if requires_full_epistasis_pool(query, explicit_parent, cargo_residues) {
        EpistasisPoolPass2Policy::FullAdaptive
    } else {
        EpistasisPoolPass2Policy::AdaptiveShallow20
    }
}

/// Cohesive chain-level context for resolving per-segment [`EpistasisPoolPass2Policy`]
/// and pre-reducing per-`ClusterId` build plans (`INV-POOL-PASS2-POLICY-1`,
/// `INV-POOL-PASS2-PRE-REDUCE-5`, `INV-W14B-MSA-POOL-PARITY-2`).
pub(crate) struct SegmentPass2PolicyCtx<'a> {
    pub(crate) chain_residues: &'a [Residue],
    pub(crate) cargo_residues: &'a [Residue],
    pub(crate) query: &'a ConstructAuditQuery<'a>,
    pub(crate) explicit_parent: Option<&'a ResolvedParentChain>,
    pub(crate) mature_bounds: Option<(usize, usize)>,
    pub(crate) stage1_topology_spans: Option<&'a [TopologySpanDto]>,
    pub(crate) is_primary_chain: bool,
}

/// Resolves the [`EpistasisPoolPass2Policy`] for a multi-domain cover segment, reusing Stage 1
/// `topology_spans` when provided (and lazily computing them at most once per chain in standalone
/// test callers; `INV-POOL-PASS2-POLICY-1`, `INV-POOL-PASS2-LAZY-TOPO-2`,
/// `INV-CORE-UNIFIED-PIPELINE-7`, `INV-W14B-MSA-POOL-PARITY-2`).
pub(crate) fn resolve_segment_pool_pass2_policy(
    ctx: &SegmentPass2PolicyCtx<'_>,
    residue_map: &DomainResidueMap,
    is_primary: bool,
    lazy_topo_spans: &mut Option<Vec<TopologySpanDto>>,
) -> EpistasisPoolPass2Policy {
    if is_primary {
        return initial_primary_pool_pass2_policy(
            ctx.query,
            ctx.explicit_parent,
            ctx.cargo_residues,
        );
    }
    if residue_map.domain_len() < MIN_UNCOVERED_DOMAIN_SEGMENT_LEN {
        return EpistasisPoolPass2Policy::Pass1Only;
    }
    if let Some(mb) = ctx.mature_bounds
        && mature_overlap_len(residue_map, mb) < MIN_UNCOVERED_DOMAIN_SEGMENT_LEN
    {
        return EpistasisPoolPass2Policy::Pass1Only;
    }
    let topo_spans: &[TopologySpanDto] = if let Some(precomputed) = ctx.stage1_topology_spans {
        precomputed
    } else {
        lazy_topo_spans.get_or_insert_with(|| {
            pvault_core::biophysics::compute_soluble_core_crop(
                pvault_core::types::PolypeptideSlice::full_length(ctx.chain_residues),
            )
            .topology_spans
        })
    };
    if is_segment_non_globular_idr_or_sp_overhang(ctx.chain_residues, residue_map, topo_spans) {
        EpistasisPoolPass2Policy::Pass1Only
    } else if requires_full_epistasis_pool(ctx.query, ctx.explicit_parent, ctx.cargo_residues) {
        EpistasisPoolPass2Policy::FullAdaptive
    } else {
        EpistasisPoolPass2Policy::AdaptiveShallow15
    }
}

/// Pre-reduced per-`ClusterId` 4-field build supremum across all non-empty segments of a chain
/// (`INV-POOL-PASS2-PRE-REDUCE-5`, `INV-GEMME-LATTICE-PRE-REDUCE-4`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct PreReducedClusterBuildPlan {
    pub(crate) cluster_id: ClusterId,
    pub(crate) pass2_policy: EpistasisPoolPass2Policy,
    pub(crate) potts_policy: PottsSolvePolicy,
    pub(crate) gemme_policy: GemmeBuildPolicy,
    pub(crate) use_primary_3d: bool,
}

/// Pre-reduces the exact per-`ClusterId` 4-field lattice supremum (`max(pass2_policy)`,
/// `max(potts_policy)`, `join(gemme_policy)`, `any(use_primary_3d)`) across all non-empty
/// `segments` in a single $O(K)$ pass (`K <= 8`) strictly before Phase A violation collection
/// (`INV-POOL-PASS2-PRE-REDUCE-5`, `INV-GEMME-LATTICE-PRE-REDUCE-4`).
pub(crate) fn pre_reduce_multidomain_cluster_plans(
    ctx: &SegmentPass2PolicyCtx<'_>,
    has_primary_3d: bool,
    segments: &[DomainCoverSegment<'_>],
) -> Vec<PreReducedClusterBuildPlan> {
    let mut plans: Vec<PreReducedClusterBuildPlan> = Vec::with_capacity(segments.len());
    let mut lazy_topo_spans: Option<Vec<pvault_core::biophysics::TopologySpanDto>> = None;
    for seg in segments {
        if seg.residue_map.is_empty() {
            continue;
        }
        let pass2_policy = resolve_segment_pool_pass2_policy(
            ctx,
            &seg.residue_map,
            seg.is_primary,
            &mut lazy_topo_spans,
        );
        let potts_policy = initial_potts_solve_policy(ctx.query, seg.is_primary);
        let gemme_policy = resolve_audit_gemme_build_policy(
            ctx.query,
            ctx.explicit_parent,
            HoistedStage4HandoffRole::from_positions(ctx.is_primary_chain, seg.is_primary),
        );
        let use_primary_3d = seg.is_primary && has_primary_3d;
        if let Some(existing) = plans
            .iter_mut()
            .find(|p| p.cluster_id == seg.hit.cluster_id)
        {
            existing.pass2_policy = existing.pass2_policy.join(pass2_policy);
            existing.potts_policy = existing.potts_policy.join(potts_policy);
            existing.gemme_policy = existing.gemme_policy.join_audit_policy(gemme_policy);
            existing.use_primary_3d |= use_primary_3d;
        } else {
            plans.push(PreReducedClusterBuildPlan {
                cluster_id: seg.hit.cluster_id,
                pass2_policy,
                potts_policy,
                gemme_policy,
                use_primary_3d,
            });
        }
    }
    plans
}

#[derive(Clone, Debug, Default)]
pub(crate) struct MultiDomainFitnessAccumulator {
    pub(crate) summary: ConstructFitnessSummary,
    worst_mutated_tier: Option<MutationalEffectClass>,
    msa_indep_acc: Option<f32>,
    msa_total_acc: Option<f32>,
    epi_tower_tainted: bool,
    stage2_guards: pvault_core::epistasis::EffectClassStructuralGuards,
}

impl MultiDomainFitnessAccumulator {
    #[cfg(test)]
    pub(crate) fn push(&mut self, win_fit: &ConstructFitnessSummary) {
        let is_3d_only =
            win_fit.fitness_source == Some(pvault_core::epistasis::FitnessSource::Pvvep3dOnly);
        let unblended_indep = (!is_3d_only).then_some(win_fit.delta_e_indep);
        let unblended_msa = (!is_3d_only).then_some(win_fit.delta_e_total);
        self.push_with_msa(
            win_fit,
            unblended_indep,
            unblended_msa,
            pvault_core::epistasis::EffectClassStructuralGuards::EMPTY,
        );
    }

    pub(crate) fn push_with_msa(
        &mut self,
        win_fit: &ConstructFitnessSummary,
        unblended_msa_indep: Option<f32>,
        unblended_msa_total: Option<f32>,
        win_guards: pvault_core::epistasis::EffectClassStructuralGuards,
    ) {
        self.summary.mutated_positions = self
            .summary
            .mutated_positions
            .saturating_add(win_fit.mutated_positions);
        self.summary.delta_e_indep += win_fit.delta_e_indep;
        self.summary.delta_e_epistatic += win_fit.delta_e_epistatic;
        self.summary.delta_e_total += win_fit.delta_e_total;
        // INV-MCP-FID-1: preserve additive per-tower epistasis across pure PVVEP08 windows,
        // and fail closed to `(None, None)` if any window carries unattributed non-zero epistasis
        // or a non-finite per-tower component.
        let win_has_epi_split =
            win_fit.delta_e_epi_struct3d.is_some() || win_fit.delta_e_epi_evo.is_some();
        let win_epi_split_finite = win_fit.delta_e_epi_struct3d.is_none_or(f32::is_finite)
            && win_fit.delta_e_epi_evo.is_none_or(f32::is_finite);
        if (!win_has_epi_split && win_fit.delta_e_epistatic != 0.0) || !win_epi_split_finite {
            self.epi_tower_tainted = true;
            self.summary.delta_e_epi_struct3d = None;
            self.summary.delta_e_epi_evo = None;
        } else if !self.epi_tower_tainted && win_has_epi_split {
            if let Some(s3) = win_fit.delta_e_epi_struct3d {
                self.summary.delta_e_epi_struct3d =
                    Some(self.summary.delta_e_epi_struct3d.unwrap_or(0.0) + s3);
            }
            if let Some(ev) = win_fit.delta_e_epi_evo {
                self.summary.delta_e_epi_evo =
                    Some(self.summary.delta_e_epi_evo.unwrap_or(0.0) + ev);
            }
        }
        self.stage2_guards = self.stage2_guards.union(win_guards);
        if let Some(indep_val) = unblended_msa_indep.filter(|v| v.is_finite()) {
            self.msa_indep_acc = Some(self.msa_indep_acc.unwrap_or(0.0) + indep_val);
        }
        if let Some(msa_val) = unblended_msa_total.filter(|v| v.is_finite()) {
            self.msa_total_acc = Some(self.msa_total_acc.unwrap_or(0.0) + msa_val);
        }
        if let Some(s3d_val) = win_fit.struct3d_delta_e {
            self.summary.struct3d_delta_e =
                Some(self.summary.struct3d_delta_e.unwrap_or(0.0) + s3d_val);
        }
        self.summary.fitness_source = pvault_core::epistasis::FitnessSource::join_domain_sources(
            self.summary.fitness_source,
            win_fit.fitness_source,
        );
        let evo_acc = (self.summary.fitness_source
            != Some(pvault_core::epistasis::FitnessSource::Pvvep3dOnly))
        .then_some(self.msa_total_acc)
        .flatten();
        self.summary.evo_delta_e = evo_acc;
        if (win_fit.mutated_positions > 0
            || win_fit
                .effect_class
                .is_some_and(MutationalEffectClass::is_deleterious))
            && let Some(ec) = win_fit.effect_class
        {
            self.worst_mutated_tier = Some(self.worst_mutated_tier.map_or(ec, |prev| prev.min(ec)));
        }
        let fitness_source = self
            .summary
            .fitness_source
            .unwrap_or(pvault_core::epistasis::FitnessSource::AnalyticalMsaFallback);
        let global_guards = if self.worst_mutated_tier
            == Some(MutationalEffectClass::MsaDisfavoredUnmodeled3d)
            && self.summary.struct3d_delta_e.is_none()
        {
            self.stage2_guards
                .union(pvault_core::epistasis::EffectClassStructuralGuards::UNMODELED_3D_GAP)
        } else {
            self.stage2_guards
        };
        let global_tier =
            MutationalEffectClass::classify(pvault_core::epistasis::MutationalEffectClassInput {
                composite_score: self.summary.delta_e_total,
                msa_total_delta_e: (fitness_source
                    != pvault_core::epistasis::FitnessSource::Pvvep3dOnly)
                    .then_some(self.msa_total_acc)
                    .flatten(),
                struct3d_delta_e: self.summary.struct3d_delta_e,
                fitness_source,
                guards: global_guards,
            });
        self.summary.effect_class = Some(
            self.worst_mutated_tier
                .map_or(global_tier, |worst| global_tier.min(worst)),
        );
    }
}

struct PrimaryDomainEvoBundle {
    clade_profile: CladeConservationProfile,
    aligned_query_cols: Option<Vec<Option<CentroidCol0>>>,
    gating_mode: EpistasisGatingMode,
    epistasis_report: ColumnEpistasisReport,
    hoisted: HoistedClusterEpistasisTable,
}

pub(crate) struct MultiDomainFitnessInput<'a> {
    pub(crate) any_evaluated: bool,
    pub(crate) max_domain_neff: f32,
    pub(crate) aligned_pct_id: f32,
    pub(crate) mature_len: usize,
    pub(crate) mature_fitness_aligned_cols: usize,
    pub(crate) scored_span: Option<ConstructSpan1>,
    pub(crate) unaudited_segments: &'a [ConstructSpan1],
    pub(crate) scope_guards: DomainScopedFitnessGuards,
    pub(crate) primary_centroid_acc: Option<String>,
    pub(crate) acc_fitness: MultiDomainFitnessAccumulator,
    pub(crate) fitness_guard: ExplicitFitnessGuard,
    pub(crate) explicit_parent: Option<&'a ResolvedParentChain>,
    pub(crate) mature_view: Option<TargetCoreView<'a>>,
    pub(crate) parent_exact: usize,
    pub(crate) parent_denom: usize,
    pub(crate) parent_global_denom: usize,
    pub(crate) parent_scored_cols: usize,
    pub(crate) parent_scored_span: Option<ConstructSpan1>,
    pub(crate) parent_m1_exempt: bool,
}

#[derive(Copy, Clone, Default)]
pub(in crate::chain_eval) struct ParentWindowGuardFlags {
    pub(in crate::chain_eval) violation_cap: FitnessViolationSeverityCap,
    pub(in crate::chain_eval) has_ultraconserved_deletion: bool,
}

#[inline]
pub(in crate::chain_eval) fn is_exact_wt_zero_point(summary: &ConstructFitnessSummary) -> bool {
    summary.mutated_positions == 0
        && summary.reference_pct_id >= 99.95
        && summary.delta_e_total >= -0.05
}

fn check_identity_and_clade_neff(
    pct_id: f32,
    neff: f32,
    anchor: &ReferenceAnchor,
) -> Result<(), FitnessEvalOutcome> {
    if pct_id < MIN_PARENT_FITNESS_IDENTITY_PCT {
        return Err(FitnessEvalOutcome::AbstainedLowIdentity {
            aligned_pct_id: pct_id,
            reference: anchor.clone(),
        });
    }
    if neff <= 1.5 {
        return Err(FitnessEvalOutcome::AbstainedShallowClade {
            neff,
            aligned_pct_id: pct_id,
            reason: ShallowCladeReason::SingletonOrLowNeff,
        });
    }
    Ok(())
}

fn apply_explicit_parent_fitness_lockstep(
    summary: &mut ConstructFitnessSummary,
    guard: ExplicitFitnessGuard,
) {
    if is_exact_wt_zero_point(summary) {
        summary.effect_class = Some(MutationalEffectClass::NearlyNeutral);
    } else {
        apply_fitness_effect_class_lockstep(summary, guard);
    }
}

fn build_multidomain_explicit_parent_fitness_outcome(
    inp: &MultiDomainFitnessInput<'_>,
    parent: &ResolvedParentChain,
) -> FitnessEvalOutcome {
    let anchor = ReferenceAnchor::ExplicitParent {
        label: parent.label.clone(),
    };
    let parent_pct_id = aligned_identity_pct_from_counts(inp.parent_exact, inp.parent_denom);
    if let Err(abstained) =
        check_identity_and_clade_neff(parent_pct_id, inp.max_domain_neff, &anchor)
    {
        return abstained;
    }
    let Some(fitness_scope) = resolve_explicit_parent_fitness_scope(
        inp.mature_len,
        inp.parent_scored_cols,
        inp.parent_scored_span,
    ) else {
        return FitnessEvalOutcome::AbstainedLowCoverage {
            aligned_cov_pct: aligned_coverage_pct(inp.parent_scored_cols, inp.mature_len),
            reference: anchor,
        };
    };
    let mut summary = inp.acc_fitness.summary.clone();
    summary.reference_accession = Some(parent.label.clone());
    let global_denom = if inp.parent_global_denom > 0 {
        inp.parent_global_denom
    } else {
        inp.parent_denom
    };
    let parent_global_pct_id = aligned_identity_pct_from_counts(inp.parent_exact, global_denom);
    summary.reference_pct_id = round_pct_1dp(parent_global_pct_id);
    if let Some(mature) = inp.mature_view {
        let m1_exempt = if inp.parent_m1_exempt {
            InitiatorMet1Exemption::ExemptLeadingMet1
        } else {
            InitiatorMet1Exemption::None
        };
        let scope_inp = ParentDomainScopeInput {
            mature_residues: mature.residues(),
            mature_start_offset0: mature.bounds_0based().0,
            parent_residues: &parent.residues,
            fitness_scope,
            actual_scored_span: inp.parent_scored_span,
            scored_cols: inp.parent_scored_cols,
            m1_exempt,
            summary_mutated_positions: summary.mutated_positions,
            summary_delta_e_total: summary.delta_e_total,
        };
        if let Err(abstained) =
            apply_parent_domain_scope_to_summary(&mut summary, &scope_inp, &anchor)
        {
            return abstained;
        }
    } else {
        summary.fitness_scope = Some(fitness_scope);
        summary.unscored_out_of_domain_positions.clear();
    }
    apply_explicit_parent_fitness_lockstep(&mut summary, inp.fitness_guard);
    let aligned_u16 = u16::try_from(inp.parent_scored_cols).unwrap_or(u16::MAX);
    FitnessEvalOutcome::scored_with_stage2_provenance(
        summary,
        anchor,
        aligned_u16,
        inp.acc_fitness.msa_indep_acc,
        inp.acc_fitness.msa_total_acc,
        inp.acc_fitness.stage2_guards,
    )
}

impl MultiDomainFitnessInput<'_> {
    #[inline]
    fn scope_candidate(&self, aligned_cov_pct: f32) -> FitnessScopeCandidate<'_> {
        FitnessScopeCandidate {
            aligned_cov_pct,
            mature_aligned_cols: self.mature_fitness_aligned_cols,
            scored_span: self.scored_span,
            unaudited_segments: self.unaudited_segments,
            has_well_covered_annotated_domain: self.scope_guards.has_well_covered_annotated_domain,
            excluded_globular_domain: self.scope_guards.excluded_globular_domain,
            has_sub_glocal_fitness_window: self.scope_guards.has_sub_glocal_fitness_window,
        }
    }
}

fn attach_clade_span_metadata(
    outcome: &mut CladeEvalOutcome,
    aligned_span_val: Option<ConstructSpan1>,
    unaudited_val: Vec<ConstructSpan1>,
) {
    if let CladeEvalOutcome::Audited {
        ref mut aligned_span,
        ref mut unaudited_segments,
        ..
    } = *outcome
    {
        *aligned_span = aligned_span_val;
        *unaudited_segments = unaudited_val;
    }
}

pub(crate) fn build_multidomain_fitness_outcome(
    inp: MultiDomainFitnessInput<'_>,
) -> FitnessEvalOutcome {
    if !inp.any_evaluated || inp.mature_len == 0 {
        return FitnessEvalOutcome::NotApplicable;
    }
    if let Some(parent) = inp.explicit_parent {
        return build_multidomain_explicit_parent_fitness_outcome(&inp, parent);
    }
    if !inp.fitness_guard.anchoring.is_explicit() {
        return FitnessEvalOutcome::AbstainedUnanchored;
    }
    let anchor = ReferenceAnchor::ExplicitClusterCentroid {
        centroid_acc: inp.primary_centroid_acc.clone(),
    };
    let aligned_cov_pct = aligned_coverage_pct(inp.mature_fitness_aligned_cols, inp.mature_len);
    if let Err(abstained) =
        check_identity_and_clade_neff(inp.aligned_pct_id, inp.max_domain_neff, &anchor)
    {
        return abstained;
    }
    let fitness_scope =
        match resolve_fitness_scope_or_abstain(&inp.scope_candidate(aligned_cov_pct), &anchor) {
            Ok(scope) => scope,
            Err(abstained) => return abstained,
        };
    let msa_indep_acc = inp.acc_fitness.msa_indep_acc;
    let msa_total_acc = inp.acc_fitness.msa_total_acc;
    let stage2_guards = inp.acc_fitness.stage2_guards;
    let mut summary = inp.acc_fitness.summary;
    summary.reference_accession = inp.primary_centroid_acc;
    summary.reference_pct_id = round_pct_1dp(inp.aligned_pct_id);
    summary.fitness_scope = Some(fitness_scope);
    summary.unscored_out_of_domain_positions.clear();
    apply_fitness_effect_class_lockstep(&mut summary, inp.fitness_guard);
    let aligned_u16 = u16::try_from(inp.mature_fitness_aligned_cols).unwrap_or(u16::MAX);
    FitnessEvalOutcome::scored_with_stage2_provenance(
        summary,
        anchor,
        aligned_u16,
        msa_indep_acc,
        msa_total_acc,
        stage2_guards,
    )
}

/// Cached per-domain clade profile, hoisted epistasis table, flat [`DomainResidueMap`], and
/// domain-local aligned columns reused by composite multi-domain `.p3d` projection with zero
/// duplicate alignment or MSA hoisting (`INV-D3-MULTIDOMAIN-3D-PROJECTION-4`, `INV-A2-4`,
/// `INV-STAGE23-DOMAIN-MAP-TOTALITY`).
pub(crate) struct CachedDomainEvoEntry {
    pub(crate) residue_map: DomainResidueMap,
    pub(crate) cluster_id: ClusterId,
    pub(crate) clade_profile: CladeConservationProfile,
    pub(crate) aligned_win_cols: Option<Vec<Option<CentroidCol0>>>,
}

#[inline]
fn is_explicitly_anchored_input(input: &SingleChainAuditInput<'_>) -> bool {
    input.cluster_pin.is_pinned()
        || input.exact_member_anchor.is_some()
        || input.seeded_unique_member_sid.is_some()
}

struct FitnessOutcomeWithCrop {
    outcome: FitnessEvalOutcome,
    glocal_crop: ExplicitParentGlocalCrop,
}

impl FitnessOutcomeWithCrop {
    #[inline]
    fn no_crop(outcome: FitnessEvalOutcome) -> Self {
        Self {
            outcome,
            glocal_crop: ExplicitParentGlocalCrop::default(),
        }
    }
}

fn finalize_multidomain_stage2(
    ctx: &Stage2WindowCtx<'_>,
    stage1_meta: Stage1ClusterMetadata,
    any_evaluated: bool,
    clade_outcome: CladeEvalOutcome,
    fitness: FitnessOutcomeWithCrop,
    primary_bundle: Option<PrimaryDomainEvoBundle>,
    domain_evo_cache: Vec<CachedDomainEvoEntry>,
) -> ChainHomologyStage2 {
    let input = ctx.input;
    let (clade_profile, aligned_query_cols, hoisted_tuple) = match (any_evaluated, primary_bundle) {
        (true, Some(primary)) => (
            Some(primary.clade_profile),
            primary.aligned_query_cols,
            Some((
                primary.gating_mode,
                primary.epistasis_report,
                primary.hoisted,
            )),
        ),
        _ => (None, None, None),
    };
    let stage1_matched_seq_id = stage1_meta
        .annotations
        .matched_seq_id
        .and_then(pvault_core::types::SeqId::new);
    let anchor = ResolvedClusterAnchor::resolve(ResolvedClusterAnchorSpec {
        annotations: stage1_meta.annotations,
        raw_cofactor_hints: stage1_meta.raw_cofactor_hints,
        clade_outcome,
        clade_profile,
        aligned_query_cols,
        hoisted_tuple,
        is_explicitly_anchored: is_explicitly_anchored_input(input),
    });
    let domain_evo_cache = if any_evaluated && anchor.is_matched_cluster() {
        domain_evo_cache
    } else {
        Vec::new()
    };
    ChainHomologyStage2 {
        anchor,
        fitness_outcome: fitness.outcome,
        explicit_parent_glocal_crop: fitness.glocal_crop,
        domain_evo_cache,
        parent_fitness_3d: ctx.parent_fitness_3d.clone(),
        pinned_seq_id: ctx
            .input
            .exact_member_anchor
            .map(|a| a.seq_id)
            .or(stage1_matched_seq_id),
    }
}

impl PrimaryDomainEvoBundle {
    fn from_window(
        clade_profile: &CladeConservationProfile,
        hoisted: &HoistedClusterEpistasisTable,
        win_cols_opt: Option<Vec<Option<CentroidCol0>>>,
        residue_map: &DomainResidueMap,
        full_len: usize,
    ) -> Self {
        let aligned_query_cols =
            expand_window_cols_to_construct(win_cols_opt, residue_map, full_len);
        let epistasis_report =
            finalize_chain_epistasis_report(clade_profile, hoisted, aligned_query_cols.as_deref());
        Self {
            clade_profile: clade_profile.clone(),
            aligned_query_cols,
            gating_mode: hoisted.gating_mode,
            epistasis_report,
            hoisted: hoisted.clone(),
        }
    }
}

#[derive(Default)]
pub(in crate::chain_eval) struct MultiDomainEvalState {
    pub(in crate::chain_eval) merged_defects: Vec<InternalConservationDefect>,
    pub(in crate::chain_eval) acc_fitness: MultiDomainFitnessAccumulator,
    pub(in crate::chain_eval) total_exact: usize,
    pub(in crate::chain_eval) total_denom: usize,
    pub(in crate::chain_eval) total_aligned_cols: usize,
    pub(in crate::chain_eval) mature_fitness_aligned_cols: usize,
    pub(in crate::chain_eval) fitness_scored_span: Option<ConstructSpan1>,
    pub(in crate::chain_eval) parent_exact: usize,
    pub(in crate::chain_eval) parent_denom: usize,
    pub(in crate::chain_eval) parent_global_denom: usize,
    pub(in crate::chain_eval) parent_scored_cols: usize,
    pub(in crate::chain_eval) parent_scored_span: Option<ConstructSpan1>,
    pub(in crate::chain_eval) parent_m1_exempt: bool,
    pub(in crate::chain_eval) parent_glocal_crop: ExplicitParentGlocalCrop,
    pub(in crate::chain_eval) parent_guard_flags: ParentWindowGuardFlags,
    pub(in crate::chain_eval) fitness_contributing_windows:
        Vec<(DomainResidueMap, Vec<Option<CentroidCol0>>)>,
    pub(in crate::chain_eval) scope_guards: DomainScopedFitnessGuards,
    pub(in crate::chain_eval) any_evaluated: bool,
    pub(in crate::chain_eval) max_domain_neff: f32,
    pub(in crate::chain_eval) max_domain_cluster_seqs: usize,
    pub(in crate::chain_eval) max_domain_matched_seqs: usize,
    primary_bundle: Option<PrimaryDomainEvoBundle>,
    domain_evo_cache: Vec<CachedDomainEvoEntry>,
}

pub(in crate::chain_eval) struct MultidomainWindowEvalInput<'a> {
    pub(in crate::chain_eval) chain: &'a ParsedFastaChain,
    pub(in crate::chain_eval) mature_bounds: Option<(usize, usize)>,
    pub(in crate::chain_eval) cluster_id: ClusterId,
    pub(in crate::chain_eval) residue_map: &'a DomainResidueMap,
    pub(in crate::chain_eval) is_primary: bool,
    pub(in crate::chain_eval) clade_profile: &'a CladeConservationProfile,
    pub(in crate::chain_eval) hoisted: &'a HoistedClusterEpistasisTable,
    pub(in crate::chain_eval) filtered_seqs: Option<&'a roaring::RoaringBitmap>,
    pub(in crate::chain_eval) p3d_opt: Option<&'a PrecomputedCluster3d>,
    pub(in crate::chain_eval) vetted_contacts:
        crate::chain_eval::holo_propagate::VettedCofactorContacts<'a>,
    pub(in crate::chain_eval) vetted_primary_metal_atom_contacts:
        crate::chain_eval::holo_propagate::VettedPrimaryMetalAtomContacts<'a>,
    pub(in crate::chain_eval) has_explicit_reference_parent: bool,
    pub(in crate::chain_eval) explicit_parent: Option<&'a ResolvedParentChain>,
    pub(in crate::chain_eval) vep_model: Option<&'a pvault_query::service::MappedPvvepModel>,
    pub(in crate::chain_eval) preserve_exact_wt_zero_nn: bool,
    pub(in crate::chain_eval) intent: pvault_core::biophysics::ConstructCompartmentIntent,
    pub(in crate::chain_eval) parent_layer2_ctx:
        Option<&'a crate::chain_eval::pvvep::AuditIndelLayer2Context>,
    pub(in crate::chain_eval) expressed_leader_ctx: ExpressedLeaderContext<'a>,
}

struct SingleChainFitnessInput<'a, S: VaultStorage> {
    chain_residues: &'a [Residue],
    mature_view: Option<TargetCoreView<'a>>,
    mature_aligned_cols: usize,
    scored_span: Option<ConstructSpan1>,
    aligned_query_cols: Option<&'a [Option<CentroidCol0>]>,
    unaudited_segments: &'a [ConstructSpan1],
    has_well_covered_annotated_domain: bool,
    clade_profile: &'a CladeConservationProfile,
    hoisted: &'a HoistedClusterEpistasisTable,
    p3d_opt: Option<&'a PrecomputedCluster3d>,
    parent_match: &'a ClusterParentMatch,
    explicit_parent: Option<&'a ResolvedParentChain>,
    centroid_acc: Option<String>,
    defects: &'a [InternalConservationDefect],
    fitness_guard: ExplicitFitnessGuard,
    vep_model: Option<&'a pvault_query::service::MappedPvvepModel>,
    vep_msa_ctx: crate::chain_eval::pvvep::PvvepMsaStageCtx<'a, S>,
    preserve_exact_wt_zero_nn: bool,
    intent: pvault_core::biophysics::ConstructCompartmentIntent,
    parent_layer2_ctx: Option<&'a crate::chain_eval::pvvep::AuditIndelLayer2Context>,
    expressed_leader_ctx: ExpressedLeaderContext<'a>,
}

fn apply_fitness_effect_class_lockstep(
    fit: &mut ConstructFitnessSummary,
    guard: ExplicitFitnessGuard,
) {
    // INV-5: Exact wild-type zero-mutation constructs without verified high-confidence core
    // deletions can never be escalated to deleterious (invariant across SP cleavage/cargo framing),
    // while preserving `INV-W3B-BURIED-CORE-DELETION-3` detection on genuine mature core deletions.
    if fit.mutated_positions == 0
        && fit.delta_e_total >= -0.05
        && !guard.has_ultraconserved_deletion
    {
        fit.effect_class = Some(MutationalEffectClass::NearlyNeutral);
        return;
    }
    let is_3d_only = fit.fitness_source == Some(pvault_core::epistasis::FitnessSource::Pvvep3dOnly);
    let deleterious =
        MutationalEffectClass::deleterious_for_struct3d(fit.struct3d_delta_e, is_3d_only);
    if guard.violation_cap == FitnessViolationSeverityCap::UltraconservedError
        || guard.has_ultraconserved_deletion
    {
        fit.effect_class = Some(deleterious);
    } else if guard.violation_cap == FitnessViolationSeverityCap::ConservedWarning
        && matches!(
            fit.effect_class,
            Some(
                MutationalEffectClass::FavoredConsensus3d
                    | MutationalEffectClass::MsaFavoredUnmodeled3d
            )
        )
    {
        // Never label a construct carrying an active CONSERVED_COLUMN_VIOLATION Warning (e.g.
        // catalytic Cys->Ala where 3D favors hydrophobic packing) as `FavoredConsensus3d` or
        // `MsaFavoredUnmodeled3d`.
        fit.effect_class = Some(MutationalEffectClass::NearlyNeutral);
    }
}

struct ResolvedParentFitnessRef<'a> {
    parent_residues: &'a [Residue],
    ref_acc: Option<String>,
    effective_pct_id: f32,
    use_parent_member: bool,
    anchor: ReferenceAnchor,
}

fn resolve_non_exact_parent_fitness_ref<'a>(
    parent_match: &'a ClusterParentMatch,
    centroid_residues: &'a [Residue],
    centroid_acc: Option<String>,
    explicit_cluster: bool,
) -> ResolvedParentFitnessRef<'a> {
    match parent_match {
        ClusterParentMatch::HighIdentityMember {
            accession,
            residues,
            pct_id,
            ..
        } => {
            let anchor = ReferenceAnchor::MatchedClusterMember {
                member_acc: accession.clone(),
                centroid_acc: centroid_acc.clone(),
                explicit_cluster,
            };
            ResolvedParentFitnessRef {
                parent_residues: residues.as_slice(),
                ref_acc: accession.clone().or(centroid_acc),
                effective_pct_id: *pct_id,
                use_parent_member: true,
                anchor,
            }
        }
        ClusterParentMatch::CentroidOnly { pct_id } => {
            let anchor = if explicit_cluster {
                ReferenceAnchor::ExplicitClusterCentroid {
                    centroid_acc: centroid_acc.clone(),
                }
            } else {
                ReferenceAnchor::AutoClusterCentroid {
                    centroid_acc: centroid_acc.clone(),
                }
            };
            ResolvedParentFitnessRef {
                parent_residues: centroid_residues,
                ref_acc: centroid_acc,
                effective_pct_id: *pct_id,
                use_parent_member: false,
                anchor,
            }
        }
        ClusterParentMatch::ExactMember { .. } => unreachable!("handled above"),
    }
}

impl<S: VaultStorage> SingleChainFitnessInput<'_, S> {
    #[inline]
    fn scope_candidate(&self, aligned_cov_pct: f32) -> FitnessScopeCandidate<'_> {
        FitnessScopeCandidate {
            aligned_cov_pct,
            mature_aligned_cols: self.mature_aligned_cols,
            scored_span: self.scored_span,
            unaudited_segments: self.unaudited_segments,
            has_well_covered_annotated_domain: self.has_well_covered_annotated_domain,
            excluded_globular_domain: false,
            has_sub_glocal_fitness_window: false,
        }
    }
}

/// Closed reference mode for unified `PVVEP07` + analytical MSA fallback single-window evaluation.
#[derive(Copy, Clone)]
enum WindowFitnessRefMode<'a> {
    Centroid,
    Parent(&'a [Residue]),
}

/// Cohesive parameter specification for [`evaluate_window_msa_and_vep_fitness`].
struct WindowMsaVepEvalSpec<'a, S: VaultStorage> {
    hoisted: &'a HoistedClusterEpistasisTable,
    query_residues: &'a [Residue],
    construct_aligned_cols: Option<&'a [Option<CentroidCol0>]>,
    ref_mode: WindowFitnessRefMode<'a>,
    p3d_opt: Option<&'a PrecomputedCluster3d>,
    vep_model: Option<&'a pvault_query::service::MappedPvvepModel>,
    vep_msa_ctx: &'a crate::chain_eval::pvvep::PvvepMsaStageCtx<'a, S>,
    preserve_exact_wt_zero_nn: bool,
    intent: pvault_core::biophysics::ConstructCompartmentIntent,
    layer2_ctx: Option<&'a crate::chain_eval::pvvep::AuditIndelLayer2Context>,
}

struct WindowMsaVepEvalOutcome {
    summary: ConstructFitnessSummary,
    unblended_msa_indep: Option<f32>,
    unblended_msa_total: Option<f32>,
    stage2_guards: pvault_core::epistasis::EffectClassStructuralGuards,
}

fn evaluate_window_msa_and_vep_fitness<S: VaultStorage>(
    spec: &WindowMsaVepEvalSpec<'_, S>,
    vep_cache: &mut crate::chain_eval::pvvep::ChainVepCache,
) -> WindowMsaVepEvalOutcome {
    let (parent_opt, ref_residues) = match spec.ref_mode {
        WindowFitnessRefMode::Centroid => (None, spec.hoisted.centroid_residues.as_slice()),
        WindowFitnessRefMode::Parent(parent) => (Some(parent), parent),
    };
    if let Some(model) = spec.vep_model
        && let Some(scored) = crate::chain_eval::pvvep::try_evaluate_pvvep_single_fitness(
            &crate::chain_eval::pvvep::PvvepSingleConstructInput {
                model,
                query_residues: spec.query_residues,
                ref_residues,
                reference_accession: None,
                p3d_opt: spec.p3d_opt,
                msa_ctx: spec.vep_msa_ctx,
                preserve_exact_wt_zero_nn: spec.preserve_exact_wt_zero_nn,
                intent: spec.intent,
                layer2_ctx: spec.layer2_ctx,
            },
            vep_cache,
        )
    {
        return WindowMsaVepEvalOutcome {
            summary: scored.summary,
            unblended_msa_indep: scored.evo_indep_nats,
            unblended_msa_total: scored.evo_total_nats,
            stage2_guards: scored.stage2_guards,
        };
    }

    // Explicit `--allow-no-vep` or `> MAX_VEP_SEQ_LEN` analytical MSA fallback (`prod_gemme` + 3D
    // indel geometry).
    let indel_3d_bundle = (spec.query_residues != ref_residues)
        .then_some(spec.p3d_opt)
        .flatten()
        .and_then(|p3d| {
            needs_3d_indel_context(
                spec.query_residues,
                spec.construct_aligned_cols,
                parent_opt,
                &spec.hoisted.centroid_residues,
            )
            .then(|| {
                crate::chain_eval::pvvep::prepare_indel_3d_bundle(
                    spec.hoisted,
                    ref_residues,
                    p3d,
                    vep_cache,
                )
            })
            .flatten()
        });
    let indel_3d_ctx = indel_3d_bundle
        .as_ref()
        .map(crate::chain_eval::pvvep::PreparedIndel3dBundle::as_context);
    let fit = match spec.ref_mode {
        WindowFitnessRefMode::Parent(parent) => spec
            .hoisted
            .evaluate_construct_relative_to_parent_glocal_with_3d(
                spec.query_residues,
                parent,
                indel_3d_ctx,
            ),
        WindowFitnessRefMode::Centroid => {
            spec.hoisted.evaluate_construct_residues_with_mode_and_3d(
                spec.query_residues,
                pvault_core::epistasis::AlignmentFrameMode::GlocalDomainOverhang,
                indel_3d_ctx,
            )
        }
    };
    let raw_msa_total = fit.delta_e_indep + fit.delta_e_epistatic;
    let unblended_msa_indep = fit.delta_e_indep.is_finite().then_some(fit.delta_e_indep);
    let unblended_msa_total = raw_msa_total.is_finite().then_some(raw_msa_total);
    WindowMsaVepEvalOutcome {
        summary: fit,
        unblended_msa_indep,
        unblended_msa_total,
        stage2_guards: pvault_core::epistasis::EffectClassStructuralGuards::EMPTY,
    }
}

fn resolve_exact_member_fitness_outcome<S: VaultStorage>(
    inp: &SingleChainFitnessInput<'_, S>,
    accession: Option<&str>,
    mature: TargetCoreView<'_>,
    aligned_cov_pct: f32,
    explicit_cluster: bool,
    vep_cache: &mut crate::chain_eval::pvvep::ChainVepCache,
) -> FitnessEvalOutcome {
    let anchor = ReferenceAnchor::ExactVaultMember {
        accession: accession.map(str::to_owned),
        centroid_acc: inp.centroid_acc.clone(),
        explicit_cluster,
    };
    if let Err(abstained) = check_identity_and_clade_neff(100.0, inp.clade_profile.neff, &anchor) {
        return abstained;
    }
    let fitness_scope =
        match resolve_fitness_scope_or_abstain(&inp.scope_candidate(aligned_cov_pct), &anchor) {
            Ok(scope) => scope,
            Err(abstained) => return abstained,
        };
    let ref_acc = accession
        .map(str::to_owned)
        .or_else(|| inp.centroid_acc.clone());
    let (mut summary, unblended_msa_indep, unblended_msa_total, stage2_guards) = if let Some(model) =
        inp.vep_model
        && let Some(scored) = crate::chain_eval::pvvep::try_evaluate_pvvep_single_fitness(
            &crate::chain_eval::pvvep::PvvepSingleConstructInput {
                model,
                query_residues: mature.residues(),
                ref_residues: mature.residues(),
                reference_accession: ref_acc.clone(),
                p3d_opt: inp.p3d_opt,
                msa_ctx: &inp.vep_msa_ctx,
                preserve_exact_wt_zero_nn: inp.preserve_exact_wt_zero_nn,
                intent: inp.intent,
                layer2_ctx: None,
            },
            vep_cache,
        ) {
        (
            scored.summary,
            scored.evo_indep_nats,
            scored.evo_total_nats,
            scored.stage2_guards,
        )
    } else {
        (
            ConstructFitnessSummary {
                mutated_positions: 0,
                delta_e_indep: 0.0,
                delta_e_epistatic: 0.0,
                delta_e_epi_struct3d: None,
                delta_e_epi_evo: None,
                delta_e_total: 0.0,
                effect_class: Some(MutationalEffectClass::NearlyNeutral),
                reference_accession: ref_acc,
                reference_pct_id: 100.0,
                struct3d_delta_e: None,
                evo_delta_e: Some(0.0),
                fitness_source: Some(pvault_core::epistasis::FitnessSource::AnalyticalMsaFallback),
                fitness_scope: Some(fitness_scope),
                unscored_out_of_domain_positions: Vec::new(),
            },
            Some(0.0),
            Some(0.0),
            pvault_core::epistasis::EffectClassStructuralGuards::EMPTY,
        )
    };
    summary.fitness_scope = Some(fitness_scope);
    summary.unscored_out_of_domain_positions.clear();
    let aligned_u16 = u16::try_from(inp.mature_aligned_cols).unwrap_or(u16::MAX);
    FitnessEvalOutcome::scored_with_stage2_provenance(
        summary,
        anchor,
        aligned_u16,
        unblended_msa_indep,
        unblended_msa_total,
        stage2_guards,
    )
}

/// Extracts the exact uncropped Phase-A `query_to_centroid_col` slice for `window_res[eval_lo..eval_hi]`
/// strictly under zero-cropping provenance (`INV-DP-SYMMETRIC-OVERHANG-1`).
///
/// Rejects every strict N/C-terminal sub-crop (`eval_lo > usize::from(phase_a_stripped_leading_m1)`
/// or `eval_hi < window_len`) so four-terminus free-overhang Gotoh alignments can never produce a
/// false negative in [`needs_3d_indel_context`].
#[inline]
fn extract_exact_phase_a_aligned_cols(
    window_cols: Option<&[Option<CentroidCol0>]>,
    window_len: usize,
    eval_lo: usize,
    eval_hi: usize,
    phase_a_stripped_leading_m1: bool,
) -> Option<&[Option<CentroidCol0>]> {
    let cols = window_cols?;
    let expected_lo = usize::from(phase_a_stripped_leading_m1);
    if cols.len() != window_len || eval_hi != window_len || eval_lo != expected_lo {
        return None;
    }
    if phase_a_stripped_leading_m1 && cols.first() != Some(&None) {
        return None;
    }
    cols.get(eval_lo..eval_hi)
}

/// Returns `true` iff `cols` certifies an exact ungapped `1:1` bijection `i -> Some(CentroidCol0(i))`
/// across every position `0..centroid_len`, with zero insertions, deletions, gaps, shifts, or
/// non-monotonicity.
#[inline]
fn is_aligned_cols_ungapped_1to1(
    cols: &[Option<CentroidCol0>],
    construct_len: usize,
    centroid_len: usize,
) -> bool {
    cols.len() == construct_len
        && construct_len == centroid_len
        && cols
            .iter()
            .enumerate()
            .all(|(i, col)| col.is_some_and(|c| c.as_usize() == i))
}

#[inline]
fn is_seq_ungapped_1to1_via_frame_projection(seq: &[Residue], centroid: &[Residue]) -> bool {
    seq.len() == centroid.len()
        && pvault_core::types::FrameProjection::<
            pvault_core::types::Construct,
            pvault_core::types::CentroidCol,
        >::build(seq, centroid)
        .is_one_to_one()
}

/// Returns `true` when `construct` (or optional `parent`) may contain an insertion or deletion
/// relative to `centroid`, skipping `prepare_indel_3d_bundle` with `0 ULP` exact parity on
/// certified ungapped `1:1` substitution-only constructs.
///
/// Reuses upstream Phase-A `construct_aligned_cols` in `O(L)` zero-heap time whenever present
/// (avoiding redundant `FrameProjection::build(construct, centroid)` Gotoh DP rebuilds), falling
/// back conservatively to `FrameProjection::build` when `construct_aligned_cols` is `None`.
fn needs_3d_indel_context(
    construct: &[Residue],
    construct_aligned_cols: Option<&[Option<CentroidCol0>]>,
    parent: Option<&[Residue]>,
    centroid: &[Residue],
) -> bool {
    if construct.len() != centroid.len() {
        return true;
    }
    let construct_ungapped_1to1 = if construct == centroid {
        true
    } else if let Some(cols) = construct_aligned_cols {
        is_aligned_cols_ungapped_1to1(cols, construct.len(), centroid.len())
    } else {
        is_seq_ungapped_1to1_via_frame_projection(construct, centroid)
    };
    if !construct_ungapped_1to1 {
        return true;
    }
    parent.is_some_and(|p| {
        p.len() != centroid.len()
            || (p != centroid
                && p != construct
                && !is_seq_ungapped_1to1_via_frame_projection(p, centroid))
    })
}

fn detect_non_exact_initiator_m1_exemption(
    mature: TargetCoreView<'_>,
    parent_residues: &[Residue],
    centroid_residues: &[Residue],
) -> InitiatorMet1Exemption {
    let direct = detect_synthetic_initiator_m1_vs_ref(
        mature.residues(),
        parent_residues,
        mature.starts_at_origin(),
    );
    if direct.is_exempt() {
        direct
    } else {
        detect_synthetic_initiator_m1_vs_ref(
            mature.residues(),
            centroid_residues,
            mature.starts_at_origin(),
        )
    }
}

fn evaluate_and_finalize_non_exact_single_fitness<S: VaultStorage>(
    inp: &SingleChainFitnessInput<'_, S>,
    mature: TargetCoreView<'_>,
    pref: ResolvedParentFitnessRef<'_>,
    fitness_scope: FitnessScope,
    vep_cache: &mut crate::chain_eval::pvvep::ChainVepCache,
) -> FitnessEvalOutcome {
    let m1_exempt = detect_non_exact_initiator_m1_exemption(
        mature,
        pref.parent_residues,
        &inp.hoisted.centroid_residues,
    );
    let eval_lo = usize::from(m1_exempt.is_exempt());
    let eval_mature: &[Residue] = &mature.residues()[eval_lo..];
    let has_core_del = has_high_confidence_core_deletion(inp.defects, inp.fitness_guard.anchoring);
    let violation_cap = FitnessViolationSeverityCap::from_defects(inp.defects);
    let ref_mode = if pref.use_parent_member {
        WindowFitnessRefMode::Parent(pref.parent_residues)
    } else {
        WindowFitnessRefMode::Centroid
    };
    let (mat_s0, mat_e0) = mature.bounds_0based();
    let construct_aligned_cols = extract_exact_phase_a_aligned_cols(
        inp.aligned_query_cols.and_then(|c| c.get(mat_s0..mat_e0)),
        mature.len(),
        eval_lo,
        mature.len(),
        m1_exempt.is_exempt(),
    );
    let win_eval = evaluate_window_msa_and_vep_fitness(
        &WindowMsaVepEvalSpec {
            hoisted: inp.hoisted,
            query_residues: eval_mature,
            construct_aligned_cols,
            ref_mode,
            p3d_opt: inp.p3d_opt,
            vep_model: inp.vep_model,
            vep_msa_ctx: &inp.vep_msa_ctx,
            preserve_exact_wt_zero_nn: inp.preserve_exact_wt_zero_nn,
            intent: inp.intent,
            layer2_ctx: None,
        },
        vep_cache,
    );
    let mut fit = win_eval.summary;
    fit.reference_accession = pref.ref_acc;
    let scope_inp = ParentDomainScopeInput {
        mature_residues: mature.residues(),
        mature_start_offset0: mat_s0,
        parent_residues: pref.parent_residues,
        fitness_scope,
        actual_scored_span: inp.scored_span,
        scored_cols: inp.mature_aligned_cols,
        m1_exempt,
        summary_mutated_positions: fit.mutated_positions,
        summary_delta_e_total: fit.delta_e_total,
    };
    if let Err(abstained) = apply_parent_domain_scope_to_summary(&mut fit, &scope_inp, &pref.anchor)
    {
        return abstained;
    }
    let effective_guard = inp
        .fitness_guard
        .with_core_deletion_and_cap(has_core_del, violation_cap);
    apply_fitness_effect_class_lockstep(&mut fit, effective_guard);
    let aligned_u16 = u16::try_from(inp.mature_aligned_cols).unwrap_or(u16::MAX);
    FitnessEvalOutcome::scored_with_stage2_provenance(
        fit,
        pref.anchor,
        aligned_u16,
        win_eval.unblended_msa_indep,
        win_eval.unblended_msa_total,
        win_eval.stage2_guards,
    )
}

/// Short terminal truncation threshold (`< 30 aa`, matching `GLOCAL_OVERHANG_TRIM_LEN`) below
/// which Stage-2 explicit-parent alignment retains the un-cropped short terminal overhang on
/// `parent_sub` for audit-verified Layer-2 scoring while preserving `>= 30 aa` glocal domain
/// extraction (`INV-PR3-PARENT-EXACT-DIFF-5`, `INV-AUDIT-INTENT-LEADER-OVERHANG-1`).
const STAGE2_SHORT_OVERHANG_RETENTION_CAP_AA: usize = 30;

/// Cohesive resolved explicit-parent slice bounds + construct-vs-parent glocal crop lengths
/// (`RCA-1`, `RCA-2`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct Stage2ExplicitParentSliceBounds {
    pub(crate) q_lo: usize,
    pub(crate) q_hi: usize,
    pub(crate) p_lo: usize,
    pub(crate) p_hi: usize,
    pub(crate) initiator_m1_exemption: InitiatorMet1Exemption,
    pub(crate) glocal_crop: ExplicitParentGlocalCrop,
}

/// Resolves the exact explicit-parent sub-slice bounds and construct-vs-parent glocal crop counts
/// for Stage-2 single-chain fitness evaluation, preserving `INV-PR3-PARENT-EXACT-DIFF-5`
/// (`>= 30 aa` non-leader domain crops), honoring `ExpressedLeaderRetention` (`RCA-1`),
/// enforcing monotonic `>= 30 aa` post-leader cropping across all intents (`RCA-2`), and
/// retaining `< 30 aa` short terminal overhangs for Layer-2 scoring.
#[must_use]
pub(crate) fn resolve_stage2_explicit_parent_slice_bounds(
    inp: &ExplicitParentSliceBoundsInput<'_>,
) -> Stage2ExplicitParentSliceBounds {
    let n_term = resolve_explicit_parent_n_term_bounds(inp, true);
    let parent_len = inp.parent_residues.len();
    let raw_c_tail_missing = parent_len.saturating_sub(1).saturating_sub(inp.aln.p_hi);
    let retained_c_len = inp
        .expressed_leader
        .retained_parent_c_tail_len(inp.parent_residues);
    let effective_c_tail_missing = raw_c_tail_missing.saturating_sub(retained_c_len);
    let q_c_overhang = inp
        .mature_len
        .saturating_sub(1)
        .saturating_sub(inp.aln.q_hi);
    let short_c_trunc = effective_c_tail_missing > 0
        && effective_c_tail_missing < STAGE2_SHORT_OVERHANG_RETENTION_CAP_AA
        && q_c_overhang < STAGE2_SHORT_OVERHANG_RETENTION_CAP_AA;

    let (q_hi, p_hi, omitted_c_aa) = if short_c_trunc {
        (
            inp.mature_len.saturating_sub(1),
            parent_len
                .saturating_sub(1)
                .saturating_sub(retained_c_len)
                .max(inp.aln.p_hi),
            0,
        )
    } else {
        let omitted_c = if effective_c_tail_missing >= STAGE2_SHORT_OVERHANG_RETENTION_CAP_AA {
            effective_c_tail_missing
        } else {
            0
        };
        (inp.aln.q_hi, inp.aln.p_hi, omitted_c)
    };
    Stage2ExplicitParentSliceBounds {
        q_lo: n_term.q_lo,
        q_hi,
        p_lo: n_term.p_lo,
        p_hi,
        initiator_m1_exemption: n_term.initiator_m1_exemption,
        glocal_crop: ExplicitParentGlocalCrop::from_counts(n_term.omitted_n_aa, omitted_c_aa),
    }
}

struct ExplicitParentFitFinalizeSpec<'a> {
    defects: &'a [InternalConservationDefect],
    mature: TargetCoreView<'a>,
    parent: &'a ResolvedParentChain,
    fitness_scope: FitnessScope,
    parent_scored_span: Option<ConstructSpan1>,
    parent_scored_cols: usize,
    eff_m1_exempt: InitiatorMet1Exemption,
    anchor: ReferenceAnchor,
}

fn finalize_explicit_parent_single_chain_fit(
    spec: ExplicitParentFitFinalizeSpec<'_>,
    win_eval: WindowMsaVepEvalOutcome,
) -> FitnessEvalOutcome {
    let mut fit = win_eval.summary;
    fit.reference_accession = Some(spec.parent.label.clone());
    let scope_inp = ParentDomainScopeInput {
        mature_residues: spec.mature.residues(),
        mature_start_offset0: spec.mature.bounds_0based().0,
        parent_residues: &spec.parent.residues,
        fitness_scope: spec.fitness_scope,
        actual_scored_span: spec.parent_scored_span,
        scored_cols: spec.parent_scored_cols,
        m1_exempt: spec.eff_m1_exempt,
        summary_mutated_positions: fit.mutated_positions,
        summary_delta_e_total: fit.delta_e_total,
    };
    let effective_scope =
        match apply_parent_domain_scope_to_summary(&mut fit, &scope_inp, &spec.anchor) {
            Ok(scope) => scope,
            Err(abstained) => return abstained,
        };
    let scoped_guard = build_scoped_explicit_parent_guard(spec.defects, effective_scope);
    apply_explicit_parent_fitness_lockstep(&mut fit, scoped_guard);
    let aligned_u16 = u16::try_from(spec.parent_scored_cols).unwrap_or(u16::MAX);
    FitnessEvalOutcome::scored_with_stage2_provenance(
        fit,
        spec.anchor,
        aligned_u16,
        win_eval.unblended_msa_indep,
        win_eval.unblended_msa_total,
        win_eval.stage2_guards,
    )
}

fn evaluate_explicit_parent_single_chain_window<S: VaultStorage>(
    inp: &SingleChainFitnessInput<'_, S>,
    mature: TargetCoreView<'_>,
    parent: &ResolvedParentChain,
    bounds: Stage2ExplicitParentSliceBounds,
    vep_cache: &mut crate::chain_eval::pvvep::ChainVepCache,
) -> WindowMsaVepEvalOutcome {
    let (mat_s0, mat_e0) = mature.bounds_0based();
    let mature_sub = &mature.residues()[bounds.q_lo..=bounds.q_hi];
    let parent_sub = &parent.residues[bounds.p_lo..=bounds.p_hi];
    let construct_aligned_cols = extract_exact_phase_a_aligned_cols(
        inp.aligned_query_cols.and_then(|c| c.get(mat_s0..mat_e0)),
        mature.len(),
        bounds.q_lo,
        bounds.q_hi.saturating_add(1),
        bounds.initiator_m1_exemption.is_exempt(),
    );
    let sliced_layer2_ctx = inp.parent_layer2_ctx.map(|ctx| {
        crate::chain_eval::pvvep::slice_layer2_ctx_to_parent_sub(ctx, bounds.p_lo, bounds.p_hi)
    });
    evaluate_window_msa_and_vep_fitness(
        &WindowMsaVepEvalSpec {
            hoisted: inp.hoisted,
            query_residues: mature_sub,
            construct_aligned_cols,
            ref_mode: WindowFitnessRefMode::Parent(parent_sub),
            p3d_opt: inp.p3d_opt,
            vep_model: inp.vep_model,
            vep_msa_ctx: &inp.vep_msa_ctx,
            preserve_exact_wt_zero_nn: inp.preserve_exact_wt_zero_nn,
            intent: inp.intent,
            layer2_ctx: sliced_layer2_ctx.as_ref(),
        },
        vep_cache,
    )
}

fn resolve_explicit_parent_single_chain_fitness_outcome<S: VaultStorage>(
    inp: &SingleChainFitnessInput<'_, S>,
    mature: TargetCoreView<'_>,
    parent: &ResolvedParentChain,
    vep_cache: &mut crate::chain_eval::pvvep::ChainVepCache,
) -> FitnessOutcomeWithCrop {
    let anchor = ReferenceAnchor::ExplicitParent {
        label: parent.label.clone(),
    };
    let (mat_s0, _) = mature.bounds_0based();
    let Some(aln) = align_query_slice_to_explicit_parent(
        mature.residues(),
        &parent.residues,
        None,
        mature.starts_at_origin(),
    ) else {
        let pair_id =
            compute_pairwise_indel_consistent_identity(mature.residues(), &parent.residues);
        return FitnessOutcomeWithCrop::no_crop(FitnessEvalOutcome::AbstainedLowIdentity {
            aligned_pct_id: pair_id.pct_id(),
            reference: anchor,
        });
    };
    let parent_leader = inp.parent_layer2_ctx.and_then(|ctx| ctx.predicted_leader);
    let bounds = resolve_stage2_explicit_parent_slice_bounds(&ExplicitParentSliceBoundsInput {
        mature_len: mature.len(),
        parent_residues: &parent.residues,
        aln: &aln,
        intent: inp.intent,
        parent_leader,
        expressed_leader: inp.expressed_leader_ctx,
    });
    let mature_sub = &mature.residues()[bounds.q_lo..=bounds.q_hi];
    let parent_sub = &parent.residues[bounds.p_lo..=bounds.p_hi];
    let pair_id = compute_pairwise_indel_consistent_identity(mature_sub, parent_sub);
    if let Err(abstained) =
        check_identity_and_clade_neff(pair_id.pct_id(), inp.clade_profile.neff, &anchor)
    {
        return FitnessOutcomeWithCrop::no_crop(abstained);
    }
    let parent_mat_s0 = mat_s0.saturating_add(bounds.q_lo);
    let parent_mat_e0 = mat_s0.saturating_add(bounds.q_hi).saturating_add(1);
    let full_map = DomainResidueMap::contiguous(0, inp.chain_residues.len());
    let (parent_scored_cols, parent_scored_span) =
        resolve_mature_scored_span_and_count_with_centroid(
            inp.aligned_query_cols,
            &full_map,
            inp.chain_residues,
            &inp.hoisted.centroid_residues,
            (parent_mat_s0, parent_mat_e0),
            mature.len(),
        );
    let Some(fitness_scope) =
        resolve_explicit_parent_fitness_scope(mature.len(), parent_scored_cols, parent_scored_span)
    else {
        return FitnessOutcomeWithCrop::no_crop(FitnessEvalOutcome::AbstainedLowCoverage {
            aligned_cov_pct: aligned_coverage_pct(parent_scored_cols, mature.len()),
            reference: anchor,
        });
    };
    let win_eval =
        evaluate_explicit_parent_single_chain_window(inp, mature, parent, bounds, vep_cache);
    let outcome = finalize_explicit_parent_single_chain_fit(
        ExplicitParentFitFinalizeSpec {
            defects: inp.defects,
            mature,
            parent,
            fitness_scope,
            parent_scored_span,
            parent_scored_cols,
            eff_m1_exempt: bounds.initiator_m1_exemption,
            anchor,
        },
        win_eval,
    );
    FitnessOutcomeWithCrop {
        glocal_crop: if outcome.scored().is_some() {
            bounds.glocal_crop
        } else {
            ExplicitParentGlocalCrop::default()
        },
        outcome,
    }
}

fn build_scoped_explicit_parent_guard(
    defects: &[InternalConservationDefect],
    fitness_scope: FitnessScope,
) -> ExplicitFitnessGuard {
    let scoped_defects: Vec<InternalConservationDefect> = match fitness_scope {
        FitnessScope::DomainScoped { scored_span, .. } => defects
            .iter()
            .filter(|v| {
                v.query_pos_1based.is_some_and(|p| {
                    p.get() >= scored_span.start_1based() && p.get() <= scored_span.end_1based()
                })
            })
            .copied()
            .collect(),
        FitnessScope::WholeCargo => defects.to_vec(),
    };
    ExplicitFitnessGuard {
        anchoring: FitnessAnchoringMode::ExplicitParent,
        has_ultraconserved_deletion: has_high_confidence_core_deletion(
            &scoped_defects,
            FitnessAnchoringMode::ExplicitParent,
        ),
        violation_cap: FitnessViolationSeverityCap::from_defects(&scoped_defects),
    }
}

fn resolve_single_chain_fitness_outcome<S: VaultStorage>(
    inp: &SingleChainFitnessInput<'_, S>,
    vep_cache: &mut crate::chain_eval::pvvep::ChainVepCache,
) -> FitnessOutcomeWithCrop {
    let Some(mature) = inp.mature_view else {
        return FitnessOutcomeWithCrop::no_crop(FitnessEvalOutcome::NotApplicable);
    };
    if let Some(parent) = inp.explicit_parent {
        return resolve_explicit_parent_single_chain_fitness_outcome(
            inp, mature, parent, vep_cache,
        );
    }
    if !inp.fitness_guard.anchoring.is_explicit() {
        return FitnessOutcomeWithCrop::no_crop(FitnessEvalOutcome::AbstainedUnanchored);
    }
    let clade_neff = inp.clade_profile.neff;
    let aligned_cov_pct = aligned_coverage_pct(inp.mature_aligned_cols, mature.len());
    let explicit_cluster = true;

    // Fast path for exact WT cluster members (`INV-W4A-2`, `INV-W4A-3`).
    if let ClusterParentMatch::ExactMember { accession, .. } = inp.parent_match {
        return FitnessOutcomeWithCrop::no_crop(resolve_exact_member_fitness_outcome(
            inp,
            accession.as_deref(),
            mature,
            aligned_cov_pct,
            explicit_cluster,
            vep_cache,
        ));
    }

    let pref = resolve_non_exact_parent_fitness_ref(
        inp.parent_match,
        inp.hoisted.centroid_residues.as_slice(),
        inp.centroid_acc.clone(),
        explicit_cluster,
    );
    if let Err(abstained) =
        check_identity_and_clade_neff(pref.effective_pct_id, clade_neff, &pref.anchor)
    {
        return FitnessOutcomeWithCrop::no_crop(abstained);
    }
    let fitness_scope =
        match resolve_fitness_scope_or_abstain(&inp.scope_candidate(aligned_cov_pct), &pref.anchor)
        {
            Ok(scope) => scope,
            Err(abstained) => return FitnessOutcomeWithCrop::no_crop(abstained),
        };
    FitnessOutcomeWithCrop::no_crop(evaluate_and_finalize_non_exact_single_fitness(
        inp,
        mature,
        pref,
        fitness_scope,
        vep_cache,
    ))
}

fn build_multidomain_clade_outcome(
    is_empty_where: bool,
    state: &MultiDomainEvalState,
    aligned_pct_id: f32,
    aligned_span_val: Option<ConstructSpan1>,
    unaudited_val: Vec<ConstructSpan1>,
) -> CladeEvalOutcome {
    let mut clade_outcome = if is_empty_where {
        CladeEvalOutcome::EmptyWhereFilter
    } else if !state.any_evaluated {
        CladeEvalOutcome::NoCluster
    } else {
        CladeEvalOutcome::from_alignment(
            CladeAlignmentStats {
                aligned_cols: state
                    .total_aligned_cols
                    .max(state.mature_fitness_aligned_cols)
                    .max(state.parent_scored_cols),
                aligned_pct_id,
                cluster_homologs: state.max_domain_cluster_seqs,
                aligned_homologs: state.max_domain_matched_seqs,
                aligned_neff: state.max_domain_neff,
            },
            &state.merged_defects,
        )
    };
    attach_clade_span_metadata(&mut clade_outcome, aligned_span_val, unaudited_val);
    clade_outcome
}

/// Resolves explicit-parent sub-slice bounds for a multi-domain cover window, applying
/// [`resolve_stage2_explicit_parent_slice_bounds`] strictly on whichever mature terminus
/// (`N` and/or `C`) `mature_dom_map` touches while keeping interior window boundaries untouched
/// (`INV-AUDIT-INTENT-LEADER-OVERHANG-1`, `RCA-1`, `RCA-2`).
#[must_use]
pub(crate) fn resolve_multidomain_window_parent_slice_bounds(
    mature_dom_map: &DomainResidueMap,
    mature_bounds: Option<(usize, usize)>,
    bounds_inp: &ExplicitParentSliceBoundsInput<'_>,
) -> Stage2ExplicitParentSliceBounds {
    let aln = bounds_inp.aln;
    let touches_n =
        mature_bounds.is_some_and(|(s0, _)| mature_dom_map.local_to_construct0(0) == Some(s0));
    let touches_c = mature_bounds.is_some_and(|(_, e0)| {
        mature_dom_map
            .domain_len()
            .checked_sub(1)
            .and_then(|last| mature_dom_map.local_to_construct0(last))
            .is_some_and(|c| c + 1 == e0)
    });
    if !touches_n && !touches_c {
        return Stage2ExplicitParentSliceBounds {
            q_lo: aln.q_lo,
            q_hi: aln.q_hi,
            p_lo: aln.p_lo,
            p_hi: aln.p_hi,
            initiator_m1_exemption: aln.initiator_m1_exemption,
            glocal_crop: ExplicitParentGlocalCrop::default(),
        };
    }
    let scoped_inp = ExplicitParentSliceBoundsInput {
        parent_leader: touches_n.then_some(bounds_inp.parent_leader).flatten(),
        expressed_leader: ExpressedLeaderContext {
            n_cleaved: if touches_n {
                bounds_inp.expressed_leader.n_cleaved
            } else {
                &[]
            },
            c_cleaved: if touches_c {
                bounds_inp.expressed_leader.c_cleaved
            } else {
                &[]
            },
            compatible_canonical_leader: touches_n
                && bounds_inp.expressed_leader.compatible_canonical_leader,
            bifurcated_expressed_compatible_canonical_leader: touches_n
                && bounds_inp
                    .expressed_leader
                    .bifurcated_expressed_compatible_canonical_leader,
        },
        ..*bounds_inp
    };
    let cand = resolve_stage2_explicit_parent_slice_bounds(&scoped_inp);
    let (q_lo, p_lo, eff_m1, omitted_n_aa) = if touches_n {
        (
            cand.q_lo,
            cand.p_lo,
            cand.initiator_m1_exemption,
            cand.glocal_crop.omitted_n_aa,
        )
    } else {
        (aln.q_lo, aln.p_lo, aln.initiator_m1_exemption, 0)
    };
    let (q_hi, p_hi, omitted_c_aa) = if touches_c {
        (cand.q_hi, cand.p_hi, cand.glocal_crop.omitted_c_aa)
    } else {
        (aln.q_hi, aln.p_hi, 0)
    };
    Stage2ExplicitParentSliceBounds {
        q_lo,
        q_hi,
        p_lo,
        p_hi,
        initiator_m1_exemption: eff_m1,
        glocal_crop: ExplicitParentGlocalCrop {
            omitted_n_aa,
            omitted_c_aa,
        },
    }
}

fn accumulate_window_explicit_parent_fitness<S: VaultStorage>(
    state: &mut MultiDomainEvalState,
    args: &MultidomainWindowEvalInput<'_>,
    parent: &ResolvedParentChain,
    (mature_dom_map, mature_win, win_cols_opt): (
        &DomainResidueMap,
        &[Residue],
        Option<&[Option<CentroidCol0>]>,
    ),
    vep_msa_ctx: &crate::chain_eval::pvvep::PvvepMsaStageCtx<'_, S>,
    vep_cache: &mut crate::chain_eval::pvvep::ChainVepCache,
) {
    let starts_at_expressed_pos0 = mature_dom_map.local_to_construct0(0) == Some(0);
    let Some(aln) = align_query_slice_to_explicit_parent(
        mature_win,
        &parent.residues,
        Some(50),
        starts_at_expressed_pos0,
    ) else {
        return;
    };
    let parent_leader = args.parent_layer2_ctx.and_then(|ctx| ctx.predicted_leader);
    let bounds = resolve_multidomain_window_parent_slice_bounds(
        mature_dom_map,
        args.mature_bounds,
        &ExplicitParentSliceBoundsInput {
            mature_len: mature_win.len(),
            parent_residues: &parent.residues,
            aln: &aln,
            intent: args.intent,
            parent_leader,
            expressed_leader: args.expressed_leader_ctx,
        },
    );
    let (q_lo, q_hi, p_lo, p_hi, eff_m1_exempt) = (
        bounds.q_lo,
        bounds.q_hi,
        bounds.p_lo,
        bounds.p_hi,
        bounds.initiator_m1_exemption,
    );
    state.parent_m1_exempt |= eff_m1_exempt.is_exempt();
    state.parent_glocal_crop = state.parent_glocal_crop.merge(bounds.glocal_crop);
    let mature_win_sub = &mature_win[q_lo..=q_hi];
    let parent_mature_win = &parent.residues[p_lo..=p_hi];
    let exact_window_cols = (mature_dom_map.domain_len() == args.residue_map.domain_len())
        .then_some(win_cols_opt)
        .flatten();
    let construct_aligned_cols = extract_exact_phase_a_aligned_cols(
        exact_window_cols,
        mature_win.len(),
        q_lo,
        q_hi.saturating_add(1),
        eff_m1_exempt.is_exempt(),
    );
    let sliced_layer2_ctx = args
        .parent_layer2_ctx
        .map(|ctx| crate::chain_eval::pvvep::slice_layer2_ctx_to_parent_sub(ctx, p_lo, p_hi));
    let win_eval = evaluate_window_msa_and_vep_fitness(
        &WindowMsaVepEvalSpec {
            hoisted: args.hoisted,
            query_residues: mature_win_sub,
            construct_aligned_cols,
            ref_mode: WindowFitnessRefMode::Parent(parent_mature_win),
            p3d_opt: args.p3d_opt,
            vep_model: args.vep_model,
            vep_msa_ctx,
            preserve_exact_wt_zero_nn: args.preserve_exact_wt_zero_nn,
            intent: args.intent,
            layer2_ctx: sliced_layer2_ctx.as_ref(),
        },
        vep_cache,
    );
    state.acc_fitness.push_with_msa(
        &win_eval.summary,
        win_eval.unblended_msa_indep,
        win_eval.unblended_msa_total,
        win_eval.stage2_guards,
    );
    let pair_id = compute_pairwise_indel_consistent_identity(mature_win_sub, parent_mature_win);
    let global =
        GlobalIndelEditStats::from_pairwise(mature_win_sub.len(), parent_mature_win.len(), pair_id);
    state.parent_exact = state
        .parent_exact
        .saturating_add(usize::from(pair_id.exact_matches));
    state.parent_denom = state
        .parent_denom
        .saturating_add(usize::from(pair_id.alignment_denominator()));
    state.parent_global_denom = state
        .parent_global_denom
        .saturating_add(global.total_alignment_cols);
    if let (Some(sub_s1), Some(sub_e1)) = (
        mature_dom_map.local_to_construct1(q_lo),
        mature_dom_map.local_to_construct1(q_hi),
    ) {
        let sub_bounds = (
            usize::from(sub_s1.get()).saturating_sub(1),
            usize::from(sub_e1.get()),
        );
        let (sub_cols, sub_span) = resolve_mature_scored_span_and_count_with_centroid(
            win_cols_opt,
            args.residue_map,
            &args.chain.residues,
            &args.hoisted.centroid_residues,
            sub_bounds,
            sub_bounds.1.saturating_sub(sub_bounds.0),
        );
        state.parent_scored_cols = state.parent_scored_cols.saturating_add(sub_cols);
        state.parent_scored_span = ConstructSpan1::union_opt(state.parent_scored_span, sub_span);
    }
}

enum MatureWindowEvalMode<'a, S: VaultStorage> {
    CoverageOnly,
    AccumulateFitness {
        vep_msa_ctx: &'a crate::chain_eval::pvvep::PvvepMsaStageCtx<'a, S>,
        vep_cache: &'a mut crate::chain_eval::pvvep::ChainVepCache,
    },
}

fn accumulate_window_centroid_fitness<S: VaultStorage>(
    state: &mut MultiDomainEvalState,
    args: &MultidomainWindowEvalInput<'_>,
    mature_dom_map: &DomainResidueMap,
    mature_win: &[Residue],
    win_cols_opt: Option<&[Option<CentroidCol0>]>,
    vep_msa_ctx: &crate::chain_eval::pvvep::PvvepMsaStageCtx<'_, S>,
    vep_cache: &mut crate::chain_eval::pvvep::ChainVepCache,
) {
    let starts_at_expressed_pos0 = mature_dom_map.local_to_construct0(0) == Some(0);
    let m1_exempt = detect_synthetic_initiator_m1_vs_ref(
        mature_win,
        &args.hoisted.centroid_residues,
        starts_at_expressed_pos0,
    );
    let eval_win: &[Residue] = if m1_exempt.is_exempt() {
        &mature_win[1..]
    } else {
        mature_win
    };
    let construct_aligned_cols =
        if !m1_exempt.is_exempt() && mature_dom_map.domain_len() == args.residue_map.domain_len() {
            extract_exact_phase_a_aligned_cols(
                win_cols_opt,
                mature_win.len(),
                0,
                mature_win.len(),
                false,
            )
        } else {
            None
        };
    let win_eval = evaluate_window_msa_and_vep_fitness(
        &WindowMsaVepEvalSpec {
            hoisted: args.hoisted,
            query_residues: eval_win,
            construct_aligned_cols,
            ref_mode: WindowFitnessRefMode::Centroid,
            p3d_opt: args.p3d_opt,
            vep_model: args.vep_model,
            vep_msa_ctx,
            preserve_exact_wt_zero_nn: args.preserve_exact_wt_zero_nn,
            intent: args.intent,
            layer2_ctx: None,
        },
        vep_cache,
    );
    state.acc_fitness.push_with_msa(
        &win_eval.summary,
        win_eval.unblended_msa_indep,
        win_eval.unblended_msa_total,
        win_eval.stage2_guards,
    );
}

fn process_window_mature_fitness_or_coverage<S: VaultStorage>(
    state: &mut MultiDomainEvalState,
    args: &MultidomainWindowEvalInput<'_>,
    win_cols_opt: Option<&[Option<CentroidCol0>]>,
    mode: MatureWindowEvalMode<'_, S>,
) {
    let Some((mat_s0, mat_e0)) = args.mature_bounds else {
        return;
    };
    let mature_dom_map =
        args.residue_map
            .clamp_to_range_0based(mat_s0, mat_e0, args.chain.residues.len());
    let mat_ov_len = mature_dom_map.domain_len();
    if args.clade_profile.neff <= 1.5 {
        if mat_ov_len >= MIN_UNCOVERED_DOMAIN_SEGMENT_LEN {
            state.scope_guards.excluded_globular_domain = true;
        }
        return;
    }
    if mat_ov_len == 0 {
        return;
    }
    if let MatureWindowEvalMode::AccumulateFitness {
        vep_msa_ctx,
        vep_cache,
    } = mode
    {
        let mature_win = mature_dom_map.extract_residues(&args.chain.residues);
        if let Some(parent) = args.explicit_parent {
            accumulate_window_explicit_parent_fitness(
                state,
                args,
                parent,
                (&mature_dom_map, &mature_win, win_cols_opt),
                vep_msa_ctx,
                vep_cache,
            );
            return;
        }
        accumulate_window_centroid_fitness(
            state,
            args,
            &mature_dom_map,
            &mature_win,
            win_cols_opt,
            vep_msa_ctx,
            vep_cache,
        );
    }
    let (win_mat_cols, win_mat_span) = resolve_mature_scored_span_and_count_with_centroid(
        win_cols_opt,
        args.residue_map,
        &args.chain.residues,
        &args.hoisted.centroid_residues,
        (mat_s0, mat_e0),
        mat_e0.saturating_sub(mat_s0),
    );
    state.mature_fitness_aligned_cols += win_mat_cols;
    if win_mat_cols < MIN_DOMAIN_SCOPED_SPAN_AA {
        state.scope_guards.has_sub_glocal_fitness_window = true;
    } else {
        state.fitness_scored_span =
            ConstructSpan1::union_opt(state.fitness_scored_span, win_mat_span);
        if let Some(cols) = win_cols_opt {
            state
                .fitness_contributing_windows
                .push((args.residue_map.clone(), cols.to_vec()));
        }
    }
}

fn target_core_view_from_stage1<'a>(
    chain: &'a ParsedFastaChain,
    stage1: &ChainBiologyStage1<'_>,
) -> Option<TargetCoreView<'a>> {
    let expressed = ExpressedPolypeptide::from_parsed_chain(chain);
    TargetCoreView::from_cleavage_profile(expressed, &stage1.cargo_cleavage_profile)
        .or_else(|| TargetCoreView::full_expressed(expressed))
}

fn resolve_stage2_expressed_leader_ctx<'a>(
    input: &'a SingleChainAuditInput<'a>,
    stage1: &ChainBiologyStage1<'_>,
    target_core: Option<TargetCoreView<'a>>,
) -> ExpressedLeaderContext<'a> {
    let chain_res = input.chain.residues.as_slice();
    let (n_cleaved, c_cleaved) = match target_core {
        Some(tc) => {
            let (s0, e0) = tc.bounds_0based();
            (
                &chain_res[..s0.min(chain_res.len())],
                &chain_res[e0.min(chain_res.len())..],
            )
        }
        None => (&[][..], &[][..]),
    };
    let sp_not_blocked = !matches!(
        stage1.resolved_sp,
        crate::chain_eval::biology::ResolvedSignalPeptide::HostIncompatibleLeader { .. }
            | crate::chain_eval::biology::ResolvedSignalPeptide::CleavageBlocked { .. }
    );
    let cargo_canon_compat = sp_not_blocked
        && stage1
            .cargo_cleavage_profile
            .canonical_leader
            .is_some_and(|l| !l.is_incompatible_with_host(input.query.host));
    let bifurcated_canon_compat = sp_not_blocked
        && stage1.frame.is_bifurcated()
        && stage1
            .expressed_sp_ctx
            .as_ref()
            .is_some_and(crate::chain_eval::frames::ExpressedSpContext::has_signal_peptide)
        && pvault_core::biophysics::detect_canonical_expression_leader_with_core(
            &input.expressed_chain.residues,
        )
        .is_some_and(|hit| !hit.kind.is_incompatible_with_host(input.query.host));
    ExpressedLeaderContext {
        n_cleaved,
        c_cleaved,
        compatible_canonical_leader: cargo_canon_compat || bifurcated_canon_compat,
        bifurcated_expressed_compatible_canonical_leader: bifurcated_canon_compat,
    }
}

struct Stage2WindowCtx<'a> {
    input: &'a SingleChainAuditInput<'a>,
    stage1: &'a ChainBiologyStage1<'a>,
    target_core: Option<TargetCoreView<'a>>,
    mature_bounds: Option<(usize, usize)>,
    has_explicit_reference_parent: bool,
    /// Parent-anchored primary 3D template resolved strictly when `explicit_parent.is_some()` and
    /// `explicit_parent.residues != cargo_chain.residues` (`INV-W11B-PARENT-FITNESS-3D-SSOT-3`).
    parent_fitness_3d: Option<std::sync::Arc<PrecomputedCluster3d>>,
    /// Lazily resolved parent-frame Layer-2 leader & overhang context strictly for Stage-2
    /// explicit-parent terminal truncations (`INV-AUDIT-INTENT-LEADER-OVERHANG-1`,
    /// `INV-AUDIT-OVERHANG-MASK-2`).
    parent_layer2_ctx: Option<crate::chain_eval::pvvep::AuditIndelLayer2Context>,
    /// Stage-1 N-/C-terminal cleavage & compatible canonical-leader context (`RCA-1`).
    expressed_leader_ctx: ExpressedLeaderContext<'a>,
}

impl Stage2WindowCtx<'_> {
    #[inline]
    #[must_use]
    fn fitness_3d_opt(&self) -> Option<&PrecomputedCluster3d> {
        self.parent_fitness_3d
            .as_deref()
            .or(self.input.spine.pre_resolved_3d.as_deref())
    }
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    fn finalize_multidomain_windows_phase_b(
        self,
        ctx: &Stage2WindowCtx<'_>,
        table_cache: &[CachedDomainTableEntry],
        pending_windows: Vec<PendingMultidomainWindow>,
        state: &mut MultiDomainEvalState,
        vep_cache: &mut crate::chain_eval::pvvep::ChainVepCache,
    ) {
        let input = ctx.input;
        let chain = input.chain;
        let query = input.query;
        let vep_model = self.vep_model();
        // INV-5: Exact WT queries skip building a throwaway `AdaptiveShallow20` neural landscape in
        // Stage 2; Stage 4 builds strictly one `FullAdaptive` landscape for batch/DMS scoring.
        let preserve_exact_wt_zero_nn = true;
        let segments = ctx.stage1.domain_arch.segments();
        let will_score_fitness =
            input.explicit_parent.is_some() || ctx.has_explicit_reference_parent;
        let precomputed_primary_hits = self.build_precomputed_primary_hits(input);

        for pending in pending_windows {
            let seg = &segments[pending.seg_idx];
            let entry = &table_cache[pending.cache_idx];
            let p3d_opt = seg.is_primary.then_some(ctx.fitness_3d_opt()).flatten();
            if let Some(ref cols) = pending.win_cols_opt {
                debug_assert_eq!(cols.len(), pending.residue_map.domain_len());
            }
            let win_input = MultidomainWindowEvalInput {
                chain,
                mature_bounds: ctx.mature_bounds,
                cluster_id: seg.hit.cluster_id,
                residue_map: &pending.residue_map,
                is_primary: seg.is_primary,
                clade_profile: &entry.clade_profile,
                hoisted: &entry.hoisted,
                filtered_seqs: query.candidate_seqs,
                p3d_opt,
                vetted_contacts: input.spine.vetted_cofactor_contacts.as_ref(),
                vetted_primary_metal_atom_contacts: input
                    .spine
                    .vetted_primary_metal_atom_contacts
                    .as_ref(),
                has_explicit_reference_parent: ctx.has_explicit_reference_parent,
                explicit_parent: input.explicit_parent,
                vep_model,
                preserve_exact_wt_zero_nn,
                intent: query.intent,
                parent_layer2_ctx: ctx.parent_layer2_ctx.as_ref(),
                expressed_leader_ctx: ctx.expressed_leader_ctx,
            };
            let vep_msa_ctx = crate::chain_eval::pvvep::PvvepMsaStageCtx {
                reader: self.reader(),
                env_vaults: self.env_vaults(),
                primary_cluster_id: Some(seg.hit.cluster_id),
                filtered_seqs:
                    crate::chain_eval::pvvep::PvvepMsaStageCtx::<S>::intersect_filtered_seqs(
                        query.candidate_seqs,
                        self.universe_mask(),
                    ),
                pinned_seq_id: entry.pinned_seq_id,
                pass2_policy: entry.pass2_policy,
                precomputed_primary_hits: seg
                    .is_primary
                    .then_some(precomputed_primary_hits)
                    .flatten(),
                pool_scope: crate::chain_eval::pvvep::MsaPoolScope::MultiClusterPooled,
            };
            let mode = if will_score_fitness {
                MatureWindowEvalMode::AccumulateFitness {
                    vep_msa_ctx: &vep_msa_ctx,
                    vep_cache,
                }
            } else {
                MatureWindowEvalMode::CoverageOnly
            };
            process_window_mature_fitness_or_coverage(
                state,
                &win_input,
                pending.win_cols_opt.as_deref(),
                mode,
            );
            // INV-SEAM-TARGET-CORE-5: preserve exact `e.residue_map == seg.residue_map` structural
            // cache-key equality and local-frame bijection in Stage 3 by projecting
            // `pending.win_cols_opt` from clamped `pending.residue_map` into `seg.residue_map` via
            // `construct0` (`None` outside `target_core_span`).
            let projected_cache_cols = pending.win_cols_opt.as_deref().map(|cols| {
                pending
                    .residue_map
                    .project_cols_into(cols, &seg.residue_map)
            });
            state.domain_evo_cache.push(CachedDomainEvoEntry {
                residue_map: seg.residue_map.clone(),
                cluster_id: seg.hit.cluster_id,
                clade_profile: entry.clade_profile.clone(),
                aligned_win_cols: projected_cache_cols,
            });
            if seg.is_primary {
                state.primary_bundle = Some(PrimaryDomainEvoBundle::from_window(
                    &entry.clade_profile,
                    &entry.hoisted,
                    pending.win_cols_opt,
                    &pending.residue_map,
                    chain.residues.len(),
                ));
            }
        }
    }
}

pub(crate) struct CachedDomainTableEntry {
    pub(crate) cluster_id: ClusterId,
    pub(crate) clade_profile: CladeConservationProfile,
    pub(crate) hoisted: HoistedClusterEpistasisTable,
    pub(crate) use_primary_3d: bool,
    pub(crate) potts_policy: PottsSolvePolicy,
    pub(crate) gemme_policy: GemmeBuildPolicy,
    pub(crate) pass2_policy: EpistasisPoolPass2Policy,
    pub(crate) pinned_seq_id: Option<SeqId>,
}

/// Cohesive request bundle for [`AuditSvc::ensure_domain_table_cached`].
pub(crate) struct DomainTableCacheRequest<'a> {
    pub(crate) cluster_id: ClusterId,
    pub(crate) query: &'a ConstructAuditQuery<'a>,
    pub(crate) pre_resolved_3d: Option<&'a PrecomputedCluster3d>,
    pub(crate) use_primary_3d: bool,
    pub(crate) potts_policy: PottsSolvePolicy,
    pub(crate) gemme_policy: GemmeBuildPolicy,
    pub(crate) pass2_policy: EpistasisPoolPass2Policy,
    pub(crate) pinned_seq_id: Option<SeqId>,
    pub(crate) precomputed_primary_hits: Option<PrecomputedPrimarySearchHits<'a>>,
}

struct PendingMultidomainWindow {
    seg_idx: usize,
    cache_idx: usize,
    residue_map: DomainResidueMap,
    win_cols_opt: Option<Vec<Option<CentroidCol0>>>,
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    fn build_multidomain_fitness_guard(
        ctx: &Stage2WindowCtx<'_>,
        state: &MultiDomainEvalState,
    ) -> ExplicitFitnessGuard {
        if ctx.input.explicit_parent.is_some() {
            ExplicitFitnessGuard {
                anchoring: FitnessAnchoringMode::ExplicitParent,
                violation_cap: state.parent_guard_flags.violation_cap,
                has_ultraconserved_deletion: state.parent_guard_flags.has_ultraconserved_deletion,
            }
        } else {
            ExplicitFitnessGuard::from_defects(
                ctx.has_explicit_reference_parent,
                &state.merged_defects,
            )
        }
    }

    fn maybe_backfill_multidomain_primary_annotations(
        self,
        state: &MultiDomainEvalState,
        arch: &ChainDomainArchitecture<'_>,
        clade_outcome: &CladeEvalOutcome,
        filtered_seqs: Option<&roaring::RoaringBitmap>,
        annotations: &mut crate::linkers_orthologs::ChainVaultAnnotations,
    ) {
        if !state.any_evaluated
            || annotations.cluster_id.is_some()
            || !matches!(
                clade_outcome,
                CladeEvalOutcome::Audited { .. } | CladeEvalOutcome::ShallowClade { .. }
            )
        {
            return;
        }
        let Some(primary_cid) = state
            .domain_evo_cache
            .first()
            .map(|e| e.cluster_id)
            .or_else(|| arch.domain_cover().first().map(|h| h.cluster_id))
        else {
            return;
        };
        annotations.cluster_id = Some(primary_cid.get());
        if annotations.family_name.is_none() {
            annotations.family_name = self
                .reader()
                .explicit_family_for_cluster(primary_cid)
                .map(|(_, name)| name.into_owned())
                .filter(|name| !name.is_empty());
        }
        if annotations.matched_accession.is_none() {
            annotations.matched_accession =
                self.lookup_allowed_cluster_centroid_accession(primary_cid, filtered_seqs);
        }
        if annotations.matched_seq_id.is_none() {
            annotations.matched_seq_id = self
                .reader()
                .cluster_meta(primary_cid)
                .map(|meta| meta.first_seq_id)
                .filter(|&sid| filtered_seqs.is_none_or(|bm| bm.contains(sid)));
        }
    }

    fn reconcile_multidomain_fitness_with_vep_fallback(
        self,
        ctx: &Stage2WindowCtx<'_>,
        clade_outcome: &CladeEvalOutcome,
        raw_fitness_outcome: FitnessEvalOutcome,
        parent_glocal_crop: ExplicitParentGlocalCrop,
        is_empty_where: bool,
        vep_cache: &mut crate::chain_eval::pvvep::ChainVepCache,
    ) -> FitnessOutcomeWithCrop {
        let input = ctx.input;
        let query = input.query;
        let msa_crop = if raw_fitness_outcome.scored().is_some() {
            parent_glocal_crop
        } else {
            ExplicitParentGlocalCrop::default()
        };
        let msa_fitness = clade_outcome.reconcile_msa_fitness(raw_fitness_outcome);
        let msa_fitness_with_crop = FitnessOutcomeWithCrop {
            glocal_crop: if msa_fitness.scored().is_some() {
                msa_crop
            } else {
                ExplicitParentGlocalCrop::default()
            },
            outcome: msa_fitness,
        };
        apply_vep_3d_fallback::<S>(
            msa_fitness_with_crop,
            clade_outcome.neff(),
            is_empty_where,
            true,
            &Vep3dFallbackArgs {
                target_core: ctx.target_core,
                p3d_opt: ctx.fitness_3d_opt(),
                vep_model: self.vep_model(),
                explicit_parent: input.explicit_parent,
                preserve_exact_wt_zero_nn: query.batch_construct_seqs.is_none()
                    && query.dms_span.is_none(),
                intent: query.intent,
                parent_layer2_ctx: ctx.parent_layer2_ctx.as_ref(),
                expressed_leader_ctx: ctx.expressed_leader_ctx,
            },
            vep_cache,
        )
    }

    fn finalize_multidomain_state_outcome(
        self,
        ctx: &Stage2WindowCtx<'_>,
        mut stage1_meta: Stage1ClusterMetadata,
        mature_len: usize,
        mut state: MultiDomainEvalState,
        vep_cache: &mut crate::chain_eval::pvvep::ChainVepCache,
    ) -> ChainHomologyStage2 {
        let (input, arch) = (ctx.input, &ctx.stage1.domain_arch);
        let (chain, query) = (input.chain, input.query);
        let is_empty_where = query
            .candidate_seqs
            .is_some_and(roaring::RoaringBitmap::is_empty);
        let aligned_pct_id = aligned_identity_pct_from_counts(state.total_exact, state.total_denom);
        let covered_intervals: Vec<(usize, usize)> = state
            .domain_evo_cache
            .iter()
            .flat_map(|e| {
                aligned_intervals_from_cols_with_map(
                    e.aligned_win_cols.as_deref(),
                    &e.residue_map,
                    MIN_UNCOVERED_DOMAIN_SEGMENT_LEN,
                )
            })
            .collect();
        let (aligned_span_val, unaudited_val) =
            compute_aligned_span_and_unaudited_segments_with_topology(
                &chain.residues,
                ctx.mature_bounds,
                &covered_intervals,
                Some(&ctx.stage1.topology_spans),
            );
        state.scope_guards.has_well_covered_annotated_domain = has_well_covered_annotated_domain(
            arch,
            ctx.mature_bounds,
            &state.fitness_contributing_windows,
        );
        let primary_centroid_acc = arch.domain_cover().first().and_then(|hit| {
            self.lookup_allowed_cluster_centroid_accession(hit.cluster_id, query.candidate_seqs)
        });
        let raw_fitness_outcome = build_multidomain_fitness_outcome(MultiDomainFitnessInput {
            any_evaluated: state.any_evaluated,
            max_domain_neff: state.max_domain_neff,
            aligned_pct_id,
            mature_len,
            mature_fitness_aligned_cols: state.mature_fitness_aligned_cols,
            scored_span: state.fitness_scored_span,
            unaudited_segments: &unaudited_val,
            scope_guards: state.scope_guards,
            primary_centroid_acc,
            acc_fitness: std::mem::take(&mut state.acc_fitness),
            fitness_guard: Self::build_multidomain_fitness_guard(ctx, &state),
            explicit_parent: input.explicit_parent,
            mature_view: ctx.target_core,
            parent_exact: state.parent_exact,
            parent_denom: state.parent_denom,
            parent_global_denom: state.parent_global_denom,
            parent_scored_cols: state.parent_scored_cols,
            parent_scored_span: state.parent_scored_span,
            parent_m1_exempt: state.parent_m1_exempt,
        });
        sort_defects_by_priority(&mut state.merged_defects);
        state.merged_defects.truncate(16);
        let clade_outcome = build_multidomain_clade_outcome(
            is_empty_where,
            &state,
            aligned_pct_id,
            aligned_span_val,
            unaudited_val,
        );
        let fitness_with_crop = self.reconcile_multidomain_fitness_with_vep_fallback(
            ctx,
            &clade_outcome,
            raw_fitness_outcome,
            state.parent_glocal_crop,
            is_empty_where,
            vep_cache,
        );
        self.maybe_backfill_multidomain_primary_annotations(
            &state,
            arch,
            &clade_outcome,
            query.candidate_seqs,
            &mut stage1_meta.annotations,
        );
        finalize_multidomain_stage2(
            ctx,
            stage1_meta,
            state.any_evaluated,
            clade_outcome,
            fitness_with_crop,
            state.primary_bundle,
            state.domain_evo_cache,
        )
    }

    fn resolve_primary_segment_pinned_seq_id(
        self,
        input: &SingleChainAuditInput<'_>,
        cluster_id: ClusterId,
    ) -> Option<SeqId> {
        let view = self.reader().index_view();
        input
            .exact_member_anchor
            .and_then(|a| {
                (view.cluster_id_for_seq(a.seq_id) == Some(cluster_id)).then_some(a.seq_id)
            })
            .or_else(|| {
                input
                    .seeded_unique_member_sid
                    .filter(|&sid| view.cluster_id_for_seq(sid) == Some(cluster_id))
            })
    }

    fn build_segment_table_cache_request<'a>(
        self,
        input: &'a SingleChainAuditInput<'a>,
        seg: &DomainCoverSegment<'_>,
        cluster_plans: &[PreReducedClusterBuildPlan],
        pre_resolved_3d: Option<&'a PrecomputedCluster3d>,
        precomputed_primary_hits: Option<PrecomputedPrimarySearchHits<'a>>,
    ) -> DomainTableCacheRequest<'a> {
        let query = input.query;
        let plan = cluster_plans
            .iter()
            .find(|p| p.cluster_id == seg.hit.cluster_id)
            .copied()
            .unwrap_or(PreReducedClusterBuildPlan {
                cluster_id: seg.hit.cluster_id,
                pass2_policy: initial_primary_pool_pass2_policy(
                    query,
                    input.explicit_parent,
                    input.search_cargo_residues,
                ),
                potts_policy: initial_potts_solve_policy(query, seg.is_primary),
                gemme_policy: resolve_audit_gemme_build_policy(
                    query,
                    input.explicit_parent,
                    HoistedStage4HandoffRole::from_positions(input.idx == 0, seg.is_primary),
                ),
                use_primary_3d: seg.is_primary && pre_resolved_3d.is_some(),
            });
        let pinned_seq_id = seg
            .is_primary
            .then(|| self.resolve_primary_segment_pinned_seq_id(input, plan.cluster_id))
            .flatten();
        DomainTableCacheRequest {
            cluster_id: plan.cluster_id,
            query,
            pre_resolved_3d,
            use_primary_3d: plan.use_primary_3d,
            potts_policy: plan.potts_policy,
            gemme_policy: plan.gemme_policy,
            pass2_policy: plan.pass2_policy,
            pinned_seq_id,
            precomputed_primary_hits: seg.is_primary.then_some(precomputed_primary_hits).flatten(),
        }
    }

    fn evaluate_multidomain_phase_a_windows(
        self,
        ctx: &Stage2WindowCtx<'_>,
        table_cache: &mut Vec<CachedDomainTableEntry>,
        state: &mut MultiDomainEvalState,
    ) -> Vec<PendingMultidomainWindow> {
        let input = ctx.input;
        let (chain, query) = (input.chain, input.query);
        let pre_resolved_3d = input.spine.pre_resolved_3d.as_deref();
        let vep_model = self.vep_model();
        // INV-5: Exact WT queries skip building a throwaway `AdaptiveShallow20` neural landscape in
        // Stage 2; Stage 4 builds strictly one `FullAdaptive` landscape for batch/DMS scoring.
        let preserve_exact_wt_zero_nn = true;
        let segments = ctx.stage1.domain_arch.segments();
        let mut pending_windows: Vec<PendingMultidomainWindow> = Vec::with_capacity(segments.len());
        let precomputed_primary_hits = self.build_precomputed_primary_hits(input);

        // Pre-reduce per-`ClusterId` 3-field policy supremum before Phase A so every `ClusterId`
        // is built once at its final supremum prior to any violation evaluation
        // (`INV-POOL-PASS2-PRE-REDUCE-5`, `INV-POOL-PASS2-LAZY-TOPO-2`).
        let cluster_plans = pre_reduce_multidomain_cluster_plans(
            &SegmentPass2PolicyCtx {
                chain_residues: &chain.residues,
                cargo_residues: input.search_cargo_residues,
                query,
                explicit_parent: input.explicit_parent,
                mature_bounds: ctx.mature_bounds,
                stage1_topology_spans: Some(&ctx.stage1.topology_spans),
                is_primary_chain: input.idx == 0,
            },
            pre_resolved_3d.is_some(),
            segments,
        );

        for (seg_idx, seg) in segments.iter().enumerate() {
            let clamped_map = match ctx.target_core {
                Some(tc) => tc.clamp_domain_map(&seg.residue_map, chain.residues.len()),
                None => seg.residue_map.clone(),
            };
            if clamped_map.is_empty() {
                continue;
            }
            let p3d_opt = seg.is_primary.then_some(pre_resolved_3d).flatten();
            let cache_req = self.build_segment_table_cache_request(
                input,
                seg,
                &cluster_plans,
                pre_resolved_3d,
                precomputed_primary_hits,
            );
            let Some(cache_idx) = self.ensure_domain_table_cached(table_cache, &cache_req) else {
                if let Some(mb) = ctx.mature_bounds
                    && mature_overlap_len(&seg.residue_map, mb) >= MIN_UNCOVERED_DOMAIN_SEGMENT_LEN
                {
                    state.scope_guards.excluded_globular_domain = true;
                }
                continue;
            };
            let entry = &table_cache[cache_idx];
            let effective_core = ctx.target_core.or_else(|| {
                TargetCoreView::full_expressed(ExpressedPolypeptide::from_parsed_chain(chain))
            });
            let win_cols_opt = effective_core.and_then(|tc| {
                self.collect_multidomain_window_fitness_guards(
                    state,
                    tc,
                    &MultidomainWindowEvalInput {
                        chain,
                        mature_bounds: ctx.mature_bounds,
                        cluster_id: seg.hit.cluster_id,
                        residue_map: &clamped_map,
                        is_primary: seg.is_primary,
                        clade_profile: &entry.clade_profile,
                        hoisted: &entry.hoisted,
                        filtered_seqs: query.candidate_seqs,
                        p3d_opt,
                        vetted_contacts: input.spine.vetted_cofactor_contacts.as_ref(),
                        vetted_primary_metal_atom_contacts: input
                            .spine
                            .vetted_primary_metal_atom_contacts
                            .as_ref(),
                        has_explicit_reference_parent: ctx.has_explicit_reference_parent,
                        explicit_parent: input.explicit_parent,
                        vep_model,
                        preserve_exact_wt_zero_nn,
                        intent: query.intent,
                        parent_layer2_ctx: ctx.parent_layer2_ctx.as_ref(),
                        expressed_leader_ctx: ctx.expressed_leader_ctx,
                    },
                )
            });
            pending_windows.push(PendingMultidomainWindow {
                seg_idx,
                cache_idx,
                residue_map: clamped_map,
                win_cols_opt,
            });
        }
        pending_windows
    }

    /// Resolves the explicit parent's primary 3D template for `parent + sequence` mutational
    /// fitness scoring (`INV-W11B-PARENT-TEMPLATE-FITNESS-SSOT-3`), strictly when
    /// `explicit_parent.is_some()` and `explicit_parent.residues != input.chain.residues`
    /// (`0` overhead on unparented or exact-WT audits).
    fn resolve_parent_fitness_3d_template(
        self,
        input: &SingleChainAuditInput<'_>,
        stage1: &ChainBiologyStage1<'_>,
    ) -> Option<std::sync::Arc<PrecomputedCluster3d>> {
        if input.spine.is_parent_anchored_3d {
            return input.spine.pre_resolved_3d.clone();
        }
        let parent = input.explicit_parent?;
        if let crate::dto::ResolvedParentSource::InlineStructure { precomputed_3d, .. } =
            &parent.source
        {
            return Some(std::sync::Arc::clone(precomputed_3d));
        }
        if parent.residues.is_empty() || parent.residues == input.chain.residues {
            return None;
        }
        match &parent.source {
            crate::dto::ResolvedParentSource::P3dTemplate { chain_id, .. } => self
                .load_p3d_chain_as_precomputed(*chain_id)
                .map(std::sync::Arc::new),
            crate::dto::ResolvedParentSource::InlineStructure { precomputed_3d, .. } => {
                Some(std::sync::Arc::clone(precomputed_3d))
            }
            crate::dto::ResolvedParentSource::VaultSequence {
                seq_id, cluster_id, ..
            } => {
                let p3d = self.structure_vault()?;
                let target_cid = (*cluster_id).or_else(|| stage1.domain_arch.primary_cluster_id());
                let exact_anchor = Some(crate::ExactMemberAnchor {
                    seq_id: *seq_id,
                    match_frame: crate::search_seed::ExactMemberMatchFrame::FullLengthVerbatim,
                    scope: crate::search_seed::ExactAnchorClusterScope::InPrimaryCluster,
                });
                let structural_hits = self.resolve_audit_p3d_novelty_hits(
                    p3d,
                    &parent.label,
                    &parent.residues,
                    input.cluster_hits,
                    false,
                );
                self.resolve_primary_3d_template_only(
                    &crate::surface_and_rescue::DualTrackTemplateResolveSpec {
                        header: &parent.label,
                        construct_slice: pvault_core::types::PolypeptideSlice::full_length(
                            &parent.residues,
                        ),
                        sp_override: pvault_core::biophysics::SignalPeptideOverride::Predicted,
                        leading_trim: pvault_query::service::colabfold::NeoNTermTrimProbe::None,
                        target_cid,
                        exact_member_anchor: exact_anchor,
                        structural_hits: &structural_hits,
                        monomer_pref: pvault_query::service::structure3d::MonomerAssemblyPreference::PreferSameSpeciesOrMonomer,
                    },
                )
            }
            crate::dto::ResolvedParentSource::RawSequence { .. } => {
                let p3d = self.structure_vault()?;
                let target_cid = stage1.domain_arch.primary_cluster_id();
                let structural_hits = self.resolve_audit_p3d_novelty_hits(
                    p3d,
                    &parent.label,
                    &parent.residues,
                    input.cluster_hits,
                    false,
                );
                self.resolve_primary_3d_template_only(
                    &crate::surface_and_rescue::DualTrackTemplateResolveSpec {
                        header: &parent.label,
                        construct_slice: pvault_core::types::PolypeptideSlice::full_length(
                            &parent.residues,
                        ),
                        sp_override: pvault_core::biophysics::SignalPeptideOverride::Predicted,
                        leading_trim: pvault_query::service::colabfold::NeoNTermTrimProbe::None,
                        target_cid,
                        exact_member_anchor: None,
                        structural_hits: &structural_hits,
                        monomer_pref: pvault_query::service::structure3d::MonomerAssemblyPreference::PreferSameSpeciesOrMonomer,
                    },
                )
            }
        }
    }

    /// Lazily resolves parent-frame Layer-2 leader & confirmed terminal overhang context strictly
    /// when `input.explicit_parent` has a candidate N-terminal leader truncation (`0 < p_lo <= 100`)
    /// or short `< 30 aa` terminal truncation (`0` overhead on unparented, WT, substitution-only,
    /// and `>= 30 aa` non-leader domain-crop audits; `INV-AUDIT-INTENT-LEADER-OVERHANG-1`,
    /// `INV-AUDIT-OVERHANG-MASK-2`).
    fn resolve_stage2_parent_topology_and_idr(
        self,
        spec: &Stage2ParentTopoSpec<'_>,
    ) -> (
        Option<crate::chain_eval::pvvep::AuditPredictedLeaderSpan>,
        Vec<ConstructSpan1>,
        bool,
        Vec<ConstructSpan1>,
    ) {
        let exact_seq_id = match &spec.parent.source {
            crate::dto::ResolvedParentSource::VaultSequence { seq_id, .. } => Some(*seq_id),
            _ => None,
        };
        let parent_pvtopo = self.topo_model().and_then(|topo_model| {
            let kingdom =
                self.resolve_chain_taxonomic_kingdom(spec.input, &spec.stage1_meta.annotations);
            crate::chain_eval::pvtopo::infer_parent_pvtopo_layer2_in_vault(
                topo_model,
                &spec.parent.residues,
                &crate::chain_eval::pvtopo::VaultPvTopoSpContext {
                    reader: self.reader(),
                    structure_vault: self.structure_vault().map(std::sync::Arc::as_ref),
                    tax_view: self.active_taxonomy_view(),
                    primary_cluster_id: spec.primary_cid,
                    exact_seq_id,
                    universe_mask: self.universe_mask(),
                    primary_3d: spec.p3d_opt,
                },
                &crate::chain_eval::pvtopo::OrganelleTransitGateCtx {
                    taxonomic_kingdom: kingdom,
                    compartment_hints: &spec.stage1_meta.annotations.compartment_hints,
                    experimental_modeled_proj: spec.exp_proj,
                    pfam_domain_spans: spec.pfam_spans,
                },
            )
        });
        let crop_1d = pvault_core::biophysics::compute_soluble_core_crop(
            pvault_core::types::PolypeptideSlice::full_length(&spec.parent.residues),
        );
        let idr_spans: Vec<ConstructSpan1> = crop_1d
            .topology_spans
            .iter()
            .filter(|s| {
                matches!(
                    s.kind,
                    pvault_core::biophysics::TopologySpanKind::LowComplexityIdr
                )
            })
            .map(|s| s.span)
            .collect();
        if let Some(pt) = parent_pvtopo {
            (
                pt.predicted_leader,
                pt.alpha_tm_spans,
                pt.has_beta_omp,
                idr_spans,
            )
        } else {
            let tm_1d = crop_1d
                .topology_spans
                .iter()
                .filter(|s| {
                    matches!(
                        s.kind,
                        pvault_core::biophysics::TopologySpanKind::TransmembraneHelix
                    )
                })
                .map(|s| s.span)
                .collect();
            (None, tm_1d, false, idr_spans)
        }
    }

    fn resolve_stage2_parent_layer2_context(
        self,
        input: &SingleChainAuditInput<'_>,
        stage1: &ChainBiologyStage1<'_>,
        stage1_meta: &Stage1ClusterMetadata,
        target_core: Option<TargetCoreView<'_>>,
        parent_fitness_3d: Option<&PrecomputedCluster3d>,
    ) -> Option<crate::chain_eval::pvvep::AuditIndelLayer2Context> {
        let (parent, mature) = (input.explicit_parent?, target_core?);
        if parent.residues.is_empty()
            || parent.residues == mature.residues()
            || (parent.residues == input.chain.residues
                && mature.bounds_0based().1 == input.chain.residues.len())
        {
            return None;
        }
        let aln = align_query_slice_to_explicit_parent(
            mature.residues(),
            &parent.residues,
            None,
            mature.starts_at_origin(),
        )?;
        let n_trunc = aln.p_lo;
        let c_trunc = parent
            .residues
            .len()
            .saturating_sub(1)
            .saturating_sub(aln.p_hi);
        let needs_layer2 = (n_trunc > 0
            && n_trunc <= crate::chain_eval::pvvep::STAGE2_MAX_LEADER_TRUNCATION_AA)
            || (c_trunc > 0 && c_trunc < STAGE2_SHORT_OVERHANG_RETENTION_CAP_AA);
        if !needs_layer2 {
            return None;
        }
        let p3d_opt = parent_fitness_3d.or(input.spine.pre_resolved_3d.as_deref());
        let (structured_3d_mask, afdb_low_plddt_mask, exp_proj) =
            build_stage2_parent_3d_masks(&parent.residues, p3d_opt);
        let primary_cid = match &parent.source {
            crate::dto::ResolvedParentSource::VaultSequence { cluster_id, .. } => {
                (*cluster_id).or_else(|| stage1.domain_arch.primary_cluster_id())
            }
            _ => stage1.domain_arch.primary_cluster_id(),
        };
        let parent_pdom_opt = self.resolve_parent_pdom_spans_for_stage2(
            &parent.residues,
            &parent.label,
            primary_cid,
            input.cluster_hits,
            input.spine,
        );
        let has_pdom_authority = parent_pdom_opt.is_some();
        let pfam_spans = parent_pdom_opt.unwrap_or_default();
        let (predicted_leader, tm_spans, has_beta_omp, idr_spans) = self
            .resolve_stage2_parent_topology_and_idr(&Stage2ParentTopoSpec {
                input,
                parent,
                stage1_meta,
                primary_cid,
                p3d_opt,
                exp_proj: exp_proj.as_ref(),
                pfam_spans: &pfam_spans,
            });
        let mut ctx = crate::chain_eval::pvvep::AuditIndelLayer2Context::build(
            &crate::chain_eval::pvvep::OverhangMaskBuildInput {
                cargo_len: parent.residues.len(),
                cargo_offset0: 0,
                structured_3d_mask: &structured_3d_mask,
                afdb_low_plddt_mask: &afdb_low_plddt_mask,
                pfam_spans_expressed: &pfam_spans,
                tm_spans_expressed: &tm_spans,
                has_beta_omp,
                idr_spans_expressed: &idr_spans,
                predicted_leader,
            },
        );
        if !has_pdom_authority {
            ctx.confirmed_terminal_overhang.fill(false);
        }
        Some(ctx)
    }

    pub(in crate::chain_eval) fn evaluate_chain_homology_stage2(
        self,
        input: &SingleChainAuditInput<'_>,
        stage1: &ChainBiologyStage1<'_>,
        stage1_meta: Stage1ClusterMetadata,
        vep_cache: &mut crate::chain_eval::pvvep::ChainVepCache,
    ) -> ChainHomologyStage2 {
        if let Some(mismatch) = input.explicit_pin_mismatch {
            return ChainHomologyStage2 {
                anchor: ResolvedClusterAnchor::resolve(ResolvedClusterAnchorSpec {
                    annotations: stage1_meta.annotations,
                    raw_cofactor_hints: stage1_meta.raw_cofactor_hints,
                    clade_outcome: CladeEvalOutcome::UnrelatedExplicitPin(mismatch.clone()),
                    clade_profile: None,
                    aligned_query_cols: None,
                    hoisted_tuple: None,
                    is_explicitly_anchored: is_explicitly_anchored_input(input),
                }),
                fitness_outcome: FitnessEvalOutcome::NotApplicable,
                explicit_parent_glocal_crop: ExplicitParentGlocalCrop::default(),
                domain_evo_cache: Vec::new(),
                parent_fitness_3d: None,
                pinned_seq_id: None,
            };
        }
        let target_core = target_core_view_from_stage1(input.chain, stage1);
        let mature_bounds = target_core_bounds_0based(target_core);
        let expressed_leader_ctx = resolve_stage2_expressed_leader_ctx(input, stage1, target_core);
        let parent_fitness_3d = self.resolve_parent_fitness_3d_template(input, stage1);
        let parent_layer2_ctx = self.resolve_stage2_parent_layer2_context(
            input,
            stage1,
            &stage1_meta,
            target_core,
            parent_fitness_3d.as_deref(),
        );
        let ctx = Stage2WindowCtx {
            input,
            stage1,
            target_core,
            mature_bounds,
            has_explicit_reference_parent: input.query.cluster_selector.is_some(),
            parent_fitness_3d,
            parent_layer2_ctx,
            expressed_leader_ctx,
        };
        if stage1.domain_arch.segments().len() >= 2 && input.query.cluster_selector.is_none() {
            let is_empty_where = input
                .query
                .candidate_seqs
                .is_some_and(roaring::RoaringBitmap::is_empty);
            if !is_empty_where
                && let Some(primary_cid) = stage1.domain_arch.primary_cluster_id()
                && stage1.domain_arch.segments().iter().all(|seg| {
                    crate::chain_eval::biology::ClusterEvolutionaryProvenance::classify_primary_with_homologous_hits(
                        self.reader(),
                        seg.hit.cluster_id,
                        input.cluster_hits,
                    ) == crate::chain_eval::biology::ClusterEvolutionaryProvenance::SyntheticOrEngineered
                })
            {
                return self.build_synthetic_cluster_stage2(
                    &ctx,
                    stage1_meta,
                    primary_cid,
                    self.vep_model(),
                    vep_cache,
                );
            }
            let mature_len = target_core.map_or(0, TargetCoreView::len);
            if let Some(primary_cid) = stage1.domain_arch.primary_cluster_id()
                && let Some((parent_match, centroid_len)) =
                    self.resolve_primary_cluster_parent_match(&ctx, &stage1_meta, primary_cid)
                && parent_match.is_full_length_single_cluster_anchor(centroid_len, mature_len)
            {
                return self.evaluate_single_or_orphan_homology_stage2(
                    &ctx,
                    stage1_meta,
                    Some(parent_match),
                    vep_cache,
                );
            }
            let mut table_cache: Vec<CachedDomainTableEntry> =
                Vec::with_capacity(stage1.domain_arch.segments().len());
            let mut state = MultiDomainEvalState::default();
            let pending_windows =
                self.evaluate_multidomain_phase_a_windows(&ctx, &mut table_cache, &mut state);
            self.finalize_multidomain_windows_phase_b(
                &ctx,
                &table_cache,
                pending_windows,
                &mut state,
                vep_cache,
            );
            return self.finalize_multidomain_state_outcome(
                &ctx,
                stage1_meta,
                mature_len,
                state,
                vep_cache,
            );
        }
        self.evaluate_single_or_orphan_homology_stage2(&ctx, stage1_meta, None, vep_cache)
    }

    pub(crate) fn ensure_domain_table_cached(
        self,
        table_cache: &mut Vec<CachedDomainTableEntry>,
        req: &DomainTableCacheRequest<'_>,
    ) -> Option<usize> {
        let req_use_primary_3d = req.use_primary_3d && req.pre_resolved_3d.is_some();
        let existing_pos = table_cache
            .iter()
            .position(|e| e.cluster_id == req.cluster_id);
        let (target_pass2, target_potts, target_gemme, target_use_3d, target_pin) =
            if let Some(pos) = existing_pos {
                let entry = &table_cache[pos];
                let pin_satisfied =
                    req.pinned_seq_id.is_none() || entry.pinned_seq_id == req.pinned_seq_id;
                if entry.pass2_policy.satisfies(req.pass2_policy)
                    && entry.potts_policy.satisfies(req.potts_policy)
                    && entry.gemme_policy.satisfies(req.gemme_policy)
                    && (!req_use_primary_3d || entry.use_primary_3d)
                    && pin_satisfied
                {
                    return Some(pos);
                }
                (
                    entry.pass2_policy.join(req.pass2_policy),
                    entry.potts_policy.join(req.potts_policy),
                    entry.gemme_policy.join_audit_policy(req.gemme_policy),
                    entry.use_primary_3d || req_use_primary_3d,
                    req.pinned_seq_id.or(entry.pinned_seq_id),
                )
            } else {
                (
                    req.pass2_policy,
                    req.potts_policy,
                    req.gemme_policy,
                    req_use_primary_3d,
                    req.pinned_seq_id,
                )
            };
        let effective_p3d = target_use_3d.then_some(req.pre_resolved_3d).flatten();
        let (prof, h) = self
            .build_hoisted_epistasis_table_with_options(
                req.cluster_id,
                HoistedEpistasisBuildOptions {
                    filtered_seqs: req.query.candidate_seqs,
                    pinned_seq_id: target_pin,
                    max_active_cols: req.query.max_active_cols.clamp(2, 64),
                    top_k: req.query.top_k.clamp(1, 32),
                    precomputed_3d: effective_p3d,
                    potts_policy: target_potts,
                    gemme_policy: target_gemme,
                    pass2_policy: target_pass2,
                    precomputed_primary_hits: req.precomputed_primary_hits,
                },
            )
            .ok()?;
        let new_entry = CachedDomainTableEntry {
            cluster_id: req.cluster_id,
            clade_profile: prof,
            hoisted: h,
            use_primary_3d: effective_p3d.is_some(),
            potts_policy: target_potts,
            gemme_policy: target_gemme,
            pass2_policy: target_pass2,
            pinned_seq_id: target_pin,
        };
        if let Some(pos) = existing_pos {
            table_cache[pos] = new_entry;
            Some(pos)
        } else {
            table_cache.push(new_entry);
            Some(table_cache.len() - 1)
        }
    }
}

struct Vep3dFallbackArgs<'a> {
    target_core: Option<TargetCoreView<'a>>,
    p3d_opt: Option<&'a PrecomputedCluster3d>,
    vep_model: Option<&'a pvault_query::service::MappedPvvepModel>,
    explicit_parent: Option<&'a ResolvedParentChain>,
    preserve_exact_wt_zero_nn: bool,
    intent: pvault_core::biophysics::ConstructCompartmentIntent,
    parent_layer2_ctx: Option<&'a crate::chain_eval::pvvep::AuditIndelLayer2Context>,
    expressed_leader_ctx: ExpressedLeaderContext<'a>,
}

fn maybe_eval_vep_3d_only<S: VaultStorage>(
    args: &Vep3dFallbackArgs<'_>,
    vep_cache: &mut crate::chain_eval::pvvep::ChainVepCache,
) -> Option<FitnessOutcomeWithCrop> {
    let (Some(mature), Some(p3d), Some(model)) = (args.target_core, args.p3d_opt, args.vep_model)
    else {
        return None;
    };
    let mature_start_offset0 = mature.bounds_0based().0;
    crate::chain_eval::pvvep::try_evaluate_pvvep_3d_only_fitness_outcome::<S>(
        &crate::chain_eval::pvvep::Pvvep3dOnlyEvalInput {
            mature_residues: mature.residues(),
            mature_start_offset0,
            p3d,
            vep_model: model,
            explicit_parent: args.explicit_parent,
            preserve_exact_wt_zero_nn: args.preserve_exact_wt_zero_nn,
            intent: args.intent,
            parent_layer2_ctx: args.parent_layer2_ctx,
            expressed_leader: args.expressed_leader_ctx,
        },
        vep_cache,
    )
    .map(|r| FitnessOutcomeWithCrop {
        outcome: r.outcome,
        glocal_crop: r.glocal_crop,
    })
}

fn apply_vep_3d_fallback<S: VaultStorage>(
    msa_fitness_with_crop: FitnessOutcomeWithCrop,
    clade_neff: Option<f32>,
    is_empty_where: bool,
    outside_domain_only: bool,
    fallback: &Vep3dFallbackArgs<'_>,
    vep_cache: &mut crate::chain_eval::pvvep::ChainVepCache,
) -> FitnessOutcomeWithCrop {
    if is_empty_where {
        return msa_fitness_with_crop;
    }
    let msa_fitness = msa_fitness_with_crop.outcome;
    let is_parent_outside = matches!(
        msa_fitness,
        FitnessEvalOutcome::AbstainedParentMutationsOutsideDomain { .. }
    );
    let eligible = if outside_domain_only {
        is_parent_outside
    } else {
        is_parent_outside
            || matches!(
                msa_fitness,
                FitnessEvalOutcome::AbstainedShallowClade { .. }
                    | FitnessEvalOutcome::AbstainedLowIdentity { .. }
                    | FitnessEvalOutcome::AbstainedLowCoverage { .. }
                    | FitnessEvalOutcome::NotApplicable
            )
    };
    if !eligible {
        return FitnessOutcomeWithCrop {
            outcome: msa_fitness,
            glocal_crop: msa_fitness_with_crop.glocal_crop,
        };
    }
    let deep_evo_fallback_reason =
        if clade_neff.is_some_and(|n| n >= crate::surface_and_rescue::CLADE_MIN_NEFF) {
            match &msa_fitness {
                FitnessEvalOutcome::AbstainedLowIdentity {
                    aligned_pct_id,
                    reference,
                } => Some(
                    crate::chain_eval::outcomes::EvoTo3dFallbackReason::LowAlignedIdentity {
                        aligned_pct_id: *aligned_pct_id,
                        ref_label: reference.format_coverage_centroid_label(),
                    },
                ),
                FitnessEvalOutcome::AbstainedLowCoverage {
                    aligned_cov_pct,
                    reference,
                } => Some(
                    crate::chain_eval::outcomes::EvoTo3dFallbackReason::LowAlignedCoverage {
                        aligned_cov_pct: *aligned_cov_pct,
                        ref_label: reference.format_coverage_centroid_label(),
                    },
                ),
                _ => None,
            }
        } else {
            None
        };
    let mut vep_candidate = maybe_eval_vep_3d_only::<S>(fallback, vep_cache);
    if let (
        Some(reason),
        Some(FitnessOutcomeWithCrop {
            outcome:
                FitnessEvalOutcome::Scored {
                    evo_fallback_skip, ..
                },
            ..
        }),
    ) = (deep_evo_fallback_reason, vep_candidate.as_mut())
    {
        *evo_fallback_skip = Some(reason);
    }
    if is_parent_outside {
        vep_candidate
            .filter(|out| out.outcome.scored().is_some())
            .unwrap_or_else(|| FitnessOutcomeWithCrop::no_crop(msa_fitness))
    } else {
        match vep_candidate {
            Some(cand)
                if matches!(
                    cand.outcome,
                    FitnessEvalOutcome::AbstainedLowIdentity { .. }
                ) =>
            {
                if matches!(
                    msa_fitness,
                    FitnessEvalOutcome::NotApplicable
                        | FitnessEvalOutcome::AbstainedShallowClade { .. }
                ) {
                    cand
                } else {
                    FitnessOutcomeWithCrop {
                        outcome: msa_fitness,
                        glocal_crop: msa_fitness_with_crop.glocal_crop,
                    }
                }
            }
            Some(cand) => cand,
            None => FitnessOutcomeWithCrop {
                outcome: msa_fitness,
                glocal_crop: msa_fitness_with_crop.glocal_crop,
            },
        }
    }
}

struct SingleChainCladeResolved<'a, S: VaultStorage> {
    clade_profile: &'a CladeConservationProfile,
    hoisted: &'a HoistedClusterEpistasisTable,
    parent_match: &'a ClusterParentMatch,
    aligned_query_cols: Option<&'a [Option<CentroidCol0>]>,
    centroid_acc: Option<String>,
    fitness_guard: ExplicitFitnessGuard,
    is_empty_where: bool,
    vep_model: Option<&'a pvault_query::service::MappedPvvepModel>,
    vep_msa_ctx: crate::chain_eval::pvvep::PvvepMsaStageCtx<'a, S>,
    preserve_exact_wt_zero_nn: bool,
}

fn compute_single_chain_aligned_and_unaudited_spans(
    residues: &[Residue],
    mature_bounds: Option<(usize, usize)>,
    aligned_query_cols: Option<&[Option<CentroidCol0>]>,
    topology_spans: &[TopologySpanDto],
) -> (Option<ConstructSpan1>, Vec<ConstructSpan1>) {
    let covered_intervals =
        aligned_intervals_from_cols(aligned_query_cols, 0, MIN_UNCOVERED_DOMAIN_SEGMENT_LEN);
    if covered_intervals.is_empty() {
        (None, Vec::new())
    } else {
        compute_aligned_span_and_unaudited_segments_with_topology(
            residues,
            mature_bounds,
            &covered_intervals,
            Some(topology_spans),
        )
    }
}

fn reconcile_single_chain_fitness_with_vep_fallback<S: VaultStorage>(
    ctx: &Stage2WindowCtx<'_>,
    outcome: &CladeEvalOutcome,
    raw_fitness: FitnessOutcomeWithCrop,
    vep_model: Option<&pvault_query::service::MappedPvvepModel>,
    preserve_exact_wt_zero_nn: bool,
    defects: &[InternalConservationDefect],
    vep_cache: &mut crate::chain_eval::pvvep::ChainVepCache,
) -> FitnessOutcomeWithCrop {
    let input = ctx.input;
    let msa_fitness = outcome.reconcile_msa_fitness(raw_fitness.outcome);
    let msa_fitness_with_crop = FitnessOutcomeWithCrop {
        glocal_crop: if msa_fitness.scored().is_some() {
            raw_fitness.glocal_crop
        } else {
            ExplicitParentGlocalCrop::default()
        },
        outcome: msa_fitness,
    };
    let vep_fallback_args = Vep3dFallbackArgs {
        target_core: ctx.target_core,
        p3d_opt: ctx.fitness_3d_opt(),
        vep_model,
        explicit_parent: input.explicit_parent,
        preserve_exact_wt_zero_nn,
        intent: input.query.intent,
        parent_layer2_ctx: ctx.parent_layer2_ctx.as_ref(),
        expressed_leader_ctx: ctx.expressed_leader_ctx,
    };
    let mut final_fitness = apply_vep_3d_fallback::<S>(
        msa_fitness_with_crop,
        outcome.neff(),
        matches!(outcome, CladeEvalOutcome::EmptyWhereFilter),
        false,
        &vep_fallback_args,
        vep_cache,
    );
    apply_clade_violation_cap_to_fitness_outcome(&mut final_fitness.outcome, defects);
    final_fitness
}

fn build_single_chain_clade_outcome<S: VaultStorage>(
    ctx: &Stage2WindowCtx<'_>,
    resolved: SingleChainCladeResolved<'_, S>,
    defects: &[InternalConservationDefect],
    vep_cache: &mut crate::chain_eval::pvvep::ChainVepCache,
) -> (CladeEvalOutcome, FitnessOutcomeWithCrop) {
    if resolved.is_empty_where {
        return (
            CladeEvalOutcome::EmptyWhereFilter,
            FitnessOutcomeWithCrop::no_crop(FitnessEvalOutcome::NotApplicable),
        );
    }
    let input = ctx.input;
    let p3d_opt = ctx.fitness_3d_opt();
    let raw_aligned_clade_cols = resolved
        .aligned_query_cols
        .map_or(0, |cols| cols.iter().filter(|c| c.is_some()).count());
    let (exact_cnt, denom_cnt) = compute_window_aligned_identity_counts(
        &input.chain.residues,
        &resolved.hoisted.centroid_residues,
        resolved.aligned_query_cols,
    );
    let aligned_pct_id = aligned_identity_pct_from_counts(exact_cnt, denom_cnt);
    let full_chain_map = DomainResidueMap::contiguous(0, input.chain.residues.len());
    let (mature_aligned_cols, scored_span) = ctx.mature_bounds.map_or((0, None), |mb| {
        resolve_mature_scored_span_and_count_with_centroid(
            resolved.aligned_query_cols,
            &full_chain_map,
            &input.chain.residues,
            &resolved.hoisted.centroid_residues,
            mb,
            mb.1.saturating_sub(mb.0),
        )
    });
    let aligned_clade_cols = raw_aligned_clade_cols.max(mature_aligned_cols);
    let (aligned_span_val, unaudited_val) = compute_single_chain_aligned_and_unaudited_spans(
        &input.chain.residues,
        ctx.mature_bounds,
        resolved.aligned_query_cols,
        &ctx.stage1.topology_spans,
    );
    let has_well_covered_annotated_domain = resolved.aligned_query_cols.is_some_and(|cols| {
        let single = [(DomainResidueMap::contiguous(0, cols.len()), cols)];
        has_well_covered_annotated_domain(&ctx.stage1.domain_arch, ctx.mature_bounds, &single)
    });
    let vep_model = resolved.vep_model;
    let preserve_exact_wt_zero_nn = resolved.preserve_exact_wt_zero_nn;
    let raw_fitness = resolve_single_chain_fitness_outcome(
        &SingleChainFitnessInput {
            chain_residues: &input.chain.residues,
            mature_view: ctx.target_core,
            mature_aligned_cols,
            scored_span,
            aligned_query_cols: resolved.aligned_query_cols,
            unaudited_segments: &unaudited_val,
            has_well_covered_annotated_domain,
            clade_profile: resolved.clade_profile,
            hoisted: resolved.hoisted,
            p3d_opt,
            parent_match: resolved.parent_match,
            explicit_parent: input.explicit_parent,
            centroid_acc: resolved.centroid_acc.clone(),
            defects,
            fitness_guard: resolved.fitness_guard,
            vep_model,
            vep_msa_ctx: resolved.vep_msa_ctx,
            preserve_exact_wt_zero_nn,
            intent: input.query.intent,
            parent_layer2_ctx: ctx.parent_layer2_ctx.as_ref(),
            expressed_leader_ctx: ctx.expressed_leader_ctx,
        },
        vep_cache,
    );
    let mut outcome = CladeEvalOutcome::from_alignment(
        CladeAlignmentStats {
            aligned_cols: aligned_clade_cols,
            aligned_pct_id,
            cluster_homologs: usize::try_from(resolved.clade_profile.total_cluster_seqs)
                .unwrap_or(usize::MAX),
            aligned_homologs: usize::try_from(resolved.clade_profile.matched_seq_count)
                .unwrap_or(usize::MAX),
            aligned_neff: resolved.clade_profile.neff,
        },
        defects,
    );
    attach_clade_span_metadata(&mut outcome, aligned_span_val, unaudited_val);
    let final_fitness = reconcile_single_chain_fitness_with_vep_fallback::<S>(
        ctx,
        &outcome,
        raw_fitness,
        vep_model,
        preserve_exact_wt_zero_nn,
        defects,
        vep_cache,
    );
    (outcome, final_fitness)
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    fn resolve_primary_cluster_parent_match(
        self,
        ctx: &Stage2WindowCtx<'_>,
        stage1_meta: &Stage1ClusterMetadata,
        cid: ClusterId,
    ) -> Option<(ClusterParentMatch, usize)> {
        let input = ctx.input;
        if input
            .query
            .candidate_seqs
            .is_some_and(roaring::RoaringBitmap::is_empty)
        {
            return None;
        }
        let centroid = self.reader().unpack_centroid_profile(cid).ok()?;
        let mature_slice = ctx
            .target_core
            .map_or(input.chain.residues.as_slice(), TargetCoreView::residues);
        let mature_starts_at_pos0 = ctx.target_core.is_none_or(TargetCoreView::starts_at_origin);
        let hinted_member_sid = input
            .seeded_unique_member_sid
            .or_else(|| stage1_meta.annotations.matched_seq_id.and_then(SeqId::new));
        let parent_match = self.resolve_cluster_parent_match(&ClusterParentMatchSpec {
            cid,
            centroid: &centroid.residues,
            mature_residues: mature_slice,
            full_residues: &input.chain.residues,
            exact_member_anchor: input.exact_member_anchor,
            hinted_member_sid,
            filtered_seqs: input.query.candidate_seqs,
            starts_at_expressed_pos0: mature_starts_at_pos0,
            is_user_explicit_pin: input.cluster_pin.is_user_explicit(),
            n_p1_prime_scar: input.n_p1_prime_scar,
        });
        Some((parent_match, centroid.residues.len()))
    }

    fn collect_single_chain_fitness_guards_for_parent(
        self,
        ctx: &Stage2WindowCtx<'_>,
        cid: ClusterId,
        centroid_residues: &[Residue],
        clade_profile: &CladeConservationProfile,
        parent_match: &ClusterParentMatch,
    ) -> (
        Vec<InternalConservationDefect>,
        Option<Vec<Option<CentroidCol0>>>,
    ) {
        let input = ctx.input;
        let chain = input.chain;
        let mature_slice = ctx
            .target_core
            .map_or(chain.residues.as_slice(), TargetCoreView::residues);
        let is_exact_vault_member = parent_match.is_exact()
            || (input.query.candidate_seqs.is_none()
                && mature_slice.len() != chain.residues.len()
                && self
                    .reader()
                    .is_exact_cluster_member(cid, centroid_residues, &chain.residues));
        let eff_target_core = ctx.target_core.or_else(|| {
            TargetCoreView::full_expressed(ExpressedPolypeptide::from_parsed_chain(chain))
        });
        let excised_parent_leader_end0 =
            input
                .explicit_parent
                .zip(eff_target_core)
                .and_then(|(parent, tc)| {
                    let aln = align_query_slice_to_explicit_parent(
                        tc.residues(),
                        &parent.residues,
                        None,
                        tc.starts_at_origin(),
                    )?;
                    crate::chain_eval::pvvep::stage2_excised_leader_end0(
                        aln.p_lo,
                        ctx.parent_layer2_ctx
                            .as_ref()
                            .and_then(|c| c.predicted_leader),
                    )
                });
        let cytosolic_exempt_leader_end0 = if input.query.intent
            == pvault_core::biophysics::ConstructCompartmentIntent::Cytosolic
        {
            excised_parent_leader_end0.unwrap_or(0)
        } else {
            0
        };
        eff_target_core.map_or_else(
            || (Vec::new(), None),
            |tc| {
                Self::collect_clustered_single_chain_fitness_guards(
                    &super::fitness_guards::ClusteredSingleChainGuardInput {
                        input,
                        target_core: tc,
                        centroid_residues,
                        clade_profile,
                        parent_match,
                        is_exact_vault_member,
                        explicit_cluster_selector: ctx.has_explicit_reference_parent,
                        cytosolic_exempt_leader_end0,
                        excised_parent_leader_end0,
                        expressed_leader_ctx: ctx.expressed_leader_ctx,
                    },
                )
            },
        )
    }

    fn resolve_single_cluster_pinned_seq_id(
        self,
        input: &SingleChainAuditInput<'_>,
        stage1_meta: &Stage1ClusterMetadata,
        cid: ClusterId,
        parent_match: Option<&ClusterParentMatch>,
    ) -> Option<SeqId> {
        let view = self.reader().index_view();
        let allowed = |sid: SeqId| {
            input
                .query
                .candidate_seqs
                .is_none_or(|bm| bm.contains(sid.get()))
        };
        parent_match
            .and_then(ClusterParentMatch::pinned_seq_id_in_cluster)
            .filter(|&sid| allowed(sid))
            .or_else(|| {
                input.exact_member_anchor.and_then(|a| {
                    (allowed(a.seq_id) && view.cluster_id_for_seq(a.seq_id) == Some(cid))
                        .then_some(a.seq_id)
                })
            })
            .or_else(|| {
                stage1_meta
                    .annotations
                    .matched_seq_id
                    .and_then(SeqId::new)
                    .filter(|&sid| allowed(sid) && view.cluster_id_for_seq(sid) == Some(cid))
            })
    }

    fn build_no_cluster_stage2(
        ctx: &Stage2WindowCtx<'_>,
        stage1_meta: Stage1ClusterMetadata,
        is_empty_where: bool,
        vep_model: Option<&pvault_query::service::MappedPvvepModel>,
        vep_cache: &mut crate::chain_eval::pvvep::ChainVepCache,
    ) -> ChainHomologyStage2 {
        let input = ctx.input;
        let preserve_exact_wt_zero_nn = true;
        let fitness = if is_empty_where {
            FitnessOutcomeWithCrop::no_crop(FitnessEvalOutcome::NotApplicable)
        } else {
            maybe_eval_vep_3d_only::<S>(
                &Vep3dFallbackArgs {
                    target_core: ctx.target_core,
                    p3d_opt: ctx.fitness_3d_opt(),
                    vep_model,
                    explicit_parent: input.explicit_parent,
                    preserve_exact_wt_zero_nn,
                    intent: input.query.intent,
                    parent_layer2_ctx: ctx.parent_layer2_ctx.as_ref(),
                    expressed_leader_ctx: ctx.expressed_leader_ctx,
                },
                vep_cache,
            )
            .unwrap_or_else(|| FitnessOutcomeWithCrop::no_crop(FitnessEvalOutcome::NotApplicable))
        };
        let clade_outcome = if is_empty_where {
            CladeEvalOutcome::EmptyWhereFilter
        } else {
            CladeEvalOutcome::NoCluster
        };
        ChainHomologyStage2 {
            anchor: ResolvedClusterAnchor::resolve(ResolvedClusterAnchorSpec {
                annotations: stage1_meta.annotations,
                raw_cofactor_hints: stage1_meta.raw_cofactor_hints,
                clade_outcome,
                clade_profile: None,
                aligned_query_cols: None,
                hoisted_tuple: None,
                is_explicitly_anchored: is_explicitly_anchored_input(input),
            }),
            fitness_outcome: fitness.outcome,
            explicit_parent_glocal_crop: fitness.glocal_crop,
            domain_evo_cache: Vec::new(),
            parent_fitness_3d: ctx.parent_fitness_3d.clone(),
            pinned_seq_id: None,
        }
    }

    /// Constructs a request-scoped [`PrecomputedPrimarySearchHits`] view for Stage-1 Pass-1 reuse
    /// strictly when `input` carries [`crate::search_seed::Stage1Pass1ReuseProvenance::PureFullQueryPass1`],
    /// is unpinned, has non-empty hits, and evaluates the verbatim search-cargo sequence
    /// (`INV-LANE7-STAGE1-REUSE-1`).
    fn build_precomputed_primary_hits<'a>(
        self,
        input: &'a SingleChainAuditInput<'a>,
    ) -> Option<PrecomputedPrimarySearchHits<'a>> {
        if input.pass1_reuse_provenance
            != crate::search_seed::Stage1Pass1ReuseProvenance::PureFullQueryPass1
            || input.cluster_pin.is_pinned()
            || input.cluster_hits.is_empty()
            || input.chain.residues.as_slice() != input.search_cargo_residues
        {
            return None;
        }
        Some(PrecomputedPrimarySearchHits {
            vault_fingerprint: VaultIdentityFingerprint::from_reader(self.reader()),
            query_residues: input.chain.residues.as_slice(),
            hits: input.cluster_hits,
            filtered_seqs: input.query.candidate_seqs,
        })
    }

    fn build_synthetic_cluster_stage2(
        self,
        ctx: &Stage2WindowCtx<'_>,
        stage1_meta: Stage1ClusterMetadata,
        primary_cid: ClusterId,
        vep_model: Option<&pvault_query::service::MappedPvvepModel>,
        vep_cache: &mut crate::chain_eval::pvvep::ChainVepCache,
    ) -> ChainHomologyStage2 {
        let input = ctx.input;
        let preserve_exact_wt_zero_nn = true;
        let cluster_homologs = self
            .reader()
            .index_view()
            .cluster_seq_id_range(primary_cid)
            .len();
        let aligned_pct_id = input
            .cluster_hits
            .iter()
            .find(|h| h.cluster_id == primary_cid)
            .map_or(100.0, |h| f32::from(h.pct_id_to_query));
        let clade_outcome = CladeEvalOutcome::ShallowClade {
            cluster_homologs,
            neff: 1.0,
            aligned_pct_id,
            reason: ShallowCladeReason::SyntheticOrEngineeredCluster,
        };
        let is_explicit_anchor =
            input.explicit_parent.is_some() || ctx.has_explicit_reference_parent;
        let raw_fitness = if is_explicit_anchor {
            FitnessEvalOutcome::AbstainedShallowClade {
                neff: 1.0,
                aligned_pct_id,
                reason: ShallowCladeReason::SyntheticOrEngineeredCluster,
            }
        } else {
            FitnessEvalOutcome::AbstainedUnanchored
        };
        let fitness = apply_vep_3d_fallback::<S>(
            FitnessOutcomeWithCrop::no_crop(raw_fitness),
            clade_outcome.neff(),
            false,
            false,
            &Vep3dFallbackArgs {
                target_core: ctx.target_core,
                p3d_opt: ctx.fitness_3d_opt(),
                vep_model,
                explicit_parent: input.explicit_parent,
                preserve_exact_wt_zero_nn,
                intent: input.query.intent,
                parent_layer2_ctx: ctx.parent_layer2_ctx.as_ref(),
                expressed_leader_ctx: ctx.expressed_leader_ctx,
            },
            vep_cache,
        );
        ChainHomologyStage2 {
            anchor: ResolvedClusterAnchor::resolve(ResolvedClusterAnchorSpec {
                annotations: stage1_meta.annotations,
                raw_cofactor_hints: stage1_meta.raw_cofactor_hints,
                clade_outcome,
                clade_profile: None,
                aligned_query_cols: None,
                hoisted_tuple: None,
                is_explicitly_anchored: is_explicitly_anchored_input(input),
            }),
            fitness_outcome: fitness.outcome,
            explicit_parent_glocal_crop: fitness.glocal_crop,
            domain_evo_cache: Vec::new(),
            parent_fitness_3d: ctx.parent_fitness_3d.clone(),
            pinned_seq_id: None,
        }
    }

    fn synthetic_primary_cluster_short_circuit(
        self,
        is_empty_where: bool,
        ctx: &Stage2WindowCtx<'_>,
    ) -> Option<ClusterId> {
        if is_empty_where {
            return None;
        }
        let primary_cid = ctx.stage1.domain_arch.primary_cluster_id()?;
        let prov =
            crate::chain_eval::biology::ClusterEvolutionaryProvenance::classify_primary_with_homologous_hits(
                self.reader(),
                primary_cid,
                ctx.input.cluster_hits,
            );
        (prov == crate::chain_eval::biology::ClusterEvolutionaryProvenance::SyntheticOrEngineered)
            .then_some(primary_cid)
    }

    fn load_single_primary_cluster_epistasis(
        self,
        ctx: &Stage2WindowCtx<'_>,
        stage1_meta: &Stage1ClusterMetadata,
        pre_resolved_parent: Option<ClusterParentMatch>,
    ) -> Option<(
        ClusterId,
        CladeConservationProfile,
        HoistedClusterEpistasisTable,
        Option<ClusterParentMatch>,
    )> {
        let input = ctx.input;
        let query = input.query;
        let cid = ctx.stage1.domain_arch.primary_cluster_id()?;
        let parent_match = pre_resolved_parent.or_else(|| {
            self.resolve_primary_cluster_parent_match(ctx, stage1_meta, cid)
                .map(|(pm, _)| pm)
        });
        let pinned_seq_id = self.resolve_single_cluster_pinned_seq_id(
            input,
            stage1_meta,
            cid,
            parent_match.as_ref(),
        );
        let max_active_cols = query.max_active_cols.clamp(2, 64);
        let top_k = query.top_k.clamp(1, 32);
        let potts_policy = initial_potts_solve_policy(query, true);
        let gemme_policy = resolve_audit_gemme_build_policy(
            query,
            input.explicit_parent,
            HoistedStage4HandoffRole::from_positions(input.idx == 0, true),
        );
        let is_explicit_pin =
            query.cluster_selector.is_some() || input.cluster_pin.is_user_explicit();
        if is_explicit_pin {
            return self
                .load_pinned_single_cluster_epistasis(
                    cid,
                    &PinnedClusterEpistasisSpec {
                        filtered_seqs: query.candidate_seqs,
                        pinned_seq_id,
                        max_active_cols,
                        top_k,
                        precomputed_3d: ctx.fitness_3d_opt(),
                        potts_policy,
                        gemme_policy,
                    },
                )
                .map(|(clade_profile, hoisted)| (cid, clade_profile, hoisted, parent_match));
        }
        self.build_hoisted_epistasis_table_with_options(
            cid,
            HoistedEpistasisBuildOptions {
                filtered_seqs: query.candidate_seqs,
                pinned_seq_id,
                max_active_cols,
                top_k,
                precomputed_3d: ctx.fitness_3d_opt(),
                potts_policy,
                gemme_policy,
                pass2_policy: initial_primary_pool_pass2_policy(
                    query,
                    input.explicit_parent,
                    input.search_cargo_residues,
                ),
                precomputed_primary_hits: self.build_precomputed_primary_hits(input),
            },
        )
        .ok()
        .map(|(clade_profile, hoisted)| (cid, clade_profile, hoisted, parent_match))
    }

    /// Strict single-cluster epistasis builder invoked when `cluster=` is explicitly pinned
    /// (`INV-F2-EXPLICIT-CLUSTER-PIN-1`): bypasses shallow-cluster multi-cluster pooling while
    /// executing identical 3D contact gating (`apply_3d_contact_gating_or_fallback`), APC
    /// background initialization (`ApcMiInitMode::ComputeIfDeep`), and `top_k` truncation.
    fn load_pinned_single_cluster_epistasis(
        self,
        cid: ClusterId,
        spec: &PinnedClusterEpistasisSpec<'_>,
    ) -> Option<(CladeConservationProfile, HoistedClusterEpistasisTable)> {
        let scoped_filter =
            crate::chain_eval::pvvep::PvvepMsaStageCtx::<S>::intersect_filtered_seqs(
                spec.filtered_seqs,
                self.universe_mask(),
            );
        let reader = self.reader();
        let clade = reader
            .compute_filtered_column_profile(cid, scoped_filter.as_deref())
            .ok()?;
        let has_any_3d = spec.precomputed_3d.is_some() || self.structure_vault().is_some();
        let candidate_top_k = if has_any_3d {
            spec.top_k.saturating_mul(8).max(64)
        } else {
            spec.top_k
        };
        let mut hoisted = reader
            .build_hoisted_epistasis_table_with_policies(
                HoistedTableBuildSpec {
                    cluster_id: cid,
                    clade_profile: &clade,
                    filtered_seqs: scoped_filter.as_deref(),
                    pinned_seq_id: spec.pinned_seq_id,
                    epistasis_report: None,
                    max_active_cols: spec.max_active_cols,
                    top_k: candidate_top_k,
                    apc_init: ApcMiInitMode::ComputeIfDeep,
                },
                HoistedTableBuildPolicies {
                    potts_scope: PottsColumnScope::FullOccupancyFiltered,
                    potts_policy: spec.potts_policy,
                    gemme_policy: spec.gemme_policy,
                },
            )
            .ok()?;
        let ca_coords = spec
            .precomputed_3d
            .and_then(|p3d| project_3d_ca_coords_onto_centroid(p3d, &hoisted.centroid_residues))
            .or_else(|| {
                self.structure_vault().and_then(|p3d| {
                    resolve_aligned_ca_coords_from_p3d(p3d, &hoisted.centroid_residues)
                })
            });
        if let Some(ca_coords) = ca_coords {
            annotate_coupling_3d_distances_local(&mut hoisted.epistasis_report, &ca_coords);
            pvault_query::service::VaultService::<S>::apply_3d_contact_gating_or_fallback(
                &mut hoisted,
                &ca_coords,
            );
        }
        hoisted.epistasis_report.top_couplings.truncate(spec.top_k);
        Some((clade, hoisted))
    }

    fn build_single_cluster_vep_msa_ctx<'a>(
        &'a self,
        input: &'a SingleChainAuditInput<'a>,
        cid: ClusterId,
        pinned_seq_id: Option<pvault_core::types::SeqId>,
    ) -> crate::chain_eval::pvvep::PvvepMsaStageCtx<'a, S> {
        let is_explicit_pin =
            input.query.cluster_selector.is_some() || input.cluster_pin.is_user_explicit();
        crate::chain_eval::pvvep::PvvepMsaStageCtx {
            reader: self.reader(),
            env_vaults: if is_explicit_pin {
                &[]
            } else {
                self.env_vaults()
            },
            primary_cluster_id: Some(cid),
            filtered_seqs: crate::chain_eval::pvvep::PvvepMsaStageCtx::<S>::intersect_filtered_seqs(
                input.query.candidate_seqs,
                self.universe_mask(),
            ),
            pinned_seq_id,
            pass2_policy: if is_explicit_pin {
                EpistasisPoolPass2Policy::Pass1Only
            } else {
                initial_primary_pool_pass2_policy(
                    input.query,
                    input.explicit_parent,
                    input.search_cargo_residues,
                )
            },
            precomputed_primary_hits: if is_explicit_pin {
                None
            } else {
                self.build_precomputed_primary_hits(input)
            },
            pool_scope: if is_explicit_pin {
                crate::chain_eval::pvvep::MsaPoolScope::PinnedSingleCluster
            } else {
                crate::chain_eval::pvvep::MsaPoolScope::MultiClusterPooled
            },
        }
    }

    fn build_single_cluster_fitness_guard(
        ctx: &Stage2WindowCtx<'_>,
        defects: &[InternalConservationDefect],
    ) -> ExplicitFitnessGuard {
        let explicit_anchor =
            ctx.has_explicit_reference_parent || ctx.input.explicit_parent.is_some();
        ExplicitFitnessGuard::from_defects(explicit_anchor, defects)
    }

    fn evaluate_single_or_orphan_homology_stage2(
        self,
        ctx: &Stage2WindowCtx<'_>,
        stage1_meta: Stage1ClusterMetadata,
        pre_resolved_parent: Option<ClusterParentMatch>,
        vep_cache: &mut crate::chain_eval::pvvep::ChainVepCache,
    ) -> ChainHomologyStage2 {
        let input = ctx.input;
        let vep_model = self.vep_model();
        let preserve_exact_wt_zero_nn = true;
        let is_empty_where = input
            .query
            .candidate_seqs
            .is_some_and(roaring::RoaringBitmap::is_empty);
        if let Some(primary_cid) = self.synthetic_primary_cluster_short_circuit(is_empty_where, ctx)
        {
            return self.build_synthetic_cluster_stage2(
                ctx,
                stage1_meta,
                primary_cid,
                vep_model,
                vep_cache,
            );
        }
        let Some((cid, clade_profile, hoisted, parent_opt)) =
            self.load_single_primary_cluster_epistasis(ctx, &stage1_meta, pre_resolved_parent)
        else {
            return Self::build_no_cluster_stage2(
                ctx,
                stage1_meta,
                is_empty_where,
                vep_model,
                vep_cache,
            );
        };
        let parent_match = parent_opt.unwrap_or(ClusterParentMatch::CentroidOnly { pct_id: 0.0 });
        let (defects, aligned_query_cols) = self.collect_single_chain_fitness_guards_for_parent(
            ctx,
            cid,
            &hoisted.centroid_residues,
            &clade_profile,
            &parent_match,
        );
        let fitness_guard = Self::build_single_cluster_fitness_guard(ctx, &defects);
        let pinned_seq_id = self.resolve_single_cluster_pinned_seq_id(
            input,
            &stage1_meta,
            cid,
            Some(&parent_match),
        );
        let vep_msa_ctx = self.build_single_cluster_vep_msa_ctx(input, cid, pinned_seq_id);
        let (clade_outcome, fitness) = build_single_chain_clade_outcome(
            ctx,
            SingleChainCladeResolved {
                clade_profile: &clade_profile,
                hoisted: &hoisted,
                parent_match: &parent_match,
                aligned_query_cols: aligned_query_cols.as_deref(),
                centroid_acc: self
                    .lookup_allowed_cluster_centroid_accession(cid, input.query.candidate_seqs),
                fitness_guard,
                is_empty_where,
                vep_model,
                vep_msa_ctx,
                preserve_exact_wt_zero_nn,
            },
            &defects,
            vep_cache,
        );
        let gating = hoisted.gating_mode;
        let ep_rep = finalize_chain_epistasis_report(
            &clade_profile,
            &hoisted,
            aligned_query_cols.as_deref(),
        );
        ChainHomologyStage2 {
            anchor: ResolvedClusterAnchor::resolve(ResolvedClusterAnchorSpec {
                annotations: stage1_meta.annotations,
                raw_cofactor_hints: stage1_meta.raw_cofactor_hints,
                clade_outcome,
                clade_profile: Some(clade_profile),
                aligned_query_cols,
                hoisted_tuple: Some((gating, ep_rep, hoisted)),
                is_explicitly_anchored: is_explicitly_anchored_input(input),
            }),
            fitness_outcome: fitness.outcome,
            explicit_parent_glocal_crop: fitness.glocal_crop,
            domain_evo_cache: Vec::new(),
            parent_fitness_3d: ctx.parent_fitness_3d.clone(),
            pinned_seq_id,
        }
    }
}

struct PinnedClusterEpistasisSpec<'a> {
    filtered_seqs: Option<&'a roaring::RoaringBitmap>,
    pinned_seq_id: Option<SeqId>,
    max_active_cols: usize,
    top_k: usize,
    precomputed_3d: Option<&'a PrecomputedCluster3d>,
    potts_policy: PottsSolvePolicy,
    gemme_policy: GemmeBuildPolicy,
}

/// Projects raw 3D chain $C_\alpha$ coordinates onto `centroid_residues` using the exact SSOT
/// `>= 12.min(centroid_len)` aligned-pair admission rule from `pvault-query`
/// (`INV-F2-EXPLICIT-CLUSTER-PIN-1`, `INV-F2-CONTACT3D-PROVENANCE-3`).
pub(crate) fn project_raw_chain_ca_coords_onto_centroid(
    chain_residues: &[Residue],
    atoms0: &[pvault_3d::nerf::BackboneResidueAtoms],
    centroid_residues: &[Residue],
) -> Option<Vec<Option<[f32; 3]>>> {
    if chain_residues.is_empty()
        || centroid_residues.is_empty()
        || chain_residues.len() != atoms0.len()
    {
        return None;
    }
    let proj = pvault_core::types::FrameProjection::<
        pvault_core::types::Construct,
        pvault_core::types::Canonical,
    >::build(chain_residues, centroid_residues);
    if proj.aligned_pair_count() < 12.min(centroid_residues.len()) {
        return None;
    }
    let mut coords = vec![None; centroid_residues.len()];
    let mut finite_count = 0usize;
    for (a_idx, atom) in atoms0.iter().enumerate() {
        let Some(q0) = pvault_core::types::ConstructPos0::try_from_usize(a_idx) else {
            continue;
        };
        if let Some(c0) = proj.project_0based(q0)
            && atom.ca.iter().all(|v| v.is_finite())
        {
            let ci = c0.as_usize();
            if let Some(slot) = coords.get_mut(ci) {
                *slot = Some(atom.ca);
                finite_count += 1;
            }
        }
    }
    (finite_count >= 12.min(centroid_residues.len())).then_some(coords)
}

/// Projects `p3d`'s $C_\alpha$ coordinates onto `centroid_residues` using the exact SSOT
/// `>= 12.min(centroid_len)` aligned-pair admission rule from `pvault-query`
/// (`INV-F2-EXPLICIT-CLUSTER-PIN-1`, `INV-F2-CONTACT3D-PROVENANCE-3`).
pub(crate) fn project_3d_ca_coords_onto_centroid(
    p3d: &PrecomputedCluster3d,
    centroid_residues: &[Residue],
) -> Option<Vec<Option<[f32; 3]>>> {
    project_raw_chain_ca_coords_onto_centroid(
        p3d.active_3d_residues(),
        &p3d.atoms0,
        centroid_residues,
    )
}

/// Returns `true` iff `p3d` satisfies the exact frozen `pvault-query` 3D contact-gating admission
/// predicate on `centroid_residues` (`>= 12.min(L)` aligned $C_\alpha$ pairs AND non-empty
/// `HoistedColumn3dContacts::from_ca_coords` neighbors; `INV-F2-CONTACT3D-PROVENANCE-3`).
#[must_use]
pub(crate) fn construct_template_supports_contact3d_gating(
    p3d: &PrecomputedCluster3d,
    centroid_residues: &[Residue],
) -> bool {
    let Some(ca_coords) = project_3d_ca_coords_onto_centroid(p3d, centroid_residues) else {
        return false;
    };
    !HoistedColumn3dContacts::from_ca_coords(&ca_coords, DEFAULT_EPISTASIS_CONTACT_CUTOFF_A)
        .neighbors
        .is_empty()
}

fn annotate_coupling_3d_distances_local(
    report: &mut ColumnEpistasisReport,
    ca_coords: &[Option<[f32; 3]>],
) {
    let frame = report.coordinate_frame;
    for c in &mut report.top_couplings {
        let Some((ci0, cj0)) = c
            .col_i
            .as_centroid_col0(frame)
            .zip(c.col_j.as_centroid_col0(frame))
        else {
            continue;
        };
        if let (Some(Some(ai)), Some(Some(aj))) =
            (ca_coords.get(ci0.as_usize()), ca_coords.get(cj0.as_usize()))
        {
            let dx = ai[0] - aj[0];
            let dy = ai[1] - aj[1];
            let dz = ai[2] - aj[2];
            let dist = dx.mul_add(dx, dy.mul_add(dy, dz * dz)).sqrt();
            c.distance_angstroms = Some((dist * 100.0).round() / 100.0);
        }
    }
}

struct Stage2ParentTopoSpec<'a> {
    input: &'a SingleChainAuditInput<'a>,
    parent: &'a ResolvedParentChain,
    stage1_meta: &'a Stage1ClusterMetadata,
    primary_cid: Option<ClusterId>,
    p3d_opt: Option<&'a PrecomputedCluster3d>,
    exp_proj: Option<&'a crate::projection::AtomConstructProjection>,
    pfam_spans: &'a [ConstructSpan1],
}

/// Builds parent-frame `(structured_3d_mask, afdb_low_plddt_mask, exp_proj)` from a single
/// `PrecomputedCluster3d` template for Stage-2 explicit-parent Layer-2 masking
/// (`INV-AUDIT-OVERHANG-MASK-2`). Experimental structures mark all mapped atoms structured;
/// AFDB predicted models mark `pLDDT >= 70` structured and `pLDDT < 70` as `afdb_low_plddt`.
fn build_stage2_parent_3d_masks(
    parent_residues: &[Residue],
    p3d_opt: Option<&PrecomputedCluster3d>,
) -> (
    Vec<bool>,
    Vec<bool>,
    Option<crate::projection::AtomConstructProjection>,
) {
    const AFDB_STRUCTURED_MIN_PLDDT: u8 = 70;
    let len = parent_residues.len();
    let mut structured = vec![false; len];
    let mut afdb_low_plddt = vec![false; len];
    let Some(p3d) = p3d_opt else {
        return (structured, afdb_low_plddt, None);
    };
    let proj = crate::projection::AtomConstructProjection::<pvault_core::types::Construct>::build(
        p3d,
        parent_residues,
    );
    let is_experimental = p3d
        .resolved_3d
        .structure_source
        .is_some_and(pvault_core::types::StructureSource::is_experimental);
    let quality = p3d.quality_track();
    for p0 in 0..len {
        let Some(a_idx) = proj.construct_to_atom_usize(p0) else {
            continue;
        };
        if is_experimental {
            structured[p0] = true;
        } else if let Some(plddt) = quality.decoded_predicted_plddt_at(a_idx) {
            if plddt >= AFDB_STRUCTURED_MIN_PLDDT {
                structured[p0] = true;
            } else {
                afdb_low_plddt[p0] = true;
            }
        } else {
            structured[p0] = true;
        }
    }
    let exp_proj = is_experimental.then_some(proj);
    (structured, afdb_low_plddt, exp_proj)
}

#[cfg(test)]
#[path = "stage2_eval_tests.rs"]
mod tests;
