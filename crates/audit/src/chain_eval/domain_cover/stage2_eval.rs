//! Single-Chain & Multi-Domain Stage-2 Homology, Clade Conservation & Mutational Fitness
//! Orchestration (`pvault_audit::chain_eval::domain_cover::stage2_eval`).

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
    apply_parent_domain_scope_to_summary, compute_mature_scored_span_and_count,
    compute_mature_scored_span_and_count_with_map, detect_synthetic_initiator_m1_vs_ref,
    has_well_covered_annotated_domain, resolve_explicit_parent_fitness_scope,
    resolve_fitness_scope_or_abstain, round_pct_1dp,
};
use super::{
    MIN_DOMAIN_SCOPED_SPAN_AA, MIN_PARENT_FITNESS_IDENTITY_PCT, MIN_UNCOVERED_DOMAIN_SEGMENT_LEN,
};
use crate::chain_eval::clade_violations::{
    FitnessAnchoringMode, FitnessUnanchoredGuard, FitnessViolationSeverityCap,
    apply_clade_violation_cap_to_fitness_outcome, build_buried_structured_core_centroid_states,
    has_high_confidence_core_deletion, sort_construct_violations_by_priority,
};
use crate::chain_eval::frames::{ExpressedPolypeptide, TargetCoreView};
use crate::chain_eval::outcomes::{
    CladeAlignmentStats, CladeEvalOutcome, DeepCladeEvidence, FitnessEvalOutcome, ReferenceAnchor,
    ResolvedClusterAnchor, ResolvedClusterAnchorSpec, ShallowCladeReason,
};
use crate::chain_eval::{
    ChainBiologyStage1, ChainHomologyStage2, SingleChainAuditInput, Stage1ClusterMetadata,
};
use crate::dto::{
    ConstructAuditQuery, ConstructColumnViolationDto, DomainAttributionDto, ResolvedParentChain,
};
use crate::structural_model::DomainResidueMap;
use crate::surface_and_rescue::CLADE_MIN_NEFF;
use pvault_core::biophysics::TopologySpanDto;
use pvault_core::epistasis::{
    ColumnEpistasisReport, ConstructFitnessSummary, EpistasisGatingMode, FitnessScope,
    MutationalEffectClass, PottsSolvePolicy, compute_pairwise_indel_consistent_identity,
};
use pvault_core::types::{
    CentroidCol0, ClusterId, Construct, ConstructSpan1, FrameProjection, Residue, SeqId,
};
use pvault_query::colabfold::ParsedFastaChain;
use pvault_query::reader::{
    Centroid3dCoreState, CladeConservationProfile, HoistedClusterEpistasisTable,
    PrecomputedPrimarySearchHits, VaultIdentityFingerprint, VaultViewportExt,
};
use pvault_query::service::EpistasisPoolPass2Policy;
use pvault_query::service::discovery::{HoistedEpistasisBuildOptions, PrecomputedCluster3d};
use pvault_storage::backend::VaultStorage;

/// Minimum parent-relative differential log-odds drop (`<= -4.0` bits, `>= 16-fold` probability
/// collapse) required alongside `aa_freq < 0.01` and `StructuredBuried` 3D state for unanchored
/// radical buried-core substitution escalation (`INV-W4A-3`).
const RADICAL_BURIED_CORE_DELTA_E_MAX: f32 = -4.0;
const RADICAL_BURIED_CORE_MAX_AA_FREQ: f32 = 0.01;
const RADICAL_BURIED_CORE_MIN_OCCUPANCY: f32 = 0.70;
const RADICAL_BURIED_CORE_MIN_NON_GAP_COUNT: u32 = 5;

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

/// Checks local 3-of-5 column alignment register coherence around centroid column `c` (`INV-W4A-3`).
fn has_local_centroid_register_coherence(
    c: usize,
    c_len: usize,
    proj: &FrameProjection<Construct, pvault_core::types::CentroidCol>,
) -> bool {
    if proj.is_one_to_one() {
        return c < c_len;
    }
    let Some(center_q) = proj
        .project_back_raw_0based(c)
        .map(pvault_core::types::Pos0::as_usize)
    else {
        return false;
    };
    let lo = c.saturating_sub(2);
    let hi = (c + 2).min(c_len.saturating_sub(1));
    let mut coherent = 0usize;
    for k in lo..=hi {
        if let Some(qk) = proj
            .project_back_raw_0based(k)
            .map(pvault_core::types::Pos0::as_usize)
            && qk.abs_diff(center_q) == k.abs_diff(c)
        {
            coherent += 1;
        }
    }
    coherent >= 3
}

struct RadicalBuriedCoreCheck<'a> {
    mature_residues: &'a [Residue],
    parent_residues: &'a [Residue],
    clade_profile: &'a CladeConservationProfile,
    hoisted: &'a HoistedClusterEpistasisTable,
    p3d_opt: Option<&'a PrecomputedCluster3d>,
}

/// Detects parent-relative radical substitutions at buried 3D structured core sites
/// (`Centroid3dCoreState::StructuredBuried`, `aa_freq[mut] < 0.01`, parent-relative differential
/// log-odds `dms_delta_e[c][mut] - dms_delta_e[c][parent] <= -4.0`, `non_gap_count >= 5`,
/// `occupancy >= 0.70`, `neff >= 5.0`, local 3-of-5 register coherence; `INV-W4A-3`).
fn has_parent_relative_radical_buried_core_mutation(inp: &RadicalBuriedCoreCheck<'_>) -> bool {
    let Some(p3d) = inp.p3d_opt else {
        return false;
    };
    if !inp.clade_profile.neff.is_finite()
        || inp.clade_profile.neff < CLADE_MIN_NEFF
        || inp.mature_residues.is_empty()
        || inp.mature_residues == inp.parent_residues
    {
        return false;
    }
    let centroid = &inp.hoisted.centroid_residues;
    let c_len = centroid.len().min(inp.hoisted.dms_delta_e.len());
    if c_len == 0 {
        return false;
    }
    let buried_states = build_buried_structured_core_centroid_states(p3d, centroid);
    if !buried_states.contains(&Centroid3dCoreState::StructuredBuried) {
        return false;
    }
    let mut_proj = FrameProjection::<Construct, pvault_core::types::CentroidCol>::build(
        inp.mature_residues,
        centroid,
    );
    let parent_is_centroid = inp.parent_residues == centroid.as_slice();
    let parent_proj = (!parent_is_centroid).then(|| {
        FrameProjection::<Construct, pvault_core::types::CentroidCol>::build(
            inp.parent_residues,
            centroid,
        )
    });
    for col_stat in &inp.clade_profile.columns {
        let c = col_stat.col_idx.as_usize();
        if c >= c_len
            || buried_states.get(c).copied() != Some(Centroid3dCoreState::StructuredBuried)
            || col_stat.non_gap_count < RADICAL_BURIED_CORE_MIN_NON_GAP_COUNT
            || col_stat.occupancy < RADICAL_BURIED_CORE_MIN_OCCUPANCY
            || !has_local_centroid_register_coherence(c, c_len, &mut_proj)
        {
            continue;
        }
        let Some(mut_aa) = mut_proj
            .project_back_raw_0based(c)
            .and_then(|q| inp.mature_residues.get(q.as_usize()).copied())
        else {
            continue;
        };
        if !mut_aa.is_canonical() {
            continue;
        }
        let parent_aa = if let Some(ref pproj) = parent_proj {
            let Some(pa) = pproj
                .project_back_raw_0based(c)
                .and_then(|q| inp.parent_residues.get(q.as_usize()).copied())
            else {
                continue;
            };
            pa
        } else {
            centroid[c]
        };
        if !parent_aa.is_canonical() || mut_aa == parent_aa {
            continue;
        }
        let mut_idx = mut_aa.as_usize();
        let parent_idx = parent_aa.as_usize();
        if col_stat.aa_frequencies[mut_idx] >= RADICAL_BURIED_CORE_MAX_AA_FREQ {
            continue;
        }
        let diff_delta_e =
            inp.hoisted.dms_delta_e[c][mut_idx] - inp.hoisted.dms_delta_e[c][parent_idx];
        if diff_delta_e.is_finite() && diff_delta_e <= RADICAL_BURIED_CORE_DELTA_E_MAX {
            return true;
        }
    }
    false
}

#[inline]
fn target_core_bounds_0based(target_core: Option<TargetCoreView<'_>>) -> Option<(usize, usize)> {
    let view = target_core?;
    let (s0, e0) = view.bounds_0based();
    (e0 > s0).then_some((s0, e0))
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
/// (`INV-POOL-PASS2-POLICY-1`).
#[inline]
pub(crate) const fn initial_primary_pool_pass2_policy(
    query: &ConstructAuditQuery<'_>,
    explicit_parent: Option<&ResolvedParentChain>,
) -> EpistasisPoolPass2Policy {
    if query.include_epistasis
        || query.include_rescue
        || explicit_parent.is_some()
        || query.cluster_selector.is_some()
        || query.batch_construct_seqs.is_some()
        || query.dms_span.is_some()
    {
        EpistasisPoolPass2Policy::FullAdaptive
    } else {
        EpistasisPoolPass2Policy::Pass1Only
    }
}

/// Cohesive chain-level context for resolving per-segment [`EpistasisPoolPass2Policy`]
/// and pre-reducing per-`ClusterId` build plans (`INV-POOL-PASS2-POLICY-1`,
/// `INV-POOL-PASS2-PRE-REDUCE-5`).
pub(crate) struct SegmentPass2PolicyCtx<'a> {
    pub(crate) chain_residues: &'a [Residue],
    pub(crate) query: &'a ConstructAuditQuery<'a>,
    pub(crate) explicit_parent: Option<&'a ResolvedParentChain>,
    pub(crate) mature_bounds: Option<(usize, usize)>,
    pub(crate) stage1_topology_spans: Option<&'a [TopologySpanDto]>,
}

/// Resolves the [`EpistasisPoolPass2Policy`] for a multi-domain cover segment, reusing Stage 1
/// `topology_spans` when provided (and lazily computing them at most once per chain in standalone
/// test callers; `INV-POOL-PASS2-POLICY-1`, `INV-POOL-PASS2-LAZY-TOPO-2`).
pub(crate) fn resolve_segment_pool_pass2_policy(
    ctx: &SegmentPass2PolicyCtx<'_>,
    residue_map: &DomainResidueMap,
    is_primary: bool,
    lazy_topo_spans: &mut Option<Vec<TopologySpanDto>>,
) -> EpistasisPoolPass2Policy {
    if is_primary {
        return initial_primary_pool_pass2_policy(ctx.query, ctx.explicit_parent);
    }
    let deep_secondary_requested = ctx.query.include_epistasis
        || ctx.query.include_rescue
        || ctx.explicit_parent.is_some()
        || ctx.query.cluster_selector.is_some();
    if !deep_secondary_requested {
        return EpistasisPoolPass2Policy::Pass1Only;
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
    } else {
        EpistasisPoolPass2Policy::FullAdaptive
    }
}

/// Pre-reduced per-`ClusterId` 3-field build supremum across all non-empty segments of a chain
/// (`INV-POOL-PASS2-PRE-REDUCE-5`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct PreReducedClusterBuildPlan {
    pub(crate) cluster_id: ClusterId,
    pub(crate) pass2_policy: EpistasisPoolPass2Policy,
    pub(crate) potts_policy: PottsSolvePolicy,
    pub(crate) use_primary_3d: bool,
}

/// Pre-reduces the exact per-`ClusterId` 3-field lattice supremum (`max(pass2_policy)`,
/// `max(potts_policy)`, `any(use_primary_3d)`) across all non-empty `segments` in a single
/// $O(K)$ pass (`K <= 8`) strictly before Phase A violation collection (`INV-POOL-PASS2-PRE-REDUCE-5`).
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
        let use_primary_3d = seg.is_primary && has_primary_3d;
        if let Some(existing) = plans
            .iter_mut()
            .find(|p| p.cluster_id == seg.hit.cluster_id)
        {
            existing.pass2_policy = existing.pass2_policy.join(pass2_policy);
            existing.potts_policy = existing.potts_policy.join(potts_policy);
            existing.use_primary_3d |= use_primary_3d;
        } else {
            plans.push(PreReducedClusterBuildPlan {
                cluster_id: seg.hit.cluster_id,
                pass2_policy,
                potts_policy,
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
}

impl MultiDomainFitnessAccumulator {
    pub(crate) fn push(&mut self, win_fit: &ConstructFitnessSummary) {
        self.summary.mutated_positions = self
            .summary
            .mutated_positions
            .saturating_add(win_fit.mutated_positions);
        self.summary.delta_e_indep += win_fit.delta_e_indep;
        self.summary.delta_e_epistatic += win_fit.delta_e_epistatic;
        self.summary.delta_e_total += win_fit.delta_e_total;
        if let Some(mpnn_val) = win_fit.mpnn_3d_delta_e {
            self.summary.mpnn_3d_delta_e =
                Some(self.summary.mpnn_3d_delta_e.unwrap_or(0.0) + mpnn_val);
        }
        self.summary.fitness_source = pvault_core::epistasis::FitnessSource::join_domain_sources(
            self.summary.fitness_source,
            win_fit.fitness_source,
        );
        if (win_fit.mutated_positions > 0
            || win_fit
                .effect_class
                .is_some_and(MutationalEffectClass::is_deleterious))
            && let Some(ec) = win_fit.effect_class
        {
            self.worst_mutated_tier = Some(self.worst_mutated_tier.map_or(ec, |prev| prev.min(ec)));
        }
        let is_mpnn_only =
            self.summary.fitness_source == Some(pvault_core::epistasis::FitnessSource::Mpnn3dOnly);
        let global_tier = MutationalEffectClass::from_delta_e_and_mpnn(
            self.summary.delta_e_total,
            self.summary.mpnn_3d_delta_e,
            is_mpnn_only,
        );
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
    pub(crate) unanchored_guard: FitnessUnanchoredGuard,
    pub(crate) explicit_parent: Option<&'a ResolvedParentChain>,
    pub(crate) mature_view: Option<TargetCoreView<'a>>,
    pub(crate) parent_exact: usize,
    pub(crate) parent_denom: usize,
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
    guard: FitnessUnanchoredGuard,
) {
    if is_exact_wt_zero_point(summary) {
        summary.effect_class = Some(MutationalEffectClass::NearlyNeutral);
    } else {
        apply_fitness_effect_class_lockstep(summary, guard, false);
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
    summary.reference_pct_id = round_pct_1dp(parent_pct_id);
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
    apply_explicit_parent_fitness_lockstep(&mut summary, inp.unanchored_guard);
    let aligned_u16 = u16::try_from(inp.parent_scored_cols).unwrap_or(u16::MAX);
    FitnessEvalOutcome::scored_with_aligned_cols(summary, anchor, aligned_u16)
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

fn finalize_scored_or_unanchored_fitness_outcome(
    summary: ConstructFitnessSummary,
    explicit_cluster: bool,
    aligned_pct_id: f32,
    anchor: ReferenceAnchor,
    aligned_cols: usize,
) -> FitnessEvalOutcome {
    if !explicit_cluster
        && !summary
            .effect_class
            .is_some_and(MutationalEffectClass::is_deleterious)
    {
        FitnessEvalOutcome::AbstainedUnanchoredOrtholog {
            aligned_pct_id,
            reference: anchor,
        }
    } else {
        let aligned_u16 = u16::try_from(aligned_cols).unwrap_or(u16::MAX);
        FitnessEvalOutcome::scored_with_aligned_cols(summary, anchor, aligned_u16)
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
    let explicit_cluster = inp.unanchored_guard.anchoring.is_explicit();
    let anchor = if explicit_cluster {
        ReferenceAnchor::ExplicitClusterCentroid {
            centroid_acc: inp.primary_centroid_acc.clone(),
        }
    } else {
        ReferenceAnchor::AutoClusterCentroid {
            centroid_acc: inp.primary_centroid_acc.clone(),
        }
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
    let mut summary = inp.acc_fitness.summary;
    summary.reference_accession = inp.primary_centroid_acc;
    summary.reference_pct_id = round_pct_1dp(inp.aligned_pct_id);
    summary.fitness_scope = Some(fitness_scope);
    summary.unscored_out_of_domain_positions.clear();
    apply_fitness_effect_class_lockstep(&mut summary, inp.unanchored_guard, false);
    finalize_scored_or_unanchored_fitness_outcome(
        summary,
        explicit_cluster,
        inp.aligned_pct_id,
        anchor,
        inp.mature_fitness_aligned_cols,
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
    pub(crate) hoisted: HoistedClusterEpistasisTable,
    pub(crate) aligned_win_cols: Option<Vec<Option<CentroidCol0>>>,
}

#[inline]
fn is_explicitly_anchored_input(input: &SingleChainAuditInput<'_>) -> bool {
    input.cluster_pin.is_pinned()
        || input.exact_member_anchor.is_some()
        || input.seeded_unique_member_sid.is_some()
}

fn finalize_multidomain_stage2(
    input: &SingleChainAuditInput<'_>,
    stage1_meta: Stage1ClusterMetadata,
    any_evaluated: bool,
    clade_outcome: CladeEvalOutcome,
    fitness_outcome: FitnessEvalOutcome,
    primary_bundle: Option<PrimaryDomainEvoBundle>,
    domain_evo_cache: Vec<CachedDomainEvoEntry>,
) -> ChainHomologyStage2 {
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
        fitness_outcome,
        domain_evo_cache,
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
    pub(in crate::chain_eval) merged_violations: Vec<ConstructColumnViolationDto>,
    pub(in crate::chain_eval) acc_fitness: MultiDomainFitnessAccumulator,
    pub(in crate::chain_eval) total_exact: usize,
    pub(in crate::chain_eval) total_denom: usize,
    pub(in crate::chain_eval) total_aligned_cols: usize,
    pub(in crate::chain_eval) mature_fitness_aligned_cols: usize,
    pub(in crate::chain_eval) fitness_scored_span: Option<ConstructSpan1>,
    pub(in crate::chain_eval) parent_exact: usize,
    pub(in crate::chain_eval) parent_denom: usize,
    pub(in crate::chain_eval) parent_scored_cols: usize,
    pub(in crate::chain_eval) parent_scored_span: Option<ConstructSpan1>,
    pub(in crate::chain_eval) parent_m1_exempt: bool,
    pub(in crate::chain_eval) parent_guard_flags: ParentWindowGuardFlags,
    pub(in crate::chain_eval) fitness_contributing_windows:
        Vec<(DomainResidueMap, Vec<Option<CentroidCol0>>)>,
    pub(in crate::chain_eval) scope_guards: DomainScopedFitnessGuards,
    pub(in crate::chain_eval) any_evaluated: bool,
    pub(in crate::chain_eval) any_unanchored_impossible_site: bool,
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
    pub(in crate::chain_eval) domain_attribution: Option<DomainAttributionDto>,
    pub(in crate::chain_eval) clade_profile: &'a CladeConservationProfile,
    pub(in crate::chain_eval) hoisted: &'a HoistedClusterEpistasisTable,
    pub(in crate::chain_eval) filtered_seqs: Option<&'a roaring::RoaringBitmap>,
    pub(in crate::chain_eval) p3d_opt: Option<&'a PrecomputedCluster3d>,
    pub(in crate::chain_eval) vetted_contacts:
        crate::chain_eval::holo_propagate::VettedCofactorContacts<'a>,
    pub(in crate::chain_eval) vetted_primary_atom_contacts:
        crate::chain_eval::holo_propagate::VettedPrimaryAtomContacts<'a>,
    pub(in crate::chain_eval) has_explicit_reference_parent: bool,
    pub(in crate::chain_eval) explicit_parent: Option<&'a ResolvedParentChain>,
    pub(in crate::chain_eval) include_epistasis: bool,
    pub(in crate::chain_eval) mpnn_models: Option<&'a pvault_query::service::MpnnModelSet>,
}

struct SingleChainFitnessInput<'a> {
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
    violations: &'a [ConstructColumnViolationDto],
    unanchored_guard: FitnessUnanchoredGuard,
    include_epistasis: bool,
    mpnn_models: Option<&'a pvault_query::service::MpnnModelSet>,
}

fn apply_fitness_effect_class_lockstep(
    fit: &mut ConstructFitnessSummary,
    guard: FitnessUnanchoredGuard,
    has_radical_buried_core: bool,
) {
    let is_mpnn_only =
        fit.fitness_source == Some(pvault_core::epistasis::FitnessSource::Mpnn3dOnly);
    let deleterious =
        MutationalEffectClass::deleterious_for_mpnn(fit.mpnn_3d_delta_e, is_mpnn_only);
    if guard.violation_cap == FitnessViolationSeverityCap::UltraconservedError
        || guard.has_unanchored_ultraconserved_deletion
        || guard.has_unanchored_impossible_site
    {
        fit.effect_class = Some(deleterious);
    } else if !guard.anchoring.is_explicit() {
        fit.effect_class = if fit.delta_e_total < -1.0 && has_radical_buried_core {
            Some(deleterious)
        } else {
            None
        };
    } else if guard.violation_cap == FitnessViolationSeverityCap::ConservedWarning
        && fit.effect_class == Some(MutationalEffectClass::Beneficial)
    {
        // Never label a construct carrying an active CONSERVED_COLUMN_VIOLATION Warning (e.g.
        // catalytic Cys->Ala where ProteinMPNN favors hydrophobic packing) as `Beneficial`.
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

impl SingleChainFitnessInput<'_> {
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

/// Closed reference mode for unified MSA + 3D-indel + MPNN single-window evaluation.
#[derive(Copy, Clone)]
enum WindowFitnessRefMode<'a> {
    Centroid,
    Parent(&'a [Residue]),
}

/// Cohesive parameter specification for [`evaluate_window_msa_and_mpnn_fitness`].
struct WindowMsaMpnnEvalSpec<'a> {
    hoisted: &'a HoistedClusterEpistasisTable,
    query_residues: &'a [Residue],
    /// Exact uncropped Phase-A `query -> centroid` column projection for `query_residues`
    /// (`extract_exact_phase_a_aligned_cols`), or `None` when Phase B evaluates a cropped/divergent
    /// subslice so [`needs_3d_indel_context`] falls back conservatively to `FrameProjection::build`.
    construct_aligned_cols: Option<&'a [Option<CentroidCol0>]>,
    ref_mode: WindowFitnessRefMode<'a>,
    p3d_opt: Option<&'a PrecomputedCluster3d>,
    mpnn_models: Option<&'a pvault_query::service::MpnnModelSet>,
    include_epistasis: bool,
}

struct MsaPlusMpnnAttempt<'a> {
    table: &'a HoistedClusterEpistasisTable,
    msa_summary: &'a ConstructFitnessSummary,
    query_residues: &'a [Residue],
    ref_residues: &'a [Residue],
    p3d_opt: Option<&'a PrecomputedCluster3d>,
    mpnn_models: Option<&'a pvault_query::service::MpnnModelSet>,
    include_epistasis: bool,
}

fn maybe_apply_msa_plus_mpnn(
    attempt: &MsaPlusMpnnAttempt<'_>,
    mpnn_cache: &mut crate::chain_eval::mpnn::ChainMpnnCache,
) -> Option<ConstructFitnessSummary> {
    if !attempt.include_epistasis {
        return None;
    }
    let (Some(p3d), Some(models)) = (attempt.p3d_opt, attempt.mpnn_models) else {
        return None;
    };
    crate::chain_eval::mpnn::try_apply_msa_plus_mpnn_single_fitness(
        &crate::chain_eval::mpnn::MsaPlusMpnnSingleInput {
            table: attempt.table,
            msa_summary: attempt.msa_summary,
            query_residues: attempt.query_residues,
            ref_residues: attempt.ref_residues,
            p3d,
            mpnn_models: models,
        },
        mpnn_cache,
    )
}

fn evaluate_window_msa_and_mpnn_fitness(
    spec: &WindowMsaMpnnEvalSpec<'_>,
    mpnn_cache: &mut crate::chain_eval::mpnn::ChainMpnnCache,
) -> ConstructFitnessSummary {
    let (parent_opt, ref_residues) = match spec.ref_mode {
        WindowFitnessRefMode::Centroid => (None, spec.hoisted.centroid_residues.as_slice()),
        WindowFitnessRefMode::Parent(parent) => (Some(parent), parent),
    };
    let indel_3d_bundle = spec.p3d_opt.and_then(|p3d| {
        needs_3d_indel_context(
            spec.query_residues,
            spec.construct_aligned_cols,
            parent_opt,
            &spec.hoisted.centroid_residues,
        )
        .then(|| {
            crate::chain_eval::mpnn::prepare_indel_3d_bundle(
                spec.hoisted,
                ref_residues,
                p3d,
                spec.mpnn_models,
                spec.include_epistasis,
                mpnn_cache,
            )
        })
        .flatten()
    });
    let indel_3d_ctx = indel_3d_bundle
        .as_ref()
        .map(crate::chain_eval::mpnn::PreparedIndel3dBundle::as_context);
    let mut fit = match spec.ref_mode {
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
    if let Some(ens) = maybe_apply_msa_plus_mpnn(
        &MsaPlusMpnnAttempt {
            table: spec.hoisted,
            msa_summary: &fit,
            query_residues: spec.query_residues,
            ref_residues,
            p3d_opt: spec.p3d_opt,
            mpnn_models: spec.mpnn_models,
            include_epistasis: spec.include_epistasis,
        },
        mpnn_cache,
    ) {
        fit = ens;
    }
    fit
}

fn resolve_exact_member_fitness_outcome(
    inp: &SingleChainFitnessInput<'_>,
    accession: Option<&str>,
    mature: TargetCoreView<'_>,
    aligned_cov_pct: f32,
    explicit_cluster: bool,
    mpnn_cache: &mut crate::chain_eval::mpnn::ChainMpnnCache,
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
    let mut summary = ConstructFitnessSummary {
        mutated_positions: 0,
        delta_e_indep: 0.0,
        delta_e_epistatic: 0.0,
        delta_e_total: 0.0,
        effect_class: Some(MutationalEffectClass::NearlyNeutral),
        reference_accession: accession
            .map(str::to_owned)
            .or_else(|| inp.centroid_acc.clone()),
        reference_pct_id: 100.0,
        mpnn_3d_delta_e: None,
        fitness_source: Some(pvault_core::epistasis::FitnessSource::MsaOnly),
        fitness_scope: Some(fitness_scope),
        unscored_out_of_domain_positions: Vec::new(),
    };
    if let Some(ens) = maybe_apply_msa_plus_mpnn(
        &MsaPlusMpnnAttempt {
            table: inp.hoisted,
            msa_summary: &summary,
            query_residues: mature.residues(),
            ref_residues: mature.residues(),
            p3d_opt: inp.p3d_opt,
            mpnn_models: inp.mpnn_models,
            include_epistasis: inp.include_epistasis,
        },
        mpnn_cache,
    ) {
        summary = ens;
        summary.fitness_scope = Some(fitness_scope);
        summary.unscored_out_of_domain_positions.clear();
    }
    let aligned_u16 = u16::try_from(inp.mature_aligned_cols).unwrap_or(u16::MAX);
    FitnessEvalOutcome::scored_with_aligned_cols(summary, anchor, aligned_u16)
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
        && FrameProjection::<Construct, pvault_core::types::CentroidCol>::build(seq, centroid)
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

fn evaluate_and_finalize_non_exact_single_fitness(
    inp: &SingleChainFitnessInput<'_>,
    mature: TargetCoreView<'_>,
    pref: ResolvedParentFitnessRef<'_>,
    fitness_scope: FitnessScope,
    mpnn_cache: &mut crate::chain_eval::mpnn::ChainMpnnCache,
) -> FitnessEvalOutcome {
    let explicit_cluster = inp.unanchored_guard.anchoring.is_explicit();
    let m1_exempt = detect_synthetic_initiator_m1_vs_ref(
        mature.residues(),
        pref.parent_residues,
        mature.starts_at_origin(),
    );
    let eval_lo = usize::from(m1_exempt.is_exempt());
    let eval_mature: &[Residue] = &mature.residues()[eval_lo..];
    let has_core_del =
        has_high_confidence_core_deletion(inp.violations, inp.unanchored_guard.anchoring);
    let violation_cap = FitnessViolationSeverityCap::from_violations(inp.violations);
    let has_ultra_err = violation_cap == FitnessViolationSeverityCap::UltraconservedError;
    let has_violation_escalation =
        has_ultra_err || has_core_del || inp.unanchored_guard.has_unanchored_impossible_site;
    let has_radical_core = if !explicit_cluster && !has_violation_escalation {
        let radical = inp.p3d_opt.is_some()
            && has_parent_relative_radical_buried_core_mutation(&RadicalBuriedCoreCheck {
                mature_residues: eval_mature,
                parent_residues: pref.parent_residues,
                clade_profile: inp.clade_profile,
                hoisted: inp.hoisted,
                p3d_opt: inp.p3d_opt,
            });
        if !radical {
            return FitnessEvalOutcome::AbstainedUnanchoredOrtholog {
                aligned_pct_id: pref.effective_pct_id,
                reference: pref.anchor,
            };
        }
        true
    } else {
        false
    };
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
    let mut fit = evaluate_window_msa_and_mpnn_fitness(
        &WindowMsaMpnnEvalSpec {
            hoisted: inp.hoisted,
            query_residues: eval_mature,
            construct_aligned_cols,
            ref_mode,
            p3d_opt: inp.p3d_opt,
            mpnn_models: inp.mpnn_models,
            include_epistasis: inp.include_epistasis,
        },
        mpnn_cache,
    );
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
    let effective_guard = FitnessUnanchoredGuard {
        has_unanchored_ultraconserved_deletion: has_core_del,
        violation_cap,
        ..inp.unanchored_guard
    };
    apply_fitness_effect_class_lockstep(&mut fit, effective_guard, has_radical_core);
    finalize_scored_or_unanchored_fitness_outcome(
        fit,
        explicit_cluster,
        pref.effective_pct_id,
        pref.anchor,
        inp.mature_aligned_cols,
    )
}

fn resolve_explicit_parent_single_chain_fitness_outcome(
    inp: &SingleChainFitnessInput<'_>,
    mature: TargetCoreView<'_>,
    parent: &ResolvedParentChain,
    mpnn_cache: &mut crate::chain_eval::mpnn::ChainMpnnCache,
) -> FitnessEvalOutcome {
    let anchor = ReferenceAnchor::ExplicitParent {
        label: parent.label.clone(),
    };
    let (mat_s0, mat_e0) = mature.bounds_0based();
    let Some(aln) = align_query_slice_to_explicit_parent(
        mature.residues(),
        &parent.residues,
        None,
        mature.starts_at_origin(),
    ) else {
        let pair_id =
            compute_pairwise_indel_consistent_identity(mature.residues(), &parent.residues);
        return FitnessEvalOutcome::AbstainedLowIdentity {
            aligned_pct_id: pair_id.pct_id(),
            reference: anchor,
        };
    };
    let mature_sub = &mature.residues()[aln.q_lo..=aln.q_hi];
    let parent_sub = &parent.residues[aln.p_lo..=aln.p_hi];
    let pair_id = compute_pairwise_indel_consistent_identity(mature_sub, parent_sub);
    let effective_pct_id = pair_id.pct_id();
    if let Err(abstained) =
        check_identity_and_clade_neff(effective_pct_id, inp.clade_profile.neff, &anchor)
    {
        return abstained;
    }
    let parent_mat_s0 = mat_s0.saturating_add(aln.q_lo);
    let parent_mat_e0 = mat_s0.saturating_add(aln.q_hi).saturating_add(1);
    let (parent_scored_cols, parent_scored_span) = compute_mature_scored_span_and_count(
        inp.aligned_query_cols,
        0,
        (parent_mat_s0, parent_mat_e0),
    );
    let Some(fitness_scope) =
        resolve_explicit_parent_fitness_scope(mature.len(), parent_scored_cols, parent_scored_span)
    else {
        return FitnessEvalOutcome::AbstainedLowCoverage {
            aligned_cov_pct: aligned_coverage_pct(parent_scored_cols, mature.len()),
            reference: anchor,
        };
    };
    let construct_aligned_cols = extract_exact_phase_a_aligned_cols(
        inp.aligned_query_cols.and_then(|c| c.get(mat_s0..mat_e0)),
        mature.len(),
        aln.q_lo,
        aln.q_hi.saturating_add(1),
        aln.initiator_m1_exemption.is_exempt(),
    );
    let mut fit = evaluate_window_msa_and_mpnn_fitness(
        &WindowMsaMpnnEvalSpec {
            hoisted: inp.hoisted,
            query_residues: mature_sub,
            construct_aligned_cols,
            ref_mode: WindowFitnessRefMode::Parent(parent_sub),
            p3d_opt: inp.p3d_opt,
            mpnn_models: inp.mpnn_models,
            include_epistasis: inp.include_epistasis,
        },
        mpnn_cache,
    );
    fit.reference_accession = Some(parent.label.clone());
    let scope_inp = ParentDomainScopeInput {
        mature_residues: mature.residues(),
        mature_start_offset0: mat_s0,
        parent_residues: &parent.residues,
        fitness_scope,
        actual_scored_span: parent_scored_span,
        scored_cols: parent_scored_cols,
        m1_exempt: aln.initiator_m1_exemption,
        summary_mutated_positions: fit.mutated_positions,
        summary_delta_e_total: fit.delta_e_total,
    };
    let effective_scope = match apply_parent_domain_scope_to_summary(&mut fit, &scope_inp, &anchor)
    {
        Ok(scope) => scope,
        Err(abstained) => return abstained,
    };
    let scoped_guard = build_scoped_explicit_parent_guard(inp.violations, effective_scope);
    apply_explicit_parent_fitness_lockstep(&mut fit, scoped_guard);
    let aligned_u16 = u16::try_from(parent_scored_cols).unwrap_or(u16::MAX);
    FitnessEvalOutcome::scored_with_aligned_cols(fit, anchor, aligned_u16)
}

fn build_scoped_explicit_parent_guard(
    violations: &[ConstructColumnViolationDto],
    fitness_scope: FitnessScope,
) -> FitnessUnanchoredGuard {
    let scoped_viols: Vec<ConstructColumnViolationDto> = match fitness_scope {
        FitnessScope::DomainScoped { scored_span, .. } => violations
            .iter()
            .filter(|v| {
                v.query_pos_1based.is_some_and(|p| {
                    p.get() >= scored_span.start_1based() && p.get() <= scored_span.end_1based()
                })
            })
            .cloned()
            .collect(),
        FitnessScope::WholeCargo => violations.to_vec(),
    };
    FitnessUnanchoredGuard {
        anchoring: FitnessAnchoringMode::ExplicitParent,
        has_unanchored_ultraconserved_deletion: has_high_confidence_core_deletion(
            &scoped_viols,
            FitnessAnchoringMode::ExplicitParent,
        ),
        violation_cap: FitnessViolationSeverityCap::from_violations(&scoped_viols),
        has_unanchored_impossible_site: false,
    }
}

fn resolve_single_chain_fitness_outcome(
    inp: &SingleChainFitnessInput<'_>,
    mpnn_cache: &mut crate::chain_eval::mpnn::ChainMpnnCache,
) -> FitnessEvalOutcome {
    let Some(mature) = inp.mature_view else {
        return FitnessEvalOutcome::NotApplicable;
    };
    if let Some(parent) = inp.explicit_parent {
        return resolve_explicit_parent_single_chain_fitness_outcome(
            inp, mature, parent, mpnn_cache,
        );
    }
    let clade_neff = inp.clade_profile.neff;
    let aligned_cov_pct = aligned_coverage_pct(inp.mature_aligned_cols, mature.len());
    let explicit_cluster = inp.unanchored_guard.anchoring.is_explicit();

    // Fast path for exact WT cluster members (`INV-W4A-2`, `INV-W4A-3`).
    if let ClusterParentMatch::ExactMember { accession, .. } = inp.parent_match {
        return resolve_exact_member_fitness_outcome(
            inp,
            accession.as_deref(),
            mature,
            aligned_cov_pct,
            explicit_cluster,
            mpnn_cache,
        );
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
        return abstained;
    }
    let fitness_scope =
        match resolve_fitness_scope_or_abstain(&inp.scope_candidate(aligned_cov_pct), &pref.anchor)
        {
            Ok(scope) => scope,
            Err(abstained) => return abstained,
        };
    evaluate_and_finalize_non_exact_single_fitness(inp, mature, pref, fitness_scope, mpnn_cache)
}

fn build_multidomain_clade_outcome(
    is_empty_where: bool,
    state: &mut MultiDomainEvalState,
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
                aligned_cols: state.total_aligned_cols,
                aligned_pct_id,
                cluster_homologs: state.max_domain_cluster_seqs,
                aligned_homologs: state.max_domain_matched_seqs,
                aligned_neff: state.max_domain_neff,
            },
            std::mem::take(&mut state.merged_violations),
        )
    };
    attach_clade_span_metadata(&mut clade_outcome, aligned_span_val, unaudited_val);
    clade_outcome
}

fn accumulate_window_explicit_parent_fitness(
    state: &mut MultiDomainEvalState,
    args: &MultidomainWindowEvalInput<'_>,
    parent: &ResolvedParentChain,
    mature_dom_map: &DomainResidueMap,
    mature_win: &[Residue],
    win_cols_opt: Option<&[Option<CentroidCol0>]>,
    mpnn_cache: &mut crate::chain_eval::mpnn::ChainMpnnCache,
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
    state.parent_m1_exempt |= aln.initiator_m1_exemption.is_exempt();
    let mature_win_sub = &mature_win[aln.q_lo..=aln.q_hi];
    let parent_mature_win = &parent.residues[aln.p_lo..=aln.p_hi];
    let exact_window_cols = (mature_dom_map.domain_len() == args.residue_map.domain_len())
        .then_some(win_cols_opt)
        .flatten();
    let construct_aligned_cols = extract_exact_phase_a_aligned_cols(
        exact_window_cols,
        mature_win.len(),
        aln.q_lo,
        aln.q_hi.saturating_add(1),
        aln.initiator_m1_exemption.is_exempt(),
    );
    let win_fit = evaluate_window_msa_and_mpnn_fitness(
        &WindowMsaMpnnEvalSpec {
            hoisted: args.hoisted,
            query_residues: mature_win_sub,
            construct_aligned_cols,
            ref_mode: WindowFitnessRefMode::Parent(parent_mature_win),
            p3d_opt: args.p3d_opt,
            mpnn_models: args.mpnn_models,
            include_epistasis: args.include_epistasis,
        },
        mpnn_cache,
    );
    state.acc_fitness.push(&win_fit);
    let pair_id = compute_pairwise_indel_consistent_identity(mature_win_sub, parent_mature_win);
    state.parent_exact = state
        .parent_exact
        .saturating_add(usize::from(pair_id.exact_matches));
    state.parent_denom = state
        .parent_denom
        .saturating_add(usize::from(pair_id.alignment_denominator()));
    if let (Some(sub_s1), Some(sub_e1)) = (
        mature_dom_map.local_to_construct1(aln.q_lo),
        mature_dom_map.local_to_construct1(aln.q_hi),
    ) {
        let sub_bounds = (
            usize::from(sub_s1.get()).saturating_sub(1),
            usize::from(sub_e1.get()),
        );
        let (sub_cols, sub_span) = compute_mature_scored_span_and_count_with_map(
            win_cols_opt,
            args.residue_map,
            sub_bounds,
        );
        state.parent_scored_cols = state.parent_scored_cols.saturating_add(sub_cols);
        state.parent_scored_span = ConstructSpan1::union_opt(state.parent_scored_span, sub_span);
    }
}

enum MatureWindowEvalMode<'a> {
    CoverageOnly,
    AccumulateFitness(&'a mut crate::chain_eval::mpnn::ChainMpnnCache),
}

/// Intersects a `neff > 1.5` multi-domain [`DomainResidueMap`] with `MatureCargoView` bounds,
/// optionally runs MSA (or MSA+MPNN) fitness accumulation, and records aligned column count and
/// `DomainScoped` invariants (`INV-PLMDCA-LAZY-GATE-1`, `INV-W1C-1`, `INV-W1C-2`,
/// `INV-PR4-FITNESS-SCOPE-1`, `INV-STAGE23-DOMAIN-MAP-TOTALITY`).
fn process_window_mature_fitness_or_coverage(
    state: &mut MultiDomainEvalState,
    args: &MultidomainWindowEvalInput<'_>,
    win_cols_opt: Option<&[Option<CentroidCol0>]>,
    mode: MatureWindowEvalMode<'_>,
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
    if let MatureWindowEvalMode::AccumulateFitness(mpnn_cache) = mode {
        let mature_win = mature_dom_map.extract_residues(&args.chain.residues);
        if let Some(parent) = args.explicit_parent {
            accumulate_window_explicit_parent_fitness(
                state,
                args,
                parent,
                &mature_dom_map,
                &mature_win,
                win_cols_opt,
                mpnn_cache,
            );
            return;
        }
        let starts_at_expressed_pos0 = mature_dom_map.local_to_construct0(0) == Some(0);
        let m1_exempt = detect_synthetic_initiator_m1_vs_ref(
            &mature_win,
            &args.hoisted.centroid_residues,
            starts_at_expressed_pos0,
        );
        let eval_win: &[Residue] = if m1_exempt.is_exempt() {
            &mature_win[1..]
        } else {
            &mature_win
        };
        let construct_aligned_cols = if !m1_exempt.is_exempt()
            && mature_dom_map.domain_len() == args.residue_map.domain_len()
        {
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
        let win_fit = evaluate_window_msa_and_mpnn_fitness(
            &WindowMsaMpnnEvalSpec {
                hoisted: args.hoisted,
                query_residues: eval_win,
                construct_aligned_cols,
                ref_mode: WindowFitnessRefMode::Centroid,
                p3d_opt: args.p3d_opt,
                mpnn_models: args.mpnn_models,
                include_epistasis: args.include_epistasis,
            },
            mpnn_cache,
        );
        state.acc_fitness.push(&win_fit);
    }
    let (win_mat_cols, win_mat_span) = compute_mature_scored_span_and_count_with_map(
        win_cols_opt,
        args.residue_map,
        (mat_s0, mat_e0),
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

struct Stage2WindowCtx<'a> {
    input: &'a SingleChainAuditInput<'a>,
    stage1: &'a ChainBiologyStage1<'a>,
    target_core: Option<TargetCoreView<'a>>,
    mature_bounds: Option<(usize, usize)>,
    has_explicit_reference_parent: bool,
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    fn finalize_multidomain_windows_phase_b(
        self,
        ctx: &Stage2WindowCtx<'_>,
        table_cache: &[CachedDomainTableEntry],
        pending_windows: Vec<PendingMultidomainWindow>,
        state: &mut MultiDomainEvalState,
        mpnn_cache: &mut crate::chain_eval::mpnn::ChainMpnnCache,
    ) {
        let input = ctx.input;
        let chain = input.chain;
        let query = input.query;
        let mpnn_models = self.mpnn_models();
        let segments = ctx.stage1.domain_arch.segments();
        let anchoring = FitnessAnchoringMode::from_explicit(ctx.has_explicit_reference_parent);
        let will_score_fitness = input.explicit_parent.is_some()
            || ctx.has_explicit_reference_parent
            || state.any_unanchored_impossible_site
            || FitnessViolationSeverityCap::from_violations(&state.merged_violations)
                == FitnessViolationSeverityCap::UltraconservedError
            || has_high_confidence_core_deletion(&state.merged_violations, anchoring);

        for pending in pending_windows {
            let seg = &segments[pending.seg_idx];
            let entry = &table_cache[pending.cache_idx];
            let p3d_opt = seg
                .is_primary
                .then_some(input.spine.pre_resolved_3d.as_deref())
                .flatten();
            if let Some(ref cols) = pending.win_cols_opt {
                debug_assert_eq!(cols.len(), pending.residue_map.domain_len());
            }
            let win_input = MultidomainWindowEvalInput {
                chain,
                mature_bounds: ctx.mature_bounds,
                cluster_id: seg.hit.cluster_id,
                residue_map: &pending.residue_map,
                is_primary: seg.is_primary,
                domain_attribution: ctx.stage1.domain_arch.attribution_for_segment(seg),
                clade_profile: &entry.clade_profile,
                hoisted: &entry.hoisted,
                filtered_seqs: query.candidate_seqs,
                p3d_opt,
                vetted_contacts: input.spine.vetted_cofactor_contacts.as_ref(),
                vetted_primary_atom_contacts: input.spine.vetted_primary_atom_contacts.as_ref(),
                has_explicit_reference_parent: ctx.has_explicit_reference_parent,
                explicit_parent: input.explicit_parent,
                include_epistasis: query.include_epistasis,
                mpnn_models,
            };
            let mode = if will_score_fitness {
                MatureWindowEvalMode::AccumulateFitness(mpnn_cache)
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
                hoisted: entry.hoisted.clone(),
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
    ) -> FitnessUnanchoredGuard {
        if ctx.input.explicit_parent.is_some() {
            FitnessUnanchoredGuard {
                anchoring: FitnessAnchoringMode::ExplicitParent,
                violation_cap: state.parent_guard_flags.violation_cap,
                has_unanchored_impossible_site: false,
                has_unanchored_ultraconserved_deletion: state
                    .parent_guard_flags
                    .has_ultraconserved_deletion,
            }
        } else {
            FitnessUnanchoredGuard::from_violations(
                ctx.has_explicit_reference_parent,
                state.any_unanchored_impossible_site,
                &state.merged_violations,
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
                .family_for_cluster(primary_cid)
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

    fn finalize_multidomain_state_outcome(
        self,
        ctx: &Stage2WindowCtx<'_>,
        mut stage1_meta: Stage1ClusterMetadata,
        mature_len: usize,
        mut state: MultiDomainEvalState,
        mpnn_cache: &mut crate::chain_eval::mpnn::ChainMpnnCache,
    ) -> ChainHomologyStage2 {
        let (input, arch, target_core, mature_bounds) = (
            ctx.input,
            &ctx.stage1.domain_arch,
            ctx.target_core,
            ctx.mature_bounds,
        );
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
                mature_bounds,
                &covered_intervals,
                Some(&ctx.stage1.base_crop.topology_spans),
            );
        state.scope_guards.has_well_covered_annotated_domain = has_well_covered_annotated_domain(
            arch,
            mature_bounds,
            &state.fitness_contributing_windows,
        );
        let primary_centroid_acc = arch.domain_cover().first().and_then(|hit| {
            self.lookup_allowed_cluster_centroid_accession(hit.cluster_id, query.candidate_seqs)
        });
        let fitness_guard = Self::build_multidomain_fitness_guard(ctx, &state);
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
            unanchored_guard: fitness_guard,
            explicit_parent: input.explicit_parent,
            mature_view: target_core,
            parent_exact: state.parent_exact,
            parent_denom: state.parent_denom,
            parent_scored_cols: state.parent_scored_cols,
            parent_scored_span: state.parent_scored_span,
            parent_m1_exempt: state.parent_m1_exempt,
        });
        sort_construct_violations_by_priority(&mut state.merged_violations);
        state.merged_violations.truncate(16);
        let clade_outcome = build_multidomain_clade_outcome(
            is_empty_where,
            &mut state,
            aligned_pct_id,
            aligned_span_val,
            unaudited_val,
        );
        let msa_fitness = clade_outcome.reconcile_msa_fitness(raw_fitness_outcome);
        let fitness_outcome = apply_mpnn_3d_fallback(
            msa_fitness,
            is_empty_where,
            true,
            &Mpnn3dFallbackArgs {
                include_epistasis: query.include_epistasis,
                target_core,
                p3d_opt: input.spine.pre_resolved_3d.as_deref(),
                mpnn_models: self.mpnn_models(),
                explicit_parent: input.explicit_parent,
            },
            mpnn_cache,
        );
        self.maybe_backfill_multidomain_primary_annotations(
            &state,
            arch,
            &clade_outcome,
            query.candidate_seqs,
            &mut stage1_meta.annotations,
        );
        finalize_multidomain_stage2(
            input,
            stage1_meta,
            state.any_evaluated,
            clade_outcome,
            fitness_outcome,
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
                pass2_policy: initial_primary_pool_pass2_policy(query, input.explicit_parent),
                potts_policy: initial_potts_solve_policy(query, seg.is_primary),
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
        let mpnn_models = self.mpnn_models();
        let segments = ctx.stage1.domain_arch.segments();
        let mut pending_windows: Vec<PendingMultidomainWindow> = Vec::with_capacity(segments.len());
        let precomputed_primary_hits = self.build_precomputed_primary_hits(input);

        // Pre-reduce per-`ClusterId` 3-field policy supremum before Phase A so every `ClusterId`
        // is built once at its final supremum prior to any violation evaluation
        // (`INV-POOL-PASS2-PRE-REDUCE-5`, `INV-POOL-PASS2-LAZY-TOPO-2`).
        let cluster_plans = pre_reduce_multidomain_cluster_plans(
            &SegmentPass2PolicyCtx {
                chain_residues: &chain.residues,
                query,
                explicit_parent: input.explicit_parent,
                mature_bounds: ctx.mature_bounds,
                stage1_topology_spans: Some(&ctx.stage1.base_crop.topology_spans),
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
                self.collect_multidomain_window_violations(
                    state,
                    tc,
                    &MultidomainWindowEvalInput {
                        chain,
                        mature_bounds: ctx.mature_bounds,
                        cluster_id: seg.hit.cluster_id,
                        residue_map: &clamped_map,
                        is_primary: seg.is_primary,
                        domain_attribution: ctx.stage1.domain_arch.attribution_for_segment(seg),
                        clade_profile: &entry.clade_profile,
                        hoisted: &entry.hoisted,
                        filtered_seqs: query.candidate_seqs,
                        p3d_opt,
                        vetted_contacts: input.spine.vetted_cofactor_contacts.as_ref(),
                        vetted_primary_atom_contacts: input
                            .spine
                            .vetted_primary_atom_contacts
                            .as_ref(),
                        has_explicit_reference_parent: ctx.has_explicit_reference_parent,
                        explicit_parent: input.explicit_parent,
                        include_epistasis: query.include_epistasis,
                        mpnn_models,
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

    /// Unified Stage 2 homology, clade conservation, and mutational fitness evaluator over
    /// `0..=N` domain segments (`INV-W3-UNIFIED-N1-NGE2-5`, `INV-W3-FORWARD-DAG-1`).
    ///
    /// - `N >= 2` (`domain_arch.segments().len() >= 2 && query.cluster_selector.is_none()`):
    ///   executes the Phase-A/Phase-B per-segment loop over each segment's [`DomainResidueMap`].
    /// - `N <= 1` (or explicit `--cluster-id`/`--family` pin): preserves full-construct
    ///   `DomainResidueMap::identity(L)` parent matching, radical buried-core gating, violation
    ///   severity capping, and `outside_domain_only = false` MPNN 3D fallback (`N = 0` or `N = 1`).
    pub(in crate::chain_eval) fn evaluate_chain_homology_stage2(
        self,
        input: &SingleChainAuditInput<'_>,
        stage1: &ChainBiologyStage1<'_>,
        stage1_meta: Stage1ClusterMetadata,
        mpnn_cache: &mut crate::chain_eval::mpnn::ChainMpnnCache,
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
                domain_evo_cache: Vec::new(),
            };
        }
        let target_core = target_core_view_from_stage1(input.chain, stage1);
        let mature_bounds = target_core_bounds_0based(target_core);
        let ctx = Stage2WindowCtx {
            input,
            stage1,
            target_core,
            mature_bounds,
            has_explicit_reference_parent: input.query.cluster_selector.is_some(),
        };
        if stage1.domain_arch.segments().len() >= 2 && input.query.cluster_selector.is_none() {
            let mature_len = target_core.map_or(0, TargetCoreView::len);
            // `INV-W3B-SINGLE-CLUSTER-MULTIDOMAIN-3`: natural multi-domain proteins whose full
            // sequence matches an in-cluster parent inside a `>= 75%`-covering centroid cluster
            // (e.g., `TPS11_ARATH` inside UniRef30 cluster `8,369,538`) route to single-cluster
            // parent-anchored evaluation while cross-cluster chimeras & tandem repeats remain on
            // multi-domain cover.
            if let Some(primary_cid) = stage1.domain_arch.primary_cluster_id()
                && let Some((parent_match, centroid_len)) =
                    self.resolve_primary_cluster_parent_match(&ctx, &stage1_meta, primary_cid)
                && parent_match.is_full_length_single_cluster_anchor(centroid_len, mature_len)
            {
                return self.evaluate_single_or_orphan_homology_stage2(
                    &ctx,
                    stage1_meta,
                    Some(parent_match),
                    mpnn_cache,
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
                mpnn_cache,
            );
            return self.finalize_multidomain_state_outcome(
                &ctx,
                stage1_meta,
                mature_len,
                state,
                mpnn_cache,
            );
        }
        self.evaluate_single_or_orphan_homology_stage2(&ctx, stage1_meta, None, mpnn_cache)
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
        let (target_pass2, target_potts, target_use_3d, target_pin) =
            if let Some(pos) = existing_pos {
                let entry = &table_cache[pos];
                let pin_satisfied =
                    req.pinned_seq_id.is_none() || entry.pinned_seq_id == req.pinned_seq_id;
                if entry.pass2_policy.satisfies(req.pass2_policy)
                    && entry.potts_policy.satisfies(req.potts_policy)
                    && (!req_use_primary_3d || entry.use_primary_3d)
                    && pin_satisfied
                {
                    return Some(pos);
                }
                (
                    entry.pass2_policy.join(req.pass2_policy),
                    entry.potts_policy.join(req.potts_policy),
                    entry.use_primary_3d || req_use_primary_3d,
                    req.pinned_seq_id.or(entry.pinned_seq_id),
                )
            } else {
                (
                    req.pass2_policy,
                    req.potts_policy,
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

struct Mpnn3dFallbackArgs<'a> {
    include_epistasis: bool,
    target_core: Option<TargetCoreView<'a>>,
    p3d_opt: Option<&'a PrecomputedCluster3d>,
    mpnn_models: Option<&'a pvault_query::service::MpnnModelSet>,
    explicit_parent: Option<&'a ResolvedParentChain>,
}

fn maybe_eval_mpnn_3d_only(
    args: &Mpnn3dFallbackArgs<'_>,
    mpnn_cache: &mut crate::chain_eval::mpnn::ChainMpnnCache,
) -> Option<FitnessEvalOutcome> {
    if !args.include_epistasis {
        return None;
    }
    let (Some(mature), Some(p3d), Some(models)) =
        (args.target_core, args.p3d_opt, args.mpnn_models)
    else {
        return None;
    };
    let mature_start_offset0 = mature.bounds_0based().0;
    crate::chain_eval::mpnn::try_evaluate_mpnn_3d_only_fitness_outcome(
        &crate::chain_eval::mpnn::Mpnn3dOnlyEvalInput {
            mature_residues: mature.residues(),
            mature_start_offset0,
            p3d,
            mpnn_models: models,
            explicit_parent: args.explicit_parent,
        },
        mpnn_cache,
    )
}

fn apply_mpnn_3d_fallback(
    msa_fitness: FitnessEvalOutcome,
    is_empty_where: bool,
    outside_domain_only: bool,
    fallback: &Mpnn3dFallbackArgs<'_>,
    mpnn_cache: &mut crate::chain_eval::mpnn::ChainMpnnCache,
) -> FitnessEvalOutcome {
    if is_empty_where {
        return msa_fitness;
    }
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
        return msa_fitness;
    }
    let mpnn_candidate = maybe_eval_mpnn_3d_only(fallback, mpnn_cache);
    if is_parent_outside {
        // Mode-scoped acceptance: accept 3D fallback over `AbstainedParentMutationsOutsideDomain`
        // strictly when 3D actually scored; otherwise retain the specific outside-domain abstention.
        mpnn_candidate
            .filter(|out| out.scored().is_some())
            .unwrap_or(msa_fitness)
    } else {
        // Preserve existing propagation of non-Scored 3D abstentions (`INV-PR3-WT-MPNN-ZERO-FPR-2`).
        mpnn_candidate.unwrap_or(msa_fitness)
    }
}

struct SingleChainCladeResolved<'a> {
    clade_profile: &'a CladeConservationProfile,
    hoisted: &'a HoistedClusterEpistasisTable,
    parent_match: &'a ClusterParentMatch,
    aligned_query_cols: Option<&'a [Option<CentroidCol0>]>,
    centroid_acc: Option<String>,
    unanchored_guard: FitnessUnanchoredGuard,
    is_empty_where: bool,
    mpnn_models: Option<&'a pvault_query::service::MpnnModelSet>,
}

fn build_single_chain_clade_outcome(
    ctx: &Stage2WindowCtx<'_>,
    resolved: &SingleChainCladeResolved<'_>,
    violations: Vec<ConstructColumnViolationDto>,
    mpnn_cache: &mut crate::chain_eval::mpnn::ChainMpnnCache,
) -> (CladeEvalOutcome, FitnessEvalOutcome) {
    if resolved.is_empty_where {
        return (
            CladeEvalOutcome::EmptyWhereFilter,
            FitnessEvalOutcome::NotApplicable,
        );
    }
    let input = ctx.input;
    let p3d_opt = input.spine.pre_resolved_3d.as_deref();
    let aligned_clade_cols = resolved
        .aligned_query_cols
        .map_or(0, |cols| cols.iter().filter(|c| c.is_some()).count());
    let (exact_cnt, denom_cnt) = compute_window_aligned_identity_counts(
        &input.chain.residues,
        &resolved.hoisted.centroid_residues,
        resolved.aligned_query_cols,
    );
    let aligned_pct_id = aligned_identity_pct_from_counts(exact_cnt, denom_cnt);
    let (mature_aligned_cols, scored_span) = ctx.mature_bounds.map_or((0, None), |mb| {
        compute_mature_scored_span_and_count(resolved.aligned_query_cols, 0, mb)
    });
    let covered_intervals = aligned_intervals_from_cols(
        resolved.aligned_query_cols,
        0,
        MIN_UNCOVERED_DOMAIN_SEGMENT_LEN,
    );
    let (aligned_span_val, unaudited_val) = if covered_intervals.is_empty() {
        (None, Vec::new())
    } else {
        compute_aligned_span_and_unaudited_segments_with_topology(
            &input.chain.residues,
            ctx.mature_bounds,
            &covered_intervals,
            Some(&ctx.stage1.base_crop.topology_spans),
        )
    };
    let has_well_covered_annotated_domain = resolved.aligned_query_cols.is_some_and(|cols| {
        let single = [(DomainResidueMap::contiguous(0, cols.len()), cols)];
        has_well_covered_annotated_domain(&ctx.stage1.domain_arch, ctx.mature_bounds, &single)
    });
    let raw_fitness_outcome = resolve_single_chain_fitness_outcome(
        &SingleChainFitnessInput {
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
            violations: &violations,
            unanchored_guard: resolved.unanchored_guard,
            include_epistasis: input.query.include_epistasis,
            mpnn_models: resolved.mpnn_models,
        },
        mpnn_cache,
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
        violations,
    );
    attach_clade_span_metadata(&mut outcome, aligned_span_val, unaudited_val);
    let msa_fitness = outcome.reconcile_msa_fitness(raw_fitness_outcome);
    let mut final_fitness = apply_mpnn_3d_fallback(
        msa_fitness,
        matches!(outcome, CladeEvalOutcome::EmptyWhereFilter),
        false,
        &Mpnn3dFallbackArgs {
            include_epistasis: input.query.include_epistasis,
            target_core: ctx.target_core,
            p3d_opt,
            mpnn_models: resolved.mpnn_models,
            explicit_parent: input.explicit_parent,
        },
        mpnn_cache,
    );
    apply_clade_violation_cap_to_fitness_outcome(&mut final_fitness, outcome.violations());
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
        });
        Some((parent_match, centroid.residues.len()))
    }

    fn collect_single_chain_violations_for_parent(
        self,
        ctx: &Stage2WindowCtx<'_>,
        cid: ClusterId,
        centroid_residues: &[Residue],
        clade_profile: &CladeConservationProfile,
        parent_match: &ClusterParentMatch,
    ) -> (
        Vec<ConstructColumnViolationDto>,
        Option<Vec<Option<CentroidCol0>>>,
        bool,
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
        eff_target_core.map_or_else(
            || (Vec::new(), None, false),
            |tc| {
                Self::collect_clustered_single_chain_violations(
                    input,
                    tc,
                    centroid_residues,
                    clade_profile,
                    parent_match,
                    is_exact_vault_member,
                    ctx.has_explicit_reference_parent,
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
        mpnn_models: Option<&pvault_query::service::MpnnModelSet>,
        mpnn_cache: &mut crate::chain_eval::mpnn::ChainMpnnCache,
    ) -> ChainHomologyStage2 {
        let input = ctx.input;
        let fitness_outcome = if is_empty_where {
            FitnessEvalOutcome::NotApplicable
        } else {
            maybe_eval_mpnn_3d_only(
                &Mpnn3dFallbackArgs {
                    include_epistasis: input.query.include_epistasis,
                    target_core: ctx.target_core,
                    p3d_opt: input.spine.pre_resolved_3d.as_deref(),
                    mpnn_models,
                    explicit_parent: input.explicit_parent,
                },
                mpnn_cache,
            )
            .unwrap_or(FitnessEvalOutcome::NotApplicable)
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
            fitness_outcome,
            domain_evo_cache: Vec::new(),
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

    fn evaluate_single_or_orphan_homology_stage2(
        self,
        ctx: &Stage2WindowCtx<'_>,
        stage1_meta: Stage1ClusterMetadata,
        pre_resolved_parent: Option<ClusterParentMatch>,
        mpnn_cache: &mut crate::chain_eval::mpnn::ChainMpnnCache,
    ) -> ChainHomologyStage2 {
        let input = ctx.input;
        let query = input.query;
        let pre_resolved_3d = input.spine.pre_resolved_3d.as_deref();
        let mpnn_models = self.mpnn_models();
        let is_empty_where = query
            .candidate_seqs
            .is_some_and(roaring::RoaringBitmap::is_empty);
        let potts_policy = initial_potts_solve_policy(query, true);
        let pass2_policy = initial_primary_pool_pass2_policy(query, input.explicit_parent);
        let precomputed_primary_hits = self.build_precomputed_primary_hits(input);
        let loaded = ctx.stage1.domain_arch.primary_cluster_id().and_then(|cid| {
            // Resolve parent BEFORE building the hoisted MSA table (`INV-W3B-MSA-PINNED-SEQID-5`)
            // so blind-header mutants deterministically pin their resolved parent `SeqId` inside
            // the 1,024-row `SampledRowBitmask`/Potts/GEMME slice without duplicate parent scans.
            let parent_match = pre_resolved_parent.or_else(|| {
                self.resolve_primary_cluster_parent_match(ctx, &stage1_meta, cid)
                    .map(|(pm, _)| pm)
            });
            let pinned_seq_id = self.resolve_single_cluster_pinned_seq_id(
                input,
                &stage1_meta,
                cid,
                parent_match.as_ref(),
            );
            self.build_hoisted_epistasis_table_with_options(
                cid,
                HoistedEpistasisBuildOptions {
                    filtered_seqs: query.candidate_seqs,
                    pinned_seq_id,
                    max_active_cols: query.max_active_cols.clamp(2, 64),
                    top_k: query.top_k.clamp(1, 32),
                    precomputed_3d: pre_resolved_3d,
                    potts_policy,
                    pass2_policy,
                    precomputed_primary_hits,
                },
            )
            .ok()
            .map(|(clade_profile, hoisted)| (cid, clade_profile, hoisted, parent_match))
        });
        let Some((cid, clade_profile, hoisted, parent_opt)) = loaded else {
            return Self::build_no_cluster_stage2(
                ctx,
                stage1_meta,
                is_empty_where,
                mpnn_models,
                mpnn_cache,
            );
        };
        let parent_match = parent_opt.unwrap_or(ClusterParentMatch::CentroidOnly { pct_id: 0.0 });
        let (violations, aligned_query_cols, has_unanchored_impossible_site) = self
            .collect_single_chain_violations_for_parent(
                ctx,
                cid,
                &hoisted.centroid_residues,
                &clade_profile,
                &parent_match,
            );
        let unanchored_guard = FitnessUnanchoredGuard::from_violations(
            ctx.has_explicit_reference_parent || input.explicit_parent.is_some(),
            has_unanchored_impossible_site,
            &violations,
        );
        let (clade_outcome, fitness_outcome) = build_single_chain_clade_outcome(
            ctx,
            &SingleChainCladeResolved {
                clade_profile: &clade_profile,
                hoisted: &hoisted,
                parent_match: &parent_match,
                aligned_query_cols: aligned_query_cols.as_deref(),
                centroid_acc: self
                    .lookup_allowed_cluster_centroid_accession(cid, input.query.candidate_seqs),
                unanchored_guard,
                is_empty_where,
                mpnn_models,
            },
            violations,
            mpnn_cache,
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
            fitness_outcome,
            domain_evo_cache: Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pvault_core::epistasis::{
        AlignmentFrameMode, ApcMiInitMode, EpistasisCoordinateFrame, HoistedEpistasisBuildInput,
        Indel3dAtomSite, Indel3dContext, IndelSsClass, MsaFusionContext, OptionalUnitQ8,
        SampledRowBitmask, SiteFusionReliability,
    };
    use pvault_query::reader::{
        ConstructViolationEvalSpec, evaluate_construct_domain_violations_with_3d_core,
    };

    fn parse_res(seq: &str) -> Vec<Residue> {
        seq.bytes()
            .map(|b| Residue::from_ascii(b).expect("valid ASCII residue"))
            .collect()
    }

    fn needs_3d_reference(
        construct: &[Residue],
        parent: Option<&[Residue]>,
        centroid: &[Residue],
    ) -> bool {
        if !is_seq_ungapped_1to1_via_frame_projection(construct, centroid) {
            return true;
        }
        parent.is_some_and(|p| !is_seq_ungapped_1to1_via_frame_projection(p, centroid))
    }

    fn phase_a_aligned_cols(query: &[Residue], centroid: &[Residue]) -> Vec<Option<CentroidCol0>> {
        evaluate_construct_domain_violations_with_3d_core(
            &ConstructViolationEvalSpec {
                query,
                centroid,
                clade_profile: None,
                contact_positions: &[],
                is_exact_vault_member: false,
                has_explicit_reference_parent: false,
                explicit_parent_residues: None,
                best_parent_member_residues: None,
                reference_3d_residues: None,
            },
            Vec::new,
        )
        .expect("valid Phase-A evaluation")
        .query_to_centroid_col
    }

    fn build_synthetic_hoisted_and_indel_3d(
        centroid: &[Residue],
    ) -> (
        HoistedClusterEpistasisTable,
        Vec<Indel3dAtomSite>,
        Vec<Option<usize>>,
    ) {
        let len = centroid.len();
        let mut col_residue_masks = vec![[SampledRowBitmask::default(); 21]; len];
        for (col_idx, &res) in centroid.iter().enumerate() {
            let aa_idx = res.as_usize().min(20);
            for row in 0..32 {
                col_residue_masks[col_idx][aa_idx].set(row);
            }
        }
        let hoisted = HoistedClusterEpistasisTable::from_input(HoistedEpistasisBuildInput {
            centroid_residues: centroid.to_vec(),
            sampled_rows: 32,
            effective_neff: 24.0,
            col_residue_masks,
            dms_delta_e: vec![[-1.25; 20]; len],
            ultraconserved_flags: vec![false; len],
            dominant_residues: centroid.to_vec(),
            epistasis_report: ColumnEpistasisReport {
                cluster_id: ClusterId::ZERO,
                evaluated_seqs: 32,
                active_columns: 0,
                coordinate_frame: EpistasisCoordinateFrame::Centroid,
                top_couplings: Vec::new(),
            },
            apc_init: ApcMiInitMode::ComputeIfDeep,
        });
        let sites: Vec<Indel3dAtomSite> = (0..len)
            .map(|i| Indel3dAtomSite {
                ca_xyz: [(i as f32) * 3.8, 0.0, 0.0],
                chain_seg_id: 0,
                reliability: SiteFusionReliability::NEUTRAL,
                ss_class: IndelSsClass::HelixInterior,
                mpnn_info_unit: OptionalUnitQ8::NONE,
            })
            .collect();
        let col_to_atom: Vec<Option<usize>> = (0..len).map(Some).collect();
        (hoisted, sites, col_to_atom)
    }

    #[test]
    fn needs_3d_indel_context_matches_frame_projection_reference_for_constructs() {
        let centroid = parse_res("ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY");
        let exact_cols = phase_a_aligned_cols(&centroid, &centroid);

        // 1. Empty sequences (`0/0` vs `0/N` vs `N/0`)
        assert_eq!(
            needs_3d_indel_context(&[], Some(&[]), None, &[]),
            needs_3d_reference(&[], None, &[])
        );
        assert_eq!(
            needs_3d_indel_context(&[], None, None, &centroid),
            needs_3d_reference(&[], None, &centroid)
        );
        assert_eq!(
            needs_3d_indel_context(&centroid, None, None, &[]),
            needs_3d_reference(&centroid, None, &[])
        );

        // 2. Exact identity (`construct == centroid`) with and without parent
        assert!(!needs_3d_indel_context(
            &centroid,
            Some(&exact_cols),
            None,
            &centroid
        ));
        assert!(!needs_3d_indel_context(
            &centroid,
            Some(&exact_cols),
            Some(&centroid),
            &centroid
        ));

        // 3. Ungapped point substitutions (`D_2 <= 64`, 1..3 mutations)
        let mut sub_mut = centroid.clone();
        sub_mut[10] = Residue::V;
        sub_mut[25] = Residue::A;
        let sub_cols = phase_a_aligned_cols(&sub_mut, &centroid);
        assert_eq!(
            needs_3d_indel_context(&sub_mut, Some(&sub_cols), None, &centroid),
            needs_3d_reference(&sub_mut, None, &centroid)
        );
        assert!(!needs_3d_indel_context(
            &sub_mut,
            Some(&sub_cols),
            None,
            &centroid
        ));
        assert_eq!(
            needs_3d_indel_context(&sub_mut, None, None, &centroid),
            needs_3d_reference(&sub_mut, None, &centroid)
        );

        // 4. Construct internal deletion, internal insertion, and equal-length paired del+ins
        let mut del_seq = centroid.clone();
        del_seq.remove(30);
        let mut ins_seq = centroid.clone();
        ins_seq.insert(30, Residue::G);
        let mut paired_indel = centroid[2..].to_vec();
        paired_indel.extend_from_slice(&[Residue::G, Residue::G]);

        for gapped_construct in [&del_seq, &ins_seq, &paired_indel] {
            let cols = phase_a_aligned_cols(gapped_construct, &centroid);
            assert!(needs_3d_indel_context(
                gapped_construct,
                Some(&cols),
                None,
                &centroid
            ));
            assert_eq!(
                needs_3d_indel_context(gapped_construct, Some(&cols), None, &centroid),
                needs_3d_reference(gapped_construct, None, &centroid)
            );
        }
    }

    #[test]
    fn needs_3d_indel_context_matches_frame_projection_reference_for_parents() {
        let centroid = parse_res("ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY");
        let mut sub_mut = centroid.clone();
        sub_mut[10] = Residue::V;
        sub_mut[25] = Residue::A;
        let sub_cols = phase_a_aligned_cols(&sub_mut, &centroid);

        let mut distinct_ungapped_parent = centroid.clone();
        distinct_ungapped_parent[15] = Residue::S;
        let mut del_seq = centroid.clone();
        del_seq.remove(30);
        let mut ins_seq = centroid.clone();
        ins_seq.insert(30, Residue::G);
        let mut paired_indel = centroid[2..].to_vec();
        paired_indel.extend_from_slice(&[Residue::G, Residue::G]);

        assert!(!needs_3d_indel_context(
            &sub_mut,
            Some(&sub_cols),
            Some(&sub_mut),
            &centroid
        ));
        assert_eq!(
            needs_3d_indel_context(
                &sub_mut,
                Some(&sub_cols),
                Some(&distinct_ungapped_parent),
                &centroid
            ),
            needs_3d_reference(&sub_mut, Some(&distinct_ungapped_parent), &centroid)
        );
        for gapped_parent in [&del_seq, &ins_seq, &paired_indel] {
            assert!(needs_3d_indel_context(
                &sub_mut,
                Some(&sub_cols),
                Some(gapped_parent),
                &centroid
            ));
            assert_eq!(
                needs_3d_indel_context(&sub_mut, Some(&sub_cols), Some(gapped_parent), &centroid),
                needs_3d_reference(&sub_mut, Some(gapped_parent), &centroid)
            );
        }
    }

    #[test]
    fn needs_3d_indel_context_rejects_gaps_clips_shifts_and_non_monotonic_cols() {
        let centroid = parse_res("ACDEFGHIKLMNPQRSTVWY");
        let mut mut_seq = centroid.clone();
        mut_seq[5] = Residue::A;
        let base_cols: Vec<Option<CentroidCol0>> = (0..centroid.len())
            .map(CentroidCol0::try_from_usize)
            .collect();
        assert!(!needs_3d_indel_context(
            &mut_seq,
            Some(&base_cols),
            None,
            &centroid
        ));

        // Internal gap (`None`)
        let mut gapped = base_cols.clone();
        gapped[7] = None;
        assert!(needs_3d_indel_context(
            &mut_seq,
            Some(&gapped),
            None,
            &centroid
        ));

        // Boundary clip (`cols.len() != construct.len()`)
        assert!(needs_3d_indel_context(
            &mut_seq,
            Some(&base_cols[..centroid.len() - 1]),
            None,
            &centroid
        ));

        // Shifted coordinates (`Some(i + 1)`)
        let shifted: Vec<Option<CentroidCol0>> = (0..centroid.len())
            .map(|i| CentroidCol0::try_from_usize(i + 1))
            .collect();
        assert!(needs_3d_indel_context(
            &mut_seq,
            Some(&shifted),
            None,
            &centroid
        ));

        // Non-monotonic swap (`[.., Some(6), Some(5), ..]`)
        let mut swapped = base_cols.clone();
        swapped.swap(5, 6);
        assert!(needs_3d_indel_context(
            &mut_seq,
            Some(&swapped),
            None,
            &centroid
        ));

        // Duplicate column index (`Some(5), Some(5)`)
        let mut dup = base_cols;
        dup[6] = dup[5];
        assert!(needs_3d_indel_context(
            &mut_seq,
            Some(&dup),
            None,
            &centroid
        ));
    }

    #[test]
    fn high_divergence_ungapped_homolog_skips_3d_with_zero_ulp_fitness_parity() {
        let centroid = parse_res("ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY");
        // Introduce 12 spread-out substitutions (`D_2 > 64`, forcing `FrameProjection::build`
        // onto `Aligned` where `.is_one_to_one() == false`), yet still strictly ungapped 1:1.
        let mut diverged = centroid.clone();
        for idx in (3..centroid.len()).step_by(5) {
            diverged[idx] = if diverged[idx] == Residue::W {
                Residue::A
            } else {
                Residue::W
            };
        }
        assert!(
            !FrameProjection::<Construct, pvault_core::types::CentroidCol>::build(
                &diverged, &centroid
            )
            .is_one_to_one(),
            "test precondition: D_2 > 64 must fall off FrameProjection::is_one_to_one()"
        );
        let cols = phase_a_aligned_cols(&diverged, &centroid);
        assert!(
            is_aligned_cols_ungapped_1to1(&cols, diverged.len(), centroid.len()),
            "Phase-A Gotoh alignment must remain strictly 1:1 on spread substitutions"
        );
        assert!(!needs_3d_indel_context(
            &diverged,
            Some(&cols),
            None,
            &centroid
        ));

        let (hoisted, sites, col_to_atom) = build_synthetic_hoisted_and_indel_3d(&centroid);
        let ctx = Indel3dContext {
            sites: &sites,
            col_to_atom: &col_to_atom,
            msa_context: MsaFusionContext::new_sanitized(24.0, 0.8),
        };
        let without_3d = hoisted.evaluate_construct_residues_with_mode_and_3d(
            &diverged,
            AlignmentFrameMode::GlocalDomainOverhang,
            None,
        );
        let with_3d = hoisted.evaluate_construct_residues_with_mode_and_3d(
            &diverged,
            AlignmentFrameMode::GlocalDomainOverhang,
            Some(ctx),
        );
        assert_eq!(
            without_3d.delta_e_indep.to_bits(),
            with_3d.delta_e_indep.to_bits()
        );
        assert_eq!(
            without_3d.delta_e_epistatic.to_bits(),
            with_3d.delta_e_epistatic.to_bits()
        );
        assert_eq!(
            without_3d.delta_e_total.to_bits(),
            with_3d.delta_e_total.to_bits()
        );
        assert_eq!(without_3d.mutated_positions, with_3d.mutated_positions);
    }

    #[test]
    fn exact_phase_a_provenance_blocks_four_terminus_overhang_subslice_false_negative() {
        // Adversarial four-terminus overlap Gotoh DP counterexample (`INV-DP-SYMMETRIC-OVERHANG-1`):
        // - `N30 = non-repetitive 30 aa` (prevents homopolymer shift shortcuts)
        // - `C = N30 + C*10 + W*21` (len = 61)
        // - `sub = N30 + G + C*10 + W*20` (len = 61)
        // - `full_query = sub + D*5` (len = 66)
        // Phase A (`full_query` vs `C`) aligns `full_query[0..61]` 1:1 onto `C[0..61]` with `D*5`
        // as `None` C-overhang (`S_N30 + 296` vs `S_N30 + 294` with forced `D->W`), whereas
        // `FrameProjection::build(sub, C)` inserts `G` at pos 30 and takes a free C-terminal
        // centroid overhang `C[60] = W` (`S_N30 + 298 > S_N30 + 296`)!
        let n30 = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKL";
        let mut c_str = String::from(n30);
        c_str.push_str(&"C".repeat(10));
        c_str.push_str(&"W".repeat(21));
        let centroid = parse_res(&c_str);

        let mut sub_str = String::from(n30);
        sub_str.push('G');
        sub_str.push_str(&"C".repeat(10));
        sub_str.push_str(&"W".repeat(20));
        let sub = parse_res(&sub_str);

        let mut full_str = sub_str;
        full_str.push_str("DDDDD");
        let full_query = parse_res(&full_str);

        let full_cols = phase_a_aligned_cols(&full_query, &centroid);
        assert_eq!(full_cols.len(), 66);
        assert!(
            is_aligned_cols_ungapped_1to1(&full_cols[0..61], 61, 61),
            "test precondition: Phase-A full_query aligns [0..61] 1:1 to C[0..61]"
        );
        assert!(full_cols[61..66].iter().all(Option::is_none));

        // Exact Phase-A provenance MUST reject the strict C-cropped subslice (`eval_hi = 61 < 66`)!
        let extracted =
            extract_exact_phase_a_aligned_cols(Some(&full_cols), full_query.len(), 0, 61, false);
        assert!(
            extracted.is_none(),
            "strict subslice must be rejected under INV-DP-SYMMETRIC-OVERHANG-1"
        );
        assert!(needs_3d_indel_context(&sub, extracted, None, &centroid));
        assert_eq!(
            needs_3d_indel_context(&sub, extracted, None, &centroid),
            needs_3d_reference(&sub, None, &centroid)
        );

        // Verify that `sub` genuinely triggers 3D insertion physics (so skipping `Indel3dContext`
        // would have broken 0-ULP parity!).
        let (hoisted, sites, col_to_atom) = build_synthetic_hoisted_and_indel_3d(&centroid);
        let ctx = Indel3dContext {
            sites: &sites,
            col_to_atom: &col_to_atom,
            msa_context: MsaFusionContext::new_sanitized(24.0, 0.8),
        };
        let without_3d = hoisted.evaluate_construct_residues_with_mode_and_3d(
            &sub,
            AlignmentFrameMode::GlocalDomainOverhang,
            None,
        );
        let with_3d = hoisted.evaluate_construct_residues_with_mode_and_3d(
            &sub,
            AlignmentFrameMode::GlocalDomainOverhang,
            Some(ctx),
        );
        assert_ne!(
            without_3d.delta_e_total.to_bits(),
            with_3d.delta_e_total.to_bits(),
            "counterexample subslice must exercise 3D insertion physics when Indel3dContext is active"
        );

        // M1-exemption provenance checks:
        let m1_cols: Vec<Option<CentroidCol0>> = std::iter::once(None)
            .chain((0..5).map(CentroidCol0::try_from_usize))
            .collect();
        // Proven Phase-A M1 strip with `cols[0] == None` succeeds.
        assert_eq!(
            extract_exact_phase_a_aligned_cols(Some(&m1_cols), 6, 1, 6, true).map(<[_]>::len),
            Some(5)
        );
        // Unproven Phase-A M1 strip (`phase_a_stripped_leading_m1 = false`) rejects `eval_lo = 1`.
        assert!(extract_exact_phase_a_aligned_cols(Some(&m1_cols), 6, 1, 6, false).is_none());
        // Claiming Phase-A M1 strip when `cols[0].is_some()` rejects defensively.
        let non_m1_cols: Vec<Option<CentroidCol0>> =
            (0..6).map(CentroidCol0::try_from_usize).collect();
        assert!(extract_exact_phase_a_aligned_cols(Some(&non_m1_cols), 6, 1, 6, true).is_none());
    }
}
