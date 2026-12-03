//! Non-Overlapping Multi-Domain Cover Selection, Window Clamping, and Clade/Epistasis Evaluation
//! (`pvault_audit::chain_eval::domain_cover`).

mod intervals;
mod parent_scope;
mod stage2_eval;

use pvault_core::epistasis::GLOCAL_MIN_DOMAIN_LEN;

const MIN_PARENT_FITNESS_IDENTITY_PCT: f32 = 90.0;
/// Minimum aligned mature columns and scored span width (`50 aa`, identical to
/// `GLOCAL_MIN_DOMAIN_LEN`) required for every admitted `DomainScoped` construct so Durbin glocal
/// zero-overhang scoring is strictly engaged (`INV-PR4-FITNESS-SCOPE-1`).
const MIN_DOMAIN_SCOPED_SPAN_AA: usize = GLOCAL_MIN_DOMAIN_LEN as usize;
/// Minimum uncovered interval length (`45 aa`; canonical autonomous globular fold minimum,
/// Wheelan et al. 2000; Finn et al. 2011) eligible for Pass-2 multi-domain cover search
/// (`INV-W2A-COVER-INTERVALS-1`).
const MIN_UNCOVERED_DOMAIN_SEGMENT_LEN: usize = 45;

#[cfg(test)]
pub(crate) use self::intervals::{
    AlignedQueryBlock, aligned_intervals_from_cols, aligned_intervals_from_cols_with_map,
    compute_aligned_span_and_unaudited_segments_with_topology,
    is_segment_non_globular_idr_or_sp_overhang, strip_micro_islands_fixed_point,
};
pub(crate) use self::intervals::{
    ChainDomainArchitecture, DomainCoverSegment, collect_pass1_cover_indices_and_uncovered,
    compute_domain_cover_topologies, extract_effective_domain_topology,
    find_uncovered_domain_segments, is_flank_idr_or_sp_tm_overhang,
    select_non_overlapping_domain_cover,
};
pub(super) use self::intervals::{
    ClusterParentMatch, ClusterParentMatchSpec, compute_window_aligned_identity_counts,
    expand_window_cols_to_construct,
};

#[cfg(test)]
pub(crate) use self::parent_scope::{
    DomainScopedFitnessGuards, FitnessScopeCandidate, compute_mature_scored_span_and_count,
    partition_parent_mutations_by_scored_span, resolve_fitness_scope,
};
pub(crate) use self::parent_scope::{InitiatorMet1Exemption, detect_synthetic_initiator_m1_vs_ref};
pub(super) use self::parent_scope::{
    ParentDomainScopeInput, align_query_slice_to_explicit_parent,
    align_query_slice_to_explicit_parent_with_proj, aligned_coverage_pct,
    apply_parent_domain_scope_to_summary, drop_leading_residue_from_map,
    resolve_explicit_parent_fitness_scope,
};

pub(crate) use self::stage2_eval::CachedDomainEvoEntry;
#[cfg(test)]
pub(crate) use self::stage2_eval::MultiDomainFitnessAccumulator;
#[cfg(test)]
pub(crate) use self::stage2_eval::{
    CachedDomainTableEntry, DomainTableCacheRequest, MultiDomainFitnessInput,
    SegmentPass2PolicyCtx, build_multidomain_fitness_outcome, initial_potts_solve_policy,
    initial_primary_pool_pass2_policy, pre_reduce_multidomain_cluster_plans,
    resolve_segment_pool_pass2_policy,
};
pub(super) use self::stage2_eval::{
    MultiDomainEvalState, MultidomainWindowEvalInput, is_exact_wt_zero_point,
};
