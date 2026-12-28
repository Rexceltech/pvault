//! Single-Chain Biophysical, Motif, Evolutionary, & 3D Audit Evaluation
//! (`pvault_query::service::audit::chain_eval`).

pub(crate) mod biology;
mod diagnostics_view;
mod domain_cover;
pub(crate) mod excised_active_site;
pub(crate) mod frames;
pub(crate) mod holo_propagate;
#[cfg(test)]
pub(crate) use self::motifs::ExpPdbCoverageAuthority;
pub(crate) mod motifs;
pub(crate) mod outcomes;
pub(crate) mod pvtopo;
pub(crate) mod pvvep;
pub(crate) mod spine;
#[cfg(test)]
pub(crate) use self::spine::{
    Tm3dChainEvalCache, TmSpan3dEnvironment, apply_3d_tm_corroboration_and_globular_filter,
    classify_tm_helix_3d_slab_evidence, order_shared_assemblies_for_interface_projection,
};

#[cfg(test)]
pub(crate) use self::biology::TaxonomicKingdom;
pub(crate) use self::biology::{
    ChainBiologyClass, ChainTopologyClass, IgBiologyClass, LowComplexityPresentation,
    PredictedSpClampOutcome, ResolvedSignalPeptide, SequenceComplexityClass,
};
pub(crate) use self::diagnostics_view::is_catalytic_or_prosite_active_site_motif;
#[cfg(test)]
pub(crate) use self::diagnostics_view::stamp_active_site_flags_on_site_track as stamp_active_site_flags_on_site_track_for_test;
#[cfg(test)]
pub(super) use self::domain_cover::MultiDomainFitnessAccumulator;
#[cfg(test)]
pub(crate) use self::domain_cover::fitness_guards::TradeoffConservationSignal;
#[cfg(test)]
pub(crate) use self::domain_cover::fitness_guards::multidomain_cleaved_exempt_n_cols_for_test;
#[cfg(test)]
pub(crate) use self::domain_cover::fitness_guards::{
    ExplicitFitnessGuard, FitnessAnchoringMode, FitnessViolationSeverityCap,
    InternalConservationDefect, InternalDefectKind, apply_clade_violation_cap_to_fitness_outcome,
    build_buried_structured_core_centroid_states, has_high_confidence_core_deletion,
};
#[cfg(test)]
pub(crate) use self::domain_cover::{
    AlignedExplicitParentSlice, align_query_slice_to_explicit_parent,
    compute_aligned_span_and_unaudited_segments_with_topology,
    resolve_multidomain_window_parent_slice_bounds, resolve_stage2_explicit_parent_slice_bounds,
};
#[cfg(test)]
pub(crate) use self::domain_cover::{
    AlignedQueryBlock, CachedDomainTableEntry, DomainScopedFitnessGuards, DomainTableCacheRequest,
    FitnessScopeCandidate, HoistedStage4HandoffRole, InitiatorMet1Exemption,
    MultiDomainFitnessInput, SegmentPass2PolicyCtx, aligned_intervals_from_cols,
    aligned_intervals_from_cols_with_map, build_multidomain_fitness_outcome,
    compute_mature_scored_span_and_count, detect_synthetic_initiator_m1_vs_ref,
    forced_full_gemme_counter_snapshot, initial_gemme_build_policy, initial_potts_solve_policy,
    initial_primary_pool_pass2_policy, is_segment_non_globular_idr_or_sp_overhang,
    partition_parent_mutations_by_scored_span, pre_reduce_multidomain_cluster_plans,
    resolve_fitness_scope, resolve_mature_scored_span_and_count_with_centroid,
    resolve_segment_pool_pass2_policy, select_non_overlapping_domain_cover,
    strip_micro_islands_fixed_point, with_forced_full_gemme, with_forced_full_gemme_counter,
};
pub(crate) use self::domain_cover::{
    CachedDomainEvoEntry, DomainCoverSegment, collect_pass1_cover_indices_and_uncovered,
    compute_domain_cover_topologies, extract_effective_domain_topology,
    find_uncovered_domain_segments, is_flank_idr_or_sp_tm_overhang,
};
pub(crate) use self::frames::ExpressedPolypeptide;
#[cfg(test)]
pub(crate) use self::frames::MatureCargoView;
pub(super) use self::motifs::StructuredLiabilityMotif;
#[cfg(test)]
pub(super) use self::motifs::{
    ContextualMotifContext, PartitionedChainMotifs, partition_chain_motifs,
    scan_mature_nglyc_sequon_spans, scan_sequence_motifs_with_projected_3di,
};
pub(crate) use self::outcomes::{
    AuditSuiteRequest, ChainBayesianEvidence, CladeEvalOutcome, DomainCompleteness,
    FitnessEvalOutcome, FitnessVerdict, InterchainDisulfideCoverage, MembraneZeroTmPolicy,
    OneDDiagnosticsContext, ResolvedClusterAnchor, ShallowCladeReason, SurfaceCysEval,
    SurfaceEvalBounds, TradeoffStabilitySignal, VaultDepthClass,
    requires_interchain_disulfide_verification,
};
#[cfg(test)]
pub(crate) use self::outcomes::{
    CladeAlignmentStats, DeepCladeEvidence, ReferenceAnchor, ResolvedClusterAnchorSpec,
    Structural3dRegime, SurfaceCysEvalContext,
};
pub(crate) use self::spine::AssemblyInterfaceMaskInput;
#[cfg(test)]
pub(crate) use self::spine::HeaderTemplatePin;
#[cfg(test)]
pub(crate) use pvault_core::types::ReferenceAccessionTier;

use self::diagnostics_view::{
    assemble_and_finalize_chain_viability, evaluate_chain_mature_buffer_and_cleavage,
};
use self::domain_cover::ChainDomainArchitecture;
#[cfg(not(test))]
use self::domain_cover::select_non_overlapping_domain_cover;
use self::frames::{CargoToExpressedFrame, ExpressedSpContext, ExpressedSpOrigin};
use self::motifs::{MotifMergePdomInputs, partition_and_merge_chain_motifs};
use super::diagnostics::DiagnosticSink;
use super::diagnostics::input_and_suite::{BatchDmsDiagOutcome, DmsWindowUnalignedOrigin};
use super::dto::{
    ChainViabilityDto, CofactorAnnotationDto, ConstructAuditQuery, ConstructDomainSpanDto,
};
use super::linkers_orthologs::{
    ChainVaultAnnotations, DomainEvalChainContext, IgClassifyInput, LabeledDomainSpan,
    PdomFamilySummary, PdomSpanOrigin, PreDomakPdomResult, classify_ig_biology_class,
    resolve_large_n_fusion_tag,
};
use super::structural_model::ChainStructuralModel;
use super::surface_and_rescue::PrecomputedChainSpineCore;
use pvault_core::biophysics::{
    BiophysicsSummaryDto, BuiltInFusionTagHit, CleavageEvalOptions, CleavageMatureProfileDto,
    ConstructCompartmentIntent, ExtremeCTagPolicy, IsoelectricBufferAuditDto,
    MembraneNTermTopology, PredictedSpClampPolicy, SignalPeptideOverride, TopologySpanDto,
    TopologySpanKind,
};
use pvault_core::epistasis::{
    BatchEvalOptions, BatchEvalResult, BatchLeaderboardMeta, BatchParentPolicy,
    ColumnEpistasisReport, ConstructBatchRankEntry, EpistasisGatingMode, MAX_CONSTRUCT_BATCH_SIZE,
    PerResidue3dSiteTrack,
};
use pvault_core::types::{
    ClusterId, CofactorCode, Construct, ConstructPos1, ConstructSpan1, FrameMask, PolypeptideSlice,
    Residue, SeqId,
};
use pvault_query::colabfold::{ParsedFastaChain, SynthesizedMsaBundle};
use pvault_query::reader::search::TransitiveClusterHit;
use pvault_query::reader::{HoistedClusterEpistasisTable, MAX_DMS_WINDOW_COLS, WindowedDmsReport};
use pvault_query::service::discovery::PrecomputedCluster3d;
use pvault_storage::backend::VaultStorage;

/// Initial cluster-derived vault annotations and cofactor hints produced in Stage 1 and moved
/// by value into Stage 2 to construct [`ResolvedClusterAnchor`] (`INV-P0-3-STAGE2-ANCHOR-SSOT-1`).
struct Stage1ClusterMetadata {
    pub(crate) annotations: ChainVaultAnnotations,
    pub(crate) raw_cofactor_hints: Vec<String>,
}

/// **Stage 1** read-only producer output: cargo-frame + frame-rebasing 1D biology, single
/// canonical cargo cleavage profile, pre-3D/TM-corroborated base crop, and initial domain cover /
/// `.pdom` architecture (`INV-W3-FORWARD-DAG-1`, `INV-W3-CLEAVAGE-CROP-SSOT-6`).
///
/// Cluster annotations and cluster-derived `raw_cofactor_hints` are transferred into Stage 2's
/// [`ResolvedClusterAnchor`] rather than stored here, making stale pre-demotion reads in Stages 3
/// and 4 unrepresentable at compile time (`INV-P0-3-STAGE2-ANCHOR-SSOT-1`).
pub(crate) struct ChainBiologyStage1<'a> {
    pub(crate) frame: CargoToExpressedFrame,
    pub(crate) expressed_sp_ctx: Option<ExpressedSpContext>,
    pub(crate) resolved_sp: ResolvedSignalPeptide,
    pub(crate) bio: BiophysicsSummaryDto,
    pub(crate) domain_arch: ChainDomainArchitecture<'a>,
    pub(crate) expressed_cleavage_opts: CleavageEvalOptions,
    pub(crate) cargo_cleavage_profile: CleavageMatureProfileDto,
    pub(crate) topology_spans: Vec<TopologySpanDto>,
    pub(crate) alpha_tm_posteriors: Vec<Option<f32>>,
    pub(crate) signal_peptide_cleavage_pos: Option<ConstructPos1>,
    pub(crate) rescued_tm_spans: Vec<ConstructSpan1>,
    pub(crate) tm_3d_cache: Option<spine::Tm3dChainEvalCache<'a>>,
    pub(crate) has_omp_beta_barrel: bool,
    pub(crate) organelle_transit_verdict: pvtopo::OrganelleTransitVerdict,
}

/// **Stage 2** read-only producer output: unified `0..=N` homology, clade conservation, and
/// mutational `ΔE` fitness evaluation (`INV-W3-FORWARD-DAG-1`, `INV-W3-RW12-NEFF-2`,
/// `INV-W3-UNIFIED-N1-NGE2-5`, `INV-P0-3-STAGE2-ANCHOR-SSOT-1`).
///
/// [`ResolvedClusterAnchor`] is the exclusive SSOT for resolved vault annotations, cluster-derived
/// `raw_cofactor_hints`, clade outcome/Neff, clade profile, aligned query columns, and hoisted
/// epistasis table.
#[cfg_attr(test, derive(Default))]
pub(crate) struct ChainHomologyStage2 {
    pub(crate) anchor: ResolvedClusterAnchor,
    pub(crate) fitness_outcome: FitnessEvalOutcome,
    /// Non-leader construct-vs-parent glocal crop counts carried from Stage 2 into Stage 4
    /// post-Stage-3 severed-domain abstention (`RCA-2`; invariant under 3D-template narrowing).
    pub(crate) explicit_parent_glocal_crop: outcomes::ExplicitParentGlocalCrop,
    pub(crate) domain_evo_cache: Vec<CachedDomainEvoEntry>,
    /// Parent-anchored primary 3D template resolved strictly when `explicit_parent.is_some()` and
    /// `explicit_parent.residues != cargo_chain.residues` (`INV-W11B-PARENT-FITNESS-3D-SSOT-3`).
    pub(crate) parent_fitness_3d: Option<std::sync::Arc<PrecomputedCluster3d>>,
    /// Exact pinned vault sequence ID resolved in Stage 2 (`INV-W3B-MSA-PINNED-SEQID-5`), handed
    /// off into Stage-4 `PrimaryChainVepHandoff` for 1:1 MSA stratification parity with
    /// `optimize_construct`.
    pub(crate) pinned_seq_id: Option<pvault_core::types::SeqId>,
}

/// **Stage 3** read-only producer output: 3.1 Admission + Per-Domain Holo + `.pdom` Backfill +
/// `resolved_3d_mask` -> 3.3 Unified `0..=N` Factual 3D Surface, Holo & Cysteine Redox
/// (`INV-W3-RW6-STAGE3-ORDER-4`, `INV-W3-UNIFIED-N1-NGE2-5`).
#[cfg_attr(test, derive(Default))]
pub(crate) struct ChainStructureStage3 {
    pub(crate) structural_model: ChainStructuralModel,
    pub(crate) topology_spans: Vec<TopologySpanDto>,
    pub(crate) signal_peptide_cleavage_pos: Option<ConstructPos1>,
    pub(crate) final_pdom: PreDomakPdomResult,
    pub(crate) stage3_compartment_flags: biology::CompartmentHintFlags,
}

pub(crate) use frames::{EvaluatedChainKind, PreparedChainState, ShortCircuitReason};

#[derive(Clone)]
pub(crate) struct PrecomputedChainSpine {
    pub(super) matched_motifs: Vec<pvault_query::prosite::MatchedCatalogMotifDto>,
    pub(super) pre_resolved_3d: Option<std::sync::Arc<PrecomputedCluster3d>>,
    pub(super) core: PrecomputedChainSpineCore,
    pub(super) pvtopo: Option<pvtopo::PvTopoSpineCache>,
    pub(super) quaternary_interface_mask: FrameMask<Construct>,
    pub(super) interchain_3d_mask: FrameMask<Construct>,
    pub(super) interchain_disulfide_mask: FrameMask<Construct>,
    pub(super) cofactor_pocket_mask: FrameMask<Construct>,
    pub(super) vetted_cofactor_contacts: holo_propagate::VettedCofactorContactsBuf,
    pub(super) vetted_primary_metal_atom_contacts:
        holo_propagate::VettedPrimaryMetalAtomContactsBuf,
    pub(super) direct_fes_cys_construct_indices: Vec<usize>,
    pub(super) verified_3d_cofactors: Vec<CofactorCode>,
    pub(super) verified_3d_cofactor_spans: Vec<holo_propagate::ObservedHoloLigand>,
    pub(super) sibling_apo_corroboration: holo_propagate::SiblingApoCorroboration,
    pub(super) exp_pdb_cofactor_census: holo_propagate::ExpPdbCofactorCensusSummary,
    pub(super) has_shared_3d_co_complex: bool,
    /// `true` iff Phase A resolved `pre_resolved_3d` on an aligned WT `explicit_parent` reference
    /// (`INV-W14B-PARENT-3D-ANCHOR-SSOT-1`), skipping Phase-C mutant-crystal solved promotion and
    /// enabling Stage-2 parent-fitness 3D reuse without redundant `.p3d` lookup.
    pub(super) is_parent_anchored_3d: bool,
    /// `true` iff Stage-1/Stage-5 pre-novelty optimistically stripped a predicted signal peptide
    /// (`novelty_core_spans[idx].is_some()`) before Stage 1 `PVTOPO01`/cleavage evaluated
    /// (`INV-W14B-MTP-ABSTENTION-AND-COVERAGE-PARITY-5`).
    pub(super) optimistic_novelty_sp_stripped: bool,
    pub(super) monomer_pref: pvault_query::service::structure3d::MonomerAssemblyPreference,
}

impl PrecomputedChainSpine {
    pub(crate) fn empty_short_circuit(seq_len: usize) -> Self {
        Self {
            matched_motifs: Vec::new(),
            pre_resolved_3d: None,
            core: PrecomputedChainSpineCore::empty_short_circuit(),
            pvtopo: None,
            quaternary_interface_mask: FrameMask::falses(seq_len),
            interchain_3d_mask: FrameMask::falses(0),
            interchain_disulfide_mask: FrameMask::falses(seq_len),
            cofactor_pocket_mask: FrameMask::falses(seq_len),
            vetted_cofactor_contacts: holo_propagate::VettedCofactorContactsBuf::empty(),
            vetted_primary_metal_atom_contacts:
                holo_propagate::VettedPrimaryMetalAtomContactsBuf::empty(),
            direct_fes_cys_construct_indices: Vec::new(),
            verified_3d_cofactors: Vec::new(),
            verified_3d_cofactor_spans: Vec::new(),
            sibling_apo_corroboration: holo_propagate::SiblingApoCorroboration::None,
            exp_pdb_cofactor_census: holo_propagate::ExpPdbCofactorCensusSummary::default(),
            has_shared_3d_co_complex: false,
            is_parent_anchored_3d: false,
            optimistic_novelty_sp_stripped: false,
            monomer_pref:
                pvault_query::service::structure3d::MonomerAssemblyPreference::PreferSameSpeciesOrMonomer,
        }
    }

    #[inline]
    pub(crate) fn tm_3d_tracks(
        &self,
    ) -> (
        Option<self::spine::Tm3dTemplateTrack<'_>>,
        Option<self::spine::Tm3dTemplateTrack<'_>>,
    ) {
        let primary = self
            .pre_resolved_3d
            .as_deref()
            .zip(self.core.projection.as_ref())
            .map(|(p3d_ctx, proj)| self::spine::Tm3dTemplateTrack { p3d_ctx, proj });
        let afdb = self
            .core
            .afdb_disorder_track
            .as_ref()
            .map(|t| self::spine::Tm3dTemplateTrack {
                p3d_ctx: t.p3d.as_ref(),
                proj: &t.projection,
            });
        (primary, afdb)
    }
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum ComplexStoichiometryKind {
    #[default]
    Monomer = 0,
    Homomer = 1,
    Heteromer = 2,
}

const _: () = assert!(core::mem::size_of::<ComplexStoichiometryKind>() == 1);
const _: () = assert!(core::mem::size_of::<Option<ComplexStoichiometryKind>>() == 1);

impl ComplexStoichiometryKind {
    #[inline]
    pub(crate) const fn is_multimer(self) -> bool {
        !matches!(self, Self::Monomer)
    }
}

pub(crate) struct SingleChainAuditInput<'a> {
    pub(super) idx: usize,
    pub(super) chain_kind: EvaluatedChainKind,
    pub(super) stoichiometry: ComplexStoichiometryKind,
    pub(super) vault_depth: VaultDepthClass,
    /// Full expressed construct sequence (`1..=L_exp`).
    pub(super) expressed_chain: &'a ParsedFastaChain,
    /// Ingress raw-to-expressed coordinate map (`INV-W1-COORD-SSOT-4`).
    pub(super) coord_map: &'a crate::fasta_input::RawToExpressedCoordMap,
    /// Cargo-frame evaluation chain (`1..=L_cargo`; identical to `expressed_chain` when
    /// `builtin_fusion.is_none()`).
    pub(super) chain: &'a ParsedFastaChain,
    /// Tag-stripped search cargo residues (`valid.cargo_chain.residues`), used for explicit-parent
    /// pairwise homology verification (`SYN-6`).
    pub(super) search_cargo_residues: &'a [Residue],
    pub(super) builtin_fusion: Option<BuiltInFusionTagHit>,
    pub(super) n_p1_prime_scar: pvault_core::biophysics::NProteaseP1PrimeScar,
    pub(super) conserved_cterm_epea_cache: Option<frames::ConservedCtermEpeaCache>,
    pub(super) cluster_hits: &'a [TransitiveClusterHit],
    pub(super) exact_member_anchor: Option<crate::ExactMemberAnchor>,
    pub(super) pass1_reuse_provenance: crate::search_seed::Stage1Pass1ReuseProvenance,
    pub(super) explicit_parent: Option<&'a crate::dto::ResolvedParentChain>,
    pub(super) bundle_opt: Option<&'a SynthesizedMsaBundle>,
    pub(super) query: &'a ConstructAuditQuery<'a>,
    pub(super) cluster_pin: crate::ClusterPin,
    pub(super) explicit_pin_mismatch: Option<&'a crate::search_seed::ExplicitClusterPinMismatch>,
    pub(super) seeded_unique_member_sid: Option<SeqId>,
    pub(super) spine: &'a PrecomputedChainSpine,
    pub(super) is_multi_copy_expressed_class: bool,
    pub(super) vep_status: &'a pvault_query::service::VepRuntimeStatus,
    pub(super) topo_status: &'a pvault_query::service::TopoRuntimeStatus,
}

/// Builds a consistent short-circuit [`ChainViabilityDto`] for a `TOO_SHORT_PEPTIDE`,
/// `NUCLEOTIDE_LIKE_SEQUENCE`, or `AMBIGUOUS_RESIDUE_SEQUENCE` chain with `None` for all
/// biophysical sub-audits and `{ none, none, none }` evidence coverage (`INV-W2A-NUCLEOTIDE-SHORT-CIRCUIT-5`,
/// `INV-W1A-X-GUARD-3LAYER-2`, `P1-9`, `INV-AUDIT-CHAIN-OUTCOME-TYPESTATE-2`).
pub(crate) fn build_short_circuit_chain_dto(
    idx: usize,
    chain: &ParsedFastaChain,
    _reason: ShortCircuitReason,
) -> ChainViabilityDto {
    ChainViabilityDto::new_stub(
        u32::try_from(idx + 1).unwrap_or(1),
        None,
        chain.header.clone(),
        chain.residues.len(),
        crate::dto::EvidenceCoverageDto::default(),
    )
}

pub(super) struct ChainViabilityBuildParts<'a> {
    pub(super) input: &'a SingleChainAuditInput<'a>,
    pub(super) bio: &'a BiophysicsSummaryDto,
    pub(super) organelle_transit_verdict: pvtopo::OrganelleTransitVerdict,
    pub(super) annotations: ChainVaultAnnotations,
    pub(super) neff: f32,
    pub(super) cluster_neff: Option<f32>,
    pub(super) msa_neff: Option<f32>,
    pub(super) msa_pool_rows: Option<u32>,
    pub(super) msa_source: Option<crate::dto::MsaSourceKind>,
    pub(super) homolog_count: usize,
    pub(super) liability_motifs: Vec<StructuredLiabilityMotif>,
    pub(super) cofactors: Vec<CofactorAnnotationDto>,
    pub(super) cleavage_profile: CleavageMatureProfileDto,
    pub(super) buffer_audit: Option<IsoelectricBufferAuditDto>,
    pub(super) buffer_ionizable_ambiguous: pvault_core::biophysics::IonizableAmbiguousMask,
    pub(super) disulfide_state: outcomes::ResolvedDisulfideState,
    pub(super) topology_spans: Vec<TopologySpanDto>,
    pub(super) domains: Vec<ConstructDomainSpanDto>,
    pub(super) stage2: ChainHomologyStage2,
    pub(super) stage3: ChainStructureStage3,
    pub(super) epistasis_gating_mode: Option<EpistasisGatingMode>,
    pub(super) epistasis_contact_source: Option<crate::dto::EpistasisContactSource>,
    pub(super) epistasis_contact_template: Option<String>,
    pub(super) epistasis: Option<ColumnEpistasisReport>,
    pub(super) biology: ChainBiologyClass,
    pub(super) bayesian_evidence: ChainBayesianEvidence,
    pub(super) interchain_disulfide_coverage: InterchainDisulfideCoverage,
    pub(super) redox_scope: crate::cys_partition::RedoxCxxcScope,
}

pub(super) type HoistedEpistasisTuple = (
    EpistasisGatingMode,
    ColumnEpistasisReport,
    HoistedClusterEpistasisTable,
);

/// Cohesive return bundle from single-chain audit evaluation (`INV-DMS-COFACTOR-LOCK-1`,
/// `INV-VEP-LANDSCAPE-REUSE-1`, `INV-PR1-STRUCTURAL-MODEL-SSOT-3`).
pub(crate) struct SingleChainAuditOutput {
    pub(crate) dto: ChainViabilityDto,
    pub(crate) summary: crate::ChainEvaluatedSummary,
    pub(crate) diagnostics: DiagnosticSink,
    pub(crate) hoisted: Option<HoistedEpistasisTuple>,
    /// Expressed-frame verified 3D cofactor-pocket mask (`len == expressed_len`, `Some` iff at
    /// least one verified 3D cofactor-coordinating/pocket residue is marked `true`).
    pub(crate) expressed_cofactor_pocket_mask: Option<Vec<bool>>,
    pub(crate) vep_cache: pvvep::ChainVepCache,
    /// Authoritative primary 3D template handed off from `ChainStructuralModel` to downstream
    /// `PrimaryChainVepHandoff` (`INV-PR1-STRUCTURAL-MODEL-SSOT-3`).
    pub(crate) primary_3d: Option<std::sync::Arc<PrecomputedCluster3d>>,
    pub(crate) primary_cluster_id: Option<ClusterId>,
    pub(crate) pinned_seq_id: Option<pvault_core::types::SeqId>,
    /// Flat per-residue 3D/1D site track rebased to expressed coordinates (`RM-171`).
    pub(crate) site_track: PerResidue3dSiteTrack,
    /// Stage-4 primary-cargo Layer-2 leader & confirmed-overhang context (`RM-187`).
    pub(crate) layer2_ctx: Option<pvvep::AuditIndelLayer2Context>,
}

/// Optional `PVVEP07` model and per-chain cache handoff for primary-chain batch & DMS evaluation.
pub(crate) struct BatchDmsVepInput<'a> {
    pub(crate) model: Option<&'a pvault_query::service::MappedPvvepModel>,
    pub(crate) handoff: Option<&'a mut pvvep::PrimaryChainVepHandoff>,
    pub(crate) cargo_cofactor_pocket_mask: Option<&'a [bool]>,
}

/// Exact interval-union summary of a domainless periodic synthetic tandem repeat (`INV-4`, `P2-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct PeriodicTandemRepeatSpec {
    pub(crate) period_aa: u8,
    pub(crate) covered_aa: u16,
    pub(crate) coverage_pct: u8,
}

/// Detects domainless periodic synthetic tandem repeats (`unit length 2..=8 aa`, `len >= 20 aa`,
/// exact sorted interval-union coverage `>= 80%`) in $O(7 L)$ single-pass time and $O(1)$ stack
/// space (`INV-4`, `P2-1`).
#[must_use]
fn detect_periodic_tandem_repeat(residues: &[Residue]) -> Option<PeriodicTandemRepeatSpec> {
    const MIN_REPEAT_SEQ_LEN: usize = 20;
    const MIN_PERIOD: usize = 2;
    const MAX_PERIOD: usize = 8;

    let len = residues.len();
    if len < MIN_REPEAT_SEQ_LEN {
        return None;
    }
    for period in MIN_PERIOD..=MAX_PERIOD {
        let limit = len.saturating_sub(period);
        let mut covered = 0usize;
        let mut last_end = 0usize;
        let mut i = 0usize;
        while i < limit {
            if residues[i] != residues[i + period] {
                i += 1;
                continue;
            }
            let run_s = i;
            while i < limit && residues[i] == residues[i + period] {
                i += 1;
            }
            let run_len = i - run_s;
            // Require >= 3 full tandem copies (seg_len = run_len + period >= 3 * period).
            if run_len >= period.saturating_mul(2) {
                let seg_s = run_s;
                let seg_e = run_s
                    .saturating_add(run_len)
                    .saturating_add(period)
                    .min(len);
                covered = covered.saturating_add(seg_e.saturating_sub(seg_s.max(last_end)));
                last_end = last_end.max(seg_e);
            }
        }
        if covered.saturating_mul(5) >= len.saturating_mul(4) {
            let pct = (covered.saturating_mul(100) / len).min(100);
            return Some(PeriodicTandemRepeatSpec {
                period_aa: u8::try_from(period).unwrap_or(8),
                covered_aa: u16::try_from(covered).unwrap_or(u16::MAX),
                coverage_pct: u8::try_from(pct).unwrap_or(100),
            });
        }
    }
    None
}

fn populate_domains_from_composite_3d(
    projected_domains: &[super::dto::ProjectedDomainTemplateDto],
    out: &mut super::linkers_orthologs::ChainDomainsAndLinkers,
) {
    let mut sorted: Vec<&super::dto::ProjectedDomainTemplateDto> =
        projected_domains.iter().collect();
    sorted.sort_unstable_by_key(|d| (d.query_span.start_1based(), d.query_span.end_1based()));

    let mut non_overlapping: Vec<&super::dto::ProjectedDomainTemplateDto> =
        Vec::with_capacity(sorted.len());
    for dom in sorted {
        let overlaps_prev = non_overlapping
            .last()
            .is_some_and(|prev| dom.query_span.start_1based() <= prev.query_span.end_1based());
        if !overlaps_prev {
            non_overlapping.push(dom);
        }
    }
    if non_overlapping.len() < 2 {
        return;
    }

    out.domains = non_overlapping
        .iter()
        .enumerate()
        .map(|(idx, d)| {
            let label = if d.template_accession.is_empty() || d.template_accession == "unknown" {
                format!("Domain {}", idx + 1)
            } else {
                format!("Domain {} ({})", idx + 1, d.template_accession)
            };
            ConstructDomainSpanDto {
                span: d.query_span,
                source: super::dto::ConstructDomainSource::Domak3d,
                label,
            }
        })
        .collect();
}

fn extract_expressed_sp_context(
    expressed_slice: PolypeptideSlice<'_>,
    cargo_residues: &[Residue],
    frame: CargoToExpressedFrame,
    pvtopo: Option<&pvtopo::PvTopoSpineCache>,
) -> ExpressedSpContext {
    let expressed_sp_override = pvtopo.map_or(
        SignalPeptideOverride::Predicted,
        pvtopo::PvTopoSpineCache::expressed_sp_override,
    );
    let cargo_sp_override = pvtopo.map_or(
        SignalPeptideOverride::Predicted,
        pvtopo::PvTopoSpineCache::sp_override,
    );
    let expressed_bio = BiophysicsSummaryDto::from_polypeptide_with_sp_override(
        expressed_slice,
        expressed_sp_override,
    );
    let expressed_crop = pvault_core::biophysics::compute_soluble_core_crop_with_request(
        &pvault_core::biophysics::SolubleCoreCropRequest::new(expressed_slice)
            .with_sp_override(expressed_sp_override),
    );
    let mut cleavage_pos = expressed_crop.signal_peptide_cleavage_pos;
    let mut topology_span = expressed_crop
        .topology_spans
        .into_iter()
        .find(|s| s.kind == TopologySpanKind::SignalPeptide);
    let mut origin = if expressed_bio.has_signal_peptide || cleavage_pos.is_some() {
        ExpressedSpOrigin::ExpressedNterm
    } else {
        ExpressedSpOrigin::None
    };

    // P0-5 / INV-SEAM-4 / INV-W11-SP-POSTERIOR-SSOT-2: When an N-terminal built-in fusion
    // (e.g., MBP-TEV-SP-Cargo) precedes a cargo-leading secretory signal peptide, `eval_chain`
    // lacked `N_INTACT` so detect the buried leader directly on the cargo N-terminus and project
    // it into expressed coordinates with `ExpressedSpOrigin::ShiftedFromCargo`.
    if !origin.is_active() && frame.is_shifted() && !cargo_residues.is_empty() {
        let cargo_full = PolypeptideSlice::full_length(cargo_residues);
        let cargo_crop = pvault_core::biophysics::compute_soluble_core_crop_with_request(
            &pvault_core::biophysics::SolubleCoreCropRequest::new(cargo_full)
                .with_sp_override(cargo_sp_override),
        );
        if let Some(cargo_sp_end) = cargo_crop.signal_peptide_cleavage_pos {
            origin = ExpressedSpOrigin::ShiftedFromCargo;
            cleavage_pos = Some(frame.shift_pos(cargo_sp_end));
            topology_span = cargo_crop
                .topology_spans
                .into_iter()
                .find(|s| s.kind == TopologySpanKind::SignalPeptide)
                .map(|mut ts| {
                    ts.span = frame.shift_span(ts.span);
                    ts
                });
        }
    }
    ExpressedSpContext {
        origin,
        cleavage_pos,
        topology_span,
    }
}

/// Expressed-frame and tag-masked cargo coordinate descriptor for windowed DMS scanning
/// (`INV-DMS-FRAME-PARITY-1`, `coherence.rs` Rule 8).
#[derive(Copy, Clone, Debug)]
pub(crate) struct DmsConstructFrame<'a> {
    pub(crate) expressed_len: usize,
    pub(crate) cargo_residues: &'a [Residue],
    pub(crate) cargo_span_expressed: Option<ConstructSpan1>,
}

/// Closed 1-byte provenance of the batch reference sequence (`NEW-02`): distinguishes an explicit
/// caller-supplied `parent` (or `mutations` relative to an explicit template) from a contextual
/// primary sequence so engineered deletion variants (`< 90%` pairwise identity) stay anchored in
/// `BatchRankingMode::ParentAnchored` via `ForcedVariantParent`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
enum BatchParentAnchorOrigin {
    #[default]
    ContextualPrimary = 0,
    ExplicitParent = 1,
}

const _: () = assert!(core::mem::size_of::<BatchParentAnchorOrigin>() == 1);
const _: () = assert!(core::mem::size_of::<Option<BatchParentAnchorOrigin>>() == 1);

impl BatchParentAnchorOrigin {
    #[inline]
    #[must_use]
    pub(crate) fn from_query(query: &ConstructAuditQuery<'_>) -> Self {
        let has_explicit_parent = query
            .parent
            .map(pvault_core::epistasis::trim_bom_and_whitespace)
            .is_some_and(|s| !s.is_empty());
        if has_explicit_parent || query.mutations.is_some() {
            Self::ExplicitParent
        } else {
            Self::ContextualPrimary
        }
    }
}

/// Borrowed reference sequences for optional batch ranking (cargo frame) and windowed DMS
/// scanning (tag-masked cargo alignment projected to expressed-construct frame,
/// `INV-DMS-FRAME-PARITY-1`).
#[derive(Copy, Clone, Debug, Default)]
pub(crate) struct BatchDmsResidues<'a> {
    pub(crate) batch_ref: Option<&'a [Residue]>,
    pub(crate) expressed_batch_ref: Option<&'a [Residue]>,
    pub(crate) dms_frame: Option<DmsConstructFrame<'a>>,
    pub(crate) parent_folded_core_cargo_span: Option<pvault_core::types::Span0<Construct>>,
    pub(crate) site_track: Option<&'a PerResidue3dSiteTrack>,
    pub(crate) invalid_entry_indices: &'a [usize],
    pub(crate) explicit_pin_mismatch: Option<&'a crate::search_seed::ExplicitClusterPinMismatch>,
    pub(crate) explicit_edits: Option<&'a [pvault_core::epistasis::ExplicitParentEditAlignment]>,
}

fn peel_large_n_fusion_tag_hit(
    expressed_residues: &[Residue],
    hit: pvault_core::biophysics::LargeFusionTagHit,
) -> pvault_core::biophysics::LargeFusionTagHit {
    if hit.is_blocked() {
        return hit;
    }
    let peeled = frames::peel_n_protease_cut(
        expressed_residues,
        hit.protease_label,
        hit.scissile_cut,
        hit.motif_recognition_end,
        expressed_residues.len(),
    );
    pvault_core::biophysics::LargeFusionTagHit {
        kind: hit.kind,
        tag_span: hit.tag_span,
        protease_label: peeled.label,
        scissile_cut: peeled.scissile_cut,
        motif_recognition_end: peeled.motif_recognition_end,
        cleavage_status: pvault_core::biophysics::LargeFusionCleavageStatus::Cleavable,
    }
}

fn build_cargo_and_expressed_cleavage_options(
    input: &SingleChainAuditInput<'_>,
    predicted_sp_clamp: PredictedSpClampPolicy,
    suppress_native_c_tag: bool,
    domain_arch: &ChainDomainArchitecture<'_>,
) -> (CleavageEvalOptions, CleavageEvalOptions) {
    let expressed_slice = input.expressed_chain.as_polypeptide_slice();
    let cargo_c_tag_policy = if suppress_native_c_tag {
        ExtremeCTagPolicy::SuppressExactWildType
    } else {
        ExtremeCTagPolicy::Detect
    };
    let cargo_end0 = input.builtin_fusion.map_or(expressed_slice.len(), |hit| {
        usize::from(hit.cargo_span_1based.end_1based())
    });
    let expressed_c_tag_policy = if suppress_native_c_tag && cargo_end0 == expressed_slice.len() {
        ExtremeCTagPolicy::SuppressExactWildType
    } else {
        ExtremeCTagPolicy::Detect
    };
    let cargo_sp_override = input.spine.pvtopo.as_ref().map_or(
        SignalPeptideOverride::Predicted,
        pvtopo::PvTopoSpineCache::sp_override,
    );
    let expressed_sp_override = input.spine.pvtopo.as_ref().map_or(
        SignalPeptideOverride::Predicted,
        pvtopo::PvTopoSpineCache::expressed_sp_override,
    );
    let raw_large_n_fusion_tag = resolve_large_n_fusion_tag(
        input.builtin_fusion,
        expressed_slice,
        expressed_sp_override,
        &domain_arch.pre_domak_pdom().spans,
        domain_arch.domain_cover(),
    );
    let large_n_fusion_tag = raw_large_n_fusion_tag.map(|hit| {
        if input.builtin_fusion.is_some() {
            hit
        } else {
            peel_large_n_fusion_tag_hit(expressed_slice.residues(), hit)
        }
    });
    let cargo_cleavage_opts = CleavageEvalOptions {
        sp_override: cargo_sp_override,
        predicted_sp_clamp,
        c_tag_policy: cargo_c_tag_policy,
        large_n_fusion_tag: if input.builtin_fusion.is_some() {
            None
        } else {
            large_n_fusion_tag
        },
        host: input.query.host,
    };
    let expressed_cleavage_opts = CleavageEvalOptions {
        sp_override: expressed_sp_override,
        predicted_sp_clamp,
        c_tag_policy: expressed_c_tag_policy,
        large_n_fusion_tag,
        host: input.query.host,
    };
    (cargo_cleavage_opts, expressed_cleavage_opts)
}

struct ChainNeffAndBufferState {
    homolog_count: usize,
    neff: f32,
    cluster_neff: Option<f32>,
    cleavage_profile: CleavageMatureProfileDto,
    buffer_audit: Option<IsoelectricBufferAuditDto>,
    buffer_ionizable_ambiguous: pvault_core::biophysics::IonizableAmbiguousMask,
    disulfide_state: outcomes::ResolvedDisulfideState,
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    /// Resolves single-cluster Ekeberg `Neff` for `target_cid` with an airtight zero-duplicate-work
    /// guard against frozen `pvault-query` (`INV-F2-OPTIMIZE-AUDIT-POOLER-PARITY-2`):
    /// - Reuses `1.0` in $O(1)$ for singletons (`member_count <= 1`).
    /// - Reuses `stage2_neff` in $O(1)$ when explicitly pinned (`ClusterPin::UserExplicit`) OR when
    ///   unpinned and `clade.neff >= 100.0 && clade.total_cluster_seqs == meta.member_count &&
    ///   (meta.member_count > 4096 || clade.matched_seq_count != clade.total_cluster_seqs)` (where
    ///   pooled outputs always have `total_cluster_seqs == matched_seq_count == n_rows <= 4096`).
    /// - Otherwise computes the single-cluster profile once via `compute_filtered_column_profile`.
    fn resolve_chain_single_cluster_neff(
        self,
        input: &SingleChainAuditInput<'_>,
        target_cid: Option<ClusterId>,
        stage2: &ChainHomologyStage2,
        stage2_neff: f32,
    ) -> Option<f32> {
        use pvault_query::reader::VaultConservationExt;

        const POOLED_EPISTASIS_SHALLOW_NEFF_FLOOR: f32 = 100.0;
        const POOLED_EPISTASIS_EXTENDED_MAX_ROWS: u32 = 4_096;

        let cid = target_cid?;
        if !stage2.anchor.clade_outcome().is_aligned_clade() {
            return None;
        }
        let meta = self.reader().index_view().cluster_meta(cid)?;
        if meta.member_count <= 1 {
            return Some(1.0);
        }
        let is_explicit_pin =
            input.query.cluster_selector.is_some() || input.cluster_pin.is_user_explicit();
        if is_explicit_pin {
            if let Some(raw_neff) = stage2
                .anchor
                .clade_outcome()
                .neff()
                .filter(|n| n.is_finite())
            {
                return Some(raw_neff);
            }
            if stage2_neff.is_finite() {
                return Some(stage2_neff);
            }
        }
        if let Some(clade) = stage2.anchor.clade_profile()
            && clade.neff.is_finite()
            && clade.neff >= POOLED_EPISTASIS_SHALLOW_NEFF_FLOOR
            && clade.total_cluster_seqs == meta.member_count
            && (meta.member_count > POOLED_EPISTASIS_EXTENDED_MAX_ROWS
                || clade.matched_seq_count != clade.total_cluster_seqs)
        {
            return Some(clade.neff);
        }
        let scoped_filter = pvvep::PvvepMsaStageCtx::<S>::intersect_filtered_seqs(
            input.query.candidate_seqs,
            self.universe_mask(),
        );
        self.reader()
            .compute_filtered_column_profile(cid, scoped_filter.as_deref())
            .ok()
            .map(|p| p.neff)
            .filter(|n| n.is_finite())
    }

    fn evaluate_chain_neff_and_buffer_state(
        self,
        input: &SingleChainAuditInput<'_>,
        target_cid: Option<ClusterId>,
        stage1: &ChainBiologyStage1<'_>,
        stage2: &ChainHomologyStage2,
        stage3: &ChainStructureStage3,
    ) -> ChainNeffAndBufferState {
        let primary_clade_total_seqs =
            stage2
                .anchor
                .clade_outcome()
                .cluster_homologs()
                .or_else(|| {
                    stage2
                        .anchor
                        .clade_profile()
                        .map(|p| p.total_cluster_seqs as usize)
                });
        let (homolog_count, neff) = if stage2.anchor.clade_outcome().is_aligned_clade() {
            self.compute_chain_homolog_count_and_neff(
                input.bundle_opt,
                target_cid,
                stage2.anchor.clade_outcome().neff(),
                primary_clade_total_seqs,
                input.query.candidate_seqs,
            )
        } else {
            // INV-W5B-ALIGNED-CLADE-COVERAGE-8: never read unrelated cluster metadata or column
            // profiles on `NoCluster`, `EmptyWhereFilter`, `UnrelatedExplicitPin`, or
            // `UnalignedMismatch`, ensuring `evidence_coverage.homology == None`.
            (0, 1.0)
        };
        let cluster_neff = self.resolve_chain_single_cluster_neff(input, target_cid, stage2, neff);
        let expressed_slice = input.expressed_chain.as_polypeptide_slice();
        let (cleavage_profile, buffer_audit, buffer_ionizable_ambiguous, disulfide_state) =
            evaluate_chain_mature_buffer_and_cleavage(
                expressed_slice,
                input.query.intent,
                stage1.expressed_cleavage_opts,
                input.builtin_fusion,
                &stage3.structural_model,
            );
        ChainNeffAndBufferState {
            homolog_count,
            neff,
            cluster_neff,
            cleavage_profile,
            buffer_audit,
            buffer_ionizable_ambiguous,
            disulfide_state,
        }
    }
}

struct ClampedSpTopology<'a> {
    topology_spans: Vec<TopologySpanDto>,
    alpha_tm_posteriors: Vec<Option<f32>>,
    signal_peptide_cleavage_pos: Option<ConstructPos1>,
    cargo_cleavage_opts: CleavageEvalOptions,
    expressed_cleavage_opts: CleavageEvalOptions,
    rescued_tm_spans: Vec<ConstructSpan1>,
    tm_3d_cache: Option<spine::Tm3dChainEvalCache<'a>>,
    has_omp_beta_barrel: bool,
    organelle_transit_verdict: pvtopo::OrganelleTransitVerdict,
}

#[inline]
fn compute_cargo_local_sp_end0(
    frame: CargoToExpressedFrame,
    resolved_sp: ResolvedSignalPeptide,
    cargo_len: usize,
) -> usize {
    let raw = resolved_sp
        .cleavage_pos()
        .map_or(0usize, |p| usize::from(p.get()));
    if frame.is_shifted() {
        raw.saturating_sub(frame.cargo_offset0()).min(cargo_len)
    } else {
        raw.min(cargo_len)
    }
}

fn compute_stage3_disulfide_sidedness_anchor(
    input: &SingleChainAuditInput<'_>,
    stage3: &ChainStructureStage3,
    sorted_tm_spans: &[ConstructSpan1],
) -> pvtopo::DisulfideSidednessAnchor {
    let Some(surf) = stage3.structural_model.surface_audit.as_ref() else {
        return pvtopo::DisulfideSidednessAnchor::None;
    };
    if surf.disulfide_pairs.is_empty() || sorted_tm_spans.is_empty() {
        return pvtopo::DisulfideSidednessAnchor::None;
    }
    let redox_scope = crate::cys_partition::RedoxCxxcScope::resolve_from_stage3(
        &stage3.final_pdom.spans,
        &stage3.structural_model.verified_3d_cofactors,
        &input.spine.matched_motifs,
        &input.chain.residues,
    );
    pvtopo::evaluate_disulfide_sidedness_anchor(
        &surf.disulfide_pairs,
        sorted_tm_spans,
        &surf.metal_coordinated_residues,
        &redox_scope,
    )
}

fn evaluate_loop_sidedness_for_chain<'a>(
    input: &SingleChainAuditInput<'a>,
    frame: CargoToExpressedFrame,
    stage3: &ChainStructureStage3,
    rescued_tm_spans: &[ConstructSpan1],
    resolved_sp: ResolvedSignalPeptide,
    lipobox_guard: pvault_core::biophysics::LipoboxGuardMode,
    tm_3d_cache: &mut Option<spine::Tm3dChainEvalCache<'a>>,
) -> (
    Vec<pvault_core::biophysics::LoopSidednessPosterior>,
    MembraneNTermTopology,
) {
    let topology_spans = stage3.topology_spans.as_slice();
    let mut tm_spans: Vec<ConstructSpan1> = topology_spans
        .iter()
        .filter(|ts| ts.kind == TopologySpanKind::TransmembraneHelix)
        .map(|ts| ts.span)
        .collect();
    tm_spans.sort_unstable_by_key(|s| (s.start_1based(), s.end_1based()));
    let disulfide_anchor = compute_stage3_disulfide_sidedness_anchor(input, stage3, &tm_spans);

    if let Some(pvtopo) = input.spine.pvtopo.as_ref() {
        return (
            Vec::new(),
            pvtopo.n_term_membrane_topology(&tm_spans, resolved_sp.is_active(), disulfide_anchor),
        );
    }
    if resolved_sp.is_active() {
        return (
            Vec::new(),
            MembraneNTermTopology::LumenalOrPeriplasmicOutside,
        );
    }
    if let Some(anchored) = disulfide_anchor.resolve_topology() {
        return (Vec::new(), anchored);
    }
    let cargo_sp_end0 = compute_cargo_local_sp_end0(frame, resolved_sp, input.chain.residues.len());
    // INV-W1-PVTOPO-TM-AUTHORITY-3: Sequence-intrinsic membrane topology MUST NOT inject user
    // `ConstructCompartmentIntent` (e.g., retired `Secreted` 0.76 Type-I prior) into biophysical
    // loop-sidedness inference.
    spine::evaluate_chain_tm_loop_sidedness_posteriors(
        &spine::ChainLoopSidednessInput {
            cargo_slice: input.chain.as_polypeptide_slice(),
            expressed_slice: input.expressed_chain.as_polypeptide_slice(),
            topology_spans,
            rescued_tm_spans,
            resolved_sp,
            expressed_sp_override: SignalPeptideOverride::Predicted,
            cargo_sp_end0,
            lipobox_guard,
            spine: input.spine,
        },
        tm_3d_cache,
    )
}

fn evaluate_stage4_tm_loop_and_posterior<'a>(
    input: &SingleChainAuditInput<'a>,
    stage1: &mut ChainBiologyStage1<'a>,
    stage3: &ChainStructureStage3,
    lipobox_guard: pvault_core::biophysics::LipoboxGuardMode,
) -> (
    MembraneNTermTopology,
    Option<pvault_core::biophysics::TmHelixPosterior>,
) {
    let (_, raw_membrane_n_term_topology) = evaluate_loop_sidedness_for_chain(
        input,
        stage1.frame,
        stage3,
        &stage1.rescued_tm_spans,
        stage1.resolved_sp,
        lipobox_guard,
        &mut stage1.tm_3d_cache,
    );
    let may_report_tm_posterior = stage1.bio.tm_helices > 0
        || stage1
            .expressed_sp_ctx
            .as_ref()
            .is_some_and(ExpressedSpContext::has_signal_peptide);
    // INV-W1-PVTOPO-TM-AUTHORITY-3: When `PVTOPO01 v3` ran on the spine, construct
    // `strongest_tm_helix` strictly from `PVTOPO01 v3` CRF α-TM posteriors + optional 3D slab
    // corroboration — ZERO legacy 1D Hessa/Pfam re-gating.
    let pre_rebase_tm_posterior = may_report_tm_posterior
        .then(|| {
            if input.spine.pvtopo.is_some() {
                spine::evaluate_strongest_pvtopo_tm_helix_posterior(
                    &input.chain.residues,
                    &stage3.topology_spans,
                    &stage1.alpha_tm_posteriors,
                    &stage1.rescued_tm_spans,
                    input.spine,
                    &mut stage1.tm_3d_cache,
                )
            } else {
                spine::evaluate_strongest_retained_tm_helix_posterior(
                    &input.chain.residues,
                    &stage3.topology_spans,
                    &stage1.rescued_tm_spans,
                    &stage3.final_pdom,
                    input.spine,
                    &mut stage1.tm_3d_cache,
                )
            }
        })
        .flatten();
    (raw_membrane_n_term_topology, pre_rebase_tm_posterior)
}

struct Stage1OrganelleSpGuardInput<'a> {
    input: &'a SingleChainAuditInput<'a>,
    frame: CargoToExpressedFrame,
    annotations: &'a ChainVaultAnnotations,
    organelle_transit_verdict: pvtopo::OrganelleTransitVerdict,
}

fn detect_organelle_transit_conflict_span(
    guard: &Stage1OrganelleSpGuardInput<'_>,
    expressed_sp_ctx: Option<&ExpressedSpContext>,
    resolved_sp: ResolvedSignalPeptide,
    topology_spans: &[TopologySpanDto],
    signal_peptide_cleavage_pos: Option<ConstructPos1>,
) -> Option<ConstructSpan1> {
    // INV-W1-PVTOPO-TM-AUTHORITY-3: Evaluate organelle transit peptides uniformly across all
    // compartment intents (`Secreted`, `Cytosolic`, `Membrane`) so intrinsic `has_signal_peptide`
    // and `sp_cleavage_pos` remain strictly intent-invariant.
    let has_canonical_leader =
        pvault_core::biophysics::detect_canonical_expression_leader_with_core(
            &guard.input.expressed_chain.residues,
        )
        .is_some();
    if !has_canonical_leader
        && let Some(raw_mt_span) = guard.organelle_transit_verdict.accepted_span()
    {
        if guard.frame.is_shifted() {
            let offset0 = guard.frame.cargo_offset0();
            let has_partner_sp = expressed_sp_ctx
                .and_then(|ctx| ctx.topology_span.as_ref())
                .is_some_and(|ts| usize::from(ts.span.start_1based()) <= offset0);
            if !has_partner_sp {
                return Some(guard.frame.shift_span(raw_mt_span));
            }
        } else {
            return Some(raw_mt_span);
        }
    }
    let has_homologous_provenance = guard.input.exact_member_anchor.is_some()
        || guard.annotations.matched_seq_id.is_some()
        || guard
            .input
            .cluster_hits
            .first()
            .is_some_and(|h| h.pct_id_to_query >= 30);
    let flags =
        biology::CompartmentHintFlags::from_hint_strings(&guard.annotations.compartment_hints);
    if !biology::is_non_secretory_organelle_leader(
        flags,
        has_homologous_provenance,
        guard.input.explicit_pin_mismatch.is_some(),
        has_canonical_leader,
    ) {
        return None;
    }
    if guard.frame.is_shifted() {
        // On shifted bifurcated N-terminal fusions (e.g., `MBP-TEV-GPX4`), suppress strictly when
        // the detected SP originates on the mitochondrial cargo itself (`start > cargo_offset0`),
        // NEVER suppressing a native/non-canonical secretory leader on the fusion partner
        // (`MalE-MBP-TEV-GPX4`, `start <= cargo_offset0`).
        let offset0 = guard.frame.cargo_offset0();
        if let Some(sp_span) = expressed_sp_ctx
            .and_then(|ctx| ctx.topology_span.as_ref())
            .map(|ts| ts.span)
        {
            return (usize::from(sp_span.start_1based()) > offset0).then_some(sp_span);
        }
        if let Some(raw_cargo_pos) = signal_peptide_cleavage_pos {
            let cargo_sp_span = topology_spans
                .iter()
                .find(|ts| ts.kind == TopologySpanKind::SignalPeptide)
                .map_or_else(|| ConstructSpan1::prefix_to(raw_cargo_pos), |ts| ts.span);
            return Some(guard.frame.shift_span(cargo_sp_span));
        }
        return None;
    }
    let ResolvedSignalPeptide::Active { cleavage_pos, .. } = resolved_sp else {
        return None;
    };
    let direct_span = topology_spans
        .iter()
        .find(|ts| ts.kind == TopologySpanKind::SignalPeptide)
        .map_or_else(|| ConstructSpan1::prefix_to(cleavage_pos), |ts| ts.span);
    Some(direct_span)
}

fn apply_prokaryotic_lipobox_sp_guard(
    input: &SingleChainAuditInput<'_>,
    initial_sp_override: SignalPeptideOverride,
    lipobox_guard: pvault_core::biophysics::LipoboxGuardMode,
    sp_state: &mut Stage1SpMutState<'_>,
    topology_spans: &mut Vec<TopologySpanDto>,
    signal_peptide_cleavage_pos: &mut Option<ConstructPos1>,
    clamp_policy: &mut PredictedSpClampPolicy,
) {
    if input.spine.pvtopo.is_some()
        || lipobox_guard != pvault_core::biophysics::LipoboxGuardMode::EnabledProkaryotic
        || initial_sp_override != SignalPeptideOverride::Predicted
        || !matches!(*sp_state.resolved_sp, ResolvedSignalPeptide::Active { .. })
    {
        return;
    }
    if pvault_core::biophysics::detect_canonical_expression_leader_with_core(
        &input.expressed_chain.residues,
    )
    .is_some()
    {
        return;
    }
    let resolved = pvault_core::biophysics::resolve_signal_peptide_residues_with_lipobox_guard(
        PolypeptideSlice::full_length(&input.expressed_chain.residues),
        SignalPeptideOverride::Predicted,
        lipobox_guard,
    );
    if resolved.has_signal_peptide {
        return;
    }
    *sp_state.resolved_sp = ResolvedSignalPeptide::Absent;
    clear_active_sp_cleavage_state(
        sp_state,
        topology_spans,
        signal_peptide_cleavage_pos,
        clamp_policy,
    );
}

fn clear_active_sp_cleavage_state(
    sp_state: &mut Stage1SpMutState<'_>,
    topology_spans: &mut Vec<TopologySpanDto>,
    signal_peptide_cleavage_pos: &mut Option<ConstructPos1>,
    clamp_policy: &mut PredictedSpClampPolicy,
) {
    sp_state.bio.has_signal_peptide = false;
    topology_spans.retain(|ts| ts.kind != TopologySpanKind::SignalPeptide);
    *signal_peptide_cleavage_pos = None;
    *clamp_policy = PredictedSpClampPolicy::Retracted;
    if let Some(ctx) = sp_state.expressed_sp_ctx.as_mut() {
        ctx.origin = ExpressedSpOrigin::None;
        ctx.cleavage_pos = None;
        ctx.topology_span = None;
    }
}

/// Stage-1 host-incompatible canonical leader SSOT guard (`INV-W14B-HOST-LEADER-NO-CLEAVE-4`,
/// `INV-W1-PVTOPO-TM-AUTHORITY-3`): under `Secreted | Membrane` intent with an explicit host
/// incompatible with a detected canonical recombinant leader (`IgK` in `e_coli`, `pelB` in
/// `mammalian`, `MFα` outside `yeast`, etc.), withholds SP cleavage
/// (`ResolvedSignalPeptide::HostIncompatibleLeader`) while preserving sequence-intrinsic
/// `topology_spans`, `signal_peptide_cleavage_pos`, `expressed_sp_ctx`, and `clamp_policy` so
/// topology metadata and `detected_tags` remain strictly host- and intent-invariant.
fn apply_host_incompatible_canonical_leader_guard(
    input: &SingleChainAuditInput<'_>,
    clamp_policy: PredictedSpClampPolicy,
    sp_state: &mut Stage1SpMutState<'_>,
) {
    let Some(host) = input.query.host else {
        return;
    };
    if !matches!(
        input.query.intent,
        ConstructCompartmentIntent::Secreted | ConstructCompartmentIntent::Membrane
    ) {
        return;
    }
    let expressed_slice = input.expressed_chain.as_polypeptide_slice();
    let expressed_sp_override = input.spine.pvtopo.as_ref().map_or(
        SignalPeptideOverride::Predicted,
        pvtopo::PvTopoSpineCache::expressed_sp_override,
    );
    let (localized_sp, cassette) = pvault_core::biophysics::localize_tag_aware_signal_peptide(
        expressed_slice,
        expressed_sp_override,
        clamp_policy,
        ExtremeCTagPolicy::Detect,
    );
    let Some(leader) = cassette
        .canonical_leader
        .filter(|l| l.is_incompatible_with_host(Some(host)))
    else {
        return;
    };
    let raw_span = match localized_sp {
        pvault_core::biophysics::LocalizedSignalPeptide::NativeLeading { span } => Some(span),
        pvault_core::biophysics::LocalizedSignalPeptide::MisorderedBehindTag {
            sp_span, ..
        } => Some(sp_span),
        pvault_core::biophysics::LocalizedSignalPeptide::Absent => sp_state
            .resolved_sp
            .cleavage_pos()
            .map(ConstructSpan1::prefix_to),
    };
    let Some(raw_span) = raw_span else {
        return;
    };
    *sp_state.resolved_sp = ResolvedSignalPeptide::HostIncompatibleLeader { leader, raw_span };
    sp_state.bio.has_signal_peptide = false;
}

fn apply_organelle_transit_guard(
    guard: &Stage1OrganelleSpGuardInput<'_>,
    sp_state: &mut Stage1SpMutState<'_>,
    topology_spans: &mut Vec<TopologySpanDto>,
    signal_peptide_cleavage_pos: &mut Option<ConstructPos1>,
    clamp_policy: &mut PredictedSpClampPolicy,
) {
    let Some(raw_span) = detect_organelle_transit_conflict_span(
        guard,
        sp_state.expressed_sp_ctx.as_ref(),
        *sp_state.resolved_sp,
        topology_spans,
        *signal_peptide_cleavage_pos,
    ) else {
        return;
    };
    *sp_state.resolved_sp = match guard.input.query.intent {
        ConstructCompartmentIntent::Secreted => {
            ResolvedSignalPeptide::OrganelleTransitConflict { raw_span }
        }
        ConstructCompartmentIntent::Cytosolic | ConstructCompartmentIntent::Membrane => {
            ResolvedSignalPeptide::Absent
        }
    };
    clear_active_sp_cleavage_state(
        sp_state,
        topology_spans,
        signal_peptide_cleavage_pos,
        clamp_policy,
    );
}

/// Fast $O(L)$ zero-allocation necessary condition for
/// [`biology::detect_wt_anchored_spase_i_cleavage_block`]: returns `true` iff there exists at
/// least one candidate SPase-I cleavage position `end` in `15..=min_len` where a substitution at
/// `(-1)` or `(-3)` flips `detect_spase_i_cleavage_block_at` from `None` (on `wt_residues`) to
/// `Some` (on `construct_residues`). Eliminates redundant second `PVTOPO01 v2` neural passes on
/// exact-WT and non-SPase-I-blocking constructs (`INV-TOPO-SINGLE-PASS-SPINE-1`).
fn has_possible_wt_spase_i_cleavage_block_site(
    wt_residues: &[Residue],
    construct_residues: &[Residue],
) -> bool {
    let min_len = wt_residues
        .len()
        .min(construct_residues.len())
        .min(usize::from(u16::MAX));
    if min_len < 15 || wt_residues[..min_len] == construct_residues[..min_len] {
        return false;
    }
    for end in 15..=min_len {
        if wt_residues[end - 1] == construct_residues[end - 1]
            && wt_residues[end - 3] == construct_residues[end - 3]
        {
            continue;
        }
        if let Ok(end_u16) = u16::try_from(end)
            && pvault_core::biophysics::detect_spase_i_cleavage_block_at(wt_residues, end_u16)
                .is_none()
            && pvault_core::biophysics::detect_spase_i_cleavage_block_at(
                construct_residues,
                end_u16,
            )
            .is_some()
        {
            return true;
        }
    }
    false
}

fn try_detect_wt_spase_i_block_on_ref(
    topo_model: Option<&pvault_query::service::MappedPvTopoModel>,
    wt_residues: &[Residue],
    construct_residues: &[Residue],
) -> Option<ResolvedSignalPeptide> {
    if !has_possible_wt_spase_i_cleavage_block_site(wt_residues, construct_residues) {
        return None;
    }
    let wt_sp_end = if let Some(model) = topo_model {
        pvtopo::detect_wt_sp_end_with_pvtopo(model, wt_residues)?
    } else {
        pvault_core::biophysics::compute_soluble_core_crop(PolypeptideSlice::full_length(
            wt_residues,
        ))
        .signal_peptide_cleavage_pos?
        .get()
    };
    let (blocked_pos, blocked_residue, cleavage_slot) =
        biology::detect_wt_anchored_spase_i_cleavage_block(
            wt_residues,
            construct_residues,
            wt_sp_end,
        )?;
    let raw_span = ConstructSpan1::from_raw_1based(1, wt_sp_end)?;
    Some(ResolvedSignalPeptide::CleavageBlocked {
        raw_span,
        blocked_pos,
        blocked_residue,
        cleavage_slot,
    })
}

struct Stage1SpMutState<'a> {
    expressed_sp_ctx: &'a mut Option<ExpressedSpContext>,
    resolved_sp: &'a mut ResolvedSignalPeptide,
    bio: &'a mut BiophysicsSummaryDto,
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    fn resolve_initial_predicted_sp_clamp(
        frame: CargoToExpressedFrame,
        cargo_slice: PolypeptideSlice<'_>,
        pre_domak_pdom: &PreDomakPdomResult,
        spine: &PrecomputedChainSpine,
        resolved_sp: &mut ResolvedSignalPeptide,
        bio: &mut pvault_core::BiophysicsSummaryDto,
    ) -> (
        PredictedSpClampOutcome,
        PredictedSpClampPolicy,
        SignalPeptideOverride,
    ) {
        let sp_start1 = spine
            .core
            .soluble_core_crop
            .topology_spans
            .iter()
            .find(|ts| ts.kind == TopologySpanKind::SignalPeptide)
            .map_or(1u16, |ts| ts.span.start_1based());
        let sp_start0 = usize::from(sp_start1.saturating_sub(1)).min(cargo_slice.len());
        let clamp_outcome =
            if pvault_core::biophysics::detect_canonical_expression_leader_with_core(
                &cargo_slice.residues()[sp_start0..],
            )
            .is_some()
            {
                PredictedSpClampOutcome::Unchanged
            } else {
                evaluate_chain_predicted_sp_clamp(
                    frame,
                    *resolved_sp,
                    sp_start1,
                    cargo_slice.len(),
                    pre_domak_pdom,
                    spine,
                )
            };
        let clamp_policy = match clamp_outcome {
            PredictedSpClampOutcome::Unchanged => PredictedSpClampPolicy::Unclamped,
            PredictedSpClampOutcome::Clamped {
                new_cleavage_pos, ..
            } => PredictedSpClampPolicy::MaxCleavageEnd(new_cleavage_pos.as_nonzero()),
            PredictedSpClampOutcome::RetractedBelowMinLength { .. } => {
                bio.has_signal_peptide = false;
                *resolved_sp = ResolvedSignalPeptide::Absent;
                PredictedSpClampPolicy::Retracted
            }
        };
        let initial_sp_override = if matches!(
            clamp_outcome,
            PredictedSpClampOutcome::RetractedBelowMinLength { .. }
        ) {
            SignalPeptideOverride::curated_flag(false)
        } else {
            spine.pvtopo.as_ref().map_or(
                SignalPeptideOverride::Predicted,
                pvtopo::PvTopoSpineCache::sp_override,
            )
        };
        (clamp_outcome, clamp_policy, initial_sp_override)
    }

    fn evaluate_stage1_organelle_transit_verdict(
        self,
        input: &SingleChainAuditInput<'_>,
        pre_domak_pdom: &PreDomakPdomResult,
        annotations: &ChainVaultAnnotations,
    ) -> pvtopo::OrganelleTransitVerdict {
        let Some(pvtopo_cache) = input.spine.pvtopo.as_ref() else {
            return pvtopo::OrganelleTransitVerdict::None;
        };
        let stage1_kingdom = self.resolve_chain_taxonomic_kingdom(input, annotations);
        let exp_proj = input
            .spine
            .pre_resolved_3d
            .as_deref()
            .is_some_and(|p| {
                p.resolved_3d
                    .structure_source
                    .is_some_and(pvault_core::types::StructureSource::is_experimental)
            })
            .then_some(input.spine.core.projection.as_ref())
            .flatten();
        let pfam_spans: Vec<ConstructSpan1> =
            pre_domak_pdom.spans.iter().map(|sp| sp.span).collect();
        pvtopo_cache.evaluate_organelle_transit_verdict(&pvtopo::OrganelleTransitGateCtx {
            taxonomic_kingdom: stage1_kingdom,
            compartment_hints: &annotations.compartment_hints,
            experimental_modeled_proj: exp_proj,
            pfam_domain_spans: &pfam_spans,
        })
    }

    fn resolve_clamped_sp_cleavage_and_topology<'a>(
        self,
        input: &SingleChainAuditInput<'a>,
        (frame, suppress_native_c_tag): (CargoToExpressedFrame, bool),
        domain_arch: &ChainDomainArchitecture<'_>,
        annotations: &ChainVaultAnnotations,
        sp_state: Stage1SpMutState<'_>,
    ) -> ClampedSpTopology<'a> {
        let Stage1SpMutState {
            expressed_sp_ctx,
            resolved_sp,
            bio,
        } = sp_state;
        let pre_domak_pdom = domain_arch.pre_domak_pdom();
        let compartment_hints = annotations.compartment_hints.as_slice();
        let spine = input.spine;
        let cargo_slice = input.chain.as_polypeptide_slice();

        let (clamp_outcome, mut clamp_policy, initial_sp_override) =
            Self::resolve_initial_predicted_sp_clamp(
                frame,
                cargo_slice,
                pre_domak_pdom,
                spine,
                resolved_sp,
                bio,
            );
        let init_res = self.resolve_initial_topology_and_tm_refutation(
            &spine::InitialTopologyTmSpec {
                construct_slice: cargo_slice,
                intent: input.query.intent,
                effective_sp_override: initial_sp_override,
                top_hit: input.cluster_hits.first(),
                pre_domak_pdom,
                compartment_hints,
                spine,
            },
            bio,
        );
        let mut topology = init_res.topology;
        biology::apply_predicted_sp_clamp_to_topology(&mut topology, clamp_outcome, cargo_slice);
        let mut topology_spans = topology.topology_spans;
        let mut signal_peptide_cleavage_pos = topology.signal_peptide_cleavage_pos;
        reconcile_clamped_sp_outcome(
            clamp_outcome,
            frame,
            signal_peptide_cleavage_pos,
            resolved_sp,
            bio,
        );
        // Single-authority Stage-1 structural & taxonomic sanity gate on `PVTOPO01 v3`
        // organelle transit peptides (`INV-W12-PVTOPO-TRANSIT-GATE-4`, `INV-W3-FORWARD-DAG-1`).
        let organelle_transit_verdict =
            self.evaluate_stage1_organelle_transit_verdict(input, pre_domak_pdom, annotations);
        // Immutable Stage-1 Secreted organelle transit-peptide (mTP/cTP) guard (`INV-W3-FORWARD-DAG-1`,
        // `INV-P3B-HONEST-1D-SP-NO-OVERRIDE-2`): atomically clears fabricated ER Signal Peptidase I
        // cleavage on mitochondrial/chloroplast non-secretory proteins before Stage 1 cleavage,
        // Stage 2 core-view, Stage 3 surface/redox, and Stage 4 diagnostics execute.
        let mut sp_state = Stage1SpMutState {
            expressed_sp_ctx,
            resolved_sp,
            bio,
        };
        let organelle_guard = Stage1OrganelleSpGuardInput {
            input,
            frame,
            annotations,
            organelle_transit_verdict,
        };
        self.apply_stage1_post_topology_sp_guards(
            &organelle_guard,
            initial_sp_override,
            &mut sp_state,
            &mut topology_spans,
            &mut signal_peptide_cleavage_pos,
            &mut clamp_policy,
        );
        let (cargo_cleavage_opts, expressed_cleavage_opts) =
            build_cargo_and_expressed_cleavage_options(
                input,
                clamp_policy,
                suppress_native_c_tag,
                domain_arch,
            );
        ClampedSpTopology {
            topology_spans,
            alpha_tm_posteriors: init_res.alpha_tm_posteriors,
            signal_peptide_cleavage_pos,
            cargo_cleavage_opts,
            expressed_cleavage_opts,
            rescued_tm_spans: init_res.rescued_tm_spans,
            has_omp_beta_barrel: init_res.has_omp_beta_barrel,
            tm_3d_cache: init_res.tm_3d_cache,
            organelle_transit_verdict,
        }
    }

    fn apply_stage1_post_topology_sp_guards(
        self,
        organelle_guard: &Stage1OrganelleSpGuardInput<'_>,
        initial_sp_override: SignalPeptideOverride,
        sp_state: &mut Stage1SpMutState<'_>,
        topology_spans: &mut Vec<TopologySpanDto>,
        signal_peptide_cleavage_pos: &mut Option<ConstructPos1>,
        clamp_policy: &mut PredictedSpClampPolicy,
    ) {
        let input = organelle_guard.input;
        let annotations = organelle_guard.annotations;
        apply_organelle_transit_guard(
            organelle_guard,
            sp_state,
            topology_spans,
            signal_peptide_cleavage_pos,
            clamp_policy,
        );
        let stage1_kingdom = self.resolve_chain_taxonomic_kingdom(input, annotations);
        apply_prokaryotic_lipobox_sp_guard(
            input,
            initial_sp_override,
            pvtopo::lipobox_guard_mode_for_kingdom(stage1_kingdom),
            sp_state,
            topology_spans,
            signal_peptide_cleavage_pos,
            clamp_policy,
        );
        apply_host_incompatible_canonical_leader_guard(input, *clamp_policy, sp_state);
        self.apply_spase_i_cleavage_block_guard(
            input,
            annotations,
            sp_state,
            topology_spans,
            signal_peptide_cleavage_pos,
            clamp_policy,
        );
    }

    /// Detects von Heijne (1986) `SPase` I `(-3, -1)` cleavage disruption (`INV-W7-8`, `INV-B1`):
    /// prioritizes an unblocked WT parent / `>= 70%`-id vault homolog SP anchor (superseding
    /// cryptic `SignalP-HMM` MAP shifts such as `P00698 G18R`), falling back to de novo predicted
    /// cleavage sites when no WT reference SP anchor applies. Under `Secreted | Membrane` intent,
    /// withholds cleavage and emits `SIGNAL_PEPTIDE_CLEAVAGE_BLOCKED`; under `Cytosolic` intent,
    /// annotates `SpCleavageCompetence::Blocked` so `SIGNAL_PEPTIDE_IN_CYTOSOLIC` never labels a
    /// cleavage-blocked leader as "Cleavable".
    fn apply_spase_i_cleavage_block_guard(
        self,
        input: &SingleChainAuditInput<'_>,
        annotations: &ChainVaultAnnotations,
        sp_state: &mut Stage1SpMutState<'_>,
        topology_spans: &mut Vec<TopologySpanDto>,
        signal_peptide_cleavage_pos: &mut Option<ConstructPos1>,
        clamp_policy: &mut PredictedSpClampPolicy,
    ) {
        if matches!(
            *sp_state.resolved_sp,
            ResolvedSignalPeptide::OrganelleTransitConflict { .. }
                | ResolvedSignalPeptide::HostIncompatibleLeader { .. }
        ) {
            return;
        }
        let expressed = input.expressed_chain.residues.as_slice();
        if pvault_core::biophysics::detect_canonical_expression_leader_with_core(expressed)
            .is_some()
        {
            return;
        }
        let topo_model = self.topo_model();
        let blocked = if let Some(parent) = input.explicit_parent {
            try_detect_wt_spase_i_block_on_ref(topo_model, &parent.residues, expressed)
        } else if input
            .cluster_hits
            .first()
            .is_some_and(|h| h.pct_id_to_query >= 70)
        {
            let wt_opt = annotations
                .matched_seq_id
                .and_then(SeqId::new)
                .and_then(|sid| self.reader().decode_sequence(sid).ok())
                .or_else(|| {
                    input
                        .cluster_hits
                        .first()
                        .and_then(|h| self.reader().unpack_centroid_profile(h.cluster_id).ok())
                        .map(|p| p.residues)
                });
            wt_opt
                .as_deref()
                .and_then(|wt| try_detect_wt_spase_i_block_on_ref(topo_model, wt, expressed))
        } else {
            None
        }
        .or_else(|| {
            let ResolvedSignalPeptide::Active { cleavage_pos, .. } = *sp_state.resolved_sp else {
                return None;
            };
            let sp_end = cleavage_pos.get();
            let (pos1, blocked_residue, cleavage_slot) =
                pvault_core::biophysics::detect_spase_i_cleavage_block_at(expressed, sp_end)?;
            let blocked_pos = ConstructPos1::new(pos1)?;
            let raw_span = ConstructSpan1::from_raw_1based(1, sp_end)?;
            Some(ResolvedSignalPeptide::CleavageBlocked {
                raw_span,
                blocked_pos,
                blocked_residue,
                cleavage_slot,
            })
        });
        if let Some(blocked_sp) = blocked {
            if matches!(
                input.query.intent,
                ConstructCompartmentIntent::Secreted | ConstructCompartmentIntent::Membrane
            ) {
                *sp_state.resolved_sp = blocked_sp;
                clear_active_sp_cleavage_state(
                    sp_state,
                    topology_spans,
                    signal_peptide_cleavage_pos,
                    clamp_policy,
                );
            } else if let ResolvedSignalPeptide::Active {
                cleavage_pos,
                cleavage_competence: _,
            } = *sp_state.resolved_sp
            {
                *sp_state.resolved_sp = ResolvedSignalPeptide::Active {
                    cleavage_pos,
                    cleavage_competence: crate::terminal_arch::SpCleavageCompetence::Blocked,
                };
            }
        }
    }
}

/// Evaluates predicted signal-peptide boundary clamping against verified 3D disulfide anchors
/// (`&spine.core.anchors`) and, strictly under legacy 1D HMM fallback (`spine.pvtopo.is_none()`),
/// homology-projected Pfam `.pdom` spans (`INV-P1-2B-SP-CLAMP-AUTHORITY-1`,
/// `INV-W1-PVTOPO-TM-AUTHORITY-3`).
///
/// When `PVTOPO01 v3` is the active topology authority (`spine.pvtopo.is_some()`), legacy
/// Pfam-overlap SP clamping/retraction is retired uniformly across AFDB and experimental
/// structures so short secreted preproproteins whose Pfam HMM starts inside the signal peptide
/// (e.g., `Q8NG41` `NPB_HUMAN`, SP `1..24`, `PF15180` `6..124`) retain their predicted SP
/// cleavage with 100% WT≡mutant continuity and zero curated-SP special-casing.
pub(crate) fn evaluate_chain_predicted_sp_clamp(
    frame: CargoToExpressedFrame,
    resolved_sp: ResolvedSignalPeptide,
    sp_start1: u16,
    cargo_len: usize,
    pre_domak_pdom: &PreDomakPdomResult,
    spine: &PrecomputedChainSpine,
) -> PredictedSpClampOutcome {
    if frame.is_shifted() {
        return PredictedSpClampOutcome::Unchanged;
    }
    let ResolvedSignalPeptide::Active { cleavage_pos, .. } = resolved_sp else {
        return PredictedSpClampOutcome::Unchanged;
    };
    let pdom_spans: &[LabeledDomainSpan] = if spine.pvtopo.is_some() {
        &[]
    } else {
        match pre_domak_pdom.origin {
            PdomSpanOrigin::HomologyProjected => &pre_domak_pdom.spans,
            PdomSpanOrigin::ReviewedExactReferenceFallback => &[],
        }
    };
    let len_u16 = u16::try_from(cargo_len).unwrap_or(u16::MAX);
    biology::evaluate_predicted_sp_clamp(
        sp_start1,
        cleavage_pos,
        len_u16,
        pdom_spans,
        &spine.core.anchors,
    )
}

fn reconcile_clamped_sp_outcome(
    clamp_outcome: PredictedSpClampOutcome,
    frame: CargoToExpressedFrame,
    signal_peptide_cleavage_pos: Option<ConstructPos1>,
    resolved_sp: &mut ResolvedSignalPeptide,
    bio: &mut BiophysicsSummaryDto,
) {
    match clamp_outcome {
        PredictedSpClampOutcome::RetractedBelowMinLength { .. } => {
            bio.has_signal_peptide = false;
            *resolved_sp = ResolvedSignalPeptide::Absent;
        }
        PredictedSpClampOutcome::Clamped {
            new_cleavage_pos, ..
        } => {
            bio.has_signal_peptide = true;
            *resolved_sp = ResolvedSignalPeptide::from_cleavage_pos(Some(new_cleavage_pos));
        }
        PredictedSpClampOutcome::Unchanged => {
            if !frame.is_shifted() {
                bio.has_signal_peptide = signal_peptide_cleavage_pos.is_some();
                *resolved_sp =
                    ResolvedSignalPeptide::from_cleavage_pos(signal_peptide_cleavage_pos);
            }
        }
    }
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    fn resolve_chain_stage2_architecture_and_sp<'a>(
        self,
        input: &SingleChainAuditInput<'a>,
        expressed_sp_ctx: Option<&ExpressedSpContext>,
    ) -> (
        ChainDomainArchitecture<'a>,
        ChainVaultAnnotations,
        Vec<String>,
        ResolvedSignalPeptide,
        BiophysicsSummaryDto,
    ) {
        let (domain_cover, mut annotations, raw_cofactor_hints) =
            self.resolve_chain_cover_and_annotations(input);
        let reviewed_ref_hint =
            self.lookup_reviewed_reference_hint_for_eval_chain(&input.chain.residues);
        if let Some(hint) = reviewed_ref_hint.as_ref() {
            merge_reviewed_hint_compartments(&hint.compartment_hints, &mut annotations);
        }
        let target_cid = input
            .cluster_pin
            .cluster_id()
            .or_else(|| annotations.cluster_id.and_then(ClusterId::new));
        let (resolved_sp, bio) = resolve_upstream_signal_peptide_and_bio(input, expressed_sp_ctx);
        let pre_domak_pdom = self.resolve_pre_domak_pdom_with_reviewed_fallback(
            input,
            &annotations,
            &domain_cover,
            reviewed_ref_hint.as_ref(),
        );
        let domain_arch = crate::AuditSvc::<S>::build_chain_domain_architecture(
            target_cid,
            domain_cover,
            pre_domak_pdom,
            input.chain.residues.len(),
        );
        (
            domain_arch,
            annotations,
            raw_cofactor_hints,
            resolved_sp,
            bio,
        )
    }

    fn evaluate_chain_biology_stage1<'a>(
        self,
        input: &SingleChainAuditInput<'a>,
    ) -> (ChainBiologyStage1<'a>, Stage1ClusterMetadata) {
        let expressed_poly = ExpressedPolypeptide::from_parsed_chain(input.expressed_chain);
        let frame = CargoToExpressedFrame::from_fusion(input.builtin_fusion, expressed_poly.len());
        let mut expressed_sp_ctx = frame.is_shifted().then(|| {
            extract_expressed_sp_context(
                expressed_poly.as_slice(),
                &input.chain.residues,
                frame,
                input.spine.pvtopo.as_ref(),
            )
        });
        let (domain_arch, annotations, raw_cofactor_hints, mut resolved_sp, mut bio) =
            self.resolve_chain_stage2_architecture_and_sp(input, expressed_sp_ctx.as_ref());
        let top_hit = input.cluster_hits.first();
        let suppress_native_c_tag = self.should_suppress_native_c_tag(input, top_hit);
        let ClampedSpTopology {
            topology_spans,
            alpha_tm_posteriors,
            signal_peptide_cleavage_pos,
            cargo_cleavage_opts,
            expressed_cleavage_opts,
            rescued_tm_spans,
            has_omp_beta_barrel,
            tm_3d_cache,
            organelle_transit_verdict,
        } = self.resolve_clamped_sp_cleavage_and_topology(
            input,
            (frame, suppress_native_c_tag),
            &domain_arch,
            &annotations,
            Stage1SpMutState {
                expressed_sp_ctx: &mut expressed_sp_ctx,
                resolved_sp: &mut resolved_sp,
                bio: &mut bio,
            },
        );
        // Single canonical Stage 1 cargo-frame cleavage evaluation (`INV-W3-CLEAVAGE-CROP-SSOT-6`)
        // shared read-only by Stage 2 fitness/cover, Stage 3.3 surface/cys, and bifurcated Stage 4.
        let cargo_cleavage_profile =
            pvault_core::biophysics::evaluate_cleavage_and_mature_profile_with_options(
                input.chain.as_polypeptide_slice(),
                input.query.intent,
                cargo_cleavage_opts,
            );
        (
            ChainBiologyStage1 {
                frame,
                expressed_sp_ctx,
                resolved_sp,
                bio,
                domain_arch,
                expressed_cleavage_opts,
                cargo_cleavage_profile,
                topology_spans,
                alpha_tm_posteriors,
                signal_peptide_cleavage_pos,
                rescued_tm_spans,
                tm_3d_cache,
                has_omp_beta_barrel,
                organelle_transit_verdict,
            },
            Stage1ClusterMetadata {
                annotations,
                raw_cofactor_hints,
            },
        )
    }

    /// Strictly forward single-chain producer spine (`Stage1 -> Stage2 -> Stage3 -> Stage4`,
    /// `INV-W3-FORWARD-DAG-1`).
    pub(super) fn evaluate_single_chain_audit(
        self,
        input: &SingleChainAuditInput<'_>,
    ) -> SingleChainAuditOutput {
        // Stage 1: immutable cargo-frame biology, cleavage, base crop, & domain arch, handing
        // cluster-derived annotations/cofactor hints off into Stage 2 (`INV-P0-3-STAGE2-ANCHOR-SSOT-1`).
        let (stage1, stage1_meta) = self.evaluate_chain_biology_stage1(input);

        // Shared per-chain `PVVEP07` landscape & `.p3d` BioAssembly 1 cache initialized once with
        // monomer exogenous-partner filter (`INV-VEP-LANDSCAPE-REUSE-1`,
        // `INV-3D-MONOMER-EXOGENOUS-GUARD-1`).
        let partner_filter = if input.stoichiometry.is_multimer() {
            pvault_query::service::structure3d::AssemblyPartnerFilter::IncludeAllAssembly1Partners
        } else {
            pvault_query::service::structure3d::AssemblyPartnerFilter::ExcludeCrossSpeciesPartners
        };
        let mut vep_cache = pvvep::ChainVepCache::with_p3d_and_policy(
            self.0.structure_vault().cloned(),
            self.active_taxonomy_arc(),
            partner_filter,
        );

        // Stage 2: unified `0..=N` homology, `ResolvedClusterAnchor` SSOT, clade conservation
        // (`RW-12` `neff` SSOT), & `PVVEP07` fitness.
        let stage2 =
            self.evaluate_chain_homology_stage2(input, &stage1, stage1_meta, &mut vep_cache);

        // Stage 3: reordered 3.1 Admission + Holo + `.pdom` Backfill + `resolved_3d_mask` ->
        // 3.2 4-Layer 3D Cropping -> 3.3 Unified `0..=N` Surface, Cys & PROSS/SERp Rescue (`RW-6`).
        let stage3 = self.evaluate_chain_structure_stage3(input, &stage1, &stage2, &mut vep_cache);

        // Stage 4: frame rebasing, expressed buffers, motifs, orthologs, & diagnostics adapter.
        self.finalize_single_chain_stage4(input, stage1, stage2, stage3, vep_cache)
    }
}

/// Resolves de novo upstream signal-peptide state and summary biophysics (`PVTOPO01 v2` primary
/// when attached, 1D HMM fallback strictly under `--allow-no-topo`;
/// `INV-P3B-HONEST-1D-SP-NO-OVERRIDE-2`).
fn resolve_upstream_signal_peptide_and_bio(
    input: &SingleChainAuditInput<'_>,
    expressed_sp_ctx: Option<&ExpressedSpContext>,
) -> (ResolvedSignalPeptide, BiophysicsSummaryDto) {
    let cargo_slice = input.chain.as_polypeptide_slice();
    let spine = input.spine;
    let sp_override = spine.pvtopo.as_ref().map_or(
        SignalPeptideOverride::Predicted,
        pvtopo::PvTopoSpineCache::sp_override,
    );
    let raw_bio = BiophysicsSummaryDto::from_polypeptide_with_sp_override(cargo_slice, sp_override);
    if let Some(sp_ctx) = expressed_sp_ctx {
        return (
            ResolvedSignalPeptide::from_cleavage_pos(sp_ctx.cleavage_pos),
            raw_bio,
        );
    }
    let raw_sp = ResolvedSignalPeptide::from_cleavage_pos(
        spine.core.soluble_core_crop.signal_peptide_cleavage_pos,
    );
    (raw_sp, raw_bio)
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    /// Returns `true` when `cargo_residues` ends with extreme C-terminal `EPEA` AND the top
    /// matched cluster centroid (or `>= 50%` consensus across up to `16` decoded cluster members,
    /// min `2` flush members) aligns flush to that `EPEA` C-terminus at `>= 75%` identity
    /// (`INV-W1A-CONSERVED-CTAG-4`).
    fn should_suppress_native_c_tag(
        self,
        input: &SingleChainAuditInput<'_>,
        top_hit: Option<&TransitiveClusterHit>,
    ) -> bool {
        let is_exact_verbatim = input
            .exact_member_anchor
            .is_some_and(|a| a.match_frame == crate::ExactMemberMatchFrame::FullLengthVerbatim);
        is_exact_verbatim
            || self.has_conserved_native_cterm_epea(
                &input.chain.residues,
                top_hit,
                input.cluster_pin.cluster_id(),
                input.conserved_cterm_epea_cache,
            )
    }

    fn has_conserved_native_cterm_epea(
        self,
        cargo_residues: &[Residue],
        top_hit: Option<&TransitiveClusterHit>,
        forced_cid: Option<ClusterId>,
        cached: Option<frames::ConservedCtermEpeaCache>,
    ) -> bool {
        if !cargo_residues.ends_with(&frames::EXTREME_CTAG_EPEA) {
            return false;
        }
        let cid = top_hit
            .filter(|h| h.cov_query >= 50 && h.pct_id_aligned >= 30)
            .map(|h| h.cluster_id)
            .or(forced_cid);
        let Some(cid) = cid else {
            return false;
        };
        if let Some(hit) = cached
            && hit.cluster_id == cid
        {
            return hit.conserved;
        }
        frames::has_cluster_conserved_cterm_epea(self.reader(), cargo_residues, cid)
    }
}

struct RebasedFusionDomains {
    domains_and_linkers: super::linkers_orthologs::ChainDomainsAndLinkers,
    motifs: motifs::PartitionedChainMotifs,
    ig_class: IgBiologyClass,
}

enum BifurcatedDomainsState {
    PendingNonFusion,
    RebasedFusion(Box<RebasedFusionDomains>),
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    fn evaluate_domains_motifs_in_frame(
        input: &SingleChainAuditInput<'_>,
        (bio, resolved_sp): (&BiophysicsSummaryDto, ResolvedSignalPeptide),
        cleavage_profile: &CleavageMatureProfileDto,
        (stage2, stage3): (&mut ChainHomologyStage2, &mut ChainStructureStage3),
        raw_membrane_n_term_topology: MembraneNTermTopology,
    ) -> (
        super::linkers_orthologs::ChainDomainsAndLinkers,
        motifs::PartitionedChainMotifs,
        IgBiologyClass,
    ) {
        let final_pdom = std::mem::take(&mut stage3.final_pdom);
        let raw_cofactor_hints = stage2.anchor.take_raw_cofactor_hints();
        let sp_is_active = resolved_sp.is_active();
        let mut motif_bio = *bio;
        motif_bio.has_signal_peptide = sp_is_active;
        let frame_active_sp_pos = sp_is_active
            .then_some(stage3.signal_peptide_cleavage_pos)
            .flatten();
        Self::evaluate_chain_domains_and_motifs(
            input,
            &motif_bio,
            (
                frame_active_sp_pos,
                &stage3.topology_spans,
                cleavage_profile,
            ),
            (stage2, stage3),
            raw_membrane_n_term_topology,
            final_pdom,
            raw_cofactor_hints,
        )
    }

    fn evaluate_and_rebase_bifurcated_cargo_phase(
        input: &SingleChainAuditInput<'_>,
        stage1: &mut ChainBiologyStage1<'_>,
        stage2: &mut ChainHomologyStage2,
        stage3: &mut ChainStructureStage3,
        raw_membrane_n_term_topology: MembraneNTermTopology,
    ) -> BifurcatedDomainsState {
        if !stage1.frame.is_bifurcated() {
            return BifurcatedDomainsState::PendingNonFusion;
        }
        let (mut domains_and_linkers, mut motifs, ig_class) =
            Self::evaluate_domains_motifs_in_frame(
                input,
                (&stage1.bio, stage1.resolved_sp),
                &stage1.cargo_cleavage_profile,
                (stage2, stage3),
                raw_membrane_n_term_topology,
            );

        // Phase B: total cargo-to-expressed coordinate rebasing + expressed SP injection.
        stage1.frame.rebase_cargo_topology_to_expressed(
            &mut stage3.topology_spans,
            &mut stage3.signal_peptide_cleavage_pos,
            stage1.expressed_sp_ctx.as_ref(),
        );
        stage1.frame.rebase_stage2_and_stage3(stage2, stage3);
        stage1
            .frame
            .rebase_domains_and_linkers(&mut domains_and_linkers);
        stage1.frame.rebase_motifs(&mut motifs);
        BifurcatedDomainsState::RebasedFusion(Box::new(RebasedFusionDomains {
            domains_and_linkers,
            motifs,
            ig_class,
        }))
    }

    fn resolve_domains_and_motifs_phase_c(
        domains_state: BifurcatedDomainsState,
        input: &SingleChainAuditInput<'_>,
        stage1: &ChainBiologyStage1<'_>,
        (stage2, stage3): (&mut ChainHomologyStage2, &mut ChainStructureStage3),
        cleavage_profile: &CleavageMatureProfileDto,
        raw_membrane_n_term_topology: MembraneNTermTopology,
    ) -> (
        super::linkers_orthologs::ChainDomainsAndLinkers,
        motifs::PartitionedChainMotifs,
        IgBiologyClass,
    ) {
        match domains_state {
            BifurcatedDomainsState::RebasedFusion(rebased) => {
                let RebasedFusionDomains {
                    domains_and_linkers,
                    motifs,
                    ig_class,
                } = *rebased;
                (domains_and_linkers, motifs, ig_class)
            }
            BifurcatedDomainsState::PendingNonFusion => Self::evaluate_domains_motifs_in_frame(
                input,
                (&stage1.bio, stage1.resolved_sp),
                cleavage_profile,
                (stage2, stage3),
                raw_membrane_n_term_topology,
            ),
        }
    }

    fn finalize_single_chain_stage4<'a>(
        self,
        input: &SingleChainAuditInput<'a>,
        mut stage1: ChainBiologyStage1<'a>,
        mut stage2: ChainHomologyStage2,
        mut stage3: ChainStructureStage3,
        vep_cache: pvvep::ChainVepCache,
    ) -> SingleChainAuditOutput {
        let target_cid = input.cluster_pin.cluster_id().or_else(|| {
            stage2
                .anchor
                .annotations()
                .cluster_id
                .and_then(ClusterId::new)
        });
        let taxonomic_kingdom =
            self.resolve_chain_taxonomic_kingdom(input, stage2.anchor.annotations());
        let lipobox_guard = pvtopo::lipobox_guard_mode_for_kingdom(taxonomic_kingdom);
        let (raw_membrane_n_term_topology, pre_rebase_tm_posterior) =
            evaluate_stage4_tm_loop_and_posterior(input, &mut stage1, &stage3, lipobox_guard);
        let domains_state = Self::evaluate_and_rebase_bifurcated_cargo_phase(
            input,
            &mut stage1,
            &mut stage2,
            &mut stage3,
            raw_membrane_n_term_topology,
        );

        reconcile_rebased_expressed_sp(
            input.expressed_chain.residues.as_slice(),
            stage1.expressed_sp_ctx.as_ref(),
            &stage3.topology_spans,
            stage3.signal_peptide_cleavage_pos,
            &mut stage1.bio,
            &mut stage1.resolved_sp,
        );
        let mut buf_state =
            self.evaluate_chain_neff_and_buffer_state(input, target_cid, &stage1, &stage2, &stage3);
        sync_rebased_sp_tag_into_cleavage(
            stage1.resolved_sp,
            &stage3.topology_spans,
            &mut buf_state.cleavage_profile,
        );
        let nterm_topology = resolve_probabilistic_sp_vs_tm1_evidence(
            input,
            stage1.resolved_sp,
            stage1.expressed_sp_ctx.as_ref(),
            &stage3.topology_spans,
            &buf_state.cleavage_profile,
            lipobox_guard,
        );
        let topology_predictor_source = if input.spine.pvtopo.is_some() {
            pvault_core::biophysics::NtermEvidenceSource::Pvtopo05
        } else {
            pvault_core::biophysics::NtermEvidenceSource::SignalpHmm
        };
        let bayesian_evidence = ChainBayesianEvidence {
            nterm_topology,
            topology_predictor_source,
            strongest_tm_helix: (stage1.bio.tm_helices > 0)
                .then_some(pre_rebase_tm_posterior)
                .flatten(),
        };
        let hoisted = stage2.anchor.take_hoisted_tuple();
        let (domains_and_linkers, motifs, ig_class) = Self::resolve_domains_and_motifs_phase_c(
            domains_state,
            input,
            &stage1,
            (&mut stage2, &mut stage3),
            &buf_state.cleavage_profile,
            raw_membrane_n_term_topology,
        );
        let authoritative_kingdom =
            self.resolve_authoritative_pvtax_kingdom(input, stage2.anchor.annotations());
        let p3d_reader = self.structure_vault().map(std::sync::Arc::as_ref);
        assemble_stage4_chain_output(
            input,
            &stage1,
            stage2,
            stage3,
            p3d_reader,
            Stage4ResolvedBundle {
                buf_state,
                bayesian_evidence,
                raw_membrane_n_term_topology,
                vep_cache,
                hoisted,
                domains_and_linkers,
                motifs,
                ig_class,
                taxonomic_kingdom,
                authoritative_kingdom,
            },
        )
    }

    fn resolve_chain_taxonomic_kingdom(
        self,
        input: &SingleChainAuditInput<'_>,
        annotations: &ChainVaultAnnotations,
    ) -> biology::TaxonomicKingdom {
        let meta = self.reader().metadata();
        let top_hit_ok = input
            .cluster_hits
            .first()
            .is_some_and(|h| h.pct_id_to_query >= 50);
        let matched_tax_id = input
            .exact_member_anchor
            .and_then(|a| {
                meta.species_tax_id_for_seq(a.seq_id)
                    .or_else(|| meta.seq_tax_id(a.seq_id))
            })
            .or_else(|| {
                top_hit_ok
                    .then_some(annotations.matched_seq_id)
                    .flatten()
                    .and_then(SeqId::new)
                    .and_then(|sid| {
                        meta.species_tax_id_for_seq(sid)
                            .or_else(|| meta.seq_tax_id(sid))
                    })
            });
        let acc_hint = biology::TaxonomicKingdom::select_accession_hint(
            input.exact_member_anchor.is_some() || top_hit_ok,
            annotations.matched_accession.as_deref(),
            input.expressed_chain.header.as_str(),
        );
        biology::TaxonomicKingdom::resolve(
            matched_tax_id,
            meta.taxonomy().map(std::sync::Arc::as_ref),
            acc_hint,
        )
    }

    /// Resolves authoritative evolutionary kingdom strictly from the primary vault's attached
    /// `tax.pvtax` side-table (`INV-AUDIT-KI02-CROSS-KINGDOM-HOST-1`, `INV-SCI-EXTERNAL-ORACLE-1(c)`).
    ///
    /// Returns [`biology::TaxonomicKingdom::Unknown`] immediately whenever `tax.pvtax` is absent,
    /// the chain is unanchored (`pct_id_to_query < 50` and no `exact_member_anchor`), or neither
    /// the matched sequence `TaxId` nor bounded (`<= 64`-member) cluster consensus resolves a
    /// non-synthetic clade. Never consults FASTA headers, Swiss-Prot mnemonics, or static ID tables.
    fn resolve_authoritative_pvtax_kingdom(
        self,
        input: &SingleChainAuditInput<'_>,
        annotations: &ChainVaultAnnotations,
    ) -> biology::TaxonomicKingdom {
        let meta = self.reader().metadata();
        let Some(pvtax) = meta.taxonomy().map(std::sync::Arc::as_ref) else {
            return biology::TaxonomicKingdom::Unknown;
        };
        let top_hit_ok = input
            .cluster_hits
            .first()
            .is_some_and(|h| h.pct_id_to_query >= 50);

        let resolve_seq_kingdom = |sid: SeqId| -> Option<biology::TaxonomicKingdom> {
            let tid = meta
                .species_tax_id_for_seq(sid)
                .or_else(|| meta.seq_tax_id(sid))?;
            biology::TaxonomicKingdom::from_pvtax_authoritative(tid, pvtax)
        };

        if let Some(anchor) = input.exact_member_anchor
            && let Some(k) = resolve_seq_kingdom(anchor.seq_id)
        {
            return k;
        }
        if !top_hit_ok {
            return biology::TaxonomicKingdom::Unknown;
        }
        if let Some(sid) = annotations.matched_seq_id.and_then(SeqId::new)
            && let Some(k) = resolve_seq_kingdom(sid)
        {
            return k;
        }
        if let Some(cid) = annotations.cluster_id.and_then(ClusterId::new) {
            let range = self.reader().index_view().cluster_seq_id_range(cid);
            return biology::TaxonomicKingdom::from_pvtax_cluster_consensus(meta, pvtax, range);
        }
        biology::TaxonomicKingdom::Unknown
    }
}

struct Stage4ResolvedBundle {
    buf_state: ChainNeffAndBufferState,
    bayesian_evidence: ChainBayesianEvidence,
    raw_membrane_n_term_topology: MembraneNTermTopology,
    vep_cache: pvvep::ChainVepCache,
    hoisted: Option<HoistedEpistasisTuple>,
    domains_and_linkers: super::linkers_orthologs::ChainDomainsAndLinkers,
    motifs: motifs::PartitionedChainMotifs,
    ig_class: IgBiologyClass,
    taxonomic_kingdom: biology::TaxonomicKingdom,
    authoritative_kingdom: biology::TaxonomicKingdom,
}

fn finalize_stage4_biology_and_cofactor_gates(
    (residues, has_omp_beta_barrel_3d): (&[Residue], bool),
    (bio, resolved_sp): (&BiophysicsSummaryDto, ResolvedSignalPeptide),
    stage2: &mut ChainHomologyStage2,
    stage3: &mut ChainStructureStage3,
    domains_and_linkers: &super::linkers_orthologs::ChainDomainsAndLinkers,
    motifs: &mut motifs::PartitionedChainMotifs,
    (ig_class, authoritative_kingdom, taxonomic_kingdom): (
        IgBiologyClass,
        biology::TaxonomicKingdom,
        biology::TaxonomicKingdom,
    ),
) -> (ChainBiologyClass, bool) {
    let pdom_summary = domains_and_linkers.pdom_summary;
    let mut compartment_flags = stage3.stage3_compartment_flags;
    if (pdom_summary.has_outer_membrane_beta_barrel() || has_omp_beta_barrel_3d)
        && bio.tm_helices == 0
        && !compartment_flags.has_outer_membrane()
    {
        stage2
            .anchor
            .annotations_mut()
            .compartment_hints
            .push("outer_membrane".to_owned());
        compartment_flags = compartment_flags.with_outer_membrane();
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Shannon entropy over 26 residues is in [0.0, log2(26) ~= 4.70], exact in f32 within 1e-6"
    )]
    let shannon_bits =
        (!residues.is_empty()).then(|| frames::shannon_sequence_entropy_bits(residues) as f32);
    let mut complexity =
        biology::SequenceComplexityClass::classify(residues.len(), bio.cys_count, shannon_bits);
    // P2-1 (`INV-4`): extend LOW_COMPLEXITY_HOMOPOLYMER to domainless 0-3D periodic synthetic
    // tandem repeats (`unit 2..=8 aa`, `>= 20 aa`, exact interval-union `>= 80%`), clamping
    // milli-bits strictly to `>= 501` so it stays disjoint from `biology.rs` (`<= 500`).
    if complexity.is_normal()
        && domains_and_linkers.domains.is_empty()
        && stage3.structural_model.surface_audit.is_none()
        && detect_periodic_tandem_repeat(residues).is_some()
    {
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "clamped entropy in [0.501, 4.70] * 1000 fits strictly in 501..=4700 (u16)"
        )]
        let milli = shannon_bits.map_or(501u16, |h| {
            ((h.clamp(0.501, 4.70) * 1000.0).round() as u16).max(501)
        });
        complexity = biology::SequenceComplexityClass::LowComplexity {
            shannon_entropy_milli_bits: Some(milli),
        };
    }
    // Reclassify unconditionally from final Stage-4 `bio.tm_helices` (which may have been
    // reconciled by `reconcile_rebased_expressed_sp` after Stage 3) alongside cached
    // `compartment_flags` (avoiding re-scanning hint strings while preventing stale topology reuse).
    let topology = ChainTopologyClass::classify(&biology::ChainTopologyClassifyInput {
        tm_helices: bio.tm_helices,
        coiled_coils: bio.coiled_coils,
        residues,
        has_omp_beta_barrel_pdom: pdom_summary.has_outer_membrane_beta_barrel(),
        has_omp_beta_barrel_3d,
        compartment_flags,
    });
    let biology = ChainBiologyClass {
        topology,
        signal_peptide: resolved_sp,
        ig_class,
        compartment_flags,
        complexity,
        authoritative_kingdom,
        taxonomic_kingdom,
    };
    let mut cleared_cofactor_pocket_mask = apply_pure_antibody_substrate_gate(
        biology,
        bio.tm_helices,
        pdom_summary,
        &mut motifs.cofactors,
        &mut stage3.structural_model,
    );
    cleared_cofactor_pocket_mask |=
        strip_excised_cofactors_for_chain(&mut motifs.cofactors, &mut stage3.structural_model);
    (biology, cleared_cofactor_pocket_mask)
}

/// Resolves explicit `parent` low-identity/low-overlap mismatch into
/// [`FitnessEvalOutcome::ExplicitParentMismatch`] strictly before Stage-4 diagnostic emission,
/// retiring post-hoc substring rewriting (`SYN-6`, `INV-W1B-5`, `INV-AUDIT-WRITEONLY-SINK-1`).
fn finalize_explicit_parent_mismatch_outcome(
    input: &SingleChainAuditInput<'_>,
    fitness_outcome: &mut FitnessEvalOutcome,
) {
    let Some(parent) = input.explicit_parent else {
        return;
    };
    match fitness_outcome {
        FitnessEvalOutcome::Scored { .. }
        | FitnessEvalOutcome::ExplicitParentMismatch(_)
        | FitnessEvalOutcome::AbstainedParentMutationsOutsideDomain { .. }
        | FitnessEvalOutcome::AbstainedTruncatedDomain { .. }
        | FitnessEvalOutcome::AbstainedLowCoverage { .. } => return,
        FitnessEvalOutcome::AbstainedLowIdentity {
            aligned_pct_id,
            reference,
        } => {
            *fitness_outcome = FitnessEvalOutcome::ExplicitParentMismatch(
                outcomes::ExplicitParentMismatchKind::LowAlignedIdentity {
                    aligned_pct_id: *aligned_pct_id,
                    reference: reference.clone(),
                },
            );
            return;
        }
        FitnessEvalOutcome::AbstainedShallowClade { .. }
        | FitnessEvalOutcome::AbstainedUnanchored
        | FitnessEvalOutcome::NotApplicable => {}
    }
    let cargo = input.search_cargo_residues;
    let pair_id =
        pvault_core::epistasis::compute_pairwise_indel_consistent_identity(cargo, &parent.residues);
    let min_len = cargo.len().min(parent.residues.len());
    let min_aligned_cols = 25usize.min(min_len);
    let aligned = usize::from(pair_id.aligned_positions);
    let has_adequate_cov = aligned >= min_aligned_cols && aligned.saturating_mul(2) >= min_len;
    let pct_id = pair_id.pct_id();
    if has_adequate_cov && pct_id >= pvault_core::epistasis::MIN_BATCH_PARENT_IDENTITY_PCT {
        return;
    }
    *fitness_outcome = if has_adequate_cov {
        FitnessEvalOutcome::ExplicitParentMismatch(
            outcomes::ExplicitParentMismatchKind::PairwiseLowIdentity {
                parent_label: parent.label.clone(),
                pct_id,
            },
        )
    } else {
        FitnessEvalOutcome::ExplicitParentMismatch(
            outcomes::ExplicitParentMismatchKind::PairwiseLowOverlap {
                parent_label: parent.label.clone(),
                aligned,
                min_len,
                min_aligned_cols,
                pct_id,
            },
        )
    };
}

/// Collects all metal-coordinating positions (vetted 3D holo contacts, direct Fe-S ligation Cys,
/// `PF00131` metallothionein domains, and predicted-apo Fe-S / soft-thiolate metal-cage Cys) for
/// Pass 2 of [`crate::cys_partition::Cysteine3dPartition`] (`INV-W9-CYS-DISJOINT-5`).
fn collect_chain_metal_coordinated_positions(
    expressed_residues: &[Residue],
    cargo_offset0: usize,
    structural_model: &ChainStructuralModel,
    domains: &[ConstructDomainSpanDto],
    cofactors: &[CofactorAnnotationDto],
    surf: &crate::dto::ChainSurfaceAuditDto,
) -> Vec<ConstructPos1> {
    let seq_len = expressed_residues.len();
    let mut positions = surf.metal_coordinated_residues.clone();
    for dom in &structural_model.domains {
        for &q0 in &dom.direct_fes_cys_construct_indices {
            if let Some(p1) = ConstructPos1::try_from_usize(q0.saturating_add(1)) {
                positions.push(p1);
            }
        }
    }
    // `PF00131` Metallothionein (`Zn7Cys20`): all cysteines inside the metallothionein domain
    // coordinate Zn/Cd clusters and must never be mis-paired as intrachain disulfides (`MT2 P02795`).
    for dom in domains {
        let lbl = dom.label.to_ascii_lowercase();
        if lbl.contains("pf00131") || lbl.contains("metallothionein") {
            let s0 = usize::from(dom.span.start_1based().saturating_sub(1)).min(seq_len);
            let e0 = usize::from(dom.span.end_1based()).min(seq_len);
            for (q0, &res) in expressed_residues.iter().enumerate().take(e0).skip(s0) {
                if res == Residue::C
                    && let Some(p1) = ConstructPos1::try_from_usize(q0.saturating_add(1))
                {
                    positions.push(p1);
                }
            }
        }
    }
    let has_fes = cofactors
        .iter()
        .any(CofactorAnnotationDto::is_actionable_o2_labile_fes);
    let has_soft_cage = holo_propagate::has_soft_thiolate_metal_cage(cofactors, surf);
    if has_fes || has_soft_cage {
        let pocket = structural_model.cofactor_pocket_mask.as_bool_slice();
        for (q0, &in_pocket) in pocket.iter().enumerate() {
            if in_pocket
                && expressed_residues.get(q0) == Some(&Residue::C)
                && let Some(p1) = ConstructPos1::try_from_usize(q0.saturating_add(1))
            {
                positions.push(p1);
            }
        }
        // On apo predicted domains (lacking crystallographic HETATM metal coordinates), cysteines
        // falsely paired as disulfides on an actionable Fe-S or soft-thiolate metal-cage protein
        // represent metal-coordinating thiolates rather than oxidizing disulfides.
        let any_predicted_apo = structural_model
            .domains
            .iter()
            .any(|d| !d.modality.is_experimental());
        if any_predicted_apo {
            for pair in &surf.disulfide_pairs {
                let qi = usize::from(pair.res_i_1based.get().saturating_sub(1));
                let qj = usize::from(pair.res_j_1based.get().saturating_sub(1));
                let on_apo = |q0: usize| {
                    structural_model
                        .resolve_domain_at_construct0(q0)
                        .is_some_and(|(d, _)| !d.modality.is_experimental())
                };
                if on_apo(qi) && on_apo(qj) {
                    positions.push(pair.res_i_1based);
                    positions.push(pair.res_j_1based);
                }
            }
        }
    }
    let _ = cargo_offset0;
    positions.sort_unstable();
    positions.dedup();
    positions
}

/// Emits expressed-construct-frame [`pvault_core::epistasis::ConstructMutationEvent`]s strictly
/// over the aligned parent core (aligned substitutions plus strictly internal indels between the
/// first and last aligned positions), excluding unaligned N/C-terminal tag/leader overhangs so
/// tagged constructs (`His6-TEV-GFP_Y66A`) match untagged constructs (`A6`, `INV-W9B-2`).
/// Expressed-construct-frame mutation events between aligned `expressed` and `parent` cores.
///
/// Internal parent deletions (`p0 > prev_p0 + 1`) have no coordinates in `expressed` (and their
/// flanking expressed residues `prev_q0` and `q0` are **retained**, not deleted), so they are
/// recorded via [`Self::has_internal_deletion`] rather than synthesizing a false `DelSpan` over
/// unmutated flanking residues in `site_track`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct AlignedCoreMutationEvents {
    pub(crate) events: Vec<pvault_core::epistasis::ConstructMutationEvent>,
    pub(crate) has_internal_deletion: bool,
}

#[cfg(test)]
pub(crate) fn emit_expressed_aligned_core_mutation_events(
    expressed: &[Residue],
    parent: &[Residue],
) -> AlignedCoreMutationEvents {
    extract_aligned_core_and_parent_edits(expressed, parent).core_muts
}

/// Maximum short terminal deletion length (`15 aa`) included in parent-frame structural-guard
/// reconciliation so terminal catalytic/metal/disulfide deletions are protected without treating
/// cleaved signal peptides (`>= 16 aa`) or whole-domain crops as point knockouts.
const MAX_SHORT_TERMINAL_GUARD_DEL_AA: usize = 15;

/// Extracts both construct-frame mutation events (for `site_track`) and parent-frame 0-based
/// Cohesive parent- and expressed-frame edit projection produced by
/// [`extract_aligned_core_and_parent_edits`].
#[derive(Default)]
struct AlignedParentEditSet {
    core_muts: AlignedCoreMutationEvents,
    parent_mut_or_del_pos0: Vec<usize>,
}

/// Projects expressed-frame mutation events (`core_muts`) AND parent-frame
/// substituted/deleted positions (`parent_mut_or_del_pos0`) from a single bidirectional
/// `FrameProjection(expressed <-> parent)` (`INV-W11-DISCORDANT-3D-STABILIZING-8`).
fn extract_aligned_core_and_parent_edits(
    expressed: &[Residue],
    parent: &[Residue],
) -> AlignedParentEditSet {
    use pvault_core::epistasis::ConstructMutationEvent;
    use pvault_core::types::{FrameProjection, Pos0};

    if expressed.is_empty() || parent.is_empty() {
        return AlignedParentEditSet::default();
    }
    let proj = FrameProjection::<Construct, Construct>::build(expressed, parent);
    let mut first_q0: Option<usize> = None;
    let mut last_q0: usize = 0;
    for q0 in 0..expressed.len() {
        if proj.project_raw_0based(q0).is_some() {
            if first_q0.is_none() {
                first_q0 = Some(q0);
            }
            last_q0 = q0;
        }
    }
    let Some(start_q0) = first_q0 else {
        return AlignedParentEditSet::default();
    };
    let mut events = Vec::new();
    let mut parent_mut_or_del_pos0 = Vec::new();
    let mut has_internal_deletion = false;
    let mut prev_aligned: Option<(usize, usize)> = None;
    let mut first_p0: Option<usize> = None;
    let mut last_p0: usize = 0;
    let mut pending_ins_len = 0usize;
    for (q0, &expr_res) in expressed
        .iter()
        .enumerate()
        .take(last_q0 + 1)
        .skip(start_q0)
    {
        let Some(p0) = proj.project_raw_0based(q0).map(Pos0::as_usize) else {
            pending_ins_len = pending_ins_len.saturating_add(1);
            continue;
        };
        if first_p0.is_none() {
            first_p0 = Some(p0);
        }
        last_p0 = p0;
        if pending_ins_len > 0 {
            if let Some((prev_q0, _)) = prev_aligned
                && let (Ok(after_pos1), Ok(inserted_len)) = (
                    u16::try_from(prev_q0.saturating_add(1)),
                    u16::try_from(pending_ins_len),
                )
            {
                events.push(ConstructMutationEvent::InsJunction {
                    after_pos1,
                    inserted_len,
                });
            }
            pending_ins_len = 0;
        }
        if let Some((_, prev_p0)) = prev_aligned
            && p0 > prev_p0.saturating_add(1)
        {
            has_internal_deletion = true;
            parent_mut_or_del_pos0.extend((prev_p0 + 1)..p0);
        }
        if let Some(&parent_res) = parent.get(p0)
            && expr_res != parent_res
            && let Some(pos1) = ConstructPos1::try_from_usize(q0.saturating_add(1))
        {
            events.push(ConstructMutationEvent::Sub { pos1 });
            parent_mut_or_del_pos0.push(p0);
        }
        prev_aligned = Some((q0, p0));
    }
    if let Some(fp0) = first_p0 {
        if fp0 > 0 && fp0 <= MAX_SHORT_TERMINAL_GUARD_DEL_AA {
            parent_mut_or_del_pos0.extend(0..fp0);
        }
        let tail_del = parent.len().saturating_sub(last_p0.saturating_add(1));
        if tail_del > 0 && tail_del <= MAX_SHORT_TERMINAL_GUARD_DEL_AA {
            parent_mut_or_del_pos0.extend((last_p0 + 1)..parent.len());
        }
    }
    parent_mut_or_del_pos0.sort_unstable();
    parent_mut_or_del_pos0.dedup();
    AlignedParentEditSet {
        core_muts: AlignedCoreMutationEvents {
            events,
            has_internal_deletion,
        },
        parent_mut_or_del_pos0,
    }
}

struct ParentFrameTemplateGuardSource<'a> {
    template: &'a PrecomputedCluster3d,
    gap_runs: &'a [pvault_core::types::PolymerGapRun],
    dom_vetted_metal_atoms: Option<holo_propagate::VettedPrimaryMetalAtomContacts<'a>>,
}

fn apply_parent_frame_source_guards(
    src: &ParentFrameTemplateGuardSource<'_>,
    parent: &[Residue],
    parent_mut_or_del_pos0: &[usize],
    p3d_reader: Option<&pvault_storage::p3d::StructureVaultReader>,
    redox_ctx: holo_propagate::SecretoryRedoxContext,
    parent_disulfide_partner: &mut [Option<usize>],
    guards: &mut pvault_core::epistasis::EffectClassStructuralGuards,
) {
    use pvault_core::types::{FrameProjection, ModelAtom};

    let tpl_res = src.template.active_3d_residues();
    if tpl_res.is_empty() || src.template.atoms0.is_empty() {
        return;
    }
    let p2t = FrameProjection::<Construct, ModelAtom>::build(parent, tpl_res);

    // 1. Admitted template intramolecular disulfide bonds (catches single-Cys, double-Cys,
    //    and Cys-deletion knockouts identically to batch mode, including authoritative PV3DSSB1).
    let ss_pairs = pvault_3d::hse::solve_native_template_disulfide_pairs_with_authoritative(
        &src.template.atoms0,
        tpl_res,
        src.gap_runs,
        Some(&src.template.resolved_3d.ensemble.state0),
        &src.template.resolved_3d.disulfide_pairs,
    );
    for (atom_i, atom_j) in ss_pairs {
        let pi_opt = p2t
            .project_back_raw_0based(atom_i)
            .map(pvault_core::types::Pos0::as_usize);
        let pj_opt = p2t
            .project_back_raw_0based(atom_j)
            .map(pvault_core::types::Pos0::as_usize);
        if let (Some(pi), Some(pj)) = (pi_opt, pj_opt)
            && parent.get(pi) == Some(&Residue::C)
            && parent.get(pj) == Some(&Residue::C)
        {
            parent_disulfide_partner[pi] = Some(pj);
            parent_disulfide_partner[pj] = Some(pi);
        }
        for p_opt in [pi_opt, pj_opt] {
            if let Some(p0) = p_opt
                && parent.get(p0) == Some(&Residue::C)
                && parent_mut_or_del_pos0.binary_search(&p0).is_ok()
            {
                *guards = guards.with_disulfide_break();
            }
        }
    }

    // 2. Coordinating metal/heme/Fe-S template contacts ONLY (strictly forbidding
    //    `vetted_cofactor_contacts` per `INV-CORE-METAL-INHIBITOR-ISO-4`). Checks both
    //    already-vetted domain contacts (preserving pure unit-test fixtures) AND parent-frame
    //    re-vetting against `parent` (catching mutant-abolished sites like `CA2 H94A:H96A`).
    if let Some(dom_atoms) = src.dom_vetted_metal_atoms {
        for atom_u16 in dom_atoms.iter_all() {
            if let Some(p0) = p2t
                .project_back_raw_0based(usize::from(atom_u16))
                .map(pvault_core::types::Pos0::as_usize)
                && parent_mut_or_del_pos0.binary_search(&p0).is_ok()
            {
                *guards = guards.with_metal_ligand();
                return;
            }
        }
    }
    if !guards.hits_metal_ligand() {
        let parent_metal_atoms = holo_propagate::collect_parent_frame_vetted_metal_atom_indices(
            p3d_reader,
            src.template,
            parent,
            redox_ctx,
        );
        for atom_u16 in parent_metal_atoms {
            if let Some(p0) = p2t
                .project_back_raw_0based(usize::from(atom_u16))
                .map(pvault_core::types::Pos0::as_usize)
                && parent_mut_or_del_pos0.binary_search(&p0).is_ok()
            {
                *guards = guards.with_metal_ligand();
                return;
            }
        }
    }
}

/// Projects substituted and deleted `explicit_parent` positions directly onto Stage-3 admitted
/// template intramolecular disulfides, coordinating metal/heme/Fe-S template contacts (strictly
/// excluding organic inhibitors/substrates per `INV-CORE-METAL-INHIBITOR-ISO-4` across the
/// deduplicated union `parent_fitness_3d ∪ domains`, re-vetting against `parent` when `p3d_reader`
/// is available so mutant-abolished metal sites like `CA2 H94A:H96A` retain full batch parity,
/// `A6`), and parent-frame catalytic/PROSITE active-site spans (applying
/// `INV-W11-PRECURSOR-MW-AND-ACTIVE-SITE-9`'s structural-disulfide partner guard).
pub(crate) fn collect_parent_frame_template_structural_guards(
    parent: &[Residue],
    parent_mut_or_del_pos0: &[usize],
    domains: &[crate::structural_model::ProjectedDomain3d],
    parent_fitness_3d: Option<&PrecomputedCluster3d>,
    p3d_reader: Option<&pvault_storage::p3d::StructureVaultReader>,
    redox_ctx: holo_propagate::SecretoryRedoxContext,
) -> pvault_core::epistasis::EffectClassStructuralGuards {
    use pvault_core::epistasis::EffectClassStructuralGuards;

    if parent.is_empty() || parent_mut_or_del_pos0.is_empty() {
        return EffectClassStructuralGuards::EMPTY;
    }
    let mut guards = EffectClassStructuralGuards::EMPTY;
    let mut parent_disulfide_partner: Vec<Option<usize>> = vec![None; parent.len()];

    let mut sources: Vec<ParentFrameTemplateGuardSource<'_>> =
        Vec::with_capacity(domains.len() + usize::from(parent_fitness_3d.is_some()));
    for dom in domains {
        sources.push(ParentFrameTemplateGuardSource {
            template: &dom.template,
            gap_runs: &dom.projection.template_gap_runs,
            dom_vetted_metal_atoms: Some(dom.vetted_metal_atom_contacts.as_ref()),
        });
    }
    if let Some(p3d) = parent_fitness_3d
        && !domains.iter().any(|d| {
            core::ptr::eq(d.template.as_ref(), p3d)
                || (d.template.p3d_chain_id().is_some()
                    && d.template.p3d_chain_id() == p3d.p3d_chain_id())
        })
    {
        sources.push(ParentFrameTemplateGuardSource {
            template: p3d,
            gap_runs: &p3d.resolved_3d.ensemble.state0.gap_runs,
            dom_vetted_metal_atoms: None,
        });
    }

    for src in &sources {
        apply_parent_frame_source_guards(
            src,
            parent,
            parent_mut_or_del_pos0,
            p3d_reader,
            redox_ctx,
            &mut parent_disulfide_partner,
            &mut guards,
        );
    }

    // 3. Parent-frame catalytic / PROSITE active-site spans (applying the exact
    //    `INV-W11-PRECURSOR-MW-AND-ACTIVE-SITE-9` structural-disulfide exclusion).
    let parent_motifs = pvault_query::prosite::scan_sequence_motifs(
        PolypeptideSlice::full_length(parent),
        None,
        false,
    );
    for m in &parent_motifs {
        if !diagnostics_view::is_catalytic_or_prosite_active_site_motif(m) {
            continue;
        }
        for &sp in &m.spans {
            let s0 = usize::from(sp.start_1based().saturating_sub(1));
            let e0 = usize::from(sp.end_1based()).min(parent.len());
            for &p0 in parent_mut_or_del_pos0 {
                if p0 >= s0 && p0 < e0 {
                    let is_structural_disulfide_outside_motif = parent_disulfide_partner[p0]
                        .is_some_and(|partner0| partner0 < s0 || partner0 >= e0);
                    if !is_structural_disulfide_outside_motif {
                        guards = guards.with_active_site();
                        break;
                    }
                }
            }
            if guards.hits_active_site() {
                break;
            }
        }
        if guards.hits_active_site() {
            break;
        }
    }
    guards
}

/// Closed 1-byte post-reconciliation action returned by
/// [`reconcile_single_construct_structural_guards_core`] (`INV-W11B-GFP-TRIAD-GUARD-4`).
/// Cohesive immutable input bundle for [`reconcile_single_construct_structural_guards_core`].
pub(crate) struct SingleConstructGuardReconcileInput<'a> {
    pub(crate) expressed: &'a [Residue],
    pub(crate) parent: &'a [Residue],
    pub(crate) site_track: &'a pvault_core::epistasis::PerResidue3dSiteTrack,
    pub(crate) domains: &'a [crate::structural_model::ProjectedDomain3d],
    pub(crate) parent_fitness_3d: Option<&'a PrecomputedCluster3d>,
    pub(crate) p3d_reader: Option<&'a pvault_storage::p3d::StructureVaultReader>,
    pub(crate) redox_ctx: holo_propagate::SecretoryRedoxContext,
    pub(crate) unblended_msa_total: Option<f32>,
    pub(crate) stage2_guards: pvault_core::epistasis::EffectClassStructuralGuards,
}

#[inline]
fn all_core_edits_modeled_in_site_track(
    core_muts: &AlignedCoreMutationEvents,
    site_track: &pvault_core::epistasis::PerResidue3dSiteTrack,
) -> bool {
    !core_muts.has_internal_deletion
        && !core_muts.events.is_empty()
        && core_muts.events.iter().all(|ev| match *ev {
            pvault_core::epistasis::ConstructMutationEvent::Sub { pos1 } => {
                site_track.has_modeled_3d_at_0based(usize::from(pos1.get().saturating_sub(1)))
            }
            pvault_core::epistasis::ConstructMutationEvent::DelSpan { start1, end1 } => (start1
                ..=end1)
                .all(|p1| site_track.has_modeled_3d_at_0based(usize::from(p1.saturating_sub(1)))),
            pvault_core::epistasis::ConstructMutationEvent::InsJunction { after_pos1, .. } => {
                site_track.has_modeled_3d_at_0based(usize::from(after_pos1.saturating_sub(1)))
            }
        })
}

/// Returns `true` iff any mutated/deleted parent position maps onto a primary predicted AFDB
/// template atom with calibrated `pLDDT <= 40` (zero `c_3d` physical 3D confidence under
/// `INV-V82-POE-FUSION-1`), which MUST remain `UNMODELED_3D_GAP` and NEVER be cleared as a
/// secondary projected experimental domain.
fn any_edit_maps_to_primary_afdb_zero_c3d(
    parent_residues: &[Residue],
    parent_mut_or_del_pos0: &[usize],
    parent_fitness_3d: Option<&PrecomputedCluster3d>,
) -> bool {
    const AFDB_ZERO_C3D_MAX_PLDDT: u8 = 40;
    let Some(p3d) = parent_fitness_3d else {
        return false;
    };
    let pvault_3d::PerResidue3dQuality::PredictedPlddt(plddt) = p3d.quality_track() else {
        return false;
    };
    if parent_mut_or_del_pos0.is_empty() || p3d.atoms0.is_empty() {
        return false;
    }
    let proj = crate::projection::AtomConstructProjection::<pvault_core::types::Construct>::build(
        p3d,
        parent_residues,
    );
    parent_mut_or_del_pos0.iter().any(|&p0| {
        proj.construct_to_atom_usize(p0)
            .and_then(|a| plddt.get(a).copied())
            .is_some_and(|q| q <= AFDB_ZERO_C3D_MAX_PLDDT)
    })
}

/// Pure reconciliation kernel shared by [`reconcile_single_construct_covalent_ptm_gap_core`] and
/// Stage-4 [`reconcile_single_construct_structural_guards`] (`A6`, `INV-W4A-3`,
/// `INV-W11-DISCORDANT-3D-STABILIZING-8`).
pub(crate) fn reconcile_single_construct_structural_guards_core(
    inp: &SingleConstructGuardReconcileInput<'_>,
    summary: &mut pvault_core::epistasis::ConstructFitnessSummary,
    verdict: &mut outcomes::FitnessVerdict,
) {
    use pvault_core::epistasis::{
        ChromophoreTriadCheckMode, EffectClassStructuralGuards, FitnessSource,
        MutationalEffectClass, MutationalEffectClassInput, apply_3d_disulfide_break_penalty,
    };

    if summary.mutated_positions == 0 {
        return;
    }
    let edits = extract_aligned_core_and_parent_edits(inp.expressed, inp.parent);
    let triad_mode = ChromophoreTriadCheckMode::ExpressedConstructTrack {
        expressed_residues: inp.expressed,
    };
    let site_track_guards = if !inp.site_track.is_empty() && !edits.core_muts.events.is_empty() {
        inp.site_track
            .extract_structural_guards_for_events_with_mode(
                &edits.core_muts.events,
                inp.expressed.len(),
                0,
                inp.expressed.len(),
                triad_mode,
            )
    } else {
        EffectClassStructuralGuards::EMPTY
    };
    let parent_template_guards = collect_parent_frame_template_structural_guards(
        inp.parent,
        &edits.parent_mut_or_del_pos0,
        inp.domains,
        inp.parent_fitness_3d,
        inp.p3d_reader,
        inp.redox_ctx,
    );
    let mut guards = inp
        .stage2_guards
        .union(site_track_guards)
        .union(parent_template_guards);
    let primary_afdb_zero_c3d = any_edit_maps_to_primary_afdb_zero_c3d(
        inp.parent,
        &edits.parent_mut_or_del_pos0,
        inp.parent_fitness_3d,
    );
    let cleared_secondary_domain_gap = guards.has_unmodeled_3d_gap()
        && !primary_afdb_zero_c3d
        && all_core_edits_modeled_in_site_track(&edits.core_muts, inp.site_track);
    if cleared_secondary_domain_gap {
        guards = guards.without_unmodeled_3d_gap();
    }
    if !cleared_secondary_domain_gap
        && !guards.breaks_3d_disulfide()
        && !guards.hits_covalent_ptm_gap()
        && !guards.hits_metal_ligand()
        && !guards.hits_active_site()
    {
        return;
    }
    if guards.breaks_3d_disulfide() {
        summary.delta_e_total = apply_3d_disulfide_break_penalty(summary.delta_e_total);
    }
    let fitness_source = summary
        .fitness_source
        .unwrap_or(FitnessSource::AnalyticalMsaFallback);
    summary.effect_class = Some(MutationalEffectClass::classify(
        MutationalEffectClassInput {
            composite_score: summary.delta_e_total,
            msa_total_delta_e: inp.unblended_msa_total,
            struct3d_delta_e: summary.struct3d_delta_e,
            fitness_source,
            guards,
        },
    ));
    *verdict = outcomes::FitnessVerdict::from_evaluated_summary(summary);
}

/// Pure reconciliation kernel retained for existing `CovalentPtmGap` unit tests (`A6`, `INV-W4A-3`).
#[cfg(test)]
pub(crate) fn reconcile_single_construct_covalent_ptm_gap_core(
    expressed: &[Residue],
    parent: &[Residue],
    site_track: &pvault_core::epistasis::PerResidue3dSiteTrack,
    summary: &mut pvault_core::epistasis::ConstructFitnessSummary,
    verdict: &mut outcomes::FitnessVerdict,
) {
    let fitness_source = summary
        .fitness_source
        .unwrap_or(pvault_core::epistasis::FitnessSource::AnalyticalMsaFallback);
    let msa_indep = (fitness_source != pvault_core::epistasis::FitnessSource::Pvvep3dOnly
        && summary.delta_e_indep.is_finite())
    .then_some(summary.delta_e_indep);
    let msa_total = msa_indep.map(|indep| {
        let epi = if summary.delta_e_epistatic.is_finite() {
            summary.delta_e_epistatic
        } else {
            0.0
        };
        indep + epi
    });
    reconcile_single_construct_structural_guards_core(
        &SingleConstructGuardReconcileInput {
            expressed,
            parent,
            site_track,
            domains: &[],
            parent_fitness_3d: None,
            p3d_reader: None,
            redox_ctx: holo_propagate::SecretoryRedoxContext::ReducingIntracellular,
            unblended_msa_total: msa_total,
            stage2_guards: pvault_core::epistasis::EffectClassStructuralGuards::EMPTY,
        },
        summary,
        verdict,
    );
}

/// Reconciles single-construct (`parent + sequence`) structural guards (`ACTIVE_SITE`,
/// `DISULFIDE_BREAK`, `METAL_LIGAND`, preserved `UNMODELED_3D_GAP`) against
/// both the expressed-frame `site_track` and parent-frame template/motif facts, refreshing
/// [`outcomes::FitnessVerdict`] in lockstep (`A6`, `INV-W4A-3`,
/// `INV-W11-DISCORDANT-3D-STABILIZING-8`).
fn reconcile_single_construct_structural_guards(
    input: &SingleChainAuditInput<'_>,
    stage1: &ChainBiologyStage1<'_>,
    structural_model: &ChainStructuralModel,
    _domains_and_linkers: &super::linkers_orthologs::ChainDomainsAndLinkers,
    p3d_reader: Option<&pvault_storage::p3d::StructureVaultReader>,
    stage2: &mut ChainHomologyStage2,
) {
    let Some(explicit_parent) = input.explicit_parent else {
        return;
    };
    let parent_fitness_3d = stage2.parent_fitness_3d.as_deref();
    let redox_ctx = holo_propagate::SecretoryRedoxContext::from_has_signal_peptide(
        stage1.resolved_sp.is_active(),
    );
    let FitnessEvalOutcome::Scored {
        summary,
        verdict,
        unblended_msa_total,
        stage2_guards,
        ..
    } = &mut stage2.fitness_outcome
    else {
        return;
    };
    reconcile_single_construct_structural_guards_core(
        &SingleConstructGuardReconcileInput {
            expressed: &input.expressed_chain.residues,
            parent: &explicit_parent.residues,
            site_track: &structural_model.site_track,
            domains: &structural_model.domains,
            parent_fitness_3d,
            p3d_reader,
            redox_ctx,
            unblended_msa_total: *unblended_msa_total,
            stage2_guards: *stage2_guards,
        },
        summary,
        verdict,
    );
}

fn overlay_authoritative_pv3dssb1_interchain_disulfides(
    domains: &[crate::structural_model::ProjectedDomain3d],
    expressed_residues: &[Residue],
    inter_mask: &mut [bool],
) {
    let seq_len = expressed_residues.len();
    for dom in domains {
        let inter_positions = &dom.template.resolved_3d.interchain_disulfide_positions;
        if inter_positions.is_empty() {
            continue;
        }
        for &pos0 in inter_positions {
            let atom_idx = usize::from(pos0);
            if dom
                .per_res_hse
                .get(atom_idx)
                .and_then(|r| r.cys_redox_state)
                != Some(pvault_3d::CysRedoxState::DisulfideBridged)
            {
                continue;
            }
            if let Some(local_q0) = dom.projection.atom_to_construct_usize(atom_idx)
                && let Some(expr_q0) = dom.residue_map.local_to_construct0(local_q0)
                && expr_q0 < seq_len
                && expressed_residues[expr_q0] == Residue::C
            {
                inter_mask[expr_q0] = true;
            }
        }
    }
}

/// Runs the single-authority disjoint 7-role [`crate::cys_partition::Cysteine3dPartition`] over
fn shift_interchain_disulfide_mask_to_expressed(
    raw_inter: &[bool],
    cargo_offset0: usize,
    seq_len: usize,
) -> Vec<bool> {
    let mut inter_mask = vec![false; seq_len];
    for (idx, &flag) in raw_inter.iter().enumerate() {
        let dst = idx.saturating_add(cargo_offset0);
        if flag && dst < seq_len {
            inter_mask[dst] = true;
        }
    }
    inter_mask
}

/// Reconciles `stage3.structural_model.surface_audit` via [`crate::cys_partition::Cysteine3dPartition`] on
/// finalized `mature_span` and refreshes `cleavage_profile`/`buffer_audit`/`disulfide_state` if
/// disulfide or catalytic `CxxC` counts changed (`INV-W9-CYS-DISJOINT-5`, `A3`, `A5`).
fn reconcile_chain_cys_partition_and_buffer(
    input: &SingleChainAuditInput<'_>,
    stage1: &ChainBiologyStage1<'_>,
    stage3: &mut ChainStructureStage3,
    domains: &[ConstructDomainSpanDto],
    cofactors: &[CofactorAnnotationDto],
    buf_state: &mut ChainNeffAndBufferState,
) -> crate::cys_partition::RedoxCxxcScope {
    let expressed_residues = &input.expressed_chain.residues;
    let redox_scope = crate::cys_partition::RedoxCxxcScope::resolve(
        domains,
        cofactors,
        &input.spine.matched_motifs,
        expressed_residues,
    );
    let seq_len = expressed_residues.len();
    if seq_len == 0 {
        return redox_scope;
    }
    let Some(surf_ref) = stage3.structural_model.surface_audit.as_ref() else {
        return redox_scope;
    };
    let mature_span = buf_state
        .cleavage_profile
        .mature_span
        .or_else(|| ConstructSpan1::from_raw_1based(1, u16::try_from(seq_len).unwrap_or(u16::MAX)));
    let Some(mature_span) = mature_span else {
        return redox_scope;
    };
    let (modeled_mask, abstained_low_res_mask) =
        ChainStructuralModel::compute_modeled_and_abstained_masks(
            &stage3.structural_model.domains,
            seq_len,
            Some(mature_span),
        );
    let authoritative_ssbond_mask = ChainStructuralModel::compute_authoritative_ssbond_mask(
        &stage3.structural_model.domains,
        seq_len,
    );
    let cargo_offset0 = stage1.frame.cargo_offset0();
    let metal_positions = collect_chain_metal_coordinated_positions(
        expressed_residues,
        cargo_offset0,
        &stage3.structural_model,
        domains,
        cofactors,
        surf_ref,
    );
    let mut inter_mask = shift_interchain_disulfide_mask_to_expressed(
        input.spine.interchain_disulfide_mask.as_bool_slice(),
        cargo_offset0,
        seq_len,
    );
    overlay_authoritative_pv3dssb1_interchain_disulfides(
        &stage3.structural_model.domains,
        expressed_residues,
        &mut inter_mask,
    );
    let Some(ref mut surf) = stage3.structural_model.surface_audit else {
        return redox_scope;
    };

    let partition = crate::cys_partition::Cysteine3dPartition::partition(
        &crate::cys_partition::Cysteine3dPartitionInput {
            expressed_residues,
            mature_span,
            modeled_mask: &modeled_mask,
            abstained_low_res_mask: &abstained_low_res_mask,
            metal_coordinated_positions: &metal_positions,
            interchain_disulfide_mask: &inter_mask,
            raw_disulfide_pairs: &surf.disulfide_pairs,
            ambiguous_cryoem_disulfide_pairs: &stage3
                .structural_model
                .ambiguous_cryoem_disulfide_pairs,
            authoritative_ssbond_mask: &authoritative_ssbond_mask,
            raw_exposed_free_cys: &surf.exposed_free_cysteines,
            redox_scope: &redox_scope,
        },
    );
    partition.apply_to_surface_audit(surf);
    stage3
        .structural_model
        .evidence
        .ambiguous_cryoem_disulfide_cys_count = partition.ambiguous_cryoem_disulfide_cys_count;
    stage3.structural_model.disulfide_bonded_cys_1based = partition.disulfide_bonded_cys_1based;
    stage3.structural_model.authoritative_exposed_free_cysteines =
        partition.authoritative_exposed_free_cysteines;
    stage3
        .structural_model
        .authoritative_exposed_free_cysteines_total_count =
        partition.authoritative_exposed_free_cysteines_total_count;
    // INV-W15A-REDUCED-TIER1-PHYSICS-1: Tier-1 cleavage/buffer/mass stay strictly reduced
    // (zero redundant Stage-4B buffer recompute pass); refresh structural disulfide telemetry only.
    buf_state.disulfide_state = outcomes::ResolvedDisulfideState::from_surface_in_mature_span(
        stage3.structural_model.surface_audit.as_ref(),
        buf_state.cleavage_profile.mature_span,
    );
    redox_scope
}

fn stamp_stage4_active_site_flags(
    input: &SingleChainAuditInput<'_>,
    stage1: &ChainBiologyStage1<'_>,
    stage3: &mut ChainStructureStage3,
) {
    let shift_u16 = if input.chain.residues.len() < input.expressed_chain.residues.len() {
        u16::try_from(stage1.frame.cargo_offset0()).unwrap_or(0)
    } else {
        0
    };
    let _ = diagnostics_view::stamp_active_site_flags_on_site_track(
        &input.spine.matched_motifs,
        shift_u16,
        &mut stage3.structural_model.site_track,
    );
}

struct Stage4EpistasisAndMsaProvenance {
    primary_3d: Option<std::sync::Arc<PrecomputedCluster3d>>,
    epistasis_gating_mode: Option<pvault_core::epistasis::EpistasisGatingMode>,
    epistasis_contact_source: Option<crate::dto::EpistasisContactSource>,
    epistasis_contact_template: Option<String>,
    epistasis: Option<pvault_core::epistasis::ColumnEpistasisReport>,
    msa_neff: Option<f32>,
    msa_pool_rows: Option<u32>,
    msa_source: crate::dto::MsaSourceKind,
}

fn resolve_stage4_epistasis_and_msa_provenance(
    input: &SingleChainAuditInput<'_>,
    stage1: &ChainBiologyStage1<'_>,
    stage2: &ChainHomologyStage2,
    stage3: &ChainStructureStage3,
    p3d_reader: Option<&pvault_storage::p3d::StructureVaultReader>,
    bundle: &Stage4ResolvedBundle,
) -> Stage4EpistasisAndMsaProvenance {
    let primary_3d = stage3.structural_model.primary_template();
    let (epistasis_gating_mode, epistasis) = project_chain_epistasis_for_frame(
        bundle.hoisted.as_ref(),
        input.query.include_epistasis,
        stage1.frame,
    );
    let (epistasis_contact_source, epistasis_contact_template) =
        resolve_epistasis_contact_provenance(
            epistasis_gating_mode,
            bundle.hoisted.as_ref(),
            stage3.structural_model.surface_audit.is_some(),
            primary_3d.as_deref(),
            p3d_reader,
        );
    let (msa_neff, msa_pool_rows, msa_source) = resolve_chain_msa_neff_and_source(
        input,
        stage2,
        bundle.buf_state.neff,
        bundle.buf_state.cluster_neff,
        bundle.vep_cache.last_landscape_msa_provenance(),
    );
    Stage4EpistasisAndMsaProvenance {
        primary_3d,
        epistasis_gating_mode,
        epistasis_contact_source,
        epistasis_contact_template,
        epistasis,
        msa_neff,
        msa_pool_rows,
        msa_source,
    }
}

/// Metal-class-exact physical-excision predicate distinguishing genuine template-atom truncation
/// loss from purely in-place active-site point substitutions on an intact extracted domain
/// (`RCA-2`).
#[inline]
fn is_physically_excised_hard_active_site(
    entry: &excised_active_site::ExcisedActiveSiteEntry,
) -> bool {
    use excised_active_site::ExcisedActiveSiteKind;
    match entry.kind {
        ExcisedActiveSiteKind::CatalyticMotif => true,
        ExcisedActiveSiteKind::HoloProstheticCofactor => {
            usize::from(entry.retained_donors).saturating_add(entry.spans.len())
                < usize::from(entry.total_donors)
        }
        ExcisedActiveSiteKind::HoloMetalSite => {
            let is_alkaline_earth = CofactorCode::from_ascii_trimmed(&entry.site_label)
                .and_then(pvault_3d::MetalClass::from_code)
                == Some(pvault_3d::MetalClass::AlkalineEarthHard);
            if is_alkaline_earth {
                entry.spans.is_empty()
            } else {
                entry.spans.is_empty()
                    || usize::from(entry.retained_donors).saturating_add(entry.spans.len())
                        < usize::from(entry.total_donors)
            }
        }
        ExcisedActiveSiteKind::CatalyticLigandContact => false,
    }
}

/// Post-Stage-3 reconciliation converting a `>= 30 aa` non-leader glocally cropped explicit-parent
/// [`FitnessEvalOutcome::Scored`] into [`FitnessEvalOutcome::AbstainedTruncatedDomain`] whenever
/// Stage 3 confirmed a severed globular domain (`TRUNCATED_GLOBULAR_DOMAIN`) or physically excised
/// metal/catalytic active site (`EXCISED_METAL_OR_CATALYTIC_SITE`) (`RCA-2`).
pub(crate) fn reconcile_truncated_domain_explicit_parent_fitness(
    structural_model: &ChainStructuralModel,
    explicit_parent_glocal_crop: outcomes::ExplicitParentGlocalCrop,
    fitness_outcome: &mut FitnessEvalOutcome,
) {
    if !explicit_parent_glocal_crop.has_severe_non_leader_crop() {
        return;
    }
    let FitnessEvalOutcome::Scored {
        reference: reference @ outcomes::ReferenceAnchor::ExplicitParent { .. },
        ..
    } = fitness_outcome
    else {
        return;
    };
    let severed_globular_domain = structural_model
        .domain_completeness
        .is_severe_globular_truncation();
    let excised_active_site_count = structural_model
        .excised_active_sites
        .iter()
        .filter(|e| is_physically_excised_hard_active_site(e))
        .count();
    if !severed_globular_domain && excised_active_site_count == 0 {
        return;
    }
    *fitness_outcome = FitnessEvalOutcome::AbstainedTruncatedDomain {
        omitted_n_aa: explicit_parent_glocal_crop.omitted_n_aa,
        omitted_c_aa: explicit_parent_glocal_crop.omitted_c_aa,
        severed_globular_domain,
        excised_active_site_count: u16::try_from(excised_active_site_count).unwrap_or(u16::MAX),
        reference: reference.clone(),
    };
}

fn reconcile_stage4_explicit_parent_fitness(
    input: &SingleChainAuditInput<'_>,
    stage1: &ChainBiologyStage1<'_>,
    stage2: &mut ChainHomologyStage2,
    stage3: &mut ChainStructureStage3,
    domains_and_linkers: &super::linkers_orthologs::ChainDomainsAndLinkers,
    p3d_reader: Option<&pvault_storage::p3d::StructureVaultReader>,
) {
    finalize_explicit_parent_mismatch_outcome(input, &mut stage2.fitness_outcome);
    reconcile_truncated_domain_explicit_parent_fitness(
        &stage3.structural_model,
        stage2.explicit_parent_glocal_crop,
        &mut stage2.fitness_outcome,
    );
    // INV-W11-DISCORDANT-3D-STABILIZING-8 + INV-W11-PRECURSOR-MW-AND-ACTIVE-SITE-9:
    // Stamp `Site1dFlags::ACTIVE_SITE` (excluding long-range structural disulfides) strictly
    // BEFORE Stage-4 single-construct structural-guard reconciliation executes.
    stamp_stage4_active_site_flags(input, stage1, stage3);
    reconcile_single_construct_structural_guards(
        input,
        stage1,
        &stage3.structural_model,
        domains_and_linkers,
        p3d_reader,
        stage2,
    );
}

struct Stage4PreparedContext {
    biology: ChainBiologyClass,
    domains: Vec<ConstructDomainSpanDto>,
    redox_scope: crate::cys_partition::RedoxCxxcScope,
    epi_msa: Stage4EpistasisAndMsaProvenance,
    expressed_cofactor_pocket_mask: Option<Vec<bool>>,
}

fn prepare_stage4_chain_context(
    input: &SingleChainAuditInput<'_>,
    stage1: &ChainBiologyStage1<'_>,
    stage2: &mut ChainHomologyStage2,
    stage3: &mut ChainStructureStage3,
    p3d_reader: Option<&pvault_storage::p3d::StructureVaultReader>,
    bundle: &mut Stage4ResolvedBundle,
) -> Stage4PreparedContext {
    reconcile_stage4_explicit_parent_fitness(
        input,
        stage1,
        stage2,
        stage3,
        &bundle.domains_and_linkers,
        p3d_reader,
    );
    let (biology, cleared_cofactor_pocket_mask) = finalize_stage4_biology_and_cofactor_gates(
        (&input.chain.residues, stage1.has_omp_beta_barrel),
        (&stage1.bio, stage1.resolved_sp),
        stage2,
        stage3,
        &bundle.domains_and_linkers,
        &mut bundle.motifs,
        (
            bundle.ig_class,
            bundle.authoritative_kingdom,
            bundle.taxonomic_kingdom,
        ),
    );
    let domains = std::mem::take(&mut bundle.domains_and_linkers.domains);
    let redox_scope = reconcile_chain_cys_partition_and_buffer(
        input,
        stage1,
        stage3,
        &domains,
        &bundle.motifs.cofactors,
        &mut bundle.buf_state,
    );
    let epi_msa = resolve_stage4_epistasis_and_msa_provenance(
        input, stage1, stage2, stage3, p3d_reader, bundle,
    );
    let (_, expressed_cofactor_pocket_mask) = resolve_expressed_cofactor_masks(
        input,
        stage1.frame,
        &stage3.structural_model,
        cleared_cofactor_pocket_mask,
        epi_msa.primary_3d.as_deref(),
        p3d_reader,
    );
    Stage4PreparedContext {
        biology,
        domains,
        redox_scope,
        epi_msa,
        expressed_cofactor_pocket_mask,
    }
}

fn assemble_stage4_chain_output(
    input: &SingleChainAuditInput<'_>,
    stage1: &ChainBiologyStage1<'_>,
    mut stage2: ChainHomologyStage2,
    mut stage3: ChainStructureStage3,
    p3d_reader: Option<&pvault_storage::p3d::StructureVaultReader>,
    mut bundle: Stage4ResolvedBundle,
) -> SingleChainAuditOutput {
    let Stage4PreparedContext {
        biology,
        domains,
        redox_scope,
        epi_msa,
        expressed_cofactor_pocket_mask,
    } = prepare_stage4_chain_context(
        input,
        stage1,
        &mut stage2,
        &mut stage3,
        p3d_reader,
        &mut bundle,
    );
    let topology_spans = std::mem::take(&mut stage3.topology_spans);
    let primary_layer2_ctx =
        build_stage4_primary_layer2_context(input, stage1, &stage3, &domains, &topology_spans);
    let annotations = stage2.anchor.take_annotations();
    let primary_cluster_id = input
        .cluster_pin
        .cluster_id()
        .or_else(|| annotations.cluster_id.and_then(ClusterId::new));
    let pinned_seq_id = stage2.pinned_seq_id;
    let (dto, summary, diagnostics, site_track) = assemble_and_finalize_chain_viability(
        ChainViabilityBuildParts {
            input,
            bio: &stage1.bio,
            organelle_transit_verdict: stage1.organelle_transit_verdict,
            annotations,
            neff: bundle.buf_state.neff,
            cluster_neff: bundle.buf_state.cluster_neff,
            msa_neff: epi_msa.msa_neff,
            msa_pool_rows: epi_msa.msa_pool_rows,
            msa_source: Some(epi_msa.msa_source),
            homolog_count: bundle.buf_state.homolog_count,
            liability_motifs: bundle.motifs.liability_motifs,
            cofactors: bundle.motifs.cofactors,
            cleavage_profile: bundle.buf_state.cleavage_profile,
            buffer_audit: bundle.buf_state.buffer_audit,
            buffer_ionizable_ambiguous: bundle.buf_state.buffer_ionizable_ambiguous,
            disulfide_state: bundle.buf_state.disulfide_state,
            topology_spans,
            domains,
            stage2,
            stage3,
            epistasis_gating_mode: epi_msa.epistasis_gating_mode,
            epistasis_contact_source: epi_msa.epistasis_contact_source,
            epistasis_contact_template: epi_msa.epistasis_contact_template,
            epistasis: epi_msa.epistasis,
            biology,
            bayesian_evidence: bundle.bayesian_evidence,
            interchain_disulfide_coverage: InterchainDisulfideCoverage::resolve(
                input.stoichiometry,
                stage1.bio.cys_count,
                input.spine.has_shared_3d_co_complex,
            ),
            redox_scope,
        },
        bundle.motifs.nglyc_sequon_spans,
        bundle.raw_membrane_n_term_topology,
    );
    SingleChainAuditOutput {
        dto,
        summary,
        diagnostics,
        hoisted: bundle.hoisted,
        expressed_cofactor_pocket_mask,
        vep_cache: bundle.vep_cache,
        primary_3d: epi_msa.primary_3d,
        primary_cluster_id,
        pinned_seq_id,
        site_track,
        layer2_ctx: primary_layer2_ctx,
    }
}

/// Computes expressed-frame `(structured_3d_mask, afdb_low_plddt_mask)` directly from finalized
/// Stage-3 projected 3D domains (`INV-AUDIT-OVERHANG-MASK-2`):
/// - `structured_3d_mask[exp0] == true` iff ANY admitted experimental domain maps `exp0` OR ANY
///   admitted AFDB predicted domain maps `exp0` with `pLDDT >= 70`.
/// - `afdb_low_plddt_mask[exp0] == true` iff ANY admitted AFDB predicted domain maps `exp0` with
///   `pLDDT < 70` AND no admitted experimental domain covers `exp0`.
fn compute_stage4_structured_and_afdb_low_plddt_masks(
    domains: &[crate::structural_model::ProjectedDomain3d],
    expressed_len: usize,
) -> (Vec<bool>, Vec<bool>) {
    const AFDB_STRUCTURED_MIN_PLDDT: u8 = 70;
    let mut exp_modeled = vec![false; expressed_len];
    let mut structured = vec![false; expressed_len];
    let mut afdb_low_plddt = vec![false; expressed_len];
    for dom in domains {
        let is_experimental = dom
            .template
            .resolved_3d
            .structure_source
            .is_some_and(pvault_core::types::StructureSource::is_experimental);
        let quality = dom.template.quality_track();
        for (local0, atom_opt) in dom
            .projection
            .construct_to_atom
            .iter()
            .take(dom.residue_map.domain_len())
            .enumerate()
        {
            let Some(a_idx) = atom_opt.map(pvault_core::types::Pos0::as_usize) else {
                continue;
            };
            let Some(exp0) = dom.residue_map.local_to_construct0(local0) else {
                continue;
            };
            if exp0 >= expressed_len {
                continue;
            }
            if is_experimental {
                exp_modeled[exp0] = true;
                structured[exp0] = true;
            } else if let Some(plddt) = quality.decoded_predicted_plddt_at(a_idx) {
                if plddt >= AFDB_STRUCTURED_MIN_PLDDT {
                    structured[exp0] = true;
                } else {
                    afdb_low_plddt[exp0] = true;
                }
            } else {
                structured[exp0] = true;
            }
        }
    }
    for exp0 in 0..expressed_len {
        if exp_modeled[exp0] {
            afdb_low_plddt[exp0] = false;
        }
    }
    (structured, afdb_low_plddt)
}

/// Assembles the Stage-4 primary-cargo [`pvvep::AuditIndelLayer2Context`] in strictly forward-DAG
/// order (`INV-W3-FORWARD-DAG-1`, `INV-AUDIT-INTENT-LEADER-OVERHANG-1`, `INV-AUDIT-OVERHANG-MASK-2`).
fn build_stage4_primary_layer2_context(
    input: &SingleChainAuditInput<'_>,
    stage1: &ChainBiologyStage1<'_>,
    stage3: &ChainStructureStage3,
    domains: &[ConstructDomainSpanDto],
    topology_spans: &[TopologySpanDto],
) -> Option<pvvep::AuditIndelLayer2Context> {
    let cargo_len = input.chain.residues.len();
    if cargo_len == 0 {
        return None;
    }
    let cargo_offset0 = stage1.frame.cargo_offset0();
    let expressed_len = input.expressed_chain.residues.len();
    let predicted_leader = input.spine.pvtopo.as_ref().and_then(|pvtopo| {
        pvtopo.extract_validated_predicted_leader(
            stage1.signal_peptide_cleavage_pos,
            stage1.organelle_transit_verdict,
            cargo_len,
        )
    });
    let (structured_3d_mask, afdb_low_plddt_mask) =
        compute_stage4_structured_and_afdb_low_plddt_masks(
            &stage3.structural_model.domains,
            expressed_len,
        );
    let pfam_spans_expressed: Vec<ConstructSpan1> = domains
        .iter()
        .filter(|d| d.source == super::dto::ConstructDomainSource::PfamPdom)
        .map(|d| d.span)
        .collect();
    let tm_spans_expressed: Vec<ConstructSpan1> = topology_spans
        .iter()
        .filter(|ts| ts.kind == TopologySpanKind::TransmembraneHelix)
        .map(|ts| ts.span)
        .collect();
    let idr_spans_expressed: Vec<ConstructSpan1> = topology_spans
        .iter()
        .filter(|ts| ts.kind == TopologySpanKind::LowComplexityIdr)
        .map(|ts| ts.span)
        .collect();
    Some(pvvep::AuditIndelLayer2Context::build(
        &pvvep::OverhangMaskBuildInput {
            cargo_len,
            cargo_offset0,
            structured_3d_mask: &structured_3d_mask,
            afdb_low_plddt_mask: &afdb_low_plddt_mask,
            pfam_spans_expressed: &pfam_spans_expressed,
            tm_spans_expressed: &tm_spans_expressed,
            has_beta_omp: stage1.has_omp_beta_barrel,
            idr_spans_expressed: &idr_spans_expressed,
            predicted_leader,
        },
    ))
}

/// Strips `CofactorClass::ReversibleCatalyticSubstrate` annotations from pure canonical antibody
/// chains (`Vhh | FabHeavy | FabLight | FullIgHeavy | ScFv`, `tm_helices == 0`, zero pre-DOMAK
/// non-Ig `.pdom` domains; `RW-11`), preserving `SmallMoleculeLigandOrInhibitor` ligands,
/// multi-Ig RTKs (`FGFR1`/`VEGFR2`/`KIT`), and chimeric antibody-enzyme fusions.
///
/// Upholds `INV-COF-SSOT-1`: returns `true` when stripping leaves zero `verified_3d` cofactors so
/// both `structural_model.cofactor_pocket_mask` and `expressed_cofactor_pocket_mask` are cleared.
pub(crate) fn apply_pure_antibody_substrate_gate(
    biology: ChainBiologyClass,
    tm_helices: u8,
    pdom_summary: PdomFamilySummary,
    cofactors: &mut Vec<CofactorAnnotationDto>,
    structural_model: &mut ChainStructuralModel,
) -> bool {
    use pvault_core::types::CofactorClass;

    if !biology.ig_class.is_canonical_antibody_format()
        || tm_helices > 0
        || pdom_summary.has_non_ig_domain()
    {
        return false;
    }
    let before = cofactors.len();
    cofactors.retain(|c| c.cofactor_class != CofactorClass::ReversibleCatalyticSubstrate);
    if cofactors.len() == before {
        return false;
    }
    structural_model
        .verified_3d_cofactors
        .retain(|c| c.classify_cofactor() != Some(CofactorClass::ReversibleCatalyticSubstrate));
    structural_model.verified_3d_cofactor_spans.retain(|e| {
        e.code.classify_cofactor() != Some(CofactorClass::ReversibleCatalyticSubstrate)
    });
    if !cofactors.iter().any(|c| c.tier.is_vetted_holo()) {
        let mask_len = structural_model.cofactor_pocket_mask.as_bool_slice().len();
        structural_model.cofactor_pocket_mask =
            pvault_core::types::FrameMask::from_vec(vec![false; mask_len]);
        return true;
    }
    false
}

/// Enforces strict per-chain mutual exclusion between `EXCISED_METAL_OR_CATALYTIC_SITE`
/// (`HoloMetalSite | HoloProstheticCofactor`) and surviving cofactor hints
/// (`COFACTOR_SUPPLEMENTATION_HINT`, `COFACTOR_BUFFER_STABILITY_HINT`,
/// `FE_S_CLUSTER_O2_LABILE_WARN`) (`INV-W14A-PFAM-EXP-REFUTE-3`, `INV-COF-SSOT-1`).
///
/// Strips any per-chain cofactor annotation matching an excised metal or prosthetic cofactor on
/// the same chain (by canonical chemical group when present, else ASCII case-insensitive label)
/// and mirrors the removal into `structural_model.verified_3d_cofactors` /
/// `verified_3d_cofactor_spans`. Returns `true` when stripping leaves zero `verified_3d`
/// cofactors so both `structural_model.cofactor_pocket_mask` and `expressed_cofactor_pocket_mask`
/// are cleared.
pub(crate) fn strip_excised_cofactors_for_chain(
    cofactors: &mut Vec<CofactorAnnotationDto>,
    structural_model: &mut ChainStructuralModel,
) -> bool {
    use self::excised_active_site::ExcisedActiveSiteKind;
    use pvault_core::types::{CanonicalCofactorGroup, CofactorClass};

    let excised_sites = &structural_model.excised_active_sites;
    let excised_keys: Vec<(Option<CanonicalCofactorGroup>, &str)> = excised_sites
        .iter()
        .filter(|e| {
            matches!(
                e.kind,
                ExcisedActiveSiteKind::HoloMetalSite
                    | ExcisedActiveSiteKind::HoloProstheticCofactor
            )
        })
        .map(|e| {
            let group = holo_propagate::canonical_cofactor_chemical_group(
                e.site_label.as_str(),
                CofactorClass::ProstheticMetalOrRedox,
            );
            (group, e.site_label.as_str())
        })
        .collect();
    if excised_keys.is_empty() {
        return false;
    }

    let matches_excised = |label: &str, class: CofactorClass| -> bool {
        let cand_group = holo_propagate::canonical_cofactor_chemical_group(label, class);
        excised_keys
            .iter()
            .any(|&(exc_group, exc_label)| match (cand_group, exc_group) {
                (Some(cg), Some(eg)) => cg == eg,
                _ => label.trim().eq_ignore_ascii_case(exc_label.trim()),
            })
    };

    let before_cofactors = cofactors.len();
    let before_verified = structural_model.verified_3d_cofactors.len();
    let before_spans = structural_model.verified_3d_cofactor_spans.len();
    cofactors.retain(|c| !matches_excised(c.label.as_str(), c.cofactor_class));
    structural_model.verified_3d_cofactors.retain(|c| {
        let class = c
            .classify_cofactor()
            .unwrap_or(CofactorClass::ProstheticMetalOrRedox);
        !matches_excised(c.as_str(), class)
    });
    structural_model.verified_3d_cofactor_spans.retain(|e| {
        let class = e
            .code
            .classify_cofactor()
            .unwrap_or(CofactorClass::ProstheticMetalOrRedox);
        !matches_excised(e.code.as_str(), class)
    });

    let changed = cofactors.len() != before_cofactors
        || structural_model.verified_3d_cofactors.len() != before_verified
        || structural_model.verified_3d_cofactor_spans.len() != before_spans;
    if !changed {
        return false;
    }
    if !cofactors.iter().any(|c| c.tier.is_vetted_holo()) {
        let mask_len = structural_model.cofactor_pocket_mask.as_bool_slice().len();
        structural_model.cofactor_pocket_mask =
            pvault_core::types::FrameMask::from_vec(vec![false; mask_len]);
        return true;
    }
    false
}

fn resolve_expressed_cofactor_masks<'a>(
    input: &'a SingleChainAuditInput<'_>,
    frame: CargoToExpressedFrame,
    structural_model: &ChainStructuralModel,
    cleared_cofactor_pocket_mask: bool,
    primary_3d: Option<&PrecomputedCluster3d>,
    p3d_reader: Option<&pvault_storage::p3d::StructureVaultReader>,
) -> (std::borrow::Cow<'a, [bool]>, Option<Vec<bool>>) {
    let expressed_len = input.expressed_chain.residues.len();
    let (expanded_spine, mut expressed) = if cleared_cofactor_pocket_mask {
        (std::borrow::Cow::Owned(vec![false; expressed_len]), None)
    } else {
        let expanded = frame.expand_frame_mask(input.spine.cofactor_pocket_mask.as_ref());
        let model_pocket_slice = structural_model.cofactor_pocket_mask.as_bool_slice();
        let expr = extract_active_expressed_cofactor_mask(
            (!model_pocket_slice.is_empty()).then_some(model_pocket_slice),
            expanded.as_ref(),
        );
        (expanded, expr)
    };
    // INV-4 (Active-Site / Cofactor Lock Boundary SSOT): Union the canonical catalytic active-site
    // and primary experimental holo cofactor/metal contact mask shared with `VepLandscapeDriver`
    // (`optimize_construct`) so both tools enforce identical active-site/cofactor lock boundaries
    // (e.g., KRAS P-loop + GDP/Mg2+ `10..=18`).
    if expressed_len > 0 && !input.chain.residues.is_empty() {
        let ssot_locks = crate::vep_landscape::extract_active_site_and_cofactor_lock_mask(
            &input.chain.residues,
            primary_3d,
            p3d_reader,
            !cleared_cofactor_pocket_mask,
        );
        if ssot_locks.iter().any(|&locked| locked) {
            let offset0 = frame.cargo_offset0();
            let mask = expressed.get_or_insert_with(|| vec![false; expressed_len]);
            if mask.len() < expressed_len {
                mask.resize(expressed_len, false);
            }
            for (cargo0, &locked) in ssot_locks.iter().enumerate() {
                if locked && let Some(slot) = mask.get_mut(offset0.saturating_add(cargo0)) {
                    *slot = true;
                }
            }
        }
    }
    // INV-TRUST-DISULFIDE-LOCK-1: Lock verified 3D disulfide-bonded cysteines in the DMS
    // extra-lock mask so windowed saturation mutagenesis never recommends mutating structural
    // disulfide partners (e.g., TEM-1 C75/C121), without perturbing PROSS/SERp rescue masks.
    if !structural_model.disulfide_bonded_cys_1based.is_empty() && expressed_len > 0 {
        let mask = expressed.get_or_insert_with(|| vec![false; expressed_len]);
        if mask.len() < expressed_len {
            mask.resize(expressed_len, false);
        }
        for &pos1 in &structural_model.disulfide_bonded_cys_1based {
            let idx0 = pos1.to_0based().as_usize();
            if let Some(slot) = mask.get_mut(idx0) {
                *slot = true;
            }
        }
    }
    (expanded_spine, expressed)
}

fn extract_active_expressed_cofactor_mask(
    model_pocket: Option<&[bool]>,
    expanded_spine_pocket: &[bool],
) -> Option<Vec<bool>> {
    let active_mask = model_pocket.unwrap_or(expanded_spine_pocket);
    active_mask
        .iter()
        .any(|&locked| locked)
        .then(|| active_mask.to_vec())
}

/// Opportunistically resolves reviewed Swiss-Prot reference hints in the active `input.chain`
/// (`eval_chain`) coordinate frame (`INV-S2A-2`), returning `None` in $O(1)$ on curated vaults or
/// standalone deployments without `reviewed_reference_vault`.
impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    fn resolve_pre_domak_pdom_with_reviewed_fallback(
        self,
        input: &SingleChainAuditInput<'_>,
        annotations: &ChainVaultAnnotations,
        domain_cover: &[&TransitiveClusterHit],
        reviewed_ref_hint: Option<&frames::ReviewedReferenceHint>,
    ) -> PreDomakPdomResult {
        let pre_domak_pdom = self.resolve_pre_domak_pdom_domains(
            input.chain,
            DomainEvalChainContext::from_audit(input, annotations),
            input.spine,
            domain_cover,
        );
        if pre_domak_pdom.spans.is_empty()
            && let Some(hint) = reviewed_ref_hint
            && !hint.domains.is_empty()
        {
            let mut reviewed = build_pre_domak_pdom_from_reviewed_domains(&hint.domains);
            reviewed.truncated_domain = pre_domak_pdom.truncated_domain;
            reviewed.has_canonical_bounds = pre_domak_pdom.has_canonical_bounds;
            return reviewed;
        }
        pre_domak_pdom
    }

    fn lookup_reviewed_reference_hint_for_eval_chain(
        self,
        eval_residues: &[Residue],
    ) -> Option<frames::ReviewedReferenceHint> {
        if self.reader().has_curated_signal_peptide() || self.reviewed_reference_vault().is_none() {
            return None;
        }
        let cassette = pvault_core::biophysics::scan_terminal_engineering_cassettes_with_policy(
            eval_residues,
            None,
            ExtremeCTagPolicy::Detect,
        );
        let bounds = cassette.search_cargo_bounds(eval_residues);
        let cargo_detect = &eval_residues[bounds.start..bounds.end];
        if let Some(hint) = self.lookup_reviewed_reference_hint(eval_residues, cargo_detect) {
            return Some(hint);
        }
        if eval_residues.ends_with(&frames::EXTREME_CTAG_EPEA) {
            let cassette_wt =
                pvault_core::biophysics::scan_terminal_engineering_cassettes_with_policy(
                    eval_residues,
                    None,
                    ExtremeCTagPolicy::SuppressExactWildType,
                );
            let wt_bounds = cassette_wt.search_cargo_bounds(eval_residues);
            let cargo_wt = &eval_residues[wt_bounds.start..wt_bounds.end];
            if cargo_wt != cargo_detect {
                return self.lookup_reviewed_reference_hint(eval_residues, cargo_wt);
            }
        }
        None
    }
}

fn merge_reviewed_hint_compartments(
    hint_compartments: &[String],
    annotations: &mut ChainVaultAnnotations,
) {
    for hint in hint_compartments {
        if !annotations
            .compartment_hints
            .iter()
            .any(|existing| existing.eq_ignore_ascii_case(hint))
        {
            annotations.compartment_hints.push(hint.clone());
        }
    }
}

fn build_pre_domak_pdom_from_reviewed_domains(
    domains: &[ConstructDomainSpanDto],
) -> PreDomakPdomResult {
    let spans: Vec<LabeledDomainSpan> = domains
        .iter()
        .map(|dom| {
            let label = dom.label.trim();
            LabeledDomainSpan {
                span: dom.span,
                family_name: (!label.is_empty()).then(|| label.to_owned()),
                canonical_len_bounds: None,
            }
        })
        .collect();
    let ann = super::linkers_orthologs::extract_pre_domak_pdom_annotations(&spans);
    PreDomakPdomResult {
        spans,
        sea_spans: ann.sea_spans,
        cofactors: ann.cofactors,
        family_summary: ann.family_summary,
        truncated_domain: None,
        has_canonical_bounds: false,
        origin: PdomSpanOrigin::ReviewedExactReferenceFallback,
    }
}

/// Resolves the probabilistic `SP-vs-TM1` posterior strictly for non-retracted, non-canonical
/// signal-peptide evaluations in the exact coordinate frame where the active SP originated
/// (`INV-AUDIT-BAYESIAN-CALIBRATION-1`, `INV-P3B-HONEST-1D-SP-NO-OVERRIDE-2`,
/// `INV-W11-SP-POSTERIOR-SSOT-2`).
fn resolve_probabilistic_sp_vs_tm1_evidence(
    input: &SingleChainAuditInput<'_>,
    resolved_sp: ResolvedSignalPeptide,
    expressed_sp_ctx: Option<&ExpressedSpContext>,
    topology_spans: &[TopologySpanDto],
    cleavage_profile: &CleavageMatureProfileDto,
    lipobox_guard: pvault_core::biophysics::LipoboxGuardMode,
) -> Option<pvault_core::biophysics::NtermTopologyEvidence> {
    if input.chain_kind != EvaluatedChainKind::FullProtein
        || cleavage_profile.canonical_leader.is_some()
        || pvault_core::biophysics::detect_canonical_expression_leader_with_core(
            &input.expressed_chain.residues,
        )
        .is_some()
    {
        return None;
    }
    let use_expressed =
        expressed_sp_ctx.is_some_and(|ctx| ctx.origin == ExpressedSpOrigin::ExpressedNterm);
    let sp_start0 = if resolved_sp.is_active() {
        topology_spans
            .iter()
            .find(|ts| ts.kind == TopologySpanKind::SignalPeptide)
            .map_or(0usize, |ts| {
                usize::from(ts.span.start_1based().saturating_sub(1))
            })
            .min(input.expressed_chain.residues.len())
    } else {
        0usize
    };
    let sp_slice = PolypeptideSlice::full_length(&input.expressed_chain.residues[sp_start0..]);
    let source = pvtopo::resolve_pvtopo_or_hmm_sp_posterior(
        input.spine.pvtopo.as_ref(),
        use_expressed,
        sp_slice,
        SignalPeptideOverride::Predicted,
        lipobox_guard,
    );
    let sp_retracted_or_blocked = !resolved_sp.is_active()
        && (source.raw_has_sp()
            || source.p_sp() >= pvault_core::biophysics::CHOW_LOW_COST_INFO_POSITIVE_MIN);
    (!sp_retracted_or_blocked).then(|| source.into_nterm_evidence())
}

pub(crate) fn reconcile_rebased_expressed_sp(
    expressed_residues: &[Residue],
    expressed_sp_ctx: Option<&ExpressedSpContext>,
    topology_spans: &[TopologySpanDto],
    signal_peptide_cleavage_pos: Option<ConstructPos1>,
    bio: &mut BiophysicsSummaryDto,
    resolved_sp: &mut ResolvedSignalPeptide,
) {
    let Some(sp_ctx) = expressed_sp_ctx else {
        return;
    };
    if matches!(
        *resolved_sp,
        ResolvedSignalPeptide::HostIncompatibleLeader { .. }
            | ResolvedSignalPeptide::OrganelleTransitConflict { .. }
            | ResolvedSignalPeptide::CleavageBlocked { .. }
    ) {
        bio.has_signal_peptide = false;
        let rebased_tm = topology_spans
            .iter()
            .filter(|ts| ts.kind == TopologySpanKind::TransmembraneHelix)
            .count();
        bio.tm_helices = u8::try_from(rebased_tm).unwrap_or(u8::MAX);
        return;
    }
    if sp_ctx.has_signal_peptide() {
        bio.has_signal_peptide = true;
        let rebased_tm = topology_spans
            .iter()
            .filter(|ts| ts.kind == TopologySpanKind::TransmembraneHelix)
            .count();
        bio.tm_helices = u8::try_from(rebased_tm).unwrap_or(u8::MAX);
    } else if let Some(shifted_sp) = signal_peptide_cleavage_pos {
        bio.has_signal_peptide = true;
        let cleavage_competence = if pvault_core::biophysics::detect_spase_i_cleavage_block_at(
            expressed_residues,
            shifted_sp.get(),
        )
        .is_some()
        {
            crate::terminal_arch::SpCleavageCompetence::Blocked
        } else {
            crate::terminal_arch::SpCleavageCompetence::Cleavable
        };
        *resolved_sp = ResolvedSignalPeptide::Active {
            cleavage_pos: shifted_sp,
            cleavage_competence,
        };
    } else {
        bio.has_signal_peptide = false;
    }
}

fn sync_rebased_sp_tag_into_cleavage(
    resolved_sp: ResolvedSignalPeptide,
    topology_spans: &[TopologySpanDto],
    cleavage_profile: &mut CleavageMatureProfileDto,
) {
    cleavage_profile
        .detected_tags
        .retain(|t| t.kind != pvault_core::biophysics::TerminalTagKind::SignalPeptide);
    if let Some(fallback_span) = resolved_sp.sequence_intrinsic_span() {
        let sp_span = topology_spans
            .iter()
            .find(|ts| ts.kind == TopologySpanKind::SignalPeptide)
            .map_or(fallback_span, |ts| ts.span);
        cleavage_profile
            .detected_tags
            .push(pvault_core::biophysics::DetectedTerminalTagDto {
                kind: pvault_core::biophysics::TerminalTagKind::SignalPeptide,
                terminus: pvault_core::biophysics::TagTerminus::NTerm,
                span: sp_span,
            });
        cleavage_profile
            .detected_tags
            .sort_by_key(|t| (t.span.start_1based(), t.span.end_1based()));
    }
}

fn project_chain_epistasis_for_frame(
    hoisted_tuple: Option<&HoistedEpistasisTuple>,
    include_epistasis: bool,
    frame: CargoToExpressedFrame,
) -> (
    Option<pvault_core::epistasis::EpistasisGatingMode>,
    Option<pvault_core::epistasis::ColumnEpistasisReport>,
) {
    let cargo_offset0 = frame.cargo_offset0();
    hoisted_tuple.map_or((None, None), |(g, r, _)| {
        let rep = include_epistasis.then(|| {
            let mut cloned = r.clone();
            if frame.is_bifurcated() && cargo_offset0 > 0 {
                cloned.shift_construct_positions(cargo_offset0);
            }
            cloned
        });
        (Some(*g), rep)
    })
}

/// Resolves the `.p3d` template accession backing cluster-centroid 3D contact gating
/// (`INV-F2-CONTACT3D-PROVENANCE-3`), mirroring `pvault_query::service::resolve_aligned_ca_coords_from_p3d`.
fn resolve_centroid_3d_contact_template_accession(
    p3d: &pvault_storage::p3d::StructureVaultReader,
    centroid_residues: &[Residue],
) -> Option<String> {
    use pvault_core::epistasis::{DEFAULT_EPISTASIS_CONTACT_CUTOFF_A, HoistedColumn3dContacts};
    use pvault_core::types::{P3dChainId, SeqHash64};
    use pvault_query::reader::{
        CentroidLengthPolicy, HomologSearchParams, VaultSearchExt, excised_domain_host_bounds,
    };
    use pvault_storage::p3d::CrossTableJoinKey;

    const CONTAINED_MIN_QUERY_COV_PCT: u8 = 75;

    if centroid_residues.is_empty() {
        return None;
    }
    let check_chain_contacts = |cid: P3dChainId| -> Option<String> {
        let chain = p3d.load_chain(cid).ok()?;
        let atoms0 = chain
            .ensemble
            .state0
            .reconstruct_full(&chain.residues)
            .ok()?;
        let ca_coords = domain_cover::project_raw_chain_ca_coords_onto_centroid(
            &chain.residues,
            &atoms0,
            centroid_residues,
        )?;
        let contacts =
            HoistedColumn3dContacts::from_ca_coords(&ca_coords, DEFAULT_EPISTASIS_CONTACT_CUTOFF_A);
        if contacts.neighbors.is_empty() {
            return None;
        }
        let acc = chain.accession.trim();
        (!acc.is_empty()).then(|| acc.to_owned())
    };

    let target_len = u16::try_from(centroid_residues.len()).ok();
    let mut hash_cids = p3d.resolve_join(CrossTableJoinKey::BySeqHash(SeqHash64::compute(
        centroid_residues,
    )));
    if !hash_cids.is_empty() {
        hash_cids.sort_by_key(|&cid| p3d.chain_priority_key(cid, target_len));
        for cid in hash_cids.into_iter().take(4) {
            if let Some(acc) = check_chain_contacts(cid) {
                return Some(acc);
            }
        }
    }

    let mut hits = p3d
        .companion_p1d()
        .search_homologous_clusters(centroid_residues, 40, None);
    hits.retain(|h| h.cov_query >= 40 || h.aln_len >= 30);
    if hits.is_empty()
        && let Some(host_bounds) = excised_domain_host_bounds(centroid_residues.len())
    {
        let params = HomologSearchParams {
            min_pct_id: 40,
            centroid_len_policy: CentroidLengthPolicy::ExplicitBounds {
                min_len: host_bounds.min_len,
                max_len: host_bounds.max_len,
            },
            ..HomologSearchParams::default()
        };
        hits = p3d
            .companion_p1d()
            .search_homologous_clusters_with_params(centroid_residues, &params);
        hits.retain(|h| h.cov_query >= CONTAINED_MIN_QUERY_COV_PCT);
    }
    hits.sort_by(|a, b| {
        b.pct_id_to_query
            .cmp(&a.pct_id_to_query)
            .then_with(|| b.cov_query.cmp(&a.cov_query))
            .then_with(|| b.alignment_score.cmp(&a.alignment_score))
    });
    for hit in hits.into_iter().take(4) {
        if let Some(cid) = P3dChainId::new(hit.cluster_id.get())
            && let Some(acc) = check_chain_contacts(cid)
        {
            return Some(acc);
        }
    }
    None
}

/// Reconciles `epistasis_contact_source` and `epistasis_contact_template` strictly against the
/// final admitted Stage-3 `surface_audit` (`INV-F2-CONTACT3D-PROVENANCE-3`).
fn resolve_epistasis_contact_provenance(
    epistasis_gating_mode: Option<pvault_core::epistasis::EpistasisGatingMode>,
    hoisted_tuple: Option<&HoistedEpistasisTuple>,
    has_admitted_surface_3d: bool,
    primary_3d: Option<&PrecomputedCluster3d>,
    p3d_reader: Option<&pvault_storage::p3d::StructureVaultReader>,
) -> (Option<crate::dto::EpistasisContactSource>, Option<String>) {
    if epistasis_gating_mode != Some(pvault_core::epistasis::EpistasisGatingMode::Contact3dGated) {
        return (None, None);
    }
    let Some((_, _, hoisted)) = hoisted_tuple else {
        return (None, None);
    };
    if has_admitted_surface_3d
        && primary_3d.is_some_and(|p3d| {
            domain_cover::construct_template_supports_contact3d_gating(
                p3d,
                &hoisted.centroid_residues,
            )
        })
    {
        return (
            Some(crate::dto::EpistasisContactSource::ConstructTemplate3d),
            None,
        );
    }
    let template = p3d_reader.and_then(|r| {
        resolve_centroid_3d_contact_template_accession(r, &hoisted.centroid_residues)
    });
    (
        Some(crate::dto::EpistasisContactSource::ClusterCentroid3d),
        template,
    )
}

/// Resolves canonical `(msa_neff, msa_pool_rows, msa_source)` across Stage-2 VEP-scored, pinned,
/// and unanchored pre-flight audit regimes (`INV-F2-OPTIMIZE-AUDIT-POOLER-PARITY-2`,
/// `INV-NEFF-BASIS-TRANSPARENCY-4`).
fn resolve_chain_msa_neff_and_source(
    input: &SingleChainAuditInput<'_>,
    stage2: &ChainHomologyStage2,
    stage2_neff: f32,
    cluster_neff: Option<f32>,
    vep_msa_provenance: Option<(Option<f32>, Option<u32>, crate::dto::MsaSourceKind)>,
) -> (Option<f32>, Option<u32>, crate::dto::MsaSourceKind) {
    let is_aligned = stage2.anchor.clade_outcome().is_aligned_clade();
    let is_explicit_pin =
        input.query.cluster_selector.is_some() || input.cluster_pin.is_user_explicit();
    let msa_neff = vep_msa_provenance
        .and_then(|(n, _, _)| n)
        .filter(|n| n.is_finite());
    let msa_pool_rows = vep_msa_provenance.and_then(|(_, rows, _)| rows);
    let raw_stage2_neff = stage2
        .anchor
        .clade_outcome()
        .neff()
        .filter(|n| n.is_finite())
        .unwrap_or(stage2_neff);
    let msa_source = if is_explicit_pin && is_aligned {
        crate::dto::MsaSourceKind::PinnedCluster
    } else if let Some((_, _, vep_src)) = vep_msa_provenance
        && msa_neff.is_some()
        && vep_src != crate::dto::MsaSourceKind::None
    {
        vep_src
    } else if is_aligned {
        if cluster_neff.is_some_and(|cn| {
            raw_stage2_neff.is_finite() && cn.is_finite() && raw_stage2_neff > cn + 1e-2
        }) {
            crate::dto::MsaSourceKind::PooledMultiCluster
        } else {
            crate::dto::MsaSourceKind::SingleCluster
        }
    } else {
        crate::dto::MsaSourceKind::None
    };
    (msa_neff, msa_pool_rows, msa_source)
}

/// Canonical Pfam `PF07654` (`C1-set`) domain label matcher re-exported for `coherence.rs` Rule 32
/// and `diagnostics_view.rs` (`INV-1B-2`, `RW-1`).
use super::linkers_orthologs::is_znf_pfam_domain_label;

/// Applies Stage 4 composite-3D domain fallback (`INV-W4A-9`).
fn apply_composite_3d_domains_fallback(
    stage3: &ChainStructureStage3,
    domains_and_linkers: &mut super::linkers_orthologs::ChainDomainsAndLinkers,
) {
    let Some(surf) = stage3.structural_model.surface_audit.as_ref() else {
        return;
    };
    if surf.projected_domains.len() >= 2 && domains_and_linkers.domains.len() < 2 {
        populate_domains_from_composite_3d(&surf.projected_domains, domains_and_linkers);
    }
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    fn evaluate_chain_domains_and_motifs(
        input: &SingleChainAuditInput<'_>,
        bio: &BiophysicsSummaryDto,
        (sp_cleavage_pos, topology_spans, cleavage_profile): (
            Option<ConstructPos1>,
            &[TopologySpanDto],
            &CleavageMatureProfileDto,
        ),
        (stage2, stage3): (&ChainHomologyStage2, &ChainStructureStage3),
        raw_membrane_n_term_topology: MembraneNTermTopology,
        pre_domak_pdom: PreDomakPdomResult,
        raw_cofactor_hints: Vec<String>,
    ) -> (
        super::linkers_orthologs::ChainDomainsAndLinkers,
        motifs::PartitionedChainMotifs,
        IgBiologyClass,
    ) {
        let annotations = stage2.anchor.annotations();
        let mut domains_and_linkers = Self::finalize_chain_domains_and_linkers(
            input.chain,
            input.spine,
            pre_domak_pdom,
            stage3.structural_model.is_composite(),
        );
        apply_composite_3d_domains_fallback(stage3, &mut domains_and_linkers);
        let header_cue =
            (!input.is_multi_copy_expressed_class).then_some(input.chain.header.as_str());
        let ig_cues = [
            header_cue,
            annotations.family_name.as_deref(),
            annotations.matched_accession.as_deref(),
        ];
        let ig_class = classify_ig_biology_class(&IgClassifyInput {
            pdom_summary: domains_and_linkers.pdom_summary,
            domains: &domains_and_linkers.domains,
            matched_motifs: &input.spine.matched_motifs,
            residues: &input.chain.residues,
            annotation_cues: &ig_cues,
        });
        let mut pdom_znf_spans = Vec::new();
        let mut pdom_fad_oxidoreductase_spans = Vec::new();
        let mut has_kinase_domain_pdom = false;
        for d in &domains_and_linkers.domains {
            if d.source == crate::dto::ConstructDomainSource::PfamPdom {
                if is_znf_pfam_domain_label(&d.label) {
                    pdom_znf_spans.push(d.span);
                }
                if motifs::is_fad_oxidoreductase_pfam_domain_label(&d.label) {
                    pdom_fad_oxidoreductase_spans.push(d.span);
                }
                if motifs::is_kinase_pfam_domain_label(&d.label) {
                    has_kinase_domain_pdom = true;
                }
            }
        }
        let motifs = partition_and_merge_chain_motifs(
            input,
            bio,
            (sp_cleavage_pos, topology_spans, cleavage_profile),
            raw_cofactor_hints,
            (stage2, stage3),
            &MotifMergePdomInputs {
                raw_membrane_n_term_topology,
                pdom_sea_spans: &domains_and_linkers.pdom_sea_spans,
                pdom_znf_spans: &pdom_znf_spans,
                pdom_fad_oxidoreductase_spans: &pdom_fad_oxidoreductase_spans,
                pdom_cofactors: &domains_and_linkers.pdom_cofactors,
                has_cytochrome_c_pdom: domains_and_linkers.pdom_summary.has_cytochrome_c_domain(),
                has_kinase_domain_pdom,
                pdom_summary: domains_and_linkers.pdom_summary,
                ig_class,
            },
        );
        (domains_and_linkers, motifs, ig_class)
    }

    fn resolve_chain_cover_and_annotations<'a>(
        self,
        input: &SingleChainAuditInput<'a>,
    ) -> (
        Vec<&'a TransitiveClusterHit>,
        ChainVaultAnnotations,
        Vec<String>,
    ) {
        let domain_cover = if input.cluster_pin.is_pinned() {
            Vec::new()
        } else {
            select_non_overlapping_domain_cover(input.cluster_hits, input.chain.residues.len())
        };
        let mut raw_cofactor_hints = Vec::new();
        let annotations = self.resolve_chain_vault_annotations(
            &crate::linkers_orthologs::VaultAnnotationLookupSpec {
                chain: input.chain,
                top_hit: input.cluster_hits.first(),
                cluster_pin: input.cluster_pin,
                seeded_unique_member_sid: input.seeded_unique_member_sid,
                exact_member_anchor: input.exact_member_anchor,
                filtered_seqs: input.query.candidate_seqs,
                header_agnostic: input.is_multi_copy_expressed_class,
            },
            &mut raw_cofactor_hints,
        );
        for &sec_hit in domain_cover.iter().skip(1) {
            let _ = self.resolve_chain_vault_annotations(
                &crate::linkers_orthologs::VaultAnnotationLookupSpec {
                    chain: input.chain,
                    top_hit: Some(sec_hit),
                    cluster_pin: crate::ClusterPin::None,
                    seeded_unique_member_sid: None,
                    exact_member_anchor: None,
                    filtered_seqs: input.query.candidate_seqs,
                    header_agnostic: input.is_multi_copy_expressed_class,
                },
                &mut raw_cofactor_hints,
            );
        }
        (domain_cover, annotations, raw_cofactor_hints)
    }

    fn resolve_stage3_pdom_and_topology(
        self,
        input: &SingleChainAuditInput<'_>,
        stage1: &ChainBiologyStage1<'_>,
        stage2: &ChainHomologyStage2,
        admitted: &[crate::structural_model::AdmittedDomainTemplate<'_>],
    ) -> (
        PreDomakPdomResult,
        biology::CompartmentHintFlags,
        ChainTopologyClass,
        IgBiologyClass,
    ) {
        let chain_slice = input.chain.as_polypeptide_slice();
        let mut final_pdom = stage1.domain_arch.pre_domak_pdom().clone();
        let should_backfill_pdom =
            crate::structural_model::AdmittedDomainTemplate::is_composite_admitted(admitted)
                || (!admitted.is_empty() && final_pdom.spans.is_empty());
        if should_backfill_pdom {
            let tpl_refs: Vec<(
                &PrecomputedCluster3d,
                &crate::structural_model::DomainResidueMap,
            )> = admitted
                .iter()
                .map(|d| (d.p3d.as_ref(), &d.residue_map))
                .collect();
            let _ = self.backfill_pre_domak_pdom_from_3d_templates(
                chain_slice.residues(),
                input.spine,
                &tpl_refs,
                &mut final_pdom,
            );
        }
        // INV-P0-3-STAGE2-ANCHOR-SSOT-1: Unmatched orphan constructs (including Stage-2 demoted
        // unanchored `UnalignedMismatch`) with zero admitted 3D templates must not inherit spurious
        // `.pdom` truncation calls from non-homologous background cluster centroids.
        if stage2.anchor.is_unmatched_orphan() && admitted.is_empty() {
            final_pdom.truncated_domain = None;
            final_pdom.has_canonical_bounds = false;
        }
        let annotations = stage2.anchor.annotations();
        let compartment_flags =
            biology::CompartmentHintFlags::from_hint_strings(&annotations.compartment_hints);
        let topology_class = ChainTopologyClass::classify(&biology::ChainTopologyClassifyInput {
            tm_helices: stage1.bio.tm_helices,
            coiled_coils: stage1.bio.coiled_coils,
            residues: chain_slice.residues(),
            has_omp_beta_barrel_pdom: final_pdom.family_summary.has_outer_membrane_beta_barrel(),
            has_omp_beta_barrel_3d: stage1.has_omp_beta_barrel,
            compartment_flags,
        });
        let ig_cues = [
            (!input.is_multi_copy_expressed_class).then_some(input.chain.header.as_str()),
            annotations.family_name.as_deref(),
            annotations.matched_accession.as_deref(),
        ];
        let ig_class_stage3 = classify_ig_biology_class(&IgClassifyInput {
            pdom_summary: final_pdom.family_summary,
            domains: &[],
            matched_motifs: &input.spine.matched_motifs,
            residues: chain_slice.residues(),
            annotation_cues: &ig_cues,
        });
        (
            final_pdom,
            compartment_flags,
            topology_class,
            ig_class_stage3,
        )
    }

    /// **Stage 3**: Reordered 3.1 Admission + Per-Domain Holo + `.pdom` Backfill +
    /// `resolved_3d_mask` -> 3.2 4-Layer 3D Cropping -> 3.3 Unified `0..=N` Surface, Cys &
    /// PROSS/SERp Rescue (`RW-6`, `INV-W3-RW6-STAGE3-ORDER-4`, `INV-W3-UNIFIED-N1-NGE2-5`).
    fn evaluate_chain_structure_stage3(
        self,
        input: &SingleChainAuditInput<'_>,
        stage1: &ChainBiologyStage1<'_>,
        stage2: &ChainHomologyStage2,
        vep_cache: &mut pvvep::ChainVepCache,
    ) -> ChainStructureStage3 {
        let chain_slice = input.chain.as_polypeptide_slice();
        let query = input.query;
        let spine = input.spine;

        // Stage 3.1: Admit `0..=N` 3D domains + resolve per-domain holo (`N >= 2`) + backfill
        // `.pdom` + classify topology/Ig + materialize primary `resolved_3d_mask` STRICTLY BEFORE
        // cropping and rescue (`RW-6`, deleting `refresh_evo_crop_3d_ctx_from_pdom`).
        let monomer_pref = spine.monomer_pref;
        let admitted =
            self.admit_chain_3d_domains(chain_slice, query, spine, stage1, stage2, monomer_pref);
        let resolved_3d_mask =
            ChainStructuralModel::compute_resolved_3d_mask(&admitted.domains, chain_slice.len());
        let (final_pdom, stage3_compartment_flags, _topology_class, _ig_class_stage3) =
            self.resolve_stage3_pdom_and_topology(input, stage1, stage2, &admitted.domains);
        let topology_spans = stage1.topology_spans.clone();
        let signal_peptide_cleavage_pos = stage1.signal_peptide_cleavage_pos;
        let active_stage3_sp_pos = stage1
            .resolved_sp
            .is_active()
            .then_some(signal_peptide_cleavage_pos)
            .flatten();

        // Stage 3.3: Unified `0..=N` factual 3D surface, holo-cofactor & cysteine redox.
        let unified = self.evaluate_chain_domains_surface_and_rescue(
            admitted,
            &super::surface_and_rescue::UnifiedDomain3dEvalInput {
                construct_slice: chain_slice,
                spine,
                topology_spans: &topology_spans,
                signal_peptide_cleavage_pos: active_stage3_sp_pos,
                has_signal_peptide: stage1.resolved_sp.is_active(),
                active_mature_span: stage1.cargo_cleavage_profile.mature_span,
                labeled_domains: &final_pdom.spans,
                pdom: super::surface_and_rescue::PdomCompletenessContext {
                    completeness: final_pdom.domain_completeness(),
                    bounds_presence: super::surface_and_rescue::PdomBoundsPresence::from_bool(
                        final_pdom.has_canonical_bounds,
                    ),
                    missing_vs_canon_aa: final_pdom
                        .truncated_domain
                        .as_ref()
                        .map(|t| t.missing_vs_canon_aa),
                },
                resolved_3d_mask,
                explicit_parent_residues: input.explicit_parent.map(|p| p.residues.as_slice()),
                #[cfg(test)]
                single_track_fold_authority: None,
                suite: AuditSuiteRequest::from_flags(
                    query.batch_construct_seqs.is_some(),
                    query.dms_span.is_some(),
                ),
            },
            vep_cache,
        );

        ChainStructureStage3 {
            structural_model: unified.structural_model,
            topology_spans,
            signal_peptide_cleavage_pos,
            final_pdom,
            stage3_compartment_flags,
        }
    }
}

/// Cohesive outcome of optional batch construct ranking and windowed DMS evaluation,
/// carrying typed suite diagnostic outcomes emitted solely via `diagnostics::input_and_suite`
/// (`INV-W3A-4`, `INV-AUDIT-WRITEONLY-SINK-1`).
#[derive(Clone, Debug, Default)]
pub(crate) struct BatchAndDmsEvalOutcome {
    pub(crate) batch_leaderboard_meta: Option<BatchLeaderboardMeta>,
    pub(crate) batch_leaderboard: Option<Vec<ConstructBatchRankEntry>>,
    pub(crate) dms_window: Option<WindowedDmsReport>,
    pub(crate) diag_outcomes: Vec<BatchDmsDiagOutcome>,
    /// Stage-4 `PVVEP08` scoring MSA `Neff` (`None` when `EvoTower` did not run) back-propagated
    /// onto `chains[0].msa_neff` (`INV-F2-OPTIMIZE-AUDIT-POOLER-PARITY-2`).
    pub(crate) stage4_msa_neff: Option<f32>,
    pub(crate) stage4_msa_pool_rows: Option<u32>,
    /// Stage-4 `PVVEP08` MSA source provenance back-propagated onto `chains[0].msa_source`.
    pub(crate) stage4_msa_source: Option<crate::dto::MsaSourceKind>,
}

fn validate_optional_batch_and_dms_inputs(
    residues: BatchDmsResidues<'_>,
    hoisted: Option<&HoistedClusterEpistasisTable>,
    primary_chain: Option<&ChainViabilityDto>,
    query: &ConstructAuditQuery<'_>,
) -> anyhow::Result<()> {
    if let Some(seqs) = query.batch_construct_seqs {
        if seqs.is_empty() {
            anyhow::bail!("construct_seqs cannot be empty");
        }
        if seqs.len() > MAX_CONSTRUCT_BATCH_SIZE {
            anyhow::bail!(
                "construct_seqs batch size {} exceeds maximum allowed ({MAX_CONSTRUCT_BATCH_SIZE})",
                seqs.len()
            );
        }
        for (idx, raw) in seqs.iter().enumerate() {
            if residues.invalid_entry_indices.binary_search(&idx).is_ok() {
                continue;
            }
            let _ = pvault_core::epistasis::parse_labeled_construct_sequence_tolerant(
                raw.as_ref(),
                idx,
            )?;
        }
    }
    if let Some(span) = query.dms_span {
        let width = span.len_u16();
        if width > MAX_DMS_WINDOW_COLS {
            anyhow::bail!(
                "scan_mutagenesis_span width {width} exceeds maximum allowed ({MAX_DMS_WINDOW_COLS} positions)"
            );
        }
        let non_empty_dms_frame = residues.dms_frame.filter(|f| f.expressed_len > 0);
        let (frame_len, frame_label) = if let Some(frame) = non_empty_dms_frame {
            (frame.expressed_len, "construct")
        } else if let Some(h) = hoisted {
            (h.centroid_residues.len(), "centroid")
        } else if let Some(ch) = primary_chain {
            (ch.seq_len, "centroid")
        } else {
            (0, "centroid")
        };
        if frame_len > 0 && usize::from(span.end_1based()) > frame_len {
            anyhow::bail!(
                "Invalid scan_mutagenesis_span [{}, {}]: must satisfy 1 <= start <= end <= {frame_len} ({frame_label} frame)",
                span.start_1based(),
                span.end_1based()
            );
        }
    }
    Ok(())
}

struct BatchDmsSkippedSpec<'a> {
    primary_chain: Option<&'a ChainViabilityDto>,
    query: &'a ConstructAuditQuery<'a>,
    sampled_rows: u16,
    vault_depth: VaultDepthClass,
    skipped_batch: bool,
    skipped_dms_span: Option<ConstructSpan1>,
}

fn build_batch_dms_skipped_outcomes(spec: &BatchDmsSkippedSpec<'_>) -> Vec<BatchDmsDiagOutcome> {
    let BatchDmsSkippedSpec {
        primary_chain,
        query,
        sampled_rows,
        vault_depth,
        skipped_batch,
        skipped_dms_span,
    } = *spec;
    let vault = query
        .vault_name
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("active vault");
    let is_empty_where = query
        .candidate_seqs
        .is_some_and(roaring::RoaringBitmap::is_empty);
    let reason = if let Some(cid) = primary_chain.and_then(|c| c.cluster_id) {
        let homologs = primary_chain.map_or(0, |c| c.homolog_count);
        let neff = primary_chain
            .and_then(|c| c.msa_neff.or(c.cluster_neff))
            .unwrap_or(1.0);
        format!(
            "matched cluster {cid} in vault '{vault}' is a singleton/empty clade ({homologs} homolog(s), Neff = {neff:.2}, {sampled_rows} sampled row(s))"
        )
    } else if is_empty_where {
        format!("the WHERE filter matched 0 candidate sequences in vault '{vault}'")
    } else {
        format!(
            "no homologous multi-sequence cluster matched in vault '{vault}' (orphan/de novo sequence)"
        )
    };
    let remediation = vault_depth.format_deeper_vault_retry_hint(query.vault_name);
    let chain_id = primary_chain.map(|ch| ch.chain_id);
    let mut outcomes = Vec::new();
    if skipped_batch {
        outcomes.push(BatchDmsDiagOutcome::BatchRankingSkipped {
            chain_id,
            reason: format!(
                "Evolutionary batch construct ranking skipped because {reason}. {remediation}"
            ),
        });
    }
    if let Some(span) = skipped_dms_span {
        if primary_chain.and_then(|c| c.cluster_id).is_none() && !is_empty_where {
            // INV-P2-2-ORPHAN-DMS-NO-SILENT-PASS-1: an explicit `scan_mutagenesis_span` request
            // on an orphan or Stage-2 demoted unaligned construct that cannot be scored by either
            // MSA or `PVVEP07` 3D must escalate to `Warning: DMS_WINDOW_UNALIGNED` rather than
            // returning a silent `PASS`, distinguishing missing 3D templates from unavailable VEP.
            let origin = if primary_chain.is_some_and(|c| c.surface_audit.is_some()) {
                DmsWindowUnalignedOrigin::OrphanVep3dUnavailable { reason }
            } else {
                DmsWindowUnalignedOrigin::OrphanNoHomologOrTemplate { reason }
            };
            outcomes.push(BatchDmsDiagOutcome::DmsWindowUnaligned {
                chain_id,
                span,
                origin,
            });
        } else {
            outcomes.push(BatchDmsDiagOutcome::DmsSkipped {
                chain_id,
                reason: format!(
                    "Windowed in-silico DMS ({}..={}) skipped because {reason}. {remediation}",
                    span.start_1based(),
                    span.end_1based()
                ),
            });
        }
    }
    outcomes
}

fn evaluate_optional_hoisted_batch(
    h_table: &HoistedClusterEpistasisTable,
    residues: BatchDmsResidues<'_>,
    query: &ConstructAuditQuery<'_>,
    indel_3d_ctx: Option<pvault_core::epistasis::Indel3dContext<'_>>,
) -> anyhow::Result<(
    Option<BatchLeaderboardMeta>,
    Option<Vec<ConstructBatchRankEntry>>,
)> {
    let Some(seqs) = query.batch_construct_seqs.filter(|s| !s.is_empty()) else {
        return Ok((None, None));
    };
    let batch_opts = build_batch_eval_options(h_table, residues, query, indel_3d_ctx);
    let BatchEvalResult { meta, entries } =
        h_table.evaluate_construct_batch_with_options(seqs, batch_opts)?;
    Ok((Some(meta), Some(entries)))
}

fn has_usable_msa_for_batch_dms(
    hoisted: Option<&HoistedClusterEpistasisTable>,
    primary_chain: Option<&ChainViabilityDto>,
) -> bool {
    let msa_available = hoisted.is_some_and(|h| h.sampled_rows >= 2);
    let primary_routed_3d_only = primary_chain
        .and_then(|c| c.construct_fitness.as_ref())
        .and_then(|f| f.fitness_source)
        == Some(pvault_core::epistasis::FitnessSource::Pvvep3dOnly);
    msa_available && !primary_routed_3d_only
}

fn resolve_batch_ref_residues<'a>(
    residues: BatchDmsResidues<'a>,
    handoff: Option<&'a pvvep::PrimaryChainVepHandoff>,
    hoisted: Option<&'a HoistedClusterEpistasisTable>,
) -> Option<&'a [Residue]> {
    residues
        .batch_ref
        .filter(|r| !r.is_empty())
        .or_else(|| {
            handoff
                .and_then(|h| (!h.cargo_residues.is_empty()).then_some(h.cargo_residues.as_slice()))
        })
        .or_else(|| hoisted.map(|h| h.centroid_residues.as_slice()))
        .or_else(|| {
            handoff
                .and_then(|h| h.primary_3d.as_deref())
                .map(PrecomputedCluster3d::active_3d_residues)
        })
        .filter(|r| !r.is_empty())
}

struct PvvepStage4LandscapeCtx<'a, S: VaultStorage> {
    model: &'a pvault_query::service::MappedPvvepModel,
    handoff: &'a mut pvvep::PrimaryChainVepHandoff,
    msa_ctx: Option<pvvep::PvvepMsaStageCtx<'a, S>>,
    cargo_cofactor_pocket_mask: Option<&'a [bool]>,
    allow_msa: bool,
    allow_3d: bool,
    sampled_rows: u16,
    vault_depth: VaultDepthClass,
}

impl<S: VaultStorage> PvvepStage4LandscapeCtx<'_, S> {
    fn get_or_build_landscape(
        &mut self,
        ref_residues: &[Residue],
    ) -> Option<std::sync::Arc<pvvep::PvvepProteinLandscape>> {
        let p3d_arc = self.handoff.primary_3d.clone();
        let p3d_opt = p3d_arc.as_deref();
        self.handoff
            .vep_cache
            .get_or_build_landscape(&pvvep::PvvepLandscapeRequest::unwindowed(
                self.model,
                ref_residues,
                p3d_opt,
                self.msa_ctx.as_ref(),
                self.allow_msa,
                self.allow_3d && p3d_opt.is_some(),
            ))
    }
}

struct PvvepBatchStageResult {
    meta: Option<BatchLeaderboardMeta>,
    entries: Option<Vec<ConstructBatchRankEntry>>,
    landscape: Option<std::sync::Arc<pvvep::PvvepProteinLandscape>>,
    diag_outcomes: Vec<BatchDmsDiagOutcome>,
}

fn evaluate_pvvep_or_fallback_batch<S: VaultStorage>(
    residues: BatchDmsResidues<'_>,
    hoisted: Option<&HoistedClusterEpistasisTable>,
    primary_chain: Option<&ChainViabilityDto>,
    query: &ConstructAuditQuery<'_>,
    vep_ctx: &mut PvvepStage4LandscapeCtx<'_, S>,
) -> anyhow::Result<PvvepBatchStageResult> {
    let Some(seqs) = query.batch_construct_seqs.filter(|s| !s.is_empty()) else {
        return Ok(PvvepBatchStageResult {
            meta: None,
            entries: None,
            landscape: None,
            diag_outcomes: Vec::new(),
        });
    };
    let ref_residues = resolve_batch_ref_residues(residues, Some(vep_ctx.handoff), hoisted)
        .map(<[Residue]>::to_vec);
    let batch_landscape = ref_residues
        .as_deref()
        .and_then(|r| vep_ctx.get_or_build_landscape(r));
    let is_explicit_parent_anchor =
        BatchParentAnchorOrigin::from_query(query) == BatchParentAnchorOrigin::ExplicitParent;
    if let Some(landscape) = batch_landscape.as_ref() {
        // Exact reference-sequence identity guard (`INV-AUDIT-OVERHANG-MASK-2`): borrow
        // `handoff.layer2_ctx` strictly when `landscape.ref_residues == handoff.cargo_residues`,
        // preventing cross-sequence frame aliasing when `batch_ref` resolves to a centroid or
        // distinct explicit parent.
        let batch_layer2_ctx = (landscape.ref_residues.as_slice()
            == vep_ctx.handoff.cargo_residues.as_slice())
        .then_some(vep_ctx.handoff.layer2_ctx.as_ref())
        .flatten();
        if let Some((meta, entries)) =
            pvvep::evaluate_pvvep_batch_leaderboard(&pvvep::PvvepBatchEvalInput {
                landscape,
                query,
                seqs,
                expressed_parent_residues: residues.expressed_batch_ref,
                site_track: residues.site_track,
                invalid_entry_indices: residues.invalid_entry_indices,
                explicit_edits: residues.explicit_edits,
                is_explicit_parent_anchor,
                hoisted_for_ultraconserved: hoisted,
                layer2_ctx: batch_layer2_ctx,
            })?
        {
            return Ok(PvvepBatchStageResult {
                meta: Some(meta),
                entries: Some(entries),
                landscape: batch_landscape,
                diag_outcomes: Vec::new(),
            });
        }
    }

    // Fallback strictly to analytical hoisted MSA when PVVEP07 abstained (`> MAX_VEP_SEQ_LEN`)
    // or routed an unanchored `DivergentOrtholog` clade batch, else emit canonical skip diagnostic.
    if vep_ctx.allow_msa
        && let Some(h_table) = hoisted
    {
        let p3d_arc = vep_ctx.handoff.primary_3d.clone();
        let ref_for_indel = ref_residues
            .as_deref()
            .unwrap_or(&h_table.centroid_residues);
        let indel_3d_bundle = p3d_arc.as_deref().and_then(|p3d| {
            pvvep::prepare_indel_3d_bundle(
                h_table,
                ref_for_indel,
                p3d,
                &mut vep_ctx.handoff.vep_cache,
            )
        });
        let (meta, entries) = evaluate_optional_hoisted_batch(
            h_table,
            residues,
            query,
            indel_3d_bundle
                .as_ref()
                .map(pvvep::PreparedIndel3dBundle::as_context),
        )?;
        return Ok(PvvepBatchStageResult {
            meta,
            entries,
            landscape: batch_landscape,
            diag_outcomes: Vec::new(),
        });
    }
    Ok(PvvepBatchStageResult {
        meta: None,
        entries: None,
        landscape: batch_landscape,
        diag_outcomes: build_batch_dms_skipped_outcomes(&BatchDmsSkippedSpec {
            primary_chain,
            query,
            sampled_rows: vep_ctx.sampled_rows,
            vault_depth: vep_ctx.vault_depth,
            skipped_batch: true,
            skipped_dms_span: None,
        }),
    })
}

fn resolve_or_reuse_dms_landscape<S: VaultStorage>(
    dms_target: &[Residue],
    batch_landscape: Option<&std::sync::Arc<pvvep::PvvepProteinLandscape>>,
    vep_ctx: &mut PvvepStage4LandscapeCtx<'_, S>,
) -> Option<std::sync::Arc<pvvep::PvvepProteinLandscape>> {
    if let Some(land) = batch_landscape
        && land.ref_residues.as_slice() == dms_target
    {
        return Some(std::sync::Arc::clone(land));
    }
    vep_ctx.get_or_build_landscape(dms_target)
}

fn inferred_pvvep_fitness_source<S: VaultStorage>(
    vep_ctx: &PvvepStage4LandscapeCtx<'_, S>,
    batch_landscape: Option<&std::sync::Arc<pvvep::PvvepProteinLandscape>>,
) -> Option<pvault_core::epistasis::FitnessSource> {
    if let Some(land) = batch_landscape {
        return Some(land.fitness_source);
    }
    let has_3d = vep_ctx.allow_3d
        && vep_ctx.model.has_struct3d()
        && vep_ctx.handoff.primary_3d.as_deref().is_some_and(|p| {
            !p.atoms0.is_empty()
                && p.atoms0.len() <= pvault_core::biophysics::pvvep::MAX_VEP_SEQ_LEN
        });
    let has_evo = vep_ctx.allow_msa && vep_ctx.model.has_evo() && vep_ctx.msa_ctx.is_some();
    match (has_3d, has_evo) {
        (true, true) => Some(pvault_core::epistasis::FitnessSource::PvvepDual3dEvo),
        (false, true) => Some(pvault_core::epistasis::FitnessSource::PvvepEvoOnly),
        (true, false) => Some(pvault_core::epistasis::FitnessSource::Pvvep3dOnly),
        (false, false) => None,
    }
}

fn evaluate_pvvep_or_fallback_dms<S: VaultStorage>(
    residues: BatchDmsResidues<'_>,
    hoisted: Option<&HoistedClusterEpistasisTable>,
    primary_chain: Option<&ChainViabilityDto>,
    query: &ConstructAuditQuery<'_>,
    dms_top_k: usize,
    batch_landscape: Option<&std::sync::Arc<pvvep::PvvepProteinLandscape>>,
    vep_ctx: &mut PvvepStage4LandscapeCtx<'_, S>,
) -> anyhow::Result<(Option<WindowedDmsReport>, Vec<BatchDmsDiagOutcome>)> {
    let Some(span) = query.dms_span else {
        return Ok((None, Vec::new()));
    };
    let primary_chain_id = primary_chain.map(|c| c.chain_id);
    let redox_regime = resolve_dms_redox_regime(query.intent, primary_chain);
    let non_empty_frame = residues.dms_frame.filter(|f| f.expressed_len > 0);
    if let Some(frame) = non_empty_frame {
        // Short-circuit tag-only / non-intersecting spans without building any neural landscape
        // while preserving exact `FitnessSource` coherence (`INV-VEP-LANDSCAPE-REUSE-1`).
        let intersects_cargo = !frame.cargo_residues.is_empty()
            && frame
                .cargo_span_expressed
                .is_some_and(|cs| span.intersect(cs).is_some());
        if !intersects_cargo {
            if let Some(empty_source) = inferred_pvvep_fitness_source(vep_ctx, batch_landscape) {
                let dms = empty_unaligned_dms_report(span, Some(empty_source));
                let diags = BatchDmsDiagOutcome::from_dms_report(primary_chain_id, span, &dms)
                    .into_iter()
                    .collect();
                return Ok((Some(dms), diags));
            }
        } else if let Some(dms_land) =
            resolve_or_reuse_dms_landscape(frame.cargo_residues, batch_landscape, vep_ctx)
        {
            return evaluate_optional_dms_window(Some(span), primary_chain_id, |s| {
                scan_pvvep_windowed_dms_in_frame(
                    &dms_land,
                    hoisted,
                    Some(frame),
                    s,
                    dms_top_k,
                    vep_ctx.cargo_cofactor_pocket_mask,
                    redox_regime,
                )
            });
        }
    } else {
        let centroid_or_ref = hoisted
            .map(|h| h.centroid_residues.as_slice())
            .or_else(|| resolve_batch_ref_residues(residues, Some(vep_ctx.handoff), hoisted))
            .map(<[Residue]>::to_vec);
        if let Some(target) = centroid_or_ref.as_deref()
            && usize::from(span.end_1based()) <= target.len()
            && let Some(dms_land) = resolve_or_reuse_dms_landscape(target, batch_landscape, vep_ctx)
        {
            return evaluate_optional_dms_window(Some(span), primary_chain_id, |s| {
                scan_pvvep_windowed_dms_in_frame(
                    &dms_land,
                    hoisted,
                    None,
                    s,
                    dms_top_k,
                    vep_ctx.cargo_cofactor_pocket_mask,
                    redox_regime,
                )
            });
        }
    }

    // Never fall back to a mismatched-sequence `batch_landscape`: fall back cleanly to hoisted
    // analytical MSA if available, or emit the canonical skipped/unaligned diagnostic outcome.
    if vep_ctx.allow_msa
        && let Some(h_table) = hoisted
    {
        return evaluate_optional_dms_window(Some(span), primary_chain_id, |s| {
            scan_hoisted_windowed_dms_in_frame(
                h_table,
                residues,
                s,
                dms_top_k,
                vep_ctx.cargo_cofactor_pocket_mask,
                redox_regime,
            )
        });
    }
    Ok((
        None,
        build_batch_dms_skipped_outcomes(&BatchDmsSkippedSpec {
            primary_chain,
            query,
            sampled_rows: vep_ctx.sampled_rows,
            vault_depth: vep_ctx.vault_depth,
            skipped_batch: false,
            skipped_dms_span: Some(span),
        }),
    ))
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    fn evaluate_pvvep_batch_and_dms(
        residues: BatchDmsResidues<'_>,
        hoisted: Option<&HoistedClusterEpistasisTable>,
        primary_chain: Option<&ChainViabilityDto>,
        query: &ConstructAuditQuery<'_>,
        dms_top_k: usize,
        vep_ctx: &mut PvvepStage4LandscapeCtx<'_, S>,
    ) -> anyhow::Result<BatchAndDmsEvalOutcome> {
        let batch =
            evaluate_pvvep_or_fallback_batch(residues, hoisted, primary_chain, query, vep_ctx)?;
        let (dms_window, mut dms_diags) = evaluate_pvvep_or_fallback_dms(
            residues,
            hoisted,
            primary_chain,
            query,
            dms_top_k,
            batch.landscape.as_ref(),
            vep_ctx,
        )?;
        let mut diag_outcomes = batch.diag_outcomes;
        diag_outcomes.append(&mut dms_diags);
        let (stage4_msa_neff, stage4_msa_pool_rows, stage4_msa_source) = vep_ctx
            .handoff
            .vep_cache
            .last_landscape_msa_provenance()
            .map_or((None, None, None), |(neff, rows, src)| {
                (neff, rows, Some(src))
            });
        Ok(BatchAndDmsEvalOutcome {
            batch_leaderboard_meta: batch.meta,
            batch_leaderboard: batch.entries,
            dms_window,
            diag_outcomes,
            stage4_msa_neff,
            stage4_msa_pool_rows,
            stage4_msa_source,
        })
    }

    pub(super) fn evaluate_optional_batch_and_dms_with_cofactor_locks(
        self,
        residues: BatchDmsResidues<'_>,
        hoisted: Option<&HoistedClusterEpistasisTable>,
        primary_chain: Option<&ChainViabilityDto>,
        query: &ConstructAuditQuery<'_>,
        vault_depth: VaultDepthClass,
        mut vep: BatchDmsVepInput<'_>,
    ) -> anyhow::Result<BatchAndDmsEvalOutcome> {
        let cargo_cofactor_pocket_mask = vep.cargo_cofactor_pocket_mask;
        if query.batch_construct_seqs.is_none() && query.dms_span.is_none() {
            return Ok(BatchAndDmsEvalOutcome::default());
        }
        if let Some(mismatch) = residues.explicit_pin_mismatch {
            return Ok(build_explicit_pin_mismatch_batch_dms_outcome(
                mismatch,
                primary_chain,
                query,
            ));
        }
        validate_optional_batch_and_dms_inputs(residues, hoisted, primary_chain, query)?;

        let dms_top_k = query
            .dms_top_k
            .unwrap_or(query.top_k)
            .clamp(1, usize::from(MAX_DMS_WINDOW_COLS) * 19);
        let sampled_rows = hoisted.map_or(0, |h| h.sampled_rows);
        let usable_msa = has_usable_msa_for_batch_dms(hoisted, primary_chain);

        // Single-authority Stage 3 -> Stage 4 3D admission (`INV-COH-41-ORPHAN-CLUSTER-DMS-EXCLUSIVITY-1`):
        // if an evaluated orphan chain rejected its candidate partial `.p3d` fragment under Stage 3
        // (`surface_audit.is_none()`), or WHERE matched 0 sequences, abstain from orphan 3D scoring.
        let blocked_orphan_3d = query
            .candidate_seqs
            .is_some_and(roaring::RoaringBitmap::is_empty)
            || (!usable_msa
                && primary_chain
                    .is_some_and(|ch| ch.cluster_id.is_none() && ch.surface_audit.is_none()));

        if !blocked_orphan_3d
            && let (Some(model), Some(handoff)) = (vep.model, vep.handoff.as_deref_mut())
        {
            let is_explicit_pin = query.cluster_selector.is_some();
            let msa_ctx = usable_msa.then(|| pvvep::PvvepMsaStageCtx {
                reader: self.reader(),
                env_vaults: if is_explicit_pin {
                    &[]
                } else {
                    self.env_vaults()
                },
                primary_cluster_id: handoff.primary_cluster_id,
                filtered_seqs: pvvep::PvvepMsaStageCtx::<S>::intersect_filtered_seqs(
                    query.candidate_seqs,
                    self.universe_mask(),
                ),
                pinned_seq_id: handoff.pinned_seq_id,
                pass2_policy: if is_explicit_pin {
                    pvault_query::service::EpistasisPoolPass2Policy::Pass1Only
                } else {
                    pvault_query::service::EpistasisPoolPass2Policy::default()
                },
                precomputed_primary_hits: None,
                pool_scope: if is_explicit_pin {
                    pvvep::MsaPoolScope::PinnedSingleCluster
                } else {
                    pvvep::MsaPoolScope::MultiClusterPooled
                },
            });
            let mut vep_ctx = PvvepStage4LandscapeCtx {
                model,
                handoff,
                msa_ctx,
                cargo_cofactor_pocket_mask,
                allow_msa: usable_msa,
                allow_3d: true,
                sampled_rows,
                vault_depth,
            };
            return Self::evaluate_pvvep_batch_and_dms(
                residues,
                hoisted,
                primary_chain,
                query,
                dms_top_k,
                &mut vep_ctx,
            );
        }

        // Analytical MSA fallback strictly when `--allow-no-vep` is set or orphan 3D admission is
        // blocked, provided a usable cluster MSA exists.
        let Some(h_table) = hoisted.filter(|_| usable_msa) else {
            return Ok(BatchAndDmsEvalOutcome {
                diag_outcomes: build_batch_dms_skipped_outcomes(&BatchDmsSkippedSpec {
                    primary_chain,
                    query,
                    sampled_rows,
                    vault_depth,
                    skipped_batch: query.batch_construct_seqs.is_some_and(|s| !s.is_empty()),
                    skipped_dms_span: query.dms_span,
                }),
                ..BatchAndDmsEvalOutcome::default()
            });
        };
        evaluate_hoisted_batch_and_dms_fallback(
            h_table,
            residues,
            primary_chain,
            query,
            dms_top_k,
            &mut vep,
        )
    }
}

fn evaluate_hoisted_batch_and_dms_fallback(
    h_table: &HoistedClusterEpistasisTable,
    residues: BatchDmsResidues<'_>,
    primary_chain: Option<&ChainViabilityDto>,
    query: &ConstructAuditQuery<'_>,
    dms_top_k: usize,
    vep: &mut BatchDmsVepInput<'_>,
) -> anyhow::Result<BatchAndDmsEvalOutcome> {
    let cargo_cofactor_pocket_mask = vep.cargo_cofactor_pocket_mask;
    let geom_only_indel_3d = prepare_analytical_indel_3d_bundle(h_table, residues.batch_ref, vep);
    let indel_3d_ctx = geom_only_indel_3d
        .as_ref()
        .map(pvvep::PreparedIndel3dBundle::as_context);
    let (batch_leaderboard_meta, batch_leaderboard) =
        evaluate_optional_hoisted_batch(h_table, residues, query, indel_3d_ctx)?;
    let redox_regime = resolve_dms_redox_regime(query.intent, primary_chain);
    let (dms_window, diag_outcomes) =
        evaluate_optional_dms_window(query.dms_span, primary_chain.map(|c| c.chain_id), |span| {
            scan_hoisted_windowed_dms_in_frame(
                h_table,
                residues,
                span,
                dms_top_k,
                cargo_cofactor_pocket_mask,
                redox_regime,
            )
        })?;
    Ok(BatchAndDmsEvalOutcome {
        batch_leaderboard_meta,
        batch_leaderboard,
        dms_window,
        diag_outcomes,
        stage4_msa_neff: None,
        stage4_msa_pool_rows: None,
        stage4_msa_source: None,
    })
}

fn scan_pvvep_windowed_dms_in_frame(
    dms_landscape: &pvvep::PvvepProteinLandscape,
    hoisted: Option<&HoistedClusterEpistasisTable>,
    dms_frame: Option<DmsConstructFrame<'_>>,
    span: ConstructSpan1,
    dms_top_k: usize,
    cargo_cofactor_pocket_mask: Option<&[bool]>,
    redox_regime: pvault_core::epistasis::CompartmentRedoxRegime,
) -> anyhow::Result<WindowedDmsReport> {
    let empty_source = Some(dms_landscape.fitness_source);
    run_windowed_dms_in_frame(
        dms_frame,
        span,
        empty_source,
        |cargo_slice, local_start, local_end| {
            let target_frame = if cargo_slice.is_some() {
                pvvep::PvvepDmsTargetFrame::Construct
            } else {
                pvvep::PvvepDmsTargetFrame::Centroid
            };
            pvvep::scan_pvvep_windowed_dms(&pvvep::PvvepWindowedDmsRequest {
                landscape: dms_landscape,
                target_frame,
                span_start_1idx: local_start,
                span_end_1idx: local_end,
                top_k: dms_top_k,
                hoisted,
                extra_locked_construct_mask: cargo_slice.and(cargo_cofactor_pocket_mask),
                redox_regime,
            })
        },
    )
}

fn scan_hoisted_windowed_dms_in_frame(
    h_table: &HoistedClusterEpistasisTable,
    residues: BatchDmsResidues<'_>,
    span: ConstructSpan1,
    dms_top_k: usize,
    cargo_cofactor_pocket_mask: Option<&[bool]>,
    redox_regime: pvault_core::epistasis::CompartmentRedoxRegime,
) -> anyhow::Result<WindowedDmsReport> {
    run_windowed_dms_in_frame(
        residues.dms_frame,
        span,
        None,
        |cargo_slice, local_start, local_end| {
            h_table.scan_windowed_dms_with_safety(
                cargo_slice,
                local_start,
                local_end,
                dms_top_k,
                pvault_core::epistasis::WindowedDmsScanOptions {
                    extra_locked_construct_mask: cargo_slice.and(cargo_cofactor_pocket_mask),
                    redox_regime,
                },
            )
        },
    )
}

fn evaluate_optional_dms_window(
    dms_span: Option<ConstructSpan1>,
    primary_chain_id: Option<u32>,
    run: impl FnOnce(ConstructSpan1) -> anyhow::Result<WindowedDmsReport>,
) -> anyhow::Result<(Option<WindowedDmsReport>, Vec<BatchDmsDiagOutcome>)> {
    let Some(span) = dms_span else {
        return Ok((None, Vec::new()));
    };
    let dms = run(span)?;
    let mut diag_outcomes = Vec::new();
    if let Some(outcome) = BatchDmsDiagOutcome::from_dms_report(primary_chain_id, span, &dms) {
        diag_outcomes.push(outcome);
    }
    Ok((Some(dms), diag_outcomes))
}

fn build_explicit_pin_mismatch_batch_dms_outcome(
    mismatch: &crate::search_seed::ExplicitClusterPinMismatch,
    primary_chain: Option<&ChainViabilityDto>,
    query: &ConstructAuditQuery<'_>,
) -> BatchAndDmsEvalOutcome {
    let chain_id = primary_chain.map(|c| c.chain_id);
    let fam_clause = mismatch
        .family_name
        .as_deref()
        .map_or_else(String::new, |f| format!(" ('{f}')"));
    let mut diag_outcomes = Vec::new();
    if query.batch_construct_seqs.is_some() {
        diag_outcomes.push(BatchDmsDiagOutcome::BatchRankingSkipped {
            chain_id,
            reason: format!(
                "Explicitly pinned cluster #{}{fam_clause} has no significant homology to the submitted construct/parent ({} aligned column(s), {}% aligned identity); batch construct ranking skipped rather than scoring against an unrelated cluster MSA.",
                mismatch.cluster_id.get(),
                mismatch.aligned_cols,
                mismatch.aligned_pct_id,
            ),
        });
    }
    if query.dms_span.is_some() {
        diag_outcomes.push(BatchDmsDiagOutcome::DmsSkipped {
            chain_id,
            reason: format!(
                "Explicitly pinned cluster #{}{fam_clause} has no significant homology to the submitted construct/parent ({} aligned column(s), {}% aligned identity); windowed DMS scan skipped rather than scoring against an unrelated cluster MSA.",
                mismatch.cluster_id.get(),
                mismatch.aligned_cols,
                mismatch.aligned_pct_id,
            ),
        });
    }
    BatchAndDmsEvalOutcome {
        diag_outcomes,
        ..BatchAndDmsEvalOutcome::default()
    }
}

fn prepare_analytical_indel_3d_bundle(
    h_table: &HoistedClusterEpistasisTable,
    batch_ref: Option<&[Residue]>,
    vep: &mut BatchDmsVepInput<'_>,
) -> Option<pvvep::PreparedIndel3dBundle> {
    let batch_ref_seq = batch_ref
        .filter(|r| !r.is_empty())
        .unwrap_or(&h_table.centroid_residues);
    let handoff = vep.handoff.as_mut()?;
    let p3d = handoff.primary_3d.as_deref()?;
    pvvep::prepare_indel_3d_bundle(h_table, batch_ref_seq, p3d, &mut handoff.vep_cache)
}

fn build_batch_eval_options<'a>(
    h_table: &HoistedClusterEpistasisTable,
    residues: BatchDmsResidues<'a>,
    query: &ConstructAuditQuery<'_>,
    indel_3d_ctx: Option<pvault_core::epistasis::Indel3dContext<'a>>,
) -> BatchEvalOptions<'a> {
    let anchor_origin = BatchParentAnchorOrigin::from_query(query);
    let pairwise_epistasis = if query.include_epistasis || query.dms_span.is_some() {
        pvault_core::epistasis::BatchPairwiseEpistasisMode::PottsPairwise
    } else {
        pvault_core::epistasis::BatchPairwiseEpistasisMode::Disabled
    };
    let disulfide_redox = pvault_core::epistasis::DisulfideRedoxState::from_oxidizing(
        query.intent != ConstructCompartmentIntent::Cytosolic,
    );
    match residues.batch_ref.filter(|r| !r.is_empty()) {
        Some(parent) => {
            let parent_policy = match anchor_origin {
                BatchParentAnchorOrigin::ExplicitParent => {
                    BatchParentPolicy::ForcedVariantParent(parent)
                }
                BatchParentAnchorOrigin::ContextualPrimary => {
                    BatchParentPolicy::ContextualParent(parent)
                }
            };
            BatchEvalOptions {
                parent_policy,
                reference_envelope: h_table.aligned_centroid_envelope(parent),
                indel_3d_context: indel_3d_ctx,
                parent_folded_core_cols: residues.parent_folded_core_cargo_span.and_then(|span| {
                    project_cargo_span_to_centroid_cols(parent, &h_table.centroid_residues, span)
                }),
                site_track: residues.site_track,
                expressed_parent_residues: residues.expressed_batch_ref,
                invalid_entry_indices: residues.invalid_entry_indices,
                pairwise_epistasis,
                explicit_edits: residues.explicit_edits,
                disulfide_redox,
            }
        }
        None => BatchEvalOptions {
            indel_3d_context: indel_3d_ctx,
            site_track: residues.site_track,
            expressed_parent_residues: residues.expressed_batch_ref,
            invalid_entry_indices: residues.invalid_entry_indices,
            pairwise_epistasis,
            explicit_edits: residues.explicit_edits,
            disulfide_redox,
            ..BatchEvalOptions::default()
        },
    }
}

#[inline]
fn resolve_dms_redox_regime(
    intent: ConstructCompartmentIntent,
    primary_chain: Option<&ChainViabilityDto>,
) -> pvault_core::epistasis::CompartmentRedoxRegime {
    let has_verified_3d_disulfide = primary_chain.is_some_and(|ch| {
        ch.surface_audit.as_ref().is_some_and(|s| {
            s.disulfide_pairs_total_count > 0 || s.interchain_disulfide_cysteines_count > 0
        })
    });
    if intent == ConstructCompartmentIntent::Secreted || has_verified_3d_disulfide {
        pvault_core::epistasis::CompartmentRedoxRegime::OxidizingDisulfide
    } else {
        pvault_core::epistasis::CompartmentRedoxRegime::ReducingCytosol
    }
}

/// Shared expressed-to-cargo frame translation + post-scan expressed-frame coordinate rebasing for
/// both `PVVEP07` and analytical-MSA windowed DMS (`INV-DMS-FRAME-PARITY-1`, `INV-W1C-6`).
fn run_windowed_dms_in_frame<'a>(
    dms_frame: Option<DmsConstructFrame<'a>>,
    requested_span: ConstructSpan1,
    empty_fitness_source: Option<pvault_core::epistasis::FitnessSource>,
    scan_fn: impl FnOnce(Option<&'a [Residue]>, u16, u16) -> anyhow::Result<WindowedDmsReport>,
) -> anyhow::Result<WindowedDmsReport> {
    let Some(frame) = dms_frame.filter(|f| f.expressed_len > 0) else {
        return scan_fn(
            None,
            requested_span.start_1based(),
            requested_span.end_1based(),
        );
    };
    let Some(cargo_span) = frame.cargo_span_expressed else {
        return Ok(empty_unaligned_dms_report(
            requested_span,
            empty_fitness_source,
        ));
    };
    if frame.cargo_residues.is_empty() {
        return Ok(empty_unaligned_dms_report(
            requested_span,
            empty_fitness_source,
        ));
    }
    let Some(inter_span) = requested_span.intersect(cargo_span) else {
        return Ok(empty_unaligned_dms_report(
            requested_span,
            empty_fitness_source,
        ));
    };
    let (inter_start, inter_end) = (inter_span.start_1based(), inter_span.end_1based());
    let cargo_shift = cargo_span.start_1based().saturating_sub(1);
    let local_start = inter_start.saturating_sub(cargo_shift);
    let local_end = inter_end.saturating_sub(cargo_shift);
    let local_dms = scan_fn(Some(frame.cargo_residues), local_start, local_end)?;
    Ok(rebase_dms_report_to_expressed_frame(
        local_dms,
        requested_span,
        (inter_start, inter_end),
        cargo_shift,
    ))
}

fn empty_unaligned_dms_report(
    requested_span: ConstructSpan1,
    fitness_source: Option<pvault_core::epistasis::FitnessSource>,
) -> WindowedDmsReport {
    WindowedDmsReport {
        target: pvault_core::epistasis::DmsWindowTarget::Construct {
            span: requested_span,
        },
        centroid_span: None,
        window_cols: 0,
        evaluated_single_mutants: 0,
        beneficial_single_count: Some(0),
        max_entries_per_site: pvault_core::epistasis::MAX_DMS_SINGLES_PER_SITE_U8,
        rank_note: None,
        mutable_columns_count: 0,
        locked_columns_count: 0,
        locked_positions: Vec::new(),
        unaligned_positions: (requested_span.start_1based()..=requested_span.end_1based())
            .collect(),
        fitness_source,
        score_unit: Some(BatchLeaderboardMeta::SCORE_UNIT_CALIBRATED_NATS.to_owned()),
        top_single_mutants: Vec::new(),
        most_deleterious_sites: Vec::new(),
        all_single_mutants: Vec::new(),
        oxidizing_redox_cys_note: None,
    }
}

fn rebase_dms_single_mutant_list(
    entries: &mut [pvault_core::epistasis::DmsSingleMutantEntry],
    cargo_shift: u16,
) {
    for m in entries {
        if let Some(local_pos) = m.construct_pos {
            let exp_pos =
                pvault_core::types::ConstructPos1::new(local_pos.get().saturating_add(cargo_shift));
            m.construct_pos = exp_pos;
            let disp = exp_pos
                .map(pvault_core::types::ConstructPos1::get)
                .or_else(|| m.centroid_col.map(pvault_core::types::CentroidCol1::get))
                .unwrap_or_else(|| local_pos.get());
            m.mutation_code = format!("{}{disp}{}", m.wt_aa, m.mut_aa);
        }
    }
}

fn rebase_dms_deleterious_site_list(
    entries: &mut [pvault_core::epistasis::DmsDeleteriousSiteSummary],
    cargo_shift: u16,
) {
    for site in entries {
        if let Some(local_pos) = site.construct_pos {
            let exp_pos =
                pvault_core::types::ConstructPos1::new(local_pos.get().saturating_add(cargo_shift));
            site.construct_pos = exp_pos;
            let disp = exp_pos
                .map(pvault_core::types::ConstructPos1::get)
                .or_else(|| site.centroid_col.map(pvault_core::types::CentroidCol1::get))
                .unwrap_or_else(|| local_pos.get());
            if let Some(mut_aa) = site.worst_mutation.chars().last() {
                site.worst_mutation = format!("{}{disp}{mut_aa}", site.wt_aa);
            }
        }
    }
}

fn rebase_dms_report_to_expressed_frame(
    mut dms: WindowedDmsReport,
    requested_span: ConstructSpan1,
    (intersection_start_1based, intersection_end_1based): (u16, u16),
    cargo_shift: u16,
) -> WindowedDmsReport {
    dms.target = pvault_core::epistasis::DmsWindowTarget::Construct {
        span: requested_span,
    };
    if cargo_shift > 0 {
        for pos in &mut dms.locked_positions {
            *pos = pos.saturating_add(cargo_shift);
        }
    }
    let mut unaligned = Vec::with_capacity(
        usize::from(intersection_start_1based.saturating_sub(requested_span.start_1based()))
            + dms.unaligned_positions.len()
            + usize::from(
                requested_span
                    .end_1based()
                    .saturating_sub(intersection_end_1based),
            ),
    );
    unaligned.extend(requested_span.start_1based()..intersection_start_1based);
    unaligned.extend(
        dms.unaligned_positions
            .into_iter()
            .map(|pos| pos.saturating_add(cargo_shift)),
    );
    if intersection_end_1based < requested_span.end_1based() {
        unaligned.extend((intersection_end_1based + 1)..=requested_span.end_1based());
    }
    unaligned.sort_unstable();
    unaligned.dedup();
    dms.unaligned_positions = unaligned;
    if cargo_shift > 0 {
        rebase_dms_single_mutant_list(&mut dms.top_single_mutants, cargo_shift);
        rebase_dms_deleterious_site_list(&mut dms.most_deleterious_sites, cargo_shift);
        rebase_dms_single_mutant_list(&mut dms.all_single_mutants, cargo_shift);
    }
    dms
}

fn rebase_expressed_span_to_cargo_0based(
    span: ConstructSpan1,
    batch_ref_offset0: usize,
    cargo_len: usize,
) -> Option<(usize, usize)> {
    if cargo_len == 0 {
        return None;
    }
    let cargo_s1 = batch_ref_offset0.saturating_add(1);
    let cargo_e1 = batch_ref_offset0.saturating_add(cargo_len);
    let s1 = usize::from(span.start_1based()).max(cargo_s1);
    let e1 = usize::from(span.end_1based()).min(cargo_e1);
    (s1 <= e1).then(|| (s1 - cargo_s1, e1 - cargo_s1))
}

/// Derives the parent's folded-core interval `[core_q_lo..=core_q_hi]` in 0-based
/// `prepared.cargo_chain.residues` coordinates using strict expressed-to-cargo rebasing,
/// per-terminus overhang eligibility flooring (`>= 15 aa` or terminal 3D-unmodeled overhang), and
/// 2-tier factual precedence (`domains` -> complement of terminal `unmodeled_3d_spans`).
pub(crate) fn derive_parent_folded_core_cargo_span(
    prepared: &frames::ValidPreparedChain,
    primary_chain: &ChainViabilityDto,
) -> Option<pvault_core::types::Span0<Construct>> {
    const MIN_TERMINAL_FLANK_AA: usize = 15;
    let cargo_len = prepared.cargo_chain.residues.len();
    if cargo_len < pvault_core::biophysics::MIN_MATURE_CORE_LEN {
        return None;
    }
    let batch_ref_offset0 = prepared.cargo_offset_in_expressed();

    let mut rebased_unmodeled: Vec<(usize, usize)> = if primary_chain.surface_audit.is_some() {
        primary_chain
            .unmodeled_3d_spans
            .iter()
            .filter_map(|&sp| {
                rebase_expressed_span_to_cargo_0based(sp, batch_ref_offset0, cargo_len)
            })
            .collect()
    } else {
        // Sequence-only batch leaderboard fallback: internally identify terminal low-complexity
        // tails on the parent cargo so truncating an unstructured terminal tail in a batch panel
        // is not misclassified as a globular core deletion (never emitted on wire DTOs).
        pvault_core::biophysics::compute_soluble_core_crop(PolypeptideSlice::full_length(
            &prepared.cargo_chain.residues,
        ))
        .topology_spans
        .into_iter()
        .filter(|ts| ts.kind == TopologySpanKind::LowComplexityIdr)
        .filter_map(|ts| rebase_expressed_span_to_cargo_0based(ts.span, 0, cargo_len))
        .collect()
    };
    rebased_unmodeled.sort_unstable();

    let has_n_term_unmodeled = rebased_unmodeled.iter().any(|&(lo, _)| lo == 0);
    let has_c_term_unmodeled = rebased_unmodeled.iter().any(|&(_, hi)| hi + 1 == cargo_len);
    let has_tighter_unmodeled = has_n_term_unmodeled || has_c_term_unmodeled;

    // Tier 1: Non-trivial `primary_chain.domains` with per-terminus tail eligibility floor.
    let mut dom_bounds: Option<(usize, usize)> = None;
    for d in &primary_chain.domains {
        let Some((lo, hi)) =
            rebase_expressed_span_to_cargo_0based(d.span, batch_ref_offset0, cargo_len)
        else {
            continue;
        };
        if d.source == super::dto::ConstructDomainSource::PfamPdom
            && lo == 0
            && hi + 1 == cargo_len
            && has_tighter_unmodeled
        {
            continue;
        }
        dom_bounds = Some(match dom_bounds {
            Some((acc_lo, acc_hi)) => (acc_lo.min(lo), acc_hi.max(hi)),
            None => (lo, hi),
        });
    }
    if let Some((dom_lo, dom_hi)) = dom_bounds {
        let core_q_lo = if dom_lo >= MIN_TERMINAL_FLANK_AA || has_n_term_unmodeled {
            dom_lo
        } else {
            0
        };
        let c_tail = cargo_len.saturating_sub(1).saturating_sub(dom_hi);
        let core_q_hi = if c_tail >= MIN_TERMINAL_FLANK_AA || has_c_term_unmodeled {
            dom_hi
        } else {
            cargo_len - 1
        };
        if core_q_lo <= core_q_hi && (core_q_lo > 0 || core_q_hi + 1 < cargo_len) {
            return pvault_core::epistasis::span0_from_inclusive(core_q_lo, core_q_hi);
        }
    }

    // Tier 2: Complement of strictly terminal `unmodeled_3d_spans` touching 0 or cargo_len - 1.
    let mut n_unmodeled_end = 0usize;
    for &(lo, hi) in &rebased_unmodeled {
        if lo <= n_unmodeled_end {
            n_unmodeled_end = n_unmodeled_end.max(hi.saturating_add(1));
        }
    }
    let mut c_unmodeled_start = cargo_len;
    for &(lo, hi) in rebased_unmodeled.iter().rev() {
        if hi.saturating_add(1) >= c_unmodeled_start {
            c_unmodeled_start = c_unmodeled_start.min(lo);
        }
    }
    if n_unmodeled_end < c_unmodeled_start
        && (c_unmodeled_start - n_unmodeled_end) >= pvault_core::biophysics::MIN_MATURE_CORE_LEN
        && (n_unmodeled_end > 0 || c_unmodeled_start < cargo_len)
    {
        return pvault_core::epistasis::span0_from_inclusive(
            n_unmodeled_end,
            c_unmodeled_start - 1,
        );
    }
    None
}

/// Projects a 0-based typed cargo-frame folded-core [`pvault_core::types::Span0`] onto aligned
/// 0-based centroid column bounds (`Span0<CentroidCol>`, `RW-3`).
fn project_cargo_span_to_centroid_cols(
    batch_ref: &[Residue],
    centroid: &[Residue],
    core_cargo_span: pvault_core::types::Span0<Construct>,
) -> Option<pvault_core::types::Span0<pvault_core::types::CentroidCol>> {
    if batch_ref.is_empty() || centroid.is_empty() {
        return None;
    }
    let core_q_lo = core_cargo_span.start_usize();
    let core_q_hi = core_cargo_span.end_usize().saturating_sub(1);
    if core_q_lo > core_q_hi {
        return None;
    }
    let proj =
        pvault_core::types::FrameProjection::<Construct, pvault_core::types::CentroidCol>::build(
            batch_ref, centroid,
        );
    let hi_clamped = core_q_hi.min(batch_ref.len() - 1);
    let mut first_col: Option<usize> = None;
    let mut last_col: Option<usize> = None;
    for q_idx in core_q_lo..=hi_clamped {
        if let Some(c_pos) = proj.project_raw_0based(q_idx) {
            let c_idx = c_pos.as_usize();
            if c_idx < centroid.len() {
                first_col = Some(first_col.map_or(c_idx, |prev| prev.min(c_idx)));
                last_col = Some(last_col.map_or(c_idx, |prev| prev.max(c_idx)));
            }
        }
    }
    first_col
        .zip(last_col)
        .and_then(|(lo, hi)| pvault_core::epistasis::span0_from_inclusive(lo, hi))
}

#[cfg(test)]
mod wave2_periodic_and_topology_tests {
    use super::*;
    use crate::tests::fixtures::parse_res;

    #[test]
    fn inv4_exact_interval_union_periodic_repeat_rejects_overlapping_double_count() {
        let seq = format!(
            "{}{}{}{}",
            "AGVLI".repeat(3),
            "DGVLIDGVLID",
            "KVLIDKVLIDK",
            "WYFHNMQPTC"
        );
        assert_eq!(seq.len(), 47);
        let res = parse_res(&seq);
        assert_eq!(
            detect_periodic_tandem_repeat(&res),
            None,
            "overlapping periodic tails must use exact interval-union (37/47 = 78.7% < 80%)"
        );

        for (name, s, expected_p) in [
            ("GGGGS20", format!("M{}", "GGGGS".repeat(20)), 5u8),
            ("EAAAK20", format!("M{}", "EAAAK".repeat(20)), 5u8),
            ("GS40", format!("M{}", "GS".repeat(40)), 2u8),
        ] {
            let spec = detect_periodic_tandem_repeat(&parse_res(&s))
                .unwrap_or_else(|| panic!("{name} must be detected"));
            assert_eq!(spec.period_aa, expected_p, "{name} period");
            assert!(spec.coverage_pct >= 80 && spec.coverage_pct <= 100);
        }
        assert_eq!(
            detect_periodic_tandem_repeat(&parse_res("GGGGSGGGGSGGGGS")),
            None
        );
        let glob = parse_res(
            "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG",
        );
        assert_eq!(detect_periodic_tandem_repeat(&glob), None);
    }

    #[test]
    fn stage4_biology_reclassifies_topology_when_tm_helices_changes_after_stage3() {
        let seq = parse_res(&"ACDEFGHIKLMNPQRSTVWY".repeat(8));
        let poly = PolypeptideSlice::full_length(&seq);
        let mut bio = BiophysicsSummaryDto::from_polypeptide_with_sp_override(
            poly,
            pvault_core::biophysics::SignalPeptideOverride::Predicted,
        );
        let mut stage2 = ChainHomologyStage2::default();
        let mut stage3 = ChainStructureStage3::default();
        let domains_and_linkers = crate::linkers_orthologs::ChainDomainsAndLinkers {
            domains: Vec::new(),
            pdom_sea_spans: Vec::new(),
            pdom_cofactors: Vec::new(),
            pdom_summary: crate::linkers_orthologs::PdomFamilySummary::default(),
        };
        let mut motifs = motifs::PartitionedChainMotifs {
            liability_motifs: Vec::new(),
            cofactors: Vec::new(),
            nglyc_sequon_spans: Vec::new(),
        };
        let eval = |b: &BiophysicsSummaryDto,
                    s2: &mut ChainHomologyStage2,
                    s3: &mut ChainStructureStage3,
                    m: &mut motifs::PartitionedChainMotifs| {
            finalize_stage4_biology_and_cofactor_gates(
                (&seq, false),
                (b, ResolvedSignalPeptide::default()),
                s2,
                s3,
                &domains_and_linkers,
                m,
                (
                    IgBiologyClass::None,
                    biology::TaxonomicKingdom::Unknown,
                    biology::TaxonomicKingdom::Unknown,
                ),
            )
            .0
            .topology
        };

        // 1 -> 0 TM reconciliation transitions SinglePassTm -> Globular.
        bio.tm_helices = 1;
        assert_eq!(
            eval(&bio, &mut stage2, &mut stage3, &mut motifs),
            ChainTopologyClass::SinglePassTm
        );
        bio.tm_helices = 0;
        assert_eq!(
            eval(&bio, &mut stage2, &mut stage3, &mut motifs),
            ChainTopologyClass::Globular
        );

        // 2 -> 1 TM reconciliation transitions MultiPassTm -> SinglePassTm.
        bio.tm_helices = 2;
        assert_eq!(
            eval(&bio, &mut stage2, &mut stage3, &mut motifs),
            ChainTopologyClass::MultiPassTm
        );
        bio.tm_helices = 1;
        assert_eq!(
            eval(&bio, &mut stage2, &mut stage3, &mut motifs),
            ChainTopologyClass::SinglePassTm
        );

        // Outer-membrane 160-aa chain: 1 -> 0 transitions SinglePassTm -> OuterMembraneBetaBarrel.
        stage3.stage3_compartment_flags =
            biology::CompartmentHintFlags::from_hint_strings(&["Outer membrane".to_owned()]);
        bio.tm_helices = 1;
        assert_eq!(
            eval(&bio, &mut stage2, &mut stage3, &mut motifs),
            ChainTopologyClass::SinglePassTm
        );
        bio.tm_helices = 0;
        assert_eq!(
            eval(&bio, &mut stage2, &mut stage3, &mut motifs),
            ChainTopologyClass::OuterMembraneBetaBarrel
        );
    }

    #[test]
    fn spase_i_block_prefilter_short_circuits_wt_and_benign_muts_but_keeps_g18r() {
        let to_res = |s: &str| -> Vec<Residue> {
            s.bytes()
                .map(|b| Residue::from_ascii(b).expect("aa"))
                .collect()
        };
        // P00698 hen egg-white lysozyme N-terminus (SP = 1..18 `MRSLLILVLCFLPLAALG`, cleavage after G18).
        let wt = to_res("MRSLLILVLCFLPLAALGKVFGRCELAAAMKRHGLDNYRGYSLGNWVCAA");
        // 1. Exact WT short-circuits cleanly (skips second PVTOPO01 v2 forward pass).
        assert!(!has_possible_wt_spase_i_cleavage_block_site(&wt, &wt));
        // 2. Neutral Ala->Gly substitution at pos 16 (not forbidden at -1/-3) short-circuits.
        let benign = to_res("MRSLLILVLCFLPLAGLGKVFGRCELAAAMKRHGLDNYRGYSLGNWVCAA");
        assert!(!has_possible_wt_spase_i_cleavage_block_site(&wt, &benign));
        // 3. True SPase-I cleavage-block mutant G18R (-1 Arg) passes prefilter.
        let g18r = to_res("MRSLLILVLCFLPLAALRKVFGRCELAAAMKRHGLDNYRGYSLGNWVCAA");
        assert!(has_possible_wt_spase_i_cleavage_block_site(&wt, &g18r));
    }

    fn build_stage4_dms_decoupling_fixture(
        wt: &str,
    ) -> (
        tempfile::TempDir,
        pvault_storage::reader::VaultReader<pvault_storage::backend::LocalMmapStorage>,
        pvault_query::service::MappedPvvepModel,
    ) {
        use pvault_core::biophysics::pvvep::{SyntheticPvvep08Spec, build_synthetic_pvvep08_buf};
        use pvault_core::types::TopologyMode;
        use pvault_storage::backend::LocalMmapStorage;
        use pvault_storage::writer::VaultWriter;
        use pvault_test_utils::parse_stockholm_stream;
        use std::io::Cursor;

        let tmp = tempfile::tempdir().expect("tempdir");
        let sto = format!(
            "# STOCKHOLM 1.0\n#=GF ID S4_DECOUPLE\nWT {wt}\n\
             H1 MDEFGHIKLMNPQRSTVWYA\nH2 MDEFGHIKLMNPQRSTAWYK\n\
             H3 MDEFGHIKLMAPQRSTVWYK\nH4 MDEFGHIKAMNPQRSTVWYK\n//\n"
        );
        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
            .expect("parse sto");
        let vault_path = tmp.path().join("s4.pvault");
        writer.finish(&vault_path).expect("finish vault");
        let reader = pvault_storage::reader::VaultReader::open(
            LocalMmapStorage::open(&vault_path).expect("m"),
        )
        .expect("open");

        let model_path = tmp.path().join("v8_evo.pvvep");
        let buf = build_synthetic_pvvep08_buf(SyntheticPvvep08Spec {
            num_members_3d: 0,
            num_members_evo: 1,
            s3d_hidden_dim: 16,
            evo_hidden_dim: 16,
            s3d_num_layers: 0,
            evo_num_layers: 1,
            s3d_k_neighbors: 4,
            evo_k_neighbors: 4,
            partner_k_neighbors: 2,
            evo_use_gauss_dca_skip: false,
            seed: 0x5404_5404,
            ..SyntheticPvvep08Spec::default()
        });
        std::fs::write(&model_path, buf.as_bytes()).expect("write model");
        let model = pvault_query::service::MappedPvvepModel::open(&model_path).expect("open model");
        (tmp, reader, model)
    }

    fn make_stage4_test_ctx<'a>(
        model: &'a pvault_query::service::MappedPvvepModel,
        handoff: &'a mut pvvep::PrimaryChainVepHandoff,
        reader: &'a pvault_storage::reader::VaultReader<pvault_storage::backend::LocalMmapStorage>,
    ) -> PvvepStage4LandscapeCtx<'a, pvault_storage::backend::LocalMmapStorage> {
        PvvepStage4LandscapeCtx {
            model,
            handoff,
            msa_ctx: Some(pvvep::PvvepMsaStageCtx {
                reader,
                env_vaults: &[],
                primary_cluster_id: pvault_core::types::ClusterId::new(0),
                filtered_seqs: None,
                pinned_seq_id: None,
                pass2_policy: pvault_query::service::EpistasisPoolPass2Policy::Pass1Only,
                precomputed_primary_hits: None,
                pool_scope: pvvep::MsaPoolScope::MultiClusterPooled,
            }),
            cargo_cofactor_pocket_mask: None,
            allow_msa: true,
            allow_3d: false,
            sampled_rows: 5,
            vault_depth: VaultDepthClass::DeepHomologOrMetagenomic,
        }
    }

    #[test]
    fn stage4_dms_never_falls_back_to_mismatched_batch_landscape_when_cargo_exceeds_max_vep_len() {
        let parent_str = "MDEFGHIKLMNPQRSTVWYK";
        let (_tmp, reader, model) = build_stage4_dms_decoupling_fixture(parent_str);
        let parent_res: Vec<Residue> = parent_str
            .bytes()
            .map(|b| Residue::from_ascii(b).expect("aa"))
            .collect();
        // Cargo exceeds `MAX_VEP_SEQ_LEN` (2,048) while `parent` is 20 aa.
        let giant_cargo = vec![Residue::A; pvault_core::biophysics::pvvep::MAX_VEP_SEQ_LEN + 12];
        let giant_len_u16 = u16::try_from(giant_cargo.len()).expect("len u16");
        let dms_frame = DmsConstructFrame {
            cargo_residues: &giant_cargo,
            cargo_span_expressed: ConstructSpan1::from_raw_1based(1, giant_len_u16),
            expressed_len: giant_cargo.len(),
        };
        let batch_seqs = vec![
            format!("wt:{parent_str}"),
            "m1a:ADEFGHIKLMNPQRSTVWYK".to_owned(),
        ];

        // Check both an in-range span (1..=5 <= parent.len()) and an out-of-parent span
        // (2050..=2055 > parent.len()): neither may error or silently scan `parent_res`.
        for (s1, e1) in [(1u16, 5u16), (2050u16, 2055u16)] {
            let mut handoff = pvvep::PrimaryChainVepHandoff {
                vep_cache: pvvep::ChainVepCache::default(),
                primary_3d: None,
                primary_cluster_id: pvault_core::types::ClusterId::new(0),
                pinned_seq_id: None,
                cargo_residues: giant_cargo.clone(),
                site_track: pvault_core::epistasis::PerResidue3dSiteTrack::default(),
                layer2_ctx: None,
            };
            let mut vep_ctx = make_stage4_test_ctx(&model, &mut handoff, &reader);
            let query = ConstructAuditQuery {
                batch_construct_seqs: Some(&batch_seqs),
                dms_span: ConstructSpan1::from_raw_1based(s1, e1),
                ..ConstructAuditQuery::new(parent_str)
            };
            let residues = BatchDmsResidues {
                batch_ref: Some(&parent_res),
                expressed_batch_ref: Some(&parent_res),
                dms_frame: Some(dms_frame),
                parent_folded_core_cargo_span: None,
                site_track: None,
                invalid_entry_indices: &[],
                explicit_pin_mismatch: None,
                explicit_edits: None,
            };
            let outcome = crate::AuditSvc::evaluate_pvvep_batch_and_dms(
                residues,
                None,
                None,
                &query,
                10,
                &mut vep_ctx,
            )
            .expect("must not return Err on giant cargo DMS");
            assert!(
                outcome.batch_leaderboard.is_some(),
                "batch leaderboard on parent <= 2048 must still be scored"
            );
            assert!(
                outcome.dms_window.is_none(),
                "DMS on giant cargo with no hoisted fallback must abstain, never scan parent"
            );
            assert!(
                !outcome.diag_outcomes.is_empty(),
                "abstained DMS must emit explicit diagnostic outcome"
            );
        }
    }

    #[test]
    fn stage4_dms_only_scores_cropped_cargo_without_wasting_parent_forward_pass() {
        let cargo_str = "MDEFGHIKLMNPQRSTVWYK";
        let (_tmp, reader, model) = build_stage4_dms_decoupling_fixture(cargo_str);
        let cargo_res: Vec<Residue> = cargo_str
            .bytes()
            .map(|b| Residue::from_ascii(b).expect("aa"))
            .collect();
        let dms_frame = DmsConstructFrame {
            cargo_residues: &cargo_res,
            cargo_span_expressed: ConstructSpan1::from_raw_1based(1, 20),
            expressed_len: cargo_res.len(),
        };

        // 1. Giant parent (> 2,048 aa) + cropped cargo (20 aa) on DMS-only request:
        //    must score cargo via PVVEP07 rather than abstaining on parent's length.
        let giant_parent = vec![Residue::L; pvault_core::biophysics::pvvep::MAX_VEP_SEQ_LEN + 32];
        let mut handoff_giant = pvvep::PrimaryChainVepHandoff {
            vep_cache: pvvep::ChainVepCache::default(),
            primary_3d: None,
            primary_cluster_id: pvault_core::types::ClusterId::new(0),
            pinned_seq_id: None,
            cargo_residues: cargo_res.clone(),
            site_track: pvault_core::epistasis::PerResidue3dSiteTrack::default(),
            layer2_ctx: None,
        };
        let mut ctx_giant = make_stage4_test_ctx(&model, &mut handoff_giant, &reader);
        let query = ConstructAuditQuery {
            dms_span: ConstructSpan1::from_raw_1based(1, 5),
            ..ConstructAuditQuery::new(cargo_str)
        };
        let out_giant = crate::AuditSvc::evaluate_pvvep_batch_and_dms(
            BatchDmsResidues {
                batch_ref: Some(&giant_parent),
                expressed_batch_ref: Some(&giant_parent),
                dms_frame: Some(dms_frame),
                parent_folded_core_cargo_span: None,
                site_track: None,
                invalid_entry_indices: &[],
                explicit_pin_mismatch: None,
                explicit_edits: None,
            },
            None,
            None,
            &query,
            10,
            &mut ctx_giant,
        )
        .expect("giant-parent DMS-only must succeed on cropped cargo");
        let dms = out_giant.dms_window.expect("cropped cargo DMS report");
        assert_eq!(
            dms.fitness_source,
            Some(pvault_core::epistasis::FitnessSource::PvvepEvoOnly)
        );
        assert_eq!(handoff_giant.vep_cache.cached_landscape_count(), 1);

        // 2. Non-giant parent (24 aa != cargo) + cropped cargo (20 aa) on DMS-only request:
        //    must cache ONLY 1 landscape (cargo), proving zero wasted parent forward pass.
        let mut diff_parent = cargo_res.clone();
        diff_parent.extend([Residue::G, Residue::S, Residue::G, Residue::S]);
        let mut handoff_diff = pvvep::PrimaryChainVepHandoff {
            vep_cache: pvvep::ChainVepCache::default(),
            primary_3d: None,
            primary_cluster_id: pvault_core::types::ClusterId::new(0),
            pinned_seq_id: None,
            cargo_residues: cargo_res.clone(),
            site_track: pvault_core::epistasis::PerResidue3dSiteTrack::default(),
            layer2_ctx: None,
        };
        let mut ctx_diff = make_stage4_test_ctx(&model, &mut handoff_diff, &reader);
        let out_diff = crate::AuditSvc::evaluate_pvvep_batch_and_dms(
            BatchDmsResidues {
                batch_ref: Some(&diff_parent),
                expressed_batch_ref: Some(&diff_parent),
                dms_frame: Some(dms_frame),
                parent_folded_core_cargo_span: None,
                site_track: None,
                invalid_entry_indices: &[],
                explicit_pin_mismatch: None,
                explicit_edits: None,
            },
            None,
            None,
            &query,
            10,
            &mut ctx_diff,
        )
        .expect("different-parent DMS-only must succeed");
        assert!(out_diff.dms_window.is_some());
        assert_eq!(
            handoff_diff.vep_cache.cached_landscape_count(),
            1,
            "DMS-only request must never waste a neural forward pass on parent != cargo"
        );
    }
}
