//! Single-Chain Biophysical, Motif, Evolutionary, & 3D Audit Evaluation
//! (`pvault_query::service::audit::chain_eval`).

pub(crate) mod biology;
mod clade_violations;
mod diagnostics_view;
mod domain_cover;
pub(crate) mod frames;
pub(crate) mod holo_propagate;
mod motifs;
pub(crate) mod mpnn;
pub(crate) mod organelle;
pub(crate) mod outcomes;
mod spine;
#[cfg(test)]
pub(crate) use self::spine::{
    Tm3dChainEvalCache, TmSpan3dEnvironment, apply_3d_tm_corroboration_and_globular_filter,
    classify_tm_helix_3d_slab_evidence, order_shared_assemblies_for_interface_projection,
};

pub(crate) use self::biology::{
    ChainBiologyClass, ChainCopyStoichiometry, ChainTopologyClass, IgBiologyClass,
    ResolvedSignalPeptide, SequenceComplexityClass, TaxonomicKingdom, TractHazards,
};
#[cfg(test)]
pub(crate) use self::clade_violations::{
    FitnessAnchoringMode, FitnessUnanchoredGuard, FitnessViolationSeverityCap,
    build_buried_structured_core_centroid_states, has_high_confidence_core_deletion,
};
#[cfg(test)]
pub(crate) use self::diagnostics_view::{
    DsspChainBoundaryCtx, DsspSliceBoundarySpec, count_post_sp_mature_cysteines,
    evaluate_cropped_cleavage_and_dssp_cap, evaluate_mature_buffer_and_boundary_caps_with_crop,
    filter_liability_motifs_to_bounds, has_post_snap_tertiary_packing,
};
#[cfg(test)]
pub(super) use self::domain_cover::MultiDomainFitnessAccumulator;
#[cfg(test)]
pub(crate) use self::domain_cover::collect_unscored_out_of_domain_positions;
#[cfg(test)]
pub(crate) use self::domain_cover::compute_aligned_span_and_unaudited_segments_with_topology;
#[cfg(test)]
pub(crate) use self::domain_cover::{
    AlignedQueryBlock, CachedDomainTableEntry, DomainScopedFitnessGuards, DomainTableCacheRequest,
    FitnessScopeCandidate, InitiatorMet1Exemption, MultiDomainFitnessInput, SegmentPass2PolicyCtx,
    aligned_intervals_from_cols, aligned_intervals_from_cols_with_map,
    build_multidomain_fitness_outcome, compute_aligned_span_and_unaudited_segments,
    compute_domain_cover_windows, compute_mature_scored_span_and_count,
    detect_synthetic_initiator_m1_vs_ref, find_uncovered_domain_segments,
    initial_potts_solve_policy, initial_primary_pool_pass2_policy,
    is_segment_non_globular_idr_or_sp_overhang, pre_reduce_multidomain_cluster_plans,
    resolve_fitness_scope, resolve_segment_pool_pass2_policy, select_non_overlapping_domain_cover,
    strip_micro_islands_fixed_point,
};
pub(crate) use self::domain_cover::{
    CachedDomainEvoEntry, DomainCoverSegment, compute_domain_cover_topologies,
    extract_effective_domain_topology, is_flank_idr_or_sp_tm_overhang,
};
pub(crate) use self::frames::ExpressedPolypeptide;
#[cfg(test)]
pub(crate) use self::frames::MatureCargoView;
pub(super) use self::motifs::{ClassifiedNglycSite, NglycSiteRole, StructuredLiabilityMotif};
#[cfg(test)]
pub(super) use self::motifs::{
    ContextualMotifContext, MotifStructuralExtras, PartitionedChainMotifs, partition_chain_motifs,
    partition_chain_motifs_with_posteriors_and_extras, scan_sequence_motifs_with_projected_3di,
};
pub(crate) use self::organelle::{
    ExperimentalNTermOverhangOutcome, OrganelleTargetingAbstention, OrganelleTargetingAudit,
};
#[cfg(test)]
pub(crate) use self::outcomes::{
    AnchorAuthority, CladeAlignmentStats, CropAbstentionReason, CropReason, ReferenceAnchor,
    ResolvedClusterAnchorSpec,
};
pub(crate) use self::outcomes::{
    ChainBayesianEvidence, CladeEvalOutcome, CropDecision, DeepCladeEvidence, DomainCompleteness,
    FitnessEvalOutcome, FitnessVerdict, InterchainDisulfideCoverage, LinkerEvalOutcome,
    MonomericSecretedCysGuardReason, ProssDeepCladeEvidence, ProtectedMonomericSecretedCys,
    RescueReportMeta, RescueTrackOutcome, ResolvedClusterAnchor, ShallowCladeReason,
    SolubleCropAbstentionReason, Structural3dRegime, SurfaceCysEval, SurfaceCysEvalContext,
    SurfaceEvalBounds, UnmodeledSecretedCysGuard, is_cppcp_or_igg_hinge_cys,
    is_in_ig_constant_or_tail,
};
pub(crate) use self::spine::AssemblyInterfaceMaskInput;
#[cfg(test)]
pub(crate) use self::spine::HeaderTemplatePin;
#[cfg(test)]
pub(crate) use pvault_core::types::ReferenceAccessionTier;

use self::diagnostics_view::{
    assemble_and_finalize_chain_viability, evaluate_chain_mature_and_cropped_buffers,
};
use self::domain_cover::ChainDomainArchitecture;
#[cfg(not(test))]
use self::domain_cover::select_non_overlapping_domain_cover;
use self::frames::{CargoToExpressedFrame, ExpressedSpContext};
use self::motifs::{MotifMergePdomInputs, partition_and_merge_chain_motifs};
use super::diagnostics::input_and_suite::{BatchDmsDiagOutcome, DmsWindowUnalignedOrigin};
use super::diagnostics::{
    ChainTwoSliceDiagnostics, ComplexOptOutCollapseMask, OrthologComplexContext,
};
use super::dto::{
    ChainViabilityDto, CofactorAnnotationDto, ConstructAuditQuery, ConstructDomainSpanDto,
    ConstructTemplateMutationDto, OrthologBackupDto,
};
use super::linkers_orthologs::{
    BackupOrthologCollection, BackupOrthologQueryCtx, ChainVaultAnnotations,
    DomainEvalChainContext, IgClassifyInput, LabeledDomainSpan, PdomFamilySummary, PdomSpanOrigin,
    PreDomakPdomResult, classify_ig_biology_class, resolve_large_n_fusion_tag,
};
use super::rescue::{ProssRescueAbstention, SerpRescueAbstention};
use super::structural_model::ChainStructuralModel;
use super::surface_and_rescue::PrecomputedChainSpineCore;
use pvault_core::biophysics::{
    BiophysicsSummaryDto, BuiltInFusionTagHit, CleavageEvalOptions, CleavageMatureProfileDto,
    ConstructCompartmentIntent, ConstructPreFlightStatus, ExtremeCTagPolicy,
    IsoelectricBufferAuditDto, MembraneNTermTopology, PredictedSpClampPolicy,
    SignalPeptideOverride, SolubleCoreCropDto, TerminalBoundaryCapAuditDto, TopologySpanKind,
    compute_soluble_core_crop_with_anchors_and_sp,
};
use pvault_core::epistasis::{
    BatchEvalOptions, BatchEvalResult, BatchLeaderboardMeta, BatchParentPolicy,
    ColumnEpistasisReport, ConstructBatchRankEntry, EpistasisGatingMode, MAX_CONSTRUCT_BATCH_SIZE,
    PerResidue3dSiteTrack,
};
use pvault_core::types::{
    CentroidCol0, ClusterId, CofactorCode, Construct, ConstructPos1, ConstructSpan1, FrameMask,
    PolypeptideSlice, Residue, SeqId, TaxId,
};
use pvault_query::colabfold::{ParsedFastaChain, SynthesizedMsaBundle};
use pvault_query::reader::search::TransitiveClusterHit;
use pvault_query::reader::{
    CladeConservationProfile, HoistedClusterEpistasisTable, MAX_DMS_WINDOW_COLS, WindowedDmsReport,
};
use pvault_query::service::discovery::PrecomputedCluster3d;
use pvault_storage::backend::VaultStorage;
use std::borrow::Cow;

/// Initial cluster-derived vault annotations and cofactor hints produced in Stage 1 and moved
/// by value into Stage 2 to construct [`ResolvedClusterAnchor`] (`INV-P0-3-STAGE2-ANCHOR-SSOT-1`).
pub(crate) struct Stage1ClusterMetadata {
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
    pub(crate) cargo_cleavage_opts: CleavageEvalOptions,
    pub(crate) expressed_cleavage_opts: CleavageEvalOptions,
    pub(crate) cargo_cleavage_profile: CleavageMatureProfileDto,
    pub(crate) base_crop: SolubleCoreCropDto,
    pub(crate) pre_abstention_reason: Option<SolubleCropAbstentionReason>,
    pub(crate) rescued_tm_spans: Vec<ConstructSpan1>,
    pub(crate) raw_membrane_n_term_topology: MembraneNTermTopology,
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
    pub(crate) domain_evo_cache: Vec<CachedDomainEvoEntry>,
}

impl ChainHomologyStage2 {
    #[inline]
    #[must_use]
    pub(crate) const fn is_unmatched_orphan(&self) -> bool {
        self.anchor.is_unmatched_orphan()
    }

    #[inline]
    #[must_use]
    pub(crate) fn annotations(&self) -> &ChainVaultAnnotations {
        self.anchor.annotations()
    }

    #[inline]
    #[must_use]
    pub(crate) fn annotations_mut(&mut self) -> &mut ChainVaultAnnotations {
        self.anchor.annotations_mut()
    }

    #[inline]
    #[must_use]
    pub(crate) fn take_annotations(&mut self) -> ChainVaultAnnotations {
        self.anchor.take_annotations()
    }

    #[inline]
    #[must_use]
    pub(crate) fn take_raw_cofactor_hints(&mut self) -> Vec<String> {
        self.anchor.take_raw_cofactor_hints()
    }

    #[inline]
    #[must_use]
    pub(crate) fn clade_outcome(&self) -> &CladeEvalOutcome {
        self.anchor.clade_outcome()
    }

    #[inline]
    #[must_use]
    pub(crate) fn clade_outcome_mut(&mut self) -> &mut CladeEvalOutcome {
        self.anchor.clade_outcome_mut()
    }

    #[inline]
    #[must_use]
    pub(crate) fn clade_profile(&self) -> Option<&CladeConservationProfile> {
        self.anchor.clade_profile()
    }

    #[inline]
    #[must_use]
    pub(crate) fn aligned_query_cols(&self) -> Option<&[Option<CentroidCol0>]> {
        self.anchor.aligned_query_cols()
    }

    #[inline]
    pub(crate) fn take_aligned_query_cols(&mut self) -> Option<Vec<Option<CentroidCol0>>> {
        self.anchor.take_aligned_query_cols()
    }

    #[inline]
    pub(crate) fn set_aligned_query_cols(&mut self, cols: Option<Vec<Option<CentroidCol0>>>) {
        self.anchor.set_aligned_query_cols(cols);
    }

    #[inline]
    #[must_use]
    pub(crate) fn hoisted_tuple(&self) -> Option<&HoistedEpistasisTuple> {
        self.anchor.hoisted_tuple()
    }

    #[inline]
    pub(crate) fn take_hoisted_tuple(&mut self) -> Option<HoistedEpistasisTuple> {
        self.anchor.take_hoisted_tuple()
    }
}

/// **Stage 3** read-only producer output: reordered 3.1 Admission + Per-Domain Holo + `.pdom`
/// Backfill + `resolved_3d_mask` -> 3.2 4-Layer 3D Cropping -> 3.3 Unified `0..=N` Surface,
/// Holo, Cys & PROSS/SERp Rescue (`INV-W3-RW6-STAGE3-ORDER-4`, `INV-W3-UNIFIED-N1-NGE2-5`).
pub(crate) struct ChainStructureStage3 {
    pub(crate) structural_model: ChainStructuralModel,
    pub(crate) soluble_core_crop: SolubleCoreCropDto,
    pub(crate) crop_abstention_reason: Option<(outcomes::CropAbstentionKind, Cow<'static, str>)>,
    pub(crate) final_pdom: PreDomakPdomResult,
    pub(crate) pross_outcome:
        RescueTrackOutcome<pvault_3d::ProssRescueMutationDto, ProssRescueAbstention>,
    pub(crate) serp_outcome: RescueTrackOutcome<pvault_3d::SerpPatchDto, SerpRescueAbstention>,
    pub(crate) rescue_meta: Option<RescueReportMeta>,
}

#[cfg(test)]
impl Default for ChainStructureStage3 {
    fn default() -> Self {
        Self {
            structural_model: ChainStructuralModel::default(),
            soluble_core_crop: pvault_core::biophysics::compute_soluble_core_crop(
                PolypeptideSlice::full_length(&[]),
            ),
            crop_abstention_reason: None,
            final_pdom: PreDomakPdomResult::default(),
            pross_outcome: RescueTrackOutcome::default(),
            serp_outcome: RescueTrackOutcome::default(),
            rescue_meta: None,
        }
    }
}

pub(crate) use frames::{EvaluatedChainKind, PreparedChainState, ShortCircuitReason};

pub(crate) struct PrecomputedChainSpine {
    pub(super) matched_motifs: Vec<pvault_query::prosite::MatchedCatalogMotifDto>,
    pub(super) pre_resolved_3d: Option<std::sync::Arc<PrecomputedCluster3d>>,
    pub(super) secondary_experimental_ref:
        Option<crate::surface_and_rescue::SecondaryExperimentalRef>,
    pub(super) core: PrecomputedChainSpineCore,
    pub(super) quaternary_interface_mask: FrameMask<Construct>,
    pub(super) interchain_3d_mask: FrameMask<Construct>,
    pub(super) interchain_disulfide_mask: FrameMask<Construct>,
    pub(super) cofactor_pocket_mask: FrameMask<Construct>,
    pub(super) vetted_cofactor_contacts: holo_propagate::VettedCofactorContactsBuf,
    pub(super) vetted_primary_atom_contacts: holo_propagate::VettedPrimaryAtomContactsBuf,
    pub(super) direct_primary_verified_cofactors: Vec<CofactorCode>,
    pub(super) propagated_metal_cys_construct_indices: Vec<usize>,
    pub(super) verified_3d_cofactors: Vec<CofactorCode>,
    pub(super) verified_3d_cofactor_spans: Vec<holo_propagate::VerifiedHoloCofactor>,
    pub(super) has_shared_3d_co_complex: bool,
}

impl PrecomputedChainSpine {
    pub(crate) fn empty_short_circuit(seq_len: usize) -> Self {
        Self {
            matched_motifs: Vec::new(),
            pre_resolved_3d: None,
            secondary_experimental_ref: None,
            core: PrecomputedChainSpineCore::empty_short_circuit(),
            quaternary_interface_mask: FrameMask::falses(seq_len),
            interchain_3d_mask: FrameMask::falses(0),
            interchain_disulfide_mask: FrameMask::falses(seq_len),
            cofactor_pocket_mask: FrameMask::falses(seq_len),
            vetted_cofactor_contacts: holo_propagate::VettedCofactorContactsBuf::empty(),
            vetted_primary_atom_contacts: holo_propagate::VettedPrimaryAtomContactsBuf::empty(),
            direct_primary_verified_cofactors: Vec::new(),
            propagated_metal_cys_construct_indices: Vec::new(),
            verified_3d_cofactors: Vec::new(),
            verified_3d_cofactor_spans: Vec::new(),
            has_shared_3d_co_complex: false,
        }
    }

    #[inline]
    pub(crate) fn disorder_track(&self) -> Option<crate::crop_3d::DisorderTemplateTrack<'_>> {
        self.core.disorder_track(
            self.pre_resolved_3d.as_deref(),
            self.vetted_cofactor_contacts.as_ref(),
        )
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

    #[inline]
    pub(super) const fn is_heteromer(self) -> bool {
        matches!(self, Self::Heteromer)
    }
}

pub(crate) struct SingleChainAuditInput<'a> {
    pub(super) idx: usize,
    pub(super) chain_kind: EvaluatedChainKind,
    pub(super) stoichiometry: ComplexStoichiometryKind,
    pub(super) opt_out_collapse_mask: ComplexOptOutCollapseMask,
    pub(super) paired_tax_ids: &'a [TaxId],
    /// Full expressed construct sequence (`1..=L_exp`).
    pub(super) expressed_chain: &'a ParsedFastaChain,
    /// Cargo-frame evaluation chain (`1..=L_cargo`; identical to `expressed_chain` when
    /// `builtin_fusion.is_none()`).
    pub(super) chain: &'a ParsedFastaChain,
    /// Tag-stripped search cargo residues (`valid.cargo_chain.residues`), used for explicit-parent
    /// pairwise homology verification (`SYN-6`).
    pub(super) search_cargo_residues: &'a [Residue],
    pub(super) builtin_fusion: Option<BuiltInFusionTagHit>,
    pub(super) cluster_hits: &'a [TransitiveClusterHit],
    pub(super) exact_member_anchor: Option<crate::ExactMemberAnchor>,
    pub(super) explicit_parent: Option<&'a crate::dto::ResolvedParentChain>,
    pub(super) bundle_opt: Option<&'a SynthesizedMsaBundle>,
    pub(super) query: &'a ConstructAuditQuery<'a>,
    pub(super) cluster_pin: crate::ClusterPin,
    pub(super) explicit_pin_mismatch: Option<&'a crate::search_seed::ExplicitClusterPinMismatch>,
    pub(super) seeded_unique_member_sid: Option<SeqId>,
    pub(super) spine: &'a PrecomputedChainSpine,
    pub(super) is_multi_copy_expressed_class: bool,
}

/// Builds a consistent short-circuit [`ChainViabilityDto`] for a `TOO_SHORT_PEPTIDE`,
/// `NUCLEOTIDE_LIKE_SEQUENCE`, or `AMBIGUOUS_RESIDUE_SEQUENCE` chain with `None` for all four
/// biophysical sub-audits (`cleavage_profile`, `buffer_audit`, `boundary_cap_audit`,
/// `soluble_core_crop`), eliminating synthetic `active_pi = 7.0` / `IsoelectricCrash` /
/// `NDegronStabilityTier::Stable` artifacts (`INV-W2A-NUCLEOTIDE-SHORT-CIRCUIT-5`,
/// `INV-W1A-X-GUARD-3LAYER-2`, `P1-9`, `INV-AUDIT-CHAIN-OUTCOME-TYPESTATE-2`).
pub(crate) fn build_short_circuit_chain_dto(
    idx: usize,
    chain: &ParsedFastaChain,
    reason: ShortCircuitReason,
) -> ChainViabilityDto {
    ChainViabilityDto {
        chain_id: u32::try_from(idx + 1).unwrap_or(1),
        identical_to_chain_id: None,
        header: chain.header.clone(),
        seq_len: chain.residues.len(),
        matched_accession: None,
        matched_seq_id: None,
        cluster_id: None,
        family_name: None,
        neff: None,
        homolog_count: 0,
        has_signal_peptide: false,
        signal_peptide_cleavage_pos: None,
        tm_helices: 0,
        coiled_coils: 0,
        longest_idr: 0,
        max_hydro_19: None,
        gravy: None,
        cys_count: 0,
        aliphatic_index: None,
        net_charge_ph74: None,
        protein_sol_score: None,
        primary_template: None,
        status: match reason {
            ShortCircuitReason::TooShortPeptide => ConstructPreFlightStatus::Warning,
            ShortCircuitReason::NucleotideLikeSequence
            | ShortCircuitReason::AmbiguousResidueSequence => ConstructPreFlightStatus::Error,
        },
        liability_motifs: Vec::new(),
        compartment_hints: Vec::new(),
        cofactors: Vec::new(),
        backup_orthologs: Vec::new(),
        cleavage_profile: None,
        exact_mass: None,
        buffer_audit: None,
        cropped_buffer_audit: None,
        boundary_cap_audit: None,
        soluble_core_crop: None,
        domains: Vec::new(),
        template_mutations: Vec::new(),
        putative_nglyc_positions: Vec::new(),
        inter_domain_linkers: Vec::new(),
        recommended_variants: Vec::new(),
        violations: Vec::new(),
        construct_fitness: None,
        surface_audit: None,
        construct_rescue: None,
        epistasis_gating_mode: None,
        epistasis: None,
    }
}

pub(super) struct ChainViabilityBuildParts<'a> {
    pub(super) input: &'a SingleChainAuditInput<'a>,
    pub(super) bio: &'a BiophysicsSummaryDto,
    pub(super) annotations: ChainVaultAnnotations,
    pub(super) neff: f32,
    pub(super) homolog_count: usize,
    pub(super) liability_motifs: Vec<StructuredLiabilityMotif>,
    pub(super) cofactors: Vec<CofactorAnnotationDto>,
    pub(super) backup_orthologs: Vec<OrthologBackupDto>,
    pub(super) ortholog_ctx: OrthologComplexContext,
    pub(super) cleavage_profile: CleavageMatureProfileDto,
    pub(super) buffer_audit: IsoelectricBufferAuditDto,
    pub(super) cropped_buffer_audit: Option<IsoelectricBufferAuditDto>,
    pub(super) boundary_cap_audit: TerminalBoundaryCapAuditDto,
    pub(super) centroid_residues: Option<&'a [Residue]>,
    pub(super) intact_vault_ref: Option<(&'a [Residue], pvault_core::types::SequenceTermini)>,
    pub(super) domains: Vec<ConstructDomainSpanDto>,
    pub(super) template_mutations: Vec<ConstructTemplateMutationDto>,
    pub(super) linker_eval: LinkerEvalOutcome,
    pub(super) stage2: ChainHomologyStage2,
    pub(super) stage3: ChainStructureStage3,
    pub(super) epistasis_gating_mode: Option<EpistasisGatingMode>,
    pub(super) epistasis: Option<ColumnEpistasisReport>,
    pub(super) cleavage_opts: CleavageEvalOptions,
    pub(super) biology: ChainBiologyClass,
    pub(super) bayesian_evidence: ChainBayesianEvidence,
    pub(super) organelle_audit: OrganelleTargetingAudit,
    pub(super) quaternary_interface_mask: Cow<'a, [bool]>,
    pub(super) cofactor_pocket_mask: Cow<'a, [bool]>,
}

pub(super) type HoistedEpistasisTuple = (
    EpistasisGatingMode,
    ColumnEpistasisReport,
    HoistedClusterEpistasisTable,
);

/// Cohesive return bundle from single-chain audit evaluation (`INV-DMS-COFACTOR-LOCK-1`,
/// `INV-MPNN-WAVE2-BOUNDED-MEM-3`, `INV-PR1-STRUCTURAL-MODEL-SSOT-3`).
pub(crate) struct SingleChainAuditOutput {
    pub(crate) dto: ChainViabilityDto,
    pub(crate) summary: crate::ChainEvaluatedSummary,
    pub(crate) diagnostics: ChainTwoSliceDiagnostics,
    pub(crate) hoisted: Option<HoistedEpistasisTuple>,
    /// Expressed-frame verified 3D cofactor-pocket mask (`len == expressed_len`, `Some` iff at
    /// least one verified 3D cofactor-coordinating/pocket residue is marked `true`).
    pub(crate) expressed_cofactor_pocket_mask: Option<Vec<bool>>,
    pub(crate) mpnn_cache: mpnn::ChainMpnnCache,
    /// Authoritative primary 3D template handed off from `ChainStructuralModel` to downstream
    /// `PrimaryChainMpnnHandoff` (`INV-PR1-STRUCTURAL-MODEL-SSOT-3`).
    pub(crate) primary_3d: Option<std::sync::Arc<PrecomputedCluster3d>>,
    /// Flat per-residue 3D/1D site track rebased to expressed coordinates (`RM-171`).
    pub(crate) site_track: PerResidue3dSiteTrack,
}

/// Optional MPNN weights and per-chain cache handoff for primary-chain batch & DMS evaluation.
pub(crate) struct BatchDmsMpnnInput<'a> {
    pub(crate) models: Option<&'a pvault_query::service::MpnnModelSet>,
    pub(crate) handoff: Option<&'a mut mpnn::PrimaryChainMpnnHandoff>,
}

/// Shared SSOT boundary alignment-slip tolerance (`6 aa`) for composite distinct-gene inter-domain
/// Furin seam resolution (`INV-5`, `AUDIT-KI-04` Part 1).
pub(crate) const MAX_COMPOSITE_SEAM_SLIP_AA: u16 = 6;

/// Single-authority Stage-4 protease liability label emitted exclusively by
/// [`screen_composite_chimera_secreted_furin_linkers`] (`INV-5`).
pub(crate) const COMPOSITE_CHIMERA_FURIN_LIABILITY_LABEL: &str =
    "Composite-chimera Furin/PCSK endoprotease cleavage site (R-x-[RK]-R-{P})";

/// Exact interval-union summary of a domainless periodic synthetic tandem repeat (`INV-4`, `P2-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct PeriodicTandemRepeatSpec {
    pub(crate) period_aa: u8,
    pub(crate) covered_aa: u16,
    pub(crate) coverage_pct: u8,
}

/// Detects domainless periodic synthetic tandem repeats (`unit length 2..=8 aa`, `len >= 20 aa`,
/// exact sorted interval-union coverage `>= 80%`) in $O(7 L)$ single-pass time and $O(1)$ stack
/// space (`INV-4`, `P2-1`).
#[must_use]
pub(crate) fn detect_periodic_tandem_repeat(
    residues: &[Residue],
) -> Option<PeriodicTandemRepeatSpec> {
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

fn extract_canonical_uniprot_gene_stem(raw: &str) -> Option<String> {
    use pvault_storage::p3d::{AccessionDomainQuery, AfdbModelSelector};
    use pvault_storage::pdom::{extract_uniprot_protein_stem, is_canonical_uniprot_accession};

    let cleaned = raw.trim().strip_prefix("UniRef30_").unwrap_or(raw.trim());
    if let Some(af) = AfdbModelSelector::parse(cleaned)
        && is_canonical_uniprot_accession(af.ac)
    {
        return Some(af.ac.to_ascii_uppercase());
    }
    let stem = extract_uniprot_protein_stem(cleaned);
    if is_canonical_uniprot_accession(stem) {
        return Some(stem.to_ascii_uppercase());
    }
    let pa = AccessionDomainQuery::parse(cleaned);
    if is_canonical_uniprot_accession(pa.bare_accession) {
        return Some(pa.bare_accession.to_ascii_uppercase());
    }
    None
}

fn resolve_composite_domain_parent_gene(
    domains_3d: &[crate::structural_model::ProjectedDomain3d],
    seg: &super::dto::ProjectedDomainTemplateDto,
) -> Option<String> {
    let dom = domains_3d.iter().find(|d| {
        d.provenance_segments.iter().any(|p| {
            p.query_span == seg.query_span && p.template_accession == seg.template_accession
        })
    })?;
    let r3d = &dom.template.resolved_3d;
    if !r3d.ref_segments.is_empty() {
        let mut best_acc: Option<([u8; 16], usize)> = None;
        for rs in &r3d.ref_segments {
            let mut cnt = 0usize;
            for a_idx in usize::from(rs.chain_atom_start)..usize::from(rs.chain_atom_end) {
                if let Some(l0) = dom.projection.atom_to_construct_usize(a_idx)
                    && let Some(c0) = dom.residue_map.local_to_construct0(l0)
                {
                    let c1 = u16::try_from(c0.saturating_add(1)).unwrap_or(u16::MAX);
                    if c1 >= seg.query_span.start_1based() && c1 <= seg.query_span.end_1based() {
                        cnt += 1;
                    }
                }
            }
            if cnt > 0 && best_acc.is_none_or(|(_, prev)| cnt > prev) {
                best_acc = Some((rs.ref_accession, cnt));
            }
        }
        if let Some((raw_acc, _)) = best_acc
            && let Ok(s) = core::str::from_utf8(&raw_acc)
            && let Some(stem) = extract_canonical_uniprot_gene_stem(s.trim_end_matches('\0'))
        {
            return Some(stem);
        }
    }
    r3d.secondary_accession
        .as_deref()
        .and_then(extract_canonical_uniprot_gene_stem)
        .or_else(|| {
            r3d.primary_accession
                .as_deref()
                .and_then(extract_canonical_uniprot_gene_stem)
        })
        .or_else(|| extract_canonical_uniprot_gene_stem(&seg.template_accession))
}

fn is_exact_template_match_at_construct0(
    domains_3d: &[crate::structural_model::ProjectedDomain3d],
    seg: &super::dto::ProjectedDomainTemplateDto,
    residues: &[Residue],
    q0: usize,
) -> bool {
    let Some(&q_res) = residues.get(q0) else {
        return false;
    };
    let Some(dom) = domains_3d.iter().find(|d| {
        d.provenance_segments.iter().any(|p| {
            p.query_span == seg.query_span && p.template_accession == seg.template_accession
        })
    }) else {
        return true;
    };
    let Some(local0) = dom.residue_map.construct0_to_local(q0) else {
        return false;
    };
    let Some(a_idx) = dom.projection.construct_to_atom_usize(local0) else {
        return false;
    };
    dom.template.active_3d_residues().get(a_idx) == Some(&q_res)
}

fn resolve_composite_seam_junction_span(
    residues: &[Residue],
    domains_3d: &[crate::structural_model::ProjectedDomain3d],
    prev: &super::dto::ProjectedDomainTemplateDto,
    next: &super::dto::ProjectedDomainTemplateDto,
) -> Option<ConstructSpan1> {
    let max_slip = usize::from(MAX_COMPOSITE_SEAM_SLIP_AA);
    let prev_s0 = usize::from(prev.query_span.start_1based().saturating_sub(1));
    let prev_e0_incl = usize::from(prev.query_span.end_1based().saturating_sub(1));
    let next_s0 = usize::from(next.query_span.start_1based().saturating_sub(1));
    let next_e0_incl = usize::from(next.query_span.end_1based().saturating_sub(1));

    // Anchor-based boundary slip trim on `prev` trailing edge (<= 6 aa, keeping >= 10 aa core).
    let mut prev_trim = 0usize;
    let prev_max_trim = max_slip.min(prev_e0_incl.saturating_sub(prev_s0 + 10));
    for t in (1..=prev_max_trim).rev() {
        let cand_q0 = prev_e0_incl + 1 - t;
        if !is_exact_template_match_at_construct0(domains_3d, prev, residues, cand_q0) {
            let anchored = cand_q0 >= 2
                && is_exact_template_match_at_construct0(domains_3d, prev, residues, cand_q0 - 1)
                && is_exact_template_match_at_construct0(domains_3d, prev, residues, cand_q0 - 2);
            if anchored || prev_trim == 0 {
                prev_trim = t;
                if anchored {
                    break;
                }
            }
        }
    }

    // Anchor-based boundary slip trim on `next` leading edge (<= 6 aa, keeping >= 10 aa core).
    let mut next_trim = 0usize;
    let next_max_trim = max_slip.min(next_e0_incl.saturating_sub(next_s0 + 10));
    for t in (1..=next_max_trim).rev() {
        let cand_q0 = next_s0 + t - 1;
        if !is_exact_template_match_at_construct0(domains_3d, next, residues, cand_q0) {
            let anchored = cand_q0 + 2 <= next_e0_incl
                && is_exact_template_match_at_construct0(domains_3d, next, residues, cand_q0 + 1)
                && is_exact_template_match_at_construct0(domains_3d, next, residues, cand_q0 + 2);
            if anchored || next_trim == 0 {
                next_trim = t;
                if anchored {
                    break;
                }
            }
        }
    }

    let j_s0 = prev_e0_incl.saturating_sub(prev_trim).saturating_add(1);
    let j_e0_excl = next_s0.saturating_add(next_trim);
    if j_e0_excl <= j_s0 || j_e0_excl > residues.len() {
        return None;
    }
    let width = j_e0_excl - j_s0;
    if !(4..=60).contains(&width) {
        return None;
    }
    let s1 = u16::try_from(j_s0.saturating_add(1)).ok()?;
    let e1 = u16::try_from(j_e0_excl).ok()?;
    ConstructSpan1::from_raw_1based(s1, e1)
}

/// Canonical Duckert et al. (2004) secreted Furin/PCSK cleavage site detector (`R-x-[RK]-R-{P}`
/// with `P1' != Pro` evaluated in the full `residues` frame at `start_0 + i + 4`).
pub(crate) fn detect_secreted_furin_liability(
    residues: &[Residue],
    start_0: usize,
    end_0_excl: usize,
    intent: ConstructCompartmentIntent,
) -> Option<String> {
    if intent != ConstructCompartmentIntent::Secreted {
        return None;
    }
    let slice = residues.get(start_0..end_0_excl)?;
    for i in 0..slice.len().saturating_sub(3) {
        if slice[i] == Residue::R
            && matches!(slice[i + 2], Residue::K | Residue::R)
            && slice[i + 3] == Residue::R
            && residues
                .get(start_0 + i + 4)
                .is_some_and(|&p1_prime| p1_prime != Residue::P)
        {
            return Some("Furin/PCSK endoprotease cleavage site (R-x-[RK]-R-{P})".to_owned());
        }
    }
    None
}

/// Unconditionally screens inter-domain junctions between adjacent composite 3D `projected_domains`
/// from distinct parent genes/templates for `R-x-[RK]-R-{P}` (`P1' != P`, Duckert et al. 2004)
/// strictly under `ConstructCompartmentIntent::Secreted` (`INV-5`, `AUDIT-KI-04` Part 1).
fn screen_composite_chimera_secreted_furin_linkers(
    residues: &[Residue],
    projected_domains: &[super::dto::ProjectedDomainTemplateDto],
    domains_3d: &[crate::structural_model::ProjectedDomain3d],
    intent: ConstructCompartmentIntent,
    target_core_bounds: Option<ConstructSpan1>,
    tm_spans: &[ConstructSpan1],
    linkers: &mut Vec<pvault_core::biophysics::InterDomainLinkerAuditDto>,
) {
    if intent != ConstructCompartmentIntent::Secreted || projected_domains.len() < 2 {
        return;
    }
    let mut sorted: Vec<&super::dto::ProjectedDomainTemplateDto> =
        projected_domains.iter().collect();
    sorted.sort_unstable_by_key(|d| (d.query_span.start_1based(), d.query_span.end_1based()));

    let mut inserted = false;
    for pair in sorted.windows(2) {
        let prev = pair[0];
        let next = pair[1];
        if prev.query_span.start_1based() >= next.query_span.start_1based()
            || prev.query_span.end_1based() >= next.query_span.end_1based()
        {
            continue;
        }
        let raw_overlap = prev
            .query_span
            .end_1based()
            .saturating_add(1)
            .saturating_sub(next.query_span.start_1based());
        if raw_overlap > MAX_COMPOSITE_SEAM_SLIP_AA {
            continue;
        }
        let prev_acc = prev.template_accession.trim();
        let next_acc = next.template_accession.trim();
        if prev_acc.is_empty()
            || next_acc.is_empty()
            || prev_acc.eq_ignore_ascii_case("unknown")
            || next_acc.eq_ignore_ascii_case("unknown")
            || prev_acc.eq_ignore_ascii_case(next_acc)
        {
            continue;
        }
        if let (Some(g1), Some(g2)) = (
            resolve_composite_domain_parent_gene(domains_3d, prev),
            resolve_composite_domain_parent_gene(domains_3d, next),
        ) && g1.eq_ignore_ascii_case(&g2)
        {
            continue;
        }
        let Some(junction_span) =
            resolve_composite_seam_junction_span(residues, domains_3d, prev, next)
        else {
            continue;
        };
        if tm_spans.iter().any(|tm| junction_span.overlaps(*tm)) {
            continue;
        }
        if let Some(core) = target_core_bounds
            && (junction_span.start_1based() < core.start_1based()
                || junction_span.end_1based() > core.end_1based())
        {
            continue;
        }
        let j_s0 = usize::from(junction_span.start_1based() - 1);
        let j_e0 = usize::from(junction_span.end_1based());
        if detect_secreted_furin_liability(residues, j_s0, j_e0, intent).is_none() {
            continue;
        }
        let seq_str: String = residues[j_s0..j_e0].iter().map(|r| r.to_char()).collect();
        let label = COMPOSITE_CHIMERA_FURIN_LIABILITY_LABEL.to_owned();
        if let Some(existing) = linkers.iter_mut().find(|l| l.span.overlaps(junction_span)) {
            if existing.protease_liability.is_none() {
                if existing.linker_class == pvault_core::biophysics::LinkerClass::NaturalInterdomain
                {
                    existing.span = junction_span;
                    existing.sequence = seq_str;
                }
                existing.protease_liability = Some(label);
            }
        } else {
            let comp = pvault_core::biophysics::AaComposition::from_residues(&residues[j_s0..j_e0]);
            let linker_class = if j_e0 - j_s0 >= 8 && comp.gravy() > 0.50 {
                pvault_core::biophysics::LinkerClass::HydrophobicCollapseRisk
            } else {
                pvault_core::biophysics::LinkerClass::NaturalInterdomain
            };
            linkers.push(pvault_core::biophysics::InterDomainLinkerAuditDto {
                span: junction_span,
                sequence: seq_str,
                linker_class,
                protease_liability: Some(label),
                end_to_end_distance_a: None,
                is_geometrically_strained: false,
            });
            inserted = true;
        }
    }
    if inserted {
        linkers.sort_unstable_by_key(|l| l.span);
    }
}

fn populate_domains_and_linkers_from_composite_3d(
    cargo_residues: &[Residue],
    projected_domains: &[super::dto::ProjectedDomainTemplateDto],
    intent: ConstructCompartmentIntent,
    target_core_bounds: Option<ConstructSpan1>,
    tm_spans: &[ConstructSpan1],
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

    let domains: Vec<ConstructDomainSpanDto> = non_overlapping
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
    let spans: Vec<ConstructSpan1> = domains.iter().map(|d| d.span).collect();
    let mut linkers = super::linkers_orthologs::evaluate_3d_anchored_inter_domain_linkers(
        cargo_residues,
        &spans,
        None,
        intent,
        tm_spans,
    );
    if let Some(core) = target_core_bounds {
        linkers.retain(|lnk| {
            lnk.span.start_1based() >= core.start_1based()
                && lnk.span.end_1based() <= core.end_1based()
        });
    }
    out.domains = domains;
    out.inter_domain_linkers = linkers;
}

fn push_outer_membrane_hint_if_absent(compartment_hints: &mut Vec<String>) {
    if !biology::CompartmentHintFlags::from_hint_strings(compartment_hints).has_outer_membrane() {
        compartment_hints.push("outer_membrane".to_owned());
    }
}

fn extract_expressed_sp_context(
    expressed_slice: PolypeptideSlice<'_>,
    cargo_residues: &[Residue],
    frame: CargoToExpressedFrame,
) -> ExpressedSpContext {
    let expressed_bio = BiophysicsSummaryDto::from_polypeptide_with_sp_override(
        expressed_slice,
        SignalPeptideOverride::Predicted,
    );
    let expressed_crop = compute_soluble_core_crop_with_anchors_and_sp(
        expressed_slice,
        &[],
        SignalPeptideOverride::Predicted,
    );
    let mut cleavage_pos = expressed_crop.signal_peptide_cleavage_pos;
    let mut topology_span = expressed_crop
        .topology_spans
        .into_iter()
        .find(|s| s.kind == TopologySpanKind::SignalPeptide);
    let mut has_signal_peptide = expressed_bio.has_signal_peptide || cleavage_pos.is_some();

    // P0-5 / INV-SEAM-4: When an N-terminal built-in fusion (e.g., MBP-TEV-SP-Cargo) precedes a
    // cargo-leading secretory signal peptide, `eval_chain` lacked `N_INTACT` so detect the buried
    // leader directly on the cargo N-terminus and project it into expressed coordinates.
    if !has_signal_peptide && frame.is_shifted() && !cargo_residues.is_empty() {
        let cargo_full = PolypeptideSlice::full_length(cargo_residues);
        let cargo_crop = compute_soluble_core_crop_with_anchors_and_sp(
            cargo_full,
            &[],
            SignalPeptideOverride::Predicted,
        );
        if let Some(cargo_sp_end) = cargo_crop.signal_peptide_cleavage_pos {
            has_signal_peptide = true;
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
        has_signal_peptide,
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
pub(crate) enum BatchParentAnchorOrigin {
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
    pub(crate) parent_folded_core_cargo_span: Option<(usize, usize)>,
    pub(crate) site_track: Option<&'a PerResidue3dSiteTrack>,
    pub(crate) invalid_entry_indices: &'a [usize],
    pub(crate) explicit_pin_mismatch: Option<&'a crate::search_seed::ExplicitClusterPinMismatch>,
}

/// Post-3D reconciliation pass (`INV-COF-SSOT-REDOX-3`): strips any `@free_dithiol_cx2c` liability
/// motif whose both thiol endpoints (`start` and `end`) are proven occupied by a 3D disulfide bridge
/// or 3D metal coordination site in expressed coordinates. Runs before DTO/cropped-view finalization
/// so raw and post-crop views stay in lockstep.
fn reconcile_3d_redox_free_dithiol_motifs(
    liability_motifs: &mut Vec<motifs::StructuredLiabilityMotif>,
    redox_occupied_cys_1based: &[ConstructPos1],
) {
    if redox_occupied_cys_1based.is_empty() {
        return;
    }
    liability_motifs.retain(|m| {
        if !m.is_free_dithiol_cx2c() {
            return true;
        }
        let Some(sp) = m.span else {
            return true;
        };
        let start_occ = redox_occupied_cys_1based.binary_search(&sp.start()).is_ok();
        let end_occ = redox_occupied_cys_1based.binary_search(&sp.end()).is_ok();
        !(start_occ && end_occ)
    });
}

fn peel_large_n_fusion_tag_hit(
    expressed_residues: &[Residue],
    hit: pvault_core::biophysics::LargeFusionTagHit,
) -> pvault_core::biophysics::LargeFusionTagHit {
    if hit.is_blocked() {
        return hit;
    }
    let peeled = pvault_core::biophysics::peel_chained_n_terminal_protease(
        expressed_residues,
        pvault_core::biophysics::ProteaseCutHit {
            label: hit.protease_label,
            motif_start: hit.scissile_cut,
            scissile_cut: hit.scissile_cut,
            motif_recognition_end: hit.motif_recognition_end,
        },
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
    let raw_large_n_fusion_tag = resolve_large_n_fusion_tag(
        input.builtin_fusion,
        expressed_slice,
        SignalPeptideOverride::Predicted,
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
        sp_override: SignalPeptideOverride::Predicted,
        predicted_sp_clamp,
        non_titratable_cys_masked: 0,
        c_tag_policy: cargo_c_tag_policy,
        large_n_fusion_tag: if input.builtin_fusion.is_some() {
            None
        } else {
            large_n_fusion_tag
        },
    };
    let expressed_cleavage_opts = CleavageEvalOptions {
        sp_override: SignalPeptideOverride::Predicted,
        predicted_sp_clamp,
        non_titratable_cys_masked: 0,
        c_tag_policy: expressed_c_tag_policy,
        large_n_fusion_tag,
    };
    (cargo_cleavage_opts, expressed_cleavage_opts)
}

struct ChainNeffAndBufferState {
    homolog_count: usize,
    neff: f32,
    cleavage_profile: CleavageMatureProfileDto,
    buffer_audit: IsoelectricBufferAuditDto,
    boundary_cap_audit: TerminalBoundaryCapAuditDto,
    cropped_buffer_audit: Option<IsoelectricBufferAuditDto>,
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    fn evaluate_chain_neff_and_buffer_state(
        self,
        input: &SingleChainAuditInput<'_>,
        target_cid: Option<ClusterId>,
        expressed_cleavage_opts: CleavageEvalOptions,
        stage2: &ChainHomologyStage2,
        stage3: &ChainStructureStage3,
    ) -> ChainNeffAndBufferState {
        let centroid_residues = stage2
            .hoisted_tuple()
            .map(|(_, _, h)| h.centroid_residues.as_slice());
        let primary_clade_total_seqs = stage2.clade_outcome().cluster_homologs().or_else(|| {
            stage2
                .clade_profile()
                .map(|p| p.total_cluster_seqs as usize)
        });
        let (homolog_count, neff) = if stage2.is_unmatched_orphan() {
            (0, 1.0)
        } else {
            self.compute_chain_homolog_count_and_neff(
                input.bundle_opt,
                target_cid,
                stage2.clade_outcome().neff(),
                primary_clade_total_seqs,
                input.query.candidate_seqs,
            )
        };
        let (cleavage_profile, buffer_audit, boundary_cap_audit, cropped_buffer_audit) =
            evaluate_chain_mature_and_cropped_buffers(
                input.expressed_chain.as_polypeptide_slice(),
                input.query.intent,
                expressed_cleavage_opts,
                input.builtin_fusion,
                &stage3.structural_model,
                &stage3.soluble_core_crop,
                centroid_residues,
            );
        ChainNeffAndBufferState {
            homolog_count,
            neff,
            cleavage_profile,
            buffer_audit,
            boundary_cap_audit,
            cropped_buffer_audit,
        }
    }
}

struct ClampedSpBaseCrop {
    base_crop: SolubleCoreCropDto,
    cargo_cleavage_opts: CleavageEvalOptions,
    expressed_cleavage_opts: CleavageEvalOptions,
    pre_abstention_reason: Option<SolubleCropAbstentionReason>,
    rescued_tm_spans: Vec<ConstructSpan1>,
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

/// Minimum fractional 1-based start (`> 70%`) of a single retained C-terminal TM anchor eligible
/// for the `Secreted`-intent Type-I ectodomain orientation prior (`RW-4`, `INV-2`).
const TYPE1_CTERM_TM_START_PCT_MIN: usize = 70;
/// Von Heijne positive-inside flanking `K+R` window length (`15 aa`), matching `tm_3d_bayes.rs`.
const TYPE1_KR_FLANK_WINDOW_AA: usize = 15;
/// Calibrated Type-I secretory ectodomain N-out prior (`p = 0.95`) for `Secreted`-intent single
/// C-terminal TM anchors lacking a detected `>= 15 aa` signal peptide (`RW-4`, `INV-2`).
const TYPE1_SECRETED_CTERM_TM_SP_PRIOR: f32 = 0.95;

/// Counts flanking `K+R` residues and window length in the 15-aa von Heijne positive-inside
/// regions immediately N- and C-terminal to a single retained TM helix (`RW-4`, `INV-2`).
fn count_single_tm_flanking_kr(
    residues: &[Residue],
    tm_span: pvault_core::types::ConstructSpan1,
    sp_end0: usize,
) -> (
    pvault_core::biophysics::LoopEvidenceInput,
    pvault_core::biophysics::LoopEvidenceInput,
) {
    let n = residues.len();
    let tm_s0 = usize::from(tm_span.start_1based().saturating_sub(1)).min(n);
    let tm_e0 = usize::from(tm_span.end_1based()).min(n);
    let n_seg_start = sp_end0.min(tm_s0);
    let n_win_start = tm_s0
        .saturating_sub(TYPE1_KR_FLANK_WINDOW_AA)
        .max(n_seg_start);
    let kr_n = residues[n_win_start..tm_s0]
        .iter()
        .filter(|&&r| matches!(r, Residue::K | Residue::R))
        .count();
    let win_n = tm_s0 - n_win_start;

    let c_win_end = tm_e0.saturating_add(TYPE1_KR_FLANK_WINDOW_AA).min(n);
    let kr_c = residues[tm_e0..c_win_end]
        .iter()
        .filter(|&&r| matches!(r, Residue::K | Residue::R))
        .count();
    let win_c = c_win_end - tm_e0;

    (
        pvault_core::biophysics::LoopEvidenceInput {
            flanking_kr_count: u16::try_from(kr_n).unwrap_or(u16::MAX),
            flanking_window_len: u16::try_from(win_n).unwrap_or(u16::MAX),
        },
        pvault_core::biophysics::LoopEvidenceInput {
            flanking_kr_count: u16::try_from(kr_c).unwrap_or(u16::MAX),
            flanking_window_len: u16::try_from(win_c).unwrap_or(u16::MAX),
        },
    )
}

/// Cohesive input context for [`apply_secreted_type1_cterm_tm_orientation`] (`RW-4`, `INV-2`).
pub(crate) struct Type1SecretedOrientationInput<'a> {
    pub(crate) intent: ConstructCompartmentIntent,
    pub(crate) resolved_sp: ResolvedSignalPeptide,
    pub(crate) cargo_residues: &'a [Residue],
    pub(crate) cargo_sp_end0: usize,
    pub(crate) topology_spans: &'a [pvault_core::biophysics::TopologySpanDto],
    pub(crate) rescued_tm_spans: &'a [ConstructSpan1],
}

/// Applies the monotone `Secreted`-intent Type-I C-terminal TM orientation prior (`RW-4`, `INV-2`)
/// via canonical [`pvault_core::biophysics::fuse_tm_helix_and_loop_sidedness`], leaving `Membrane`
/// and `Cytosolic` intents, `SignalP-HMM min_len = 15`, and `kr_n > kr_c` orientations untouched.
pub(crate) fn apply_secreted_type1_cterm_tm_orientation(
    spec: &Type1SecretedOrientationInput<'_>,
    base_loops: Vec<pvault_core::biophysics::LoopSidednessPosterior>,
    base_n_term_topo: MembraneNTermTopology,
) -> (
    Vec<pvault_core::biophysics::LoopSidednessPosterior>,
    MembraneNTermTopology,
) {
    use pvault_core::biophysics::{
        BayesianDecisionTier, DecisionCostProfile, TailAnchoredPrior, Tm3dSlabEvidence,
        TmHelixDomainContext, TmHelixEvidenceInput, TmInsertionContext, TmTopologyFusionInput,
        fuse_tm_helix_and_loop_sidedness,
    };

    if spec.intent != ConstructCompartmentIntent::Secreted || spec.resolved_sp.is_active() {
        return (base_loops, base_n_term_topo);
    }
    let seq_len = spec.cargo_residues.len();
    if seq_len == 0 {
        return (base_loops, base_n_term_topo);
    }
    let mut single_tm: Option<pvault_core::biophysics::TopologySpanDto> = None;
    for &sp in spec.topology_spans {
        if sp.kind == TopologySpanKind::TransmembraneHelix {
            if single_tm.is_some() {
                return (base_loops, base_n_term_topo);
            }
            single_tm = Some(sp);
        }
    }
    let Some(tm) = single_tm else {
        return (base_loops, base_n_term_topo);
    };
    if usize::from(tm.span.start_1based()).saturating_mul(100)
        <= seq_len.saturating_mul(TYPE1_CTERM_TM_START_PCT_MIN)
    {
        return (base_loops, base_n_term_topo);
    }
    let (loop_n, loop_c) =
        count_single_tm_flanking_kr(spec.cargo_residues, tm.span, spec.cargo_sp_end0);
    // Allow C-terminal cytosolic tails (<= 60 aa) whose proximal 15-aa flank is occupied by a
    // juxtamembrane S-palmitoylation Cys cluster (e.g., viral Type-I spikes like SARS-CoV-2
    // P0DTC2: N-15 K+R=2, C-15 K+R=1, full 37-aa C-tail K+R=4) to satisfy the K+R tie/surplus
    // check while still preserving true Type-IV tail-anchored negatives where the full tail has
    // fewer K+R than the N-terminal flank.
    let tm_e0 = usize::from(tm.span.end_1based()).min(seq_len);
    let c_tail_end = tm_e0.saturating_add(60).min(seq_len);
    let c_tail_kr = u16::try_from(
        spec.cargo_residues[tm_e0..c_tail_end]
            .iter()
            .filter(|&&r| matches!(r, Residue::K | Residue::R))
            .count(),
    )
    .unwrap_or(u16::MAX);
    if loop_c.flanking_kr_count < loop_n.flanking_kr_count && c_tail_kr < loop_n.flanking_kr_count {
        return (base_loops, base_n_term_topo);
    }
    let slab_3d = if spec.rescued_tm_spans.contains(&tm.span) {
        Tm3dSlabEvidence::CorroboratedByBundleSlab
    } else {
        Tm3dSlabEvidence::Unmodeled
    };
    let helix_input = [TmHelixEvidenceInput {
        hessa_dg_kcal: (-tm.peak_score).min(0.0),
        domain_context: TmHelixDomainContext::None,
        slab_3d,
        insertion_context: TmInsertionContext::Standalone,
    }];
    let loops_input = [loop_n, loop_c];
    let override_fusion = fuse_tm_helix_and_loop_sidedness(&TmTopologyFusionInput {
        helices: &helix_input,
        loops: &loops_input,
        sp_posterior: TYPE1_SECRETED_CTERM_TM_SP_PRIOR,
        tail_anchored_prior: TailAnchoredPrior::None,
        cost_profile: DecisionCostProfile::HighFpCostWarningOrCrop,
    });
    let base_l0_llr = base_loops.first().map_or(f32::NEG_INFINITY, |l| l.log_odds);
    let override_l0_llr = override_fusion
        .loops
        .first()
        .map_or(f32::NEG_INFINITY, |l| l.log_odds);
    if override_l0_llr < base_l0_llr {
        return (base_loops, base_n_term_topo);
    }
    let n_term_topo = match override_fusion.loops.first().map(|l| l.tier) {
        Some(BayesianDecisionTier::ConfidentPositive) => {
            MembraneNTermTopology::LumenalOrPeriplasmicOutside
        }
        Some(BayesianDecisionTier::ConfidentNegative) => MembraneNTermTopology::CytosolicInside,
        _ => MembraneNTermTopology::Indeterminate,
    };
    (override_fusion.loops, n_term_topo)
}

fn evaluate_loop_sidedness_for_chain(
    input: &SingleChainAuditInput<'_>,
    frame: CargoToExpressedFrame,
    topology_spans: &[pvault_core::biophysics::TopologySpanDto],
    rescued_tm_spans: &[ConstructSpan1],
    resolved_sp: ResolvedSignalPeptide,
) -> (
    Vec<pvault_core::biophysics::LoopSidednessPosterior>,
    MembraneNTermTopology,
) {
    let cargo_sp_end0 = compute_cargo_local_sp_end0(frame, resolved_sp, input.chain.residues.len());
    let (base_loops, base_n_term_topo) =
        spine::evaluate_chain_tm_loop_sidedness_posteriors(&spine::ChainLoopSidednessInput {
            cargo_slice: input.chain.as_polypeptide_slice(),
            expressed_slice: input.expressed_chain.as_polypeptide_slice(),
            topology_spans,
            rescued_tm_spans,
            resolved_sp,
            expressed_sp_override: SignalPeptideOverride::Predicted,
            cargo_sp_end0,
            spine: input.spine,
        });
    apply_secreted_type1_cterm_tm_orientation(
        &Type1SecretedOrientationInput {
            intent: input.query.intent,
            resolved_sp,
            cargo_residues: &input.chain.residues,
            cargo_sp_end0,
            topology_spans,
            rescued_tm_spans,
        },
        base_loops,
        base_n_term_topo,
    )
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    fn resolve_clamped_sp_cleavage_and_base_crop(
        self,
        input: &SingleChainAuditInput<'_>,
        (frame, suppress_native_c_tag): (CargoToExpressedFrame, bool),
        domain_arch: &ChainDomainArchitecture<'_>,
        compartment_hints: &[String],
        resolved_sp: &mut ResolvedSignalPeptide,
        bio: &mut BiophysicsSummaryDto,
    ) -> ClampedSpBaseCrop {
        let pre_domak_pdom = domain_arch.pre_domak_pdom();
        let spine = input.spine;
        let cargo_slice = input.chain.as_polypeptide_slice();

        let clamp_outcome =
            if pvault_core::biophysics::detect_canonical_expression_leader_with_core(
                cargo_slice.residues(),
            )
            .is_some()
            {
                super::crop_3d::PredictedSpClampOutcome::Unchanged
            } else {
                evaluate_chain_predicted_sp_clamp(
                    frame,
                    *resolved_sp,
                    cargo_slice.len(),
                    pre_domak_pdom,
                    spine,
                )
            };
        let clamp_policy = match clamp_outcome {
            super::crop_3d::PredictedSpClampOutcome::Unchanged => PredictedSpClampPolicy::Unclamped,
            super::crop_3d::PredictedSpClampOutcome::Clamped {
                new_cleavage_pos, ..
            } => PredictedSpClampPolicy::MaxCleavageEnd(new_cleavage_pos.as_nonzero()),
            super::crop_3d::PredictedSpClampOutcome::RetractedBelowMinLength { .. } => {
                bio.has_signal_peptide = false;
                *resolved_sp = ResolvedSignalPeptide::Absent;
                PredictedSpClampPolicy::Retracted
            }
        };
        let (cargo_cleavage_opts, expressed_cleavage_opts) =
            build_cargo_and_expressed_cleavage_options(
                input,
                clamp_policy,
                suppress_native_c_tag,
                domain_arch,
            );
        let initial_crop_sp_override = if matches!(
            clamp_outcome,
            super::crop_3d::PredictedSpClampOutcome::RetractedBelowMinLength { .. }
        ) {
            SignalPeptideOverride::curated_flag(false)
        } else {
            SignalPeptideOverride::Predicted
        };
        let init_res = self.resolve_initial_crop_and_tm_refutation(
            &spine::InitialCropTmSpec {
                construct_slice: cargo_slice,
                intent: input.query.intent,
                effective_sp_override: initial_crop_sp_override,
                top_hit: input.cluster_hits.first(),
                pre_domak_pdom,
                compartment_hints,
                spine,
            },
            bio,
        );
        let mut base_crop = init_res.crop;
        super::crop_3d::apply_predicted_sp_clamp_to_crop(
            &mut base_crop,
            clamp_outcome,
            cargo_slice,
        );
        reconcile_clamped_sp_outcome(clamp_outcome, frame, &base_crop, resolved_sp, bio);
        ClampedSpBaseCrop {
            base_crop,
            cargo_cleavage_opts,
            expressed_cleavage_opts,
            pre_abstention_reason: init_res.pre_abstention_reason,
            rescued_tm_spans: init_res.rescued_tm_spans,
        }
    }
}

fn experimental_3d_starts_after_sp(
    spine: &PrecomputedChainSpine,
    cleavage_pos: pvault_core::types::ConstructPos1,
    cargo_len: usize,
) -> bool {
    let Some(p3d_ctx) = spine.pre_resolved_3d.as_deref() else {
        return false;
    };
    if !p3d_ctx
        .resolved_3d
        .structure_source
        .is_some_and(pvault_core::types::StructureSource::is_experimental)
    {
        return false;
    }
    let Some(proj) = spine.core.projection.as_ref() else {
        return false;
    };
    let sp_end0 = usize::from(cleavage_pos.get()).min(cargo_len);
    for q0 in 0..sp_end0 {
        if proj.construct_to_atom_usize(q0).is_some() {
            return false;
        }
    }
    let mut downstream_modeled = 0usize;
    for q0 in sp_end0..cargo_len {
        if proj.construct_to_atom_usize(q0).is_some() {
            downstream_modeled += 1;
            if downstream_modeled >= 40 {
                return true;
            }
        }
    }
    false
}

/// INV-W1B-SP-CLAMP-1 & INV-P3B-HONEST-1D-SP-NO-OVERRIDE-2: clamps predicted SP strictly upstream
/// against homology-projected `.pdom` domain starts (`PdomSpanOrigin::HomologyProjected`) and 3D
/// structural disulfides, while excluding pre-protein Pfam HMMs (e.g. Somatotropin `PF00103`
/// starting at residue 9 on hGH `P01241`) when an experimental 3D structure models `>= 40`
/// downstream residues strictly after `cleavage_pos` with `1..=cleavage_pos` unmodeled.
/// Exact-sequence `ReviewedExactReferenceFallback` spans are excluded so exact WT sequences and
/// mature-core 1-distant mutants obey identical SP clamping.
fn evaluate_chain_predicted_sp_clamp(
    frame: CargoToExpressedFrame,
    resolved_sp: ResolvedSignalPeptide,
    cargo_len: usize,
    pre_domak_pdom: &PreDomakPdomResult,
    spine: &PrecomputedChainSpine,
) -> super::crop_3d::PredictedSpClampOutcome {
    if frame.is_shifted() {
        return super::crop_3d::PredictedSpClampOutcome::Unchanged;
    }
    let ResolvedSignalPeptide::Active { cleavage_pos } = resolved_sp else {
        return super::crop_3d::PredictedSpClampOutcome::Unchanged;
    };
    let pdom_spans: &[LabeledDomainSpan] = match pre_domak_pdom.origin {
        PdomSpanOrigin::HomologyProjected => &pre_domak_pdom.spans,
        PdomSpanOrigin::ReviewedExactReferenceFallback => &[],
    };
    let len_u16 = u16::try_from(cargo_len).unwrap_or(u16::MAX);
    if experimental_3d_starts_after_sp(spine, cleavage_pos, cargo_len) {
        let filtered: Vec<LabeledDomainSpan> = pdom_spans
            .iter()
            .filter(|dom| {
                !(dom.span.start_1based() <= 15 && dom.span.start_1based() < cleavage_pos.get())
            })
            .cloned()
            .collect();
        super::crop_3d::evaluate_predicted_sp_clamp(
            cleavage_pos,
            len_u16,
            &filtered,
            &spine.core.anchors,
        )
    } else {
        super::crop_3d::evaluate_predicted_sp_clamp(
            cleavage_pos,
            len_u16,
            pdom_spans,
            &spine.core.anchors,
        )
    }
}

fn reconcile_clamped_sp_outcome(
    clamp_outcome: super::crop_3d::PredictedSpClampOutcome,
    frame: CargoToExpressedFrame,
    base_crop: &SolubleCoreCropDto,
    resolved_sp: &mut ResolvedSignalPeptide,
    bio: &mut BiophysicsSummaryDto,
) {
    match clamp_outcome {
        super::crop_3d::PredictedSpClampOutcome::RetractedBelowMinLength { .. } => {
            bio.has_signal_peptide = false;
            *resolved_sp = ResolvedSignalPeptide::Absent;
        }
        super::crop_3d::PredictedSpClampOutcome::Clamped {
            new_cleavage_pos, ..
        } => {
            bio.has_signal_peptide = true;
            *resolved_sp = ResolvedSignalPeptide::Active {
                cleavage_pos: new_cleavage_pos,
            };
        }
        super::crop_3d::PredictedSpClampOutcome::Unchanged => {
            if !frame.is_shifted() {
                if base_crop.signal_peptide_cleavage_pos.is_some() {
                    bio.has_signal_peptide = true;
                }
                *resolved_sp =
                    ResolvedSignalPeptide::from_cleavage_pos(base_crop.signal_peptide_cleavage_pos);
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
        let domain_arch = self.build_chain_domain_architecture(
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
        let expressed_sp_ctx = frame.is_shifted().then(|| {
            extract_expressed_sp_context(expressed_poly.as_slice(), &input.chain.residues, frame)
        });
        let (domain_arch, annotations, raw_cofactor_hints, mut resolved_sp, mut bio) =
            self.resolve_chain_stage2_architecture_and_sp(input, expressed_sp_ctx.as_ref());
        let top_hit = input.cluster_hits.first();
        let suppress_native_c_tag = self.should_suppress_native_c_tag(input, top_hit);
        let ClampedSpBaseCrop {
            base_crop,
            cargo_cleavage_opts,
            expressed_cleavage_opts,
            pre_abstention_reason,
            rescued_tm_spans,
        } = self.resolve_clamped_sp_cleavage_and_base_crop(
            input,
            (frame, suppress_native_c_tag),
            &domain_arch,
            &annotations.compartment_hints,
            &mut resolved_sp,
            &mut bio,
        );
        // Single canonical Stage 1 cargo-frame cleavage evaluation (`INV-W3-CLEAVAGE-CROP-SSOT-6`)
        // shared read-only by Stage 2 fitness/cover, Stage 3.2 crop_3d, Stage 3.3 surface/cys,
        // and bifurcated Stage 4 cargo phase.
        let cargo_cleavage_profile =
            pvault_core::biophysics::evaluate_cleavage_and_mature_profile_with_options(
                input.chain.as_polypeptide_slice(),
                input.query.intent,
                cargo_cleavage_opts,
            );
        let (_, raw_membrane_n_term_topology) = evaluate_loop_sidedness_for_chain(
            input,
            frame,
            &base_crop.topology_spans,
            &rescued_tm_spans,
            resolved_sp,
        );
        (
            ChainBiologyStage1 {
                frame,
                expressed_sp_ctx,
                resolved_sp,
                bio,
                domain_arch,
                cargo_cleavage_opts,
                expressed_cleavage_opts,
                cargo_cleavage_profile,
                base_crop,
                pre_abstention_reason,
                rescued_tm_spans,
                raw_membrane_n_term_topology,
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

        // Shared per-chain MPNN cache initialized once with `.p3d` BioAssembly 1 reader and
        // monomer exogenous-partner filter (`RM-162`/`RM-164`/`RM-165`,
        // `INV-3D-MONOMER-EXOGENOUS-GUARD-1`).
        let partner_filter = if input.stoichiometry.is_multimer() {
            pvault_query::service::structure3d::AssemblyPartnerFilter::IncludeAllAssembly1Partners
        } else {
            pvault_query::service::structure3d::AssemblyPartnerFilter::ExcludeCrossSpeciesPartners
        };
        let mut mpnn_cache = mpnn::ChainMpnnCache::with_p3d_and_policy(
            self.0.structure_vault().cloned(),
            self.active_taxonomy_arc(),
            partner_filter,
        );

        // Stage 2: unified `0..=N` homology, `ResolvedClusterAnchor` SSOT, clade conservation
        // (`RW-12` `neff` SSOT), & fitness.
        let stage2 =
            self.evaluate_chain_homology_stage2(input, &stage1, stage1_meta, &mut mpnn_cache);

        // Stage 3: reordered 3.1 Admission + Holo + `.pdom` Backfill + `resolved_3d_mask` ->
        // 3.2 4-Layer 3D Cropping -> 3.3 Unified `0..=N` Surface, Cys & PROSS/SERp Rescue (`RW-6`).
        let stage3 = self.evaluate_chain_structure_stage3(input, &stage1, &stage2, &mut mpnn_cache);

        // Stage 4: frame rebasing, expressed buffers, motifs, orthologs, & diagnostics adapter.
        self.finalize_single_chain_stage4(input, stage1, stage2, stage3, mpnn_cache)
    }
}

/// Resolves de novo 1D upstream signal-peptide state and summary biophysics strictly from
/// sequence physics (`INV-P3B-HONEST-1D-SP-NO-OVERRIDE-2`: no silent Swiss-Prot curated SP or
/// cytoplasmic N-terminal suppression overrides).
fn resolve_upstream_signal_peptide_and_bio(
    input: &SingleChainAuditInput<'_>,
    expressed_sp_ctx: Option<&ExpressedSpContext>,
) -> (ResolvedSignalPeptide, BiophysicsSummaryDto) {
    let cargo_slice = input.chain.as_polypeptide_slice();
    let spine = input.spine;
    let raw_bio = BiophysicsSummaryDto::from_polypeptide_with_sp_override(
        cargo_slice,
        SignalPeptideOverride::Predicted,
    );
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
            )
    }

    fn has_conserved_native_cterm_epea(
        self,
        cargo_residues: &[Residue],
        top_hit: Option<&TransitiveClusterHit>,
        forced_cid: Option<ClusterId>,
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
        let reader = self.reader();
        if let Some(meta) = reader.cluster_meta(cid)
            && let Some(centroid_sid) = SeqId::new(meta.first_seq_id)
            && let Ok(centroid_seq) = reader.decode_sequence(centroid_sid)
            && frames::is_flush_conserved_cterm_epea(cargo_residues, &centroid_seq)
        {
            return true;
        }
        let range = reader.index_view().cluster_seq_id_range(cid);
        let mut cluster_cache = None;
        let mut scratch = Vec::new();
        let mut decoded = 0usize;
        let mut flush_matches = 0usize;
        for raw_sid in range.take(16) {
            let Some(sid) = SeqId::new(raw_sid) else {
                continue;
            };
            if reader
                .decode_sequence_with_cluster_cache(sid, &mut cluster_cache, &mut scratch)
                .is_err()
            {
                continue;
            }
            decoded += 1;
            if frames::is_flush_conserved_cterm_epea(cargo_residues, &scratch) {
                flush_matches += 1;
            }
        }
        decoded >= 2 && flush_matches >= 2 && flush_matches.saturating_mul(2) >= decoded
    }
}

struct RebasedFusionDomains {
    domains_and_linkers: super::linkers_orthologs::ChainDomainsAndLinkers,
    motifs: motifs::PartitionedChainMotifs,
    backup_orthologs: Vec<OrthologBackupDto>,
    ortholog_ctx: OrthologComplexContext,
    ig_class: IgBiologyClass,
}

enum BifurcatedDomainsState {
    PendingNonFusion,
    RebasedFusion(Box<RebasedFusionDomains>),
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    fn evaluate_and_rebase_bifurcated_cargo_phase(
        self,
        input: &SingleChainAuditInput<'_>,
        stage1: &mut ChainBiologyStage1<'_>,
        stage2: &mut ChainHomologyStage2,
        stage3: &mut ChainStructureStage3,
        (raw_membrane_n_term_topology, loop_sidedness_posteriors): (
            MembraneNTermTopology,
            &[pvault_core::biophysics::LoopSidednessPosterior],
        ),
    ) -> BifurcatedDomainsState {
        if !stage1.frame.is_bifurcated() {
            return BifurcatedDomainsState::PendingNonFusion;
        }
        let mut cargo_bio_for_motifs = stage1.bio;
        cargo_bio_for_motifs.has_signal_peptide = stage1.resolved_sp.is_active();
        let final_pdom = std::mem::take(&mut stage3.final_pdom);
        let raw_cofactor_hints = stage2.take_raw_cofactor_hints();
        let (mut domains_and_linkers, mut motifs, ig_class) =
            Self::evaluate_chain_domains_and_motifs(
                input,
                &cargo_bio_for_motifs,
                (&stage3.soluble_core_crop, &stage1.cargo_cleavage_profile),
                (stage2, stage3),
                (raw_membrane_n_term_topology, loop_sidedness_posteriors),
                final_pdom,
                raw_cofactor_hints,
            );
        let cargo_sp_len = stage3
            .soluble_core_crop
            .signal_peptide_cleavage_pos
            .map_or(0u32, |p| u32::from(p.get()));
        let cargo_mature_len = u32::try_from(input.chain.residues.len())
            .unwrap_or(u32::MAX)
            .saturating_sub(cargo_sp_len);
        let (backup_orthologs, ortholog_ctx) = self.resolve_chain_backup_orthologs_and_ctx(
            input,
            &stage2.anchor,
            &stage1.bio,
            cargo_mature_len,
            ig_class,
            domains_and_linkers
                .pdom_summary
                .has_outer_membrane_beta_barrel(),
        );

        // Phase B: total cargo-to-expressed coordinate rebasing + expressed SP injection.
        stage1.frame.rebase_cargo_crop_to_cloneable(
            &mut stage3.soluble_core_crop,
            stage1.expressed_sp_ctx.as_ref(),
            &input.expressed_chain.residues,
            input.builtin_fusion,
        );
        stage1
            .frame
            .rebase_crop_abstention_reason(&mut stage3.crop_abstention_reason);
        stage1.frame.rebase_stage2_and_stage3(stage2, stage3);
        stage1
            .frame
            .rebase_domains_and_linkers(&mut domains_and_linkers);
        stage1.frame.rebase_motifs(&mut motifs);
        BifurcatedDomainsState::RebasedFusion(Box::new(RebasedFusionDomains {
            domains_and_linkers,
            motifs,
            backup_orthologs,
            ortholog_ctx,
            ig_class,
        }))
    }

    fn resolve_domains_motifs_and_orthologs_phase_c(
        self,
        domains_state: BifurcatedDomainsState,
        input: &SingleChainAuditInput<'_>,
        stage1: &ChainBiologyStage1<'_>,
        (stage2, stage3): (&mut ChainHomologyStage2, &mut ChainStructureStage3),
        cleavage_profile: &CleavageMatureProfileDto,
        (raw_membrane_n_term_topology, loop_sidedness_posteriors): (
            MembraneNTermTopology,
            &[pvault_core::biophysics::LoopSidednessPosterior],
        ),
    ) -> (
        super::linkers_orthologs::ChainDomainsAndLinkers,
        motifs::PartitionedChainMotifs,
        Vec<OrthologBackupDto>,
        OrthologComplexContext,
        IgBiologyClass,
    ) {
        match domains_state {
            BifurcatedDomainsState::RebasedFusion(rebased) => {
                let RebasedFusionDomains {
                    mut domains_and_linkers,
                    motifs,
                    backup_orthologs,
                    ortholog_ctx,
                    ig_class,
                } = *rebased;
                if let Some(core) = cleavage_profile.target_core_span {
                    domains_and_linkers.inter_domain_linkers.retain(|lnk| {
                        lnk.span.start_1based() >= core.start_1based()
                            && lnk.span.end_1based() <= core.end_1based()
                    });
                }
                (
                    domains_and_linkers,
                    motifs,
                    backup_orthologs,
                    ortholog_ctx,
                    ig_class,
                )
            }
            BifurcatedDomainsState::PendingNonFusion => {
                let final_pdom = std::mem::take(&mut stage3.final_pdom);
                let raw_cofactor_hints = stage2.take_raw_cofactor_hints();
                let (dl, m, ig_class) = Self::evaluate_chain_domains_and_motifs(
                    input,
                    &stage1.bio,
                    (&stage3.soluble_core_crop, cleavage_profile),
                    (stage2, stage3),
                    (raw_membrane_n_term_topology, loop_sidedness_posteriors),
                    final_pdom,
                    raw_cofactor_hints,
                );
                let sp_len = stage3
                    .soluble_core_crop
                    .signal_peptide_cleavage_pos
                    .map_or(0u32, |p| u32::from(p.get()));
                let q_mature_len = if cleavage_profile.mature_len > 0 {
                    let mat_len = u32::from(cleavage_profile.mature_len);
                    let mat_start = cleavage_profile
                        .mature_span
                        .map_or(1u32, |s| u32::from(s.start_1based()));
                    if sp_len > 0 && mat_start == 1 {
                        mat_len.saturating_sub(sp_len)
                    } else {
                        mat_len
                    }
                } else {
                    u32::try_from(input.chain.residues.len())
                        .unwrap_or(u32::MAX)
                        .saturating_sub(sp_len)
                };
                let (orths, octx) = self.resolve_chain_backup_orthologs_and_ctx(
                    input,
                    &stage2.anchor,
                    &stage1.bio,
                    q_mature_len,
                    ig_class,
                    dl.pdom_summary.has_outer_membrane_beta_barrel(),
                );
                (dl, m, orths, octx, ig_class)
            }
        }
    }

    fn finalize_single_chain_stage4(
        self,
        input: &SingleChainAuditInput<'_>,
        mut stage1: ChainBiologyStage1<'_>,
        mut stage2: ChainHomologyStage2,
        mut stage3: ChainStructureStage3,
        mpnn_cache: mpnn::ChainMpnnCache,
    ) -> SingleChainAuditOutput {
        let target_cid = input
            .cluster_pin
            .cluster_id()
            .or_else(|| stage2.annotations().cluster_id.and_then(ClusterId::new));
        let (loop_sidedness_posteriors, raw_membrane_n_term_topology) =
            evaluate_loop_sidedness_for_chain(
                input,
                stage1.frame,
                &stage3.soluble_core_crop.topology_spans,
                &stage1.rescued_tm_spans,
                stage1.resolved_sp,
            );
        let pre_rebase_tm_posterior = spine::evaluate_strongest_retained_tm_helix_posterior(
            &input.chain.residues,
            &stage3.soluble_core_crop.topology_spans,
            &stage1.rescued_tm_spans,
            &stage3.final_pdom,
            input.spine,
        );
        let domains_state = self.evaluate_and_rebase_bifurcated_cargo_phase(
            input,
            &mut stage1,
            &mut stage2,
            &mut stage3,
            (raw_membrane_n_term_topology, &loop_sidedness_posteriors),
        );

        stage1.bio.longest_idr = stage3.soluble_core_crop.max_idr_span_len();
        reconcile_rebased_expressed_sp(
            stage1.expressed_sp_ctx.as_ref(),
            &stage3.soluble_core_crop,
            &mut stage1.bio,
            &mut stage1.resolved_sp,
        );
        let sp_vs_tm1_posterior =
            resolve_probabilistic_sp_vs_tm1_evidence(input, stage1.resolved_sp);
        let bayesian_evidence = ChainBayesianEvidence {
            sp_vs_tm1: sp_vs_tm1_posterior,
            strongest_tm_helix: (stage1.bio.tm_helices > 0)
                .then_some(pre_rebase_tm_posterior)
                .flatten(),
        };
        let mut buf_state = self.evaluate_chain_neff_and_buffer_state(
            input,
            target_cid,
            stage1.expressed_cleavage_opts,
            &stage2,
            &stage3,
        );
        sync_rebased_sp_tag_into_cleavage(
            stage1.resolved_sp,
            &stage3.soluble_core_crop,
            &mut buf_state.cleavage_profile,
        );
        let hoisted = stage2.take_hoisted_tuple();
        let centroid_residues = hoisted
            .as_ref()
            .map(|(_, _, h)| h.centroid_residues.as_slice());
        let (centroid_termini, matched_member_ref) =
            self.resolve_intact_vault_reference_member(stage2.annotations(), centroid_residues);
        let (domains_and_linkers, motifs, backup_orthologs, ortholog_ctx, ig_class) = self
            .resolve_domains_motifs_and_orthologs_phase_c(
                domains_state,
                input,
                &stage1,
                (&mut stage2, &mut stage3),
                &buf_state.cleavage_profile,
                (raw_membrane_n_term_topology, &loop_sidedness_posteriors),
            );
        let taxonomic_kingdom = self.resolve_chain_taxonomic_kingdom(input, stage2.annotations());
        let authoritative_kingdom =
            self.resolve_authoritative_pvtax_kingdom(input, stage2.annotations());
        assemble_stage4_chain_output(
            input,
            &stage1,
            stage2,
            stage3,
            Stage4ResolvedBundle {
                buf_state,
                bayesian_evidence,
                raw_membrane_n_term_topology,
                mpnn_cache,
                hoisted,
                centroid_termini,
                matched_member_ref,
                domains_and_linkers,
                motifs,
                backup_orthologs,
                ortholog_ctx,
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
    mpnn_cache: mpnn::ChainMpnnCache,
    hoisted: Option<HoistedEpistasisTuple>,
    centroid_termini: pvault_core::types::SequenceTermini,
    matched_member_ref: Option<(Vec<Residue>, pvault_core::types::SequenceTermini)>,
    domains_and_linkers: super::linkers_orthologs::ChainDomainsAndLinkers,
    motifs: motifs::PartitionedChainMotifs,
    backup_orthologs: Vec<OrthologBackupDto>,
    ortholog_ctx: OrthologComplexContext,
    ig_class: IgBiologyClass,
    taxonomic_kingdom: biology::TaxonomicKingdom,
    authoritative_kingdom: biology::TaxonomicKingdom,
}

fn finalize_stage4_biology_and_cofactor_gates(
    input: &SingleChainAuditInput<'_>,
    stage1: &ChainBiologyStage1<'_>,
    stage2: &mut ChainHomologyStage2,
    stage3: &mut ChainStructureStage3,
    bundle: &mut Stage4ResolvedBundle,
) -> (ChainBiologyClass, bool) {
    let pdom_summary = bundle.domains_and_linkers.pdom_summary;
    let has_omp_beta_barrel_3d = input.spine.core.membrane_slabs_3d.has_omp_beta_barrel_3d;
    if (pdom_summary.has_outer_membrane_beta_barrel() || has_omp_beta_barrel_3d)
        && stage1.bio.tm_helices == 0
    {
        push_outer_membrane_hint_if_absent(&mut stage2.annotations_mut().compartment_hints);
    }
    let compartment_flags =
        biology::CompartmentHintFlags::from_hint_strings(&stage2.annotations().compartment_hints);
    let cys_count = u16::try_from(
        input
            .chain
            .residues
            .iter()
            .filter(|&&r| r == Residue::C)
            .count(),
    )
    .unwrap_or(u16::MAX);
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Shannon entropy over 26 residues is in [0.0, log2(26) ~= 4.70], exact in f32 within 1e-6"
    )]
    let shannon_bits = (!input.chain.residues.is_empty())
        .then(|| frames::shannon_sequence_entropy_bits(&input.chain.residues) as f32);
    let mut complexity = biology::SequenceComplexityClass::classify(
        input.chain.residues.len(),
        cys_count,
        None,
        shannon_bits,
    );
    // P2-1 (`INV-4`): extend LOW_COMPLEXITY_HOMOPOLYMER to domainless 0-3D periodic synthetic
    // tandem repeats (`unit 2..=8 aa`, `>= 20 aa`, exact interval-union `>= 80%`), clamping
    // milli-bits strictly to `>= 501` so it stays disjoint from `biology.rs` (`<= 500`).
    if complexity.is_normal()
        && bundle.domains_and_linkers.domains.is_empty()
        && stage3.structural_model.surface_audit.is_none()
        && detect_periodic_tandem_repeat(&input.chain.residues).is_some()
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
    let biology = ChainBiologyClass {
        topology: ChainTopologyClass::classify(&biology::ChainTopologyClassifyInput {
            tm_helices: stage1.bio.tm_helices,
            coiled_coils: stage1.bio.coiled_coils,
            residues: &input.chain.residues,
            has_omp_beta_barrel_pdom: pdom_summary.has_outer_membrane_beta_barrel(),
            has_omp_beta_barrel_3d,
            compartment_flags,
        }),
        signal_peptide: stage1.resolved_sp,
        ig_class: bundle.ig_class,
        compartment_flags,
        complexity,
        authoritative_kingdom: bundle.authoritative_kingdom,
        taxonomic_kingdom: bundle.taxonomic_kingdom,
    };
    let cleared_cofactor_pocket_mask = apply_pure_antibody_substrate_gate(
        biology,
        stage1.bio.tm_helices,
        pdom_summary,
        &mut bundle.motifs.cofactors,
        &mut stage3.structural_model,
    );
    reconcile_3d_redox_free_dithiol_motifs(
        &mut bundle.motifs.liability_motifs,
        &stage3.structural_model.redox_occupied_cys_1based,
    );
    (biology, cleared_cofactor_pocket_mask)
}

fn evaluate_stage4_organelle_targeting(
    input: &SingleChainAuditInput<'_>,
    stage1: &ChainBiologyStage1<'_>,
    stage3: &ChainStructureStage3,
    biology: ChainBiologyClass,
    cleavage_profile: &CleavageMatureProfileDto,
    domains: &[ConstructDomainSpanDto],
    taxonomic_kingdom: biology::TaxonomicKingdom,
) -> organelle::OrganelleTargetingAudit {
    organelle::evaluate_corroborated_organelle_targeting(&organelle::OrganelleEvalInput {
        chain_kind: input.chain_kind,
        expressed_residues: &input.expressed_chain.residues,
        intent: input.query.intent,
        effective_host: input.query.policy().effective_host,
        biology,
        cleavage_profile,
        builtin_fusion: input.builtin_fusion,
        frame: stage1.frame,
        structural_model: &stage3.structural_model,
        spine_projection: input.spine.core.projection.as_ref(),
        afdb_disorder_track: input.spine.core.afdb_disorder_track.as_ref(),
        secondary_experimental_ref: input.spine.secondary_experimental_ref.as_ref(),
        domains,
        taxonomic_kingdom,
    })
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
        | FitnessEvalOutcome::AbstainedUnanchoredOrtholog { .. }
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

fn assemble_stage4_chain_output(
    input: &SingleChainAuditInput<'_>,
    stage1: &ChainBiologyStage1<'_>,
    mut stage2: ChainHomologyStage2,
    mut stage3: ChainStructureStage3,
    mut bundle: Stage4ResolvedBundle,
) -> SingleChainAuditOutput {
    finalize_explicit_parent_mismatch_outcome(input, &mut stage2.fitness_outcome);
    let (biology, cleared_cofactor_pocket_mask) = finalize_stage4_biology_and_cofactor_gates(
        input,
        stage1,
        &mut stage2,
        &mut stage3,
        &mut bundle,
    );
    let centroid_residues = bundle
        .hoisted
        .as_ref()
        .map(|(_, _, h)| h.centroid_residues.as_slice());
    let primary_3d = stage3.structural_model.primary_template();
    let site_track = std::mem::take(&mut stage3.structural_model.site_track);
    let (epistasis_gating_mode, epistasis) = project_chain_epistasis_for_frame(
        bundle.hoisted.as_ref(),
        input.query.include_epistasis,
        stage1.frame.is_bifurcated(),
        input.builtin_fusion,
    );
    let (cofactor_pocket_mask, expressed_cofactor_pocket_mask) = resolve_expressed_cofactor_masks(
        input,
        stage1.frame,
        &stage3.structural_model,
        cleared_cofactor_pocket_mask,
    );
    let domains = bundle.domains_and_linkers.domains;
    let linker_eval = LinkerEvalOutcome::from_domains_and_linkers(
        &domains,
        bundle.domains_and_linkers.inter_domain_linkers,
    );
    let organelle_audit = evaluate_stage4_organelle_targeting(
        input,
        stage1,
        &stage3,
        biology,
        &bundle.buf_state.cleavage_profile,
        &domains,
        bundle.taxonomic_kingdom,
    );
    let annotations = stage2.take_annotations();
    let (dto, summary, diagnostics) = assemble_and_finalize_chain_viability(
        ChainViabilityBuildParts {
            input,
            bio: &stage1.bio,
            annotations,
            neff: bundle.buf_state.neff,
            homolog_count: bundle.buf_state.homolog_count,
            liability_motifs: bundle.motifs.liability_motifs,
            cofactors: bundle.motifs.cofactors,
            backup_orthologs: bundle.backup_orthologs,
            ortholog_ctx: bundle.ortholog_ctx,
            cleavage_profile: bundle.buf_state.cleavage_profile,
            buffer_audit: bundle.buf_state.buffer_audit,
            cropped_buffer_audit: bundle.buf_state.cropped_buffer_audit,
            boundary_cap_audit: bundle.buf_state.boundary_cap_audit,
            centroid_residues,
            intact_vault_ref: select_intact_vault_ref(
                centroid_residues,
                bundle.centroid_termini,
                bundle.matched_member_ref.as_ref(),
            ),
            domains,
            template_mutations: bundle.domains_and_linkers.template_mutations,
            linker_eval,
            stage2,
            stage3,
            epistasis_gating_mode,
            epistasis,
            cleavage_opts: stage1.expressed_cleavage_opts,
            biology,
            bayesian_evidence: bundle.bayesian_evidence,
            organelle_audit,
            quaternary_interface_mask: stage1
                .frame
                .expand_frame_mask(input.spine.quaternary_interface_mask.as_ref()),
            cofactor_pocket_mask,
        },
        &bundle.motifs.nglyc_sites,
        bundle.raw_membrane_n_term_topology,
    );
    SingleChainAuditOutput {
        dto,
        summary,
        diagnostics,
        hoisted: bundle.hoisted,
        expressed_cofactor_pocket_mask,
        mpnn_cache: bundle.mpnn_cache,
        primary_3d,
        site_track,
    }
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    fn resolve_intact_vault_reference_member(
        self,
        annotations: &ChainVaultAnnotations,
        centroid_residues: Option<&[Residue]>,
    ) -> (
        pvault_core::types::SequenceTermini,
        Option<(Vec<Residue>, pvault_core::types::SequenceTermini)>,
    ) {
        let centroid_termini = annotations
            .cluster_id
            .and_then(ClusterId::new)
            .map_or(pvault_core::types::SequenceTermini::NONE, |cid| {
                self.reader().cluster_centroid_termini(cid)
            });
        if centroid_residues.is_some()
            && centroid_termini.has_intact_n_term()
            && centroid_termini.has_intact_c_term()
        {
            return (centroid_termini, None);
        }
        let matched = annotations
            .matched_seq_id
            .and_then(SeqId::new)
            .and_then(|sid| {
                let termini = self.reader().seq_termini_at(sid);
                if !termini.has_intact_n_term() && !termini.has_intact_c_term() {
                    return None;
                }
                let seq = self.reader().decode_sequence(sid).ok()?;
                Some((seq, termini))
            });
        (centroid_termini, matched)
    }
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
    if !cofactors.iter().any(|c| c.verified_3d) {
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
) -> (std::borrow::Cow<'a, [bool]>, Option<Vec<bool>>) {
    if cleared_cofactor_pocket_mask {
        return (
            std::borrow::Cow::Owned(vec![false; input.expressed_chain.residues.len()]),
            None,
        );
    }
    let expanded_spine = frame.expand_frame_mask(input.spine.cofactor_pocket_mask.as_ref());
    let model_pocket_slice = structural_model.cofactor_pocket_mask.as_bool_slice();
    let expressed = extract_active_expressed_cofactor_mask(
        (!model_pocket_slice.is_empty()).then_some(model_pocket_slice),
        expanded_spine.as_ref(),
    );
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

#[inline]
fn is_reviewed_pdom_sea_label(label: &str) -> bool {
    let trimmed = label.trim();
    let base = trimmed.split('.').next().unwrap_or(trimmed);
    base.eq_ignore_ascii_case("PF01390") || trimmed.eq_ignore_ascii_case("SEA")
}

fn build_pre_domak_pdom_from_reviewed_domains(
    domains: &[ConstructDomainSpanDto],
) -> PreDomakPdomResult {
    let mut spans = Vec::with_capacity(domains.len());
    let mut sea_spans = Vec::new();
    let mut cofactors: Vec<&'static pvault_core::types::PfamObligateCofactor> = Vec::new();
    let mut family_summary = PdomFamilySummary::default();

    for dom in domains {
        let label = dom.label.trim();
        spans.push(LabeledDomainSpan {
            span: dom.span,
            family_name: (!label.is_empty()).then(|| label.to_owned()),
            canonical_len_bounds: None,
        });
        if label.is_empty() {
            continue;
        }
        if is_reviewed_pdom_sea_label(label) {
            sea_spans.push(dom.span);
        }
        if let Some(cf) = pvault_core::types::lookup_pfam_obligate_cofactor(label)
            && !cofactors.iter().any(|ex| ex.accession == cf.accession)
        {
            cofactors.push(cf);
        }
        family_summary.record_family_name(label);
    }

    PreDomakPdomResult {
        spans,
        sea_spans,
        cofactors,
        family_summary,
        truncated_domain: None,
        has_canonical_bounds: false,
        origin: PdomSpanOrigin::ReviewedExactReferenceFallback,
    }
}

/// Evaluates the exact conditional Bayesian product-law posterior cleavage probability
/// $P_{\text{fused}}(C \ge \text{pos}_1 \mid X) = P_{\text{fused}}(\text{SP} \mid X) \cdot
/// \frac{P_{\text{hmm}}(C \ge \text{pos}_1 \mid X)}{P_{\text{hmm}}(\text{SP} \mid X)}$,
/// honoring biochemical SPase-I `P1'/P2 == Pro` exclusion, Hessa TM1 competition, and upstream
/// `.pdom`/3D-disulfide SP retraction (`INV-P3B-HONEST-1D-SP-NO-OVERRIDE-2`).
pub(crate) fn fused_sp_cys_cleavage_posterior(
    pos1: u16,
    resolved_sp: ResolvedSignalPeptide,
    hmm_resolved: pvault_core::biophysics::ResolvedSignalPeptide,
    hmm: &pvault_core::biophysics::SignalPeptideHmmPosterior,
    sp_post: &pvault_core::biophysics::NTermSpVsTm1Posterior,
) -> f32 {
    let sp_retracted_or_blocked = !resolved_sp.is_active()
        && (hmm_resolved.has_signal_peptide
            || sp_post.p_sp >= pvault_core::biophysics::CHOW_LOW_COST_INFO_POSITIVE_MIN);
    if sp_retracted_or_blocked
        || !hmm.p_sp.is_finite()
        || !sp_post.p_sp.is_finite()
        || hmm.p_sp <= 0.0
    {
        return 0.0_f32;
    }
    let scale = (sp_post.p_sp / hmm.p_sp).clamp(0.0, 1.0);
    (hmm.p_cleaved_before(pos1) * scale).clamp(0.0, 1.0)
}

/// Resolves the probabilistic `SP-vs-TM1` posterior strictly for non-retracted signal-peptide
/// evaluations (`INV-AUDIT-BAYESIAN-CALIBRATION-1`, `INV-P3B-HONEST-1D-SP-NO-OVERRIDE-2`).
fn resolve_probabilistic_sp_vs_tm1_evidence(
    input: &SingleChainAuditInput<'_>,
    resolved_sp: ResolvedSignalPeptide,
) -> Option<pvault_core::biophysics::NTermSpVsTm1Posterior> {
    if input.chain_kind != EvaluatedChainKind::FullProtein
        || pvault_core::biophysics::detect_canonical_expression_leader_with_core(
            &input.expressed_chain.residues,
        )
        .is_some()
    {
        return None;
    }
    let (hmm_resolved, _, sp_post) =
        pvault_core::biophysics::resolve_signal_peptide_posterior_residues(
            input.expressed_chain.as_polypeptide_slice(),
            SignalPeptideOverride::Predicted,
        );
    let sp_retracted_or_blocked = !resolved_sp.is_active()
        && (hmm_resolved.has_signal_peptide
            || sp_post.p_sp >= pvault_core::biophysics::CHOW_LOW_COST_INFO_POSITIVE_MIN);
    if sp_retracted_or_blocked {
        None
    } else {
        Some(sp_post)
    }
}

fn select_intact_vault_ref<'a>(
    centroid_residues: Option<&'a [Residue]>,
    centroid_termini: pvault_core::types::SequenceTermini,
    matched_member_ref: Option<&'a (Vec<Residue>, pvault_core::types::SequenceTermini)>,
) -> Option<(&'a [Residue], pvault_core::types::SequenceTermini)> {
    if let Some((seq, termini)) = matched_member_ref {
        Some((seq.as_slice(), *termini))
    } else if let Some(cent) = centroid_residues
        && (centroid_termini.has_intact_n_term() || centroid_termini.has_intact_c_term())
    {
        Some((cent, centroid_termini))
    } else {
        None
    }
}

fn reconcile_rebased_expressed_sp(
    expressed_sp_ctx: Option<&ExpressedSpContext>,
    soluble_core_crop: &SolubleCoreCropDto,
    bio: &mut BiophysicsSummaryDto,
    resolved_sp: &mut ResolvedSignalPeptide,
) {
    let Some(sp_ctx) = expressed_sp_ctx else {
        return;
    };
    if sp_ctx.has_signal_peptide {
        bio.has_signal_peptide = true;
        let rebased_tm = soluble_core_crop
            .topology_spans
            .iter()
            .filter(|ts| ts.kind == TopologySpanKind::TransmembraneHelix)
            .count();
        bio.tm_helices = u8::try_from(rebased_tm).unwrap_or(u8::MAX);
    } else if let Some(shifted_sp) = soluble_core_crop.signal_peptide_cleavage_pos {
        bio.has_signal_peptide = true;
        *resolved_sp = ResolvedSignalPeptide::Active {
            cleavage_pos: shifted_sp,
        };
    } else {
        bio.has_signal_peptide = false;
    }
}

fn sync_rebased_sp_tag_into_cleavage(
    resolved_sp: ResolvedSignalPeptide,
    soluble_core_crop: &SolubleCoreCropDto,
    cleavage_profile: &mut CleavageMatureProfileDto,
) {
    if resolved_sp.is_active()
        && let Some(sp_span) = soluble_core_crop
            .topology_spans
            .iter()
            .find(|ts| ts.kind == TopologySpanKind::SignalPeptide)
            .map(|ts| ts.span)
        && !cleavage_profile
            .detected_tags
            .iter()
            .any(|t| t.kind == pvault_core::biophysics::TerminalTagKind::SignalPeptide)
    {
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
    is_bifurcated: bool,
    builtin_fusion: Option<BuiltInFusionTagHit>,
) -> (
    Option<pvault_core::epistasis::EpistasisGatingMode>,
    Option<pvault_core::epistasis::ColumnEpistasisReport>,
) {
    let cargo_offset0 = builtin_fusion.map_or(0usize, |hit| {
        usize::from(hit.cargo_span_1based.start_1based().saturating_sub(1))
    });
    hoisted_tuple.map_or((None, None), |(g, r, _)| {
        let rep = include_epistasis.then(|| {
            let mut cloned = r.clone();
            if is_bifurcated && cargo_offset0 > 0 {
                cloned.shift_construct_positions(cargo_offset0);
            }
            cloned
        });
        (Some(*g), rep)
    })
}

/// Returns `true` iff a `.pdom` domain label represents a canonical immunoglobulin-fold Pfam
/// family (`PF07686` V-set, `PF07654` C1-set, or `PF00047` ig).
fn is_ig_pfam_domain_label(label: &str) -> bool {
    if crate::linkers_orthologs::is_ig_v_or_c1_pfam_family_name(label) {
        return true;
    }
    label
        .split(|c: char| c.is_ascii_whitespace() || matches!(c, '(' | ')' | ',' | ';'))
        .any(|tok| {
            let base = tok.split('.').next().unwrap_or(tok);
            base.eq_ignore_ascii_case("PF00047") || tok.eq_ignore_ascii_case("ig")
        })
}

/// Returns `true` iff a `.pdom` domain label specifically represents Pfam `PF07686` (`V-set`).
pub(crate) fn is_ig_v_set_domain_label(label: &str) -> bool {
    label
        .split(|c: char| c.is_ascii_whitespace() || matches!(c, '(' | ')' | ',' | ';'))
        .any(|tok| {
            let base = tok.split('.').next().unwrap_or(tok);
            base.eq_ignore_ascii_case("PF07686") || tok.eq_ignore_ascii_case("V-set")
        })
}

/// Returns `true` iff a `.pdom` domain label specifically represents Pfam `PF07654` (`C1-set`).
pub(crate) fn is_ig_c1_set_domain_label(label: &str) -> bool {
    label
        .split(|c: char| c.is_ascii_whitespace() || matches!(c, '(' | ')' | ',' | ';'))
        .any(|tok| {
            let base = tok.split('.').next().unwrap_or(tok);
            base.eq_ignore_ascii_case("PF07654") || tok.eq_ignore_ascii_case("C1-set")
        })
}

/// Returns `true` iff a `.pdom` domain label represents a canonical zinc-finger Pfam family
/// (e.g. `PF00320` `GATA`, `PF00105` `zf-C4`, `PF00096` `zf-C2H2`, `PF00097` `zf-C3HC4`,
/// `PF00642` `zf-CCCH`), explicitly excluding `PF14260`/`zf-C4pol` (`4Fe-4S`).
fn is_znf_pfam_domain_label(label: &str) -> bool {
    let mut matched = false;
    for tok in label.split(|c: char| c.is_ascii_whitespace() || matches!(c, '(' | ')' | ',' | ';'))
    {
        if tok.is_empty() {
            continue;
        }
        let base = tok.split('.').next().unwrap_or(tok);
        if base.eq_ignore_ascii_case("PF14260") || tok.eq_ignore_ascii_case("zf-C4pol") {
            return false;
        }
        if base.eq_ignore_ascii_case("PF00320")
            || base.eq_ignore_ascii_case("PF00105")
            || base.eq_ignore_ascii_case("PF00096")
            || base.eq_ignore_ascii_case("PF00097")
            || base.eq_ignore_ascii_case("PF00642")
            || base.eq_ignore_ascii_case("PF00641")
            || base.eq_ignore_ascii_case("PF00098")
            || base.eq_ignore_ascii_case("PF00628")
            || base.eq_ignore_ascii_case("PF00412")
            || base.eq_ignore_ascii_case("PF01363")
            || base.eq_ignore_ascii_case("PF02891")
            || base.eq_ignore_ascii_case("PF00569")
            || base.eq_ignore_ascii_case("PF02135")
            || base.eq_ignore_ascii_case("PF01530")
            || base.eq_ignore_ascii_case("PF04570")
            || tok.eq_ignore_ascii_case("GATA")
            || tok.get(..3).is_some_and(|p| p.eq_ignore_ascii_case("zf-"))
        {
            matched = true;
        }
    }
    matched
}

/// Applies Stage 4 composite-3D domain/linker fallback (`INV-W4A-9`) and unconditionally screens
/// distinct-parent-gene composite inter-domain junctions for secreted Furin motifs (`AUDIT-KI-04`
/// Part 1, `INV-5`).
fn apply_composite_3d_domains_and_furin_screening(
    cargo_residues: &[Residue],
    stage3: &ChainStructureStage3,
    intent: ConstructCompartmentIntent,
    target_core_span: Option<ConstructSpan1>,
    tm_spans: &[ConstructSpan1],
    domains_and_linkers: &mut super::linkers_orthologs::ChainDomainsAndLinkers,
) {
    let Some(surf) = stage3.structural_model.surface_audit.as_ref() else {
        return;
    };
    if surf.projected_domains.len() < 2 {
        return;
    }
    if domains_and_linkers.domains.len() < 2 {
        populate_domains_and_linkers_from_composite_3d(
            cargo_residues,
            &surf.projected_domains,
            intent,
            target_core_span,
            tm_spans,
            domains_and_linkers,
        );
    }
    screen_composite_chimera_secreted_furin_linkers(
        cargo_residues,
        &surf.projected_domains,
        &stage3.structural_model.domains,
        intent,
        target_core_span,
        tm_spans,
        &mut domains_and_linkers.inter_domain_linkers,
    );
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    fn evaluate_chain_domains_and_motifs(
        input: &SingleChainAuditInput<'_>,
        bio: &BiophysicsSummaryDto,
        (soluble_core_crop, cleavage_profile): (&SolubleCoreCropDto, &CleavageMatureProfileDto),
        (stage2, stage3): (&ChainHomologyStage2, &ChainStructureStage3),
        (raw_membrane_n_term_topology, loop_sidedness_posteriors): (
            MembraneNTermTopology,
            &[pvault_core::biophysics::LoopSidednessPosterior],
        ),
        pre_domak_pdom: PreDomakPdomResult,
        raw_cofactor_hints: Vec<String>,
    ) -> (
        super::linkers_orthologs::ChainDomainsAndLinkers,
        motifs::PartitionedChainMotifs,
        IgBiologyClass,
    ) {
        let annotations = stage2.annotations();
        let tm_spans: Vec<ConstructSpan1> = soluble_core_crop
            .topology_spans
            .iter()
            .filter(|ts| ts.kind == TopologySpanKind::TransmembraneHelix)
            .map(|ts| ts.span)
            .collect();
        let mut domains_and_linkers = Self::finalize_chain_domains_and_linkers(
            input.chain,
            DomainEvalChainContext::from_audit(input, annotations),
            input.spine,
            pre_domak_pdom,
            cleavage_profile.target_core_span,
            stage3.structural_model.is_composite(),
            &tm_spans,
        );
        apply_composite_3d_domains_and_furin_screening(
            &input.chain.residues,
            stage3,
            input.query.intent,
            cleavage_profile.target_core_span,
            &tm_spans,
            &mut domains_and_linkers,
        );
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
        let pdom_ig_spans: Vec<pvault_core::types::ConstructSpan1> = domains_and_linkers
            .domains
            .iter()
            .filter(|d| {
                d.source == crate::dto::ConstructDomainSource::PfamPdom
                    && is_ig_pfam_domain_label(&d.label)
            })
            .map(|d| d.span)
            .collect();
        let pdom_v_set_spans: Vec<pvault_core::types::ConstructSpan1> = domains_and_linkers
            .domains
            .iter()
            .filter(|d| {
                d.source == crate::dto::ConstructDomainSource::PfamPdom
                    && is_ig_v_set_domain_label(&d.label)
            })
            .map(|d| d.span)
            .collect();
        let pdom_c1_set_spans: Vec<pvault_core::types::ConstructSpan1> = domains_and_linkers
            .domains
            .iter()
            .filter(|d| {
                d.source == crate::dto::ConstructDomainSource::PfamPdom
                    && is_ig_c1_set_domain_label(&d.label)
            })
            .map(|d| d.span)
            .collect();
        let pdom_znf_spans: Vec<pvault_core::types::ConstructSpan1> = domains_and_linkers
            .domains
            .iter()
            .filter(|d| {
                d.source == crate::dto::ConstructDomainSource::PfamPdom
                    && is_znf_pfam_domain_label(&d.label)
            })
            .map(|d| d.span)
            .collect();
        let motifs = partition_and_merge_chain_motifs(
            input,
            bio,
            (soluble_core_crop, cleavage_profile),
            raw_cofactor_hints,
            (stage2, stage3),
            &MotifMergePdomInputs {
                raw_membrane_n_term_topology,
                loop_sidedness_posteriors,
                pdom_sea_spans: &domains_and_linkers.pdom_sea_spans,
                pdom_ig_spans: &pdom_ig_spans,
                pdom_v_set_spans: &pdom_v_set_spans,
                pdom_c1_set_spans: &pdom_c1_set_spans,
                pdom_znf_spans: &pdom_znf_spans,
                pdom_cofactors: &domains_and_linkers.pdom_cofactors,
                has_cytochrome_c_pdom: domains_and_linkers.pdom_summary.has_cytochrome_c_domain(),
                ig_class,
            },
        );
        (domains_and_linkers, motifs, ig_class)
    }

    fn resolve_chain_backup_orthologs_and_ctx(
        self,
        input: &SingleChainAuditInput<'_>,
        anchor: &ResolvedClusterAnchor,
        bio: &BiophysicsSummaryDto,
        q_mature_len: u32,
        ig_class: IgBiologyClass,
        has_omp_beta_barrel_pdom: bool,
    ) -> (Vec<OrthologBackupDto>, OrthologComplexContext) {
        // INV-P0-3-STAGE2-ANCHOR-SSOT-1: unanchored `UnalignedMismatch` orphans and unrelated
        // explicit cluster pins must never mine `input.cluster_hits` for backup orthologs.
        if !anchor.is_matched_cluster() {
            return (Vec::new(), OrthologComplexContext::MonomerOrHomomer);
        }
        let annotations = anchor.annotations();
        let top_hit = input.cluster_hits.first();
        let chain_slice = input.chain.as_polypeptide_slice();
        let query_is_omp_beta_barrel =
            ChainTopologyClass::classify(&biology::ChainTopologyClassifyInput {
                tm_helices: bio.tm_helices,
                coiled_coils: bio.coiled_coils,
                residues: chain_slice.residues(),
                has_omp_beta_barrel_pdom,
                has_omp_beta_barrel_3d: input.spine.core.membrane_slabs_3d.has_omp_beta_barrel_3d,
                compartment_flags: biology::CompartmentHintFlags::from_hint_strings(
                    &annotations.compartment_hints,
                ),
            })
            .is_outer_membrane_beta_barrel();
        if ig_class.is_antibody_ig_v() || query_is_omp_beta_barrel {
            return (Vec::new(), OrthologComplexContext::MonomerOrHomomer);
        }
        // Strict `query_tax_id` provenance (`INV-6`): inherit query species TaxId ONLY from a
        // verified same-protein anchor (`exact_member_anchor` or `>= 98%` ID + `>= 90%` coverage)
        // so blind/remote queries never inherit a cross-species cluster centroid taxon.
        let has_verified_same_protein_anchor = input.exact_member_anchor.is_some()
            || top_hit.is_some_and(|h| h.pct_id_to_query >= 98 && h.cov_query >= 90);
        let query_tax_id = has_verified_same_protein_anchor
            .then_some(annotations.matched_seq_id)
            .flatten()
            .and_then(SeqId::new)
            .and_then(|sid| {
                let meta = self.reader().metadata();
                meta.species_tax_id_for_seq(sid)
                    .or_else(|| meta.seq_tax_id(sid))
            });
        let BackupOrthologCollection {
            orthologs,
            top_in_paired_species,
        } = top_hit.map_or_else(BackupOrthologCollection::default, |h| {
            let paired_tax_ids = if input.stoichiometry.is_heteromer() {
                input.paired_tax_ids
            } else {
                &[]
            };
            self.collect_cluster_backup_orthologs(
                h,
                chain_slice,
                BackupOrthologQueryCtx {
                    q_bio: bio,
                    q_mature_len,
                    paired_tax_ids,
                    query_tax_id,
                    query_is_omp_beta_barrel,
                },
            )
        });
        let ortholog_ctx = if input.stoichiometry.is_heteromer() {
            OrthologComplexContext::Heteromer {
                top_in_paired_species,
            }
        } else {
            OrthologComplexContext::MonomerOrHomomer
        };
        (orthologs, ortholog_ctx)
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
    ) -> (PreDomakPdomResult, ChainTopologyClass, IgBiologyClass) {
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
        if stage2.is_unmatched_orphan() && admitted.is_empty() {
            final_pdom.truncated_domain = None;
            final_pdom.has_canonical_bounds = false;
        }
        let annotations = stage2.annotations();
        let topology_class = ChainTopologyClass::classify(&biology::ChainTopologyClassifyInput {
            tm_helices: stage1.bio.tm_helices,
            coiled_coils: stage1.bio.coiled_coils,
            residues: chain_slice.residues(),
            has_omp_beta_barrel_pdom: final_pdom.family_summary.has_outer_membrane_beta_barrel(),
            has_omp_beta_barrel_3d: input.spine.core.membrane_slabs_3d.has_omp_beta_barrel_3d,
            compartment_flags: biology::CompartmentHintFlags::from_hint_strings(
                &annotations.compartment_hints,
            ),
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
        (final_pdom, topology_class, ig_class_stage3)
    }

    /// **Stage 3**: Reordered 3.1 Admission + Per-Domain Holo + `.pdom` Backfill +
    /// `resolved_3d_mask` -> 3.2 4-Layer 3D Cropping -> 3.3 Unified `0..=N` Surface, Cys &
    /// PROSS/SERp Rescue (`RW-6`, `INV-W3-RW6-STAGE3-ORDER-4`, `INV-W3-UNIFIED-N1-NGE2-5`).
    fn evaluate_chain_structure_stage3(
        self,
        input: &SingleChainAuditInput<'_>,
        stage1: &ChainBiologyStage1<'_>,
        stage2: &ChainHomologyStage2,
        mpnn_cache: &mut mpnn::ChainMpnnCache,
    ) -> ChainStructureStage3 {
        let chain_slice = input.chain.as_polypeptide_slice();
        let query = input.query;
        let spine = input.spine;

        // Stage 3.1: Admit `0..=N` 3D domains + resolve per-domain holo (`N >= 2`) + backfill
        // `.pdom` + classify topology/Ig + materialize primary `resolved_3d_mask` STRICTLY BEFORE
        // cropping and rescue (`RW-6`, deleting `refresh_evo_crop_3d_ctx_from_pdom`).
        let monomer_pref = if input.stoichiometry.is_multimer() {
            pvault_query::service::structure3d::MonomerAssemblyPreference::Neutral
        } else {
            pvault_query::service::structure3d::MonomerAssemblyPreference::PreferSameSpeciesOrMonomer
        };
        let admitted =
            self.admit_chain_3d_domains(chain_slice, query, spine, stage1, stage2, monomer_pref);
        let resolved_3d_mask =
            ChainStructuralModel::compute_resolved_3d_mask(&admitted, chain_slice.len());
        let (final_pdom, topology_class, ig_class_stage3) =
            self.resolve_stage3_pdom_and_topology(input, stage1, stage2, &admitted);
        let taxonomic_kingdom = self.resolve_chain_taxonomic_kingdom(input, stage2.annotations());

        // Stage 3.2: 4-Layer 3D soluble-core cropping consuming authoritative `topology_class`,
        // `admitted_domains` (`0..=N`), and Stage 1's `cargo_cleavage_profile`.
        let super::crop_3d::FourLayerCropOutcome {
            crop: soluble_core_crop,
            abstention: crop_abstention_reason,
            fold_authority,
        } = super::crop_3d::resolve_4layer_3d_soluble_core_crop(
            &super::crop_3d::FourLayerCropInput {
                construct_slice: chain_slice,
                intent: query.intent,
                requested_host: query.host,
                taxonomic_kingdom,
                topology_class,
                raw_membrane_n_term_topology: stage1.raw_membrane_n_term_topology,
                has_signal_peptide: stage1.resolved_sp.is_active(),
                base_crop: stage1.base_crop.clone(),
                pre_abstention_reason: stage1.pre_abstention_reason,
                spine,
                admitted_domains: &admitted,
                clade_profile: stage2.clade_profile(),
                aligned_query_cols: stage2.aligned_query_cols(),
                cargo_cleavage_profile: &stage1.cargo_cleavage_profile,
            },
        );

        // Stage 3.3: Unified `0..=N` surface, holo-cofactor, cysteine redox & PROSS/SERp rescue.
        let unified = self.evaluate_chain_domains_surface_and_rescue(
            admitted,
            &super::surface_and_rescue::UnifiedDomain3dEvalInput {
                construct_slice: chain_slice,
                intent: query.intent,
                include_rescue: query.include_rescue,
                vault_name: query.vault_name,
                rescue_caps: (8, 4),
                spine,
                cargo_cleavage_profile: &stage1.cargo_cleavage_profile,
                cleavage_opts: stage1.cargo_cleavage_opts,
                active_crop: &soluble_core_crop,
                has_signal_peptide: stage1.resolved_sp.is_active(),
                antibody_ig_v: ig_class_stage3.is_antibody_ig_v(),
                topology_class,
                labeled_domains: &final_pdom.spans,
                pdom: super::surface_and_rescue::PdomCompletenessContext {
                    completeness: final_pdom.domain_completeness(),
                    bounds_presence: super::surface_and_rescue::PdomBoundsPresence::from_bool(
                        final_pdom.has_canonical_bounds,
                    ),
                },
                resolved_3d_mask,
                single_track_fold_authority: fold_authority,
                suite: super::diagnostics::AuditSuiteRequest::from_flags(
                    query.batch_construct_seqs.is_some(),
                    query.dms_span.is_some(),
                ),
            },
            mpnn_cache,
        );

        ChainStructureStage3 {
            structural_model: unified.structural_model,
            soluble_core_crop,
            crop_abstention_reason,
            final_pdom,
            pross_outcome: unified.pross_outcome,
            serp_outcome: unified.serp_outcome,
            rescue_meta: unified.rescue_meta,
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
}

fn is_deep_vault_name(vault_name: Option<&str>) -> bool {
    vault_name.is_some_and(|v| {
        let lower = v.trim().to_ascii_lowercase();
        lower.contains("uniref")
            || lower.contains("env")
            || lower.contains("mgnify")
            || lower.contains("bfd")
    })
}

fn format_deeper_vault_retry_hint(
    vault_name: Option<&str>,
    is_uniref_or_metagenomic: bool,
) -> String {
    let vault = vault_name
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("active vault");
    if is_uniref_or_metagenomic || is_deep_vault_name(vault_name) {
        format!(
            "No deeper homologs exist in '{vault}'; supply an explicit multi-sequence cluster_id if an evolutionary family is known."
        )
    } else {
        "Retry against a deeper sequence vault (e.g. 'uniref30_2601') or supply an explicit multi-sequence cluster_id.".to_owned()
    }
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

fn build_batch_dms_skipped_outcomes(
    primary_chain: Option<&ChainViabilityDto>,
    query: &ConstructAuditQuery<'_>,
    sampled_rows: u16,
    is_uniref_or_metagenomic: bool,
) -> Vec<BatchDmsDiagOutcome> {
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
        let neff = primary_chain.and_then(|c| c.neff).unwrap_or(1.0);
        format!(
            "matched cluster {cid} in vault '{vault}' is a singleton/empty clade ({homologs} homolog(s), Neff = {neff:.1}, {sampled_rows} sampled row(s))"
        )
    } else if is_empty_where {
        format!("the WHERE filter matched 0 candidate sequences in vault '{vault}'")
    } else {
        format!(
            "no homologous multi-sequence cluster matched in vault '{vault}' (orphan/de novo sequence)"
        )
    };
    let remediation = format_deeper_vault_retry_hint(query.vault_name, is_uniref_or_metagenomic);
    let chain_id = primary_chain.map(|ch| ch.chain_id);
    let mut outcomes = Vec::new();
    if query.batch_construct_seqs.is_some_and(|s| !s.is_empty()) {
        outcomes.push(BatchDmsDiagOutcome::BatchRankingSkipped {
            chain_id,
            reason: format!(
                "Evolutionary batch construct ranking skipped because {reason}. {remediation}"
            ),
        });
    }
    if let Some(span) = query.dms_span {
        if primary_chain.and_then(|c| c.cluster_id).is_none() && !is_empty_where {
            // INV-P2-2-ORPHAN-DMS-NO-SILENT-PASS-1: an explicit `scan_mutagenesis_span` request
            // on an orphan or Stage-2 demoted unaligned construct that cannot be scored by either
            // MSA or ProteinMPNN 3D must escalate to `Warning: DMS_WINDOW_UNALIGNED` rather than
            // returning a silent `PASS`, distinguishing missing 3D templates from unavailable MPNN.
            let origin = if primary_chain.is_some_and(|c| c.surface_audit.is_some()) {
                DmsWindowUnalignedOrigin::OrphanMpnn3dUnavailable {
                    reason,
                    remediation,
                }
            } else {
                DmsWindowUnalignedOrigin::OrphanNoHomologOrTemplate {
                    reason,
                    remediation,
                }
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

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    #[cfg(test)]
    pub(super) fn evaluate_optional_batch_and_dms(
        residues: BatchDmsResidues<'_>,
        hoisted: Option<&HoistedClusterEpistasisTable>,
        primary_chain: Option<&ChainViabilityDto>,
        query: &ConstructAuditQuery<'_>,
        is_uniref_or_metagenomic: bool,
        mpnn_models: Option<&pvault_query::service::MpnnModelSet>,
        mpnn_handoff: Option<&mut mpnn::PrimaryChainMpnnHandoff>,
    ) -> anyhow::Result<BatchAndDmsEvalOutcome> {
        Self::evaluate_optional_batch_and_dms_with_cofactor_locks(
            residues,
            None,
            hoisted,
            primary_chain,
            query,
            is_uniref_or_metagenomic,
            BatchDmsMpnnInput {
                models: mpnn_models,
                handoff: mpnn_handoff,
            },
        )
    }

    pub(super) fn evaluate_optional_batch_and_dms_with_cofactor_locks(
        residues: BatchDmsResidues<'_>,
        cargo_cofactor_pocket_mask: Option<&[bool]>,
        hoisted: Option<&HoistedClusterEpistasisTable>,
        primary_chain: Option<&ChainViabilityDto>,
        query: &ConstructAuditQuery<'_>,
        is_uniref_or_metagenomic: bool,
        mut mpnn: BatchDmsMpnnInput<'_>,
    ) -> anyhow::Result<BatchAndDmsEvalOutcome> {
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
        let Some(h_table) = hoisted.filter(|h| h.sampled_rows >= 2) else {
            // Mode 2 (`Mpnn3dOnly`): score orphan / shallow-clade batch & DMS via ProteinMPNN
            // whenever a `.p3d` template (`<= 2_048 aa`) and `ProteinMPNN` weights are available.
            if let Some(outcome) = try_evaluate_orphan_mpnn_3d_batch_and_dms(
                residues,
                cargo_cofactor_pocket_mask,
                primary_chain,
                query,
                dms_top_k,
                mpnn.models,
                mpnn.handoff.as_deref_mut(),
            )? {
                return Ok(outcome);
            }
            return Ok(BatchAndDmsEvalOutcome {
                batch_leaderboard_meta: None,
                batch_leaderboard: None,
                dms_window: None,
                diag_outcomes: build_batch_dms_skipped_outcomes(
                    primary_chain,
                    query,
                    sampled_rows,
                    is_uniref_or_metagenomic,
                ),
            });
        };

        let (mpnn_bundle, geom_only_indel_3d) =
            prepare_batch_mpnn_and_indel_3d_bundles(h_table, residues.batch_ref, &mut mpnn);
        let mpnn_ctx = mpnn_bundle
            .as_ref()
            .map(mpnn::PreparedBatchMpnnBundle::as_batch_context);
        let indel_3d_ctx = mpnn_bundle
            .as_ref()
            .map(mpnn::PreparedBatchMpnnBundle::as_indel_3d_context)
            .or_else(|| {
                geom_only_indel_3d
                    .as_ref()
                    .map(mpnn::PreparedIndel3dBundle::as_context)
            });

        // INV-D2-GLOCAL-HMM-AND-CORE-DEL-7 & INV-W3A-3 & RW-3 & INV-INDEL-3D-PHYSICS-1 & RM-171
        // & NEW-02: pass `ForcedVariantParent` whenever the caller explicitly supplied `parent`
        // (or `mutations`), keeping large engineered deletions in `BatchRankingMode::ParentAnchored`,
        // while retaining `ContextualParent` for unanchored primary+batch panels so divergent
        // ortholog batches still downgrade cleanly to `DivergentOrtholog`.
        let anchor_origin = BatchParentAnchorOrigin::from_query(query);
        let (batch_leaderboard_meta, batch_leaderboard) = match query.batch_construct_seqs {
            Some(seqs) if !seqs.is_empty() => {
                let batch_opts = build_batch_eval_options(
                    h_table,
                    residues,
                    anchor_origin,
                    mpnn_ctx,
                    indel_3d_ctx,
                );
                let BatchEvalResult { meta, entries } =
                    h_table.evaluate_construct_batch_with_options(seqs, batch_opts)?;
                (Some(meta), Some(entries))
            }
            _ => (None, None),
        };
        // INV-DMS-FRAME-PARITY-1 & INV-W1C-6: `evaluate_windowed_dms_in_frame` aligns strictly
        // the tag-masked mature cargo slice against the centroid while accepting and reporting
        // coordinates in the submitted expressed-construct frame (`1..=L_exp`), recording
        // `BatchDmsDiagOutcome::DmsWindowUnaligned` when the requested span lies inside a tag.
        let redox_regime = resolve_dms_redox_regime(query.intent, primary_chain);
        let dms_align = DmsMpnnAlignment {
            batch_ref: residues.batch_ref,
            primary_3d: mpnn
                .handoff
                .as_deref()
                .and_then(|h| h.primary_3d.as_deref()),
            mpnn_ctx,
            redox_regime,
        };
        let (dms_window, diag_outcomes) = evaluate_optional_hoisted_dms(
            h_table,
            residues.dms_frame,
            cargo_cofactor_pocket_mask,
            primary_chain,
            query,
            dms_top_k,
            dms_align,
        )?;
        Ok(BatchAndDmsEvalOutcome {
            batch_leaderboard_meta,
            batch_leaderboard,
            dms_window,
            diag_outcomes,
        })
    }
}

fn evaluate_optional_hoisted_dms(
    h_table: &HoistedClusterEpistasisTable,
    dms_frame: Option<DmsConstructFrame<'_>>,
    cargo_cofactor_pocket_mask: Option<&[bool]>,
    primary_chain: Option<&ChainViabilityDto>,
    query: &ConstructAuditQuery<'_>,
    dms_top_k: usize,
    dms_align: DmsMpnnAlignment<'_>,
) -> anyhow::Result<(
    Option<pvault_core::epistasis::WindowedDmsReport>,
    Vec<BatchDmsDiagOutcome>,
)> {
    let Some(span) = query.dms_span else {
        return Ok((None, Vec::new()));
    };
    let dms = evaluate_windowed_dms_in_frame(
        h_table,
        dms_frame,
        cargo_cofactor_pocket_mask,
        span,
        dms_top_k,
        dms_align,
    )?;
    let mut diag_outcomes = Vec::new();
    if let Some(outcome) = BatchDmsDiagOutcome::from_dms_report(
        primary_chain.map(|c| c.chain_id),
        span,
        query.include_epistasis,
        &dms,
    ) {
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

fn prepare_batch_mpnn_and_indel_3d_bundles(
    h_table: &HoistedClusterEpistasisTable,
    batch_ref: Option<&[Residue]>,
    mpnn: &mut BatchDmsMpnnInput<'_>,
) -> (
    Option<mpnn::PreparedBatchMpnnBundle>,
    Option<mpnn::PreparedIndel3dBundle>,
) {
    // Mode 1 (`MsaPlusMpnn3d`): condition ProteinMPNN once on `Q_overlaid` (falling back to
    // centroid when no explicit primary sequence was supplied) and share across batch + DMS.
    let batch_ref_seq = batch_ref
        .filter(|r| !r.is_empty())
        .unwrap_or(&h_table.centroid_residues);
    let mpnn_bundle = mpnn.models.and_then(|models| {
        let handoff = mpnn.handoff.as_mut()?;
        let p3d = handoff.primary_3d.as_deref()?;
        mpnn::prepare_batch_mpnn_bundle(
            h_table,
            batch_ref_seq,
            p3d,
            models,
            &mut handoff.mpnn_cache,
        )
    });
    let geom_only_indel_3d = if mpnn_bundle.is_none() {
        mpnn.handoff.as_mut().and_then(|handoff| {
            let p3d = handoff.primary_3d.as_deref()?;
            mpnn::prepare_indel_3d_bundle(
                h_table,
                batch_ref_seq,
                p3d,
                None,
                false,
                &mut handoff.mpnn_cache,
            )
        })
    } else {
        None
    };
    (mpnn_bundle, geom_only_indel_3d)
}

fn build_batch_eval_options<'a>(
    h_table: &HoistedClusterEpistasisTable,
    residues: BatchDmsResidues<'a>,
    anchor_origin: BatchParentAnchorOrigin,
    mpnn_ctx: Option<pvault_core::epistasis::BatchMpnnContext<'a>>,
    indel_3d_ctx: Option<pvault_core::epistasis::Indel3dContext<'a>>,
) -> BatchEvalOptions<'a> {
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
                mpnn_context: mpnn_ctx,
                indel_3d_context: indel_3d_ctx,
                parent_folded_core_cols: residues.parent_folded_core_cargo_span.and_then(|span| {
                    project_cargo_span_to_centroid_cols(parent, &h_table.centroid_residues, span)
                }),
                site_track: residues.site_track,
                expressed_parent_residues: residues.expressed_batch_ref,
                invalid_entry_indices: residues.invalid_entry_indices,
            }
        }
        None => BatchEvalOptions {
            mpnn_context: mpnn_ctx,
            indel_3d_context: indel_3d_ctx,
            site_track: residues.site_track,
            expressed_parent_residues: residues.expressed_batch_ref,
            invalid_entry_indices: residues.invalid_entry_indices,
            ..BatchEvalOptions::default()
        },
    }
}

fn eval_orphan_mpnn_batch_leaderboard(
    query: &ConstructAuditQuery<'_>,
    residues: BatchDmsResidues<'_>,
    ref_residues: &[Residue],
    ref_to_atom: &[Option<usize>],
    ddg_log_odds: &[[f32; 20]],
    (buried_mask, indel_3d_sites, atom_reliability, cofactor_blind_mask, mpnn_model): (
        &[bool],
        &[pvault_core::epistasis::Indel3dAtomSite],
        &[pvault_core::epistasis::SiteFusionReliability],
        &[bool],
        &'static str,
    ),
) -> anyhow::Result<(
    Option<BatchLeaderboardMeta>,
    Option<Vec<ConstructBatchRankEntry>>,
)> {
    let Some(seqs) = query.batch_construct_seqs.filter(|s| !s.is_empty()) else {
        return Ok((None, None));
    };
    let mpnn_core_span = residues
        .batch_ref
        .is_some_and(|r| r == ref_residues)
        .then_some(residues.parent_folded_core_cargo_span)
        .flatten();
    let mut res = pvault_core::epistasis::evaluate_mpnn_3d_only_batch_with_3d_options(
        ref_residues,
        ref_to_atom,
        ddg_log_odds,
        seqs,
        pvault_core::epistasis::Mpnn3dOnlyOptions {
            buried_core_atom_mask: (!buried_mask.is_empty()).then_some(buried_mask),
            parent_folded_core_span: mpnn_core_span,
            indel_3d_sites: Some(indel_3d_sites),
            atom_reliability: Some(atom_reliability),
            model_label: Some(mpnn_model),
            site_track: residues.site_track,
            expressed_parent_residues: residues.expressed_batch_ref,
            invalid_entry_indices: residues.invalid_entry_indices,
            site_safety: pvault_core::epistasis::EpistasisSiteSafetyContext {
                cofactor_blind_mpnn_atom_mask: (!cofactor_blind_mask.is_empty())
                    .then_some(cofactor_blind_mask),
                redox_regime: pvault_core::epistasis::CompartmentRedoxRegime::ReducingCytosol,
            },
        },
    )?;
    res.meta.mpnn_model = Some(mpnn_model.to_owned());
    Ok((Some(res.meta), Some(res.entries)))
}

fn try_evaluate_orphan_mpnn_3d_batch_and_dms(
    residues: BatchDmsResidues<'_>,
    cargo_cofactor_pocket_mask: Option<&[bool]>,
    primary_chain: Option<&ChainViabilityDto>,
    query: &ConstructAuditQuery<'_>,
    dms_top_k: usize,
    mpnn_models: Option<&pvault_query::service::MpnnModelSet>,
    mpnn_handoff: Option<&mut mpnn::PrimaryChainMpnnHandoff>,
) -> anyhow::Result<Option<BatchAndDmsEvalOutcome>> {
    // Single-authority Stage 3 -> Stage 4 3D admission (`INV-COH-41-ORPHAN-CLUSTER-DMS-EXCLUSIVITY-1`):
    // if an evaluated orphan chain rejected its candidate partial `.p3d` fragment under Stage 3
    // `has_sufficient_surface_3d_coverage` (`surface_audit.is_none()`, emitting `Surface3dSkipped`
    // and `OrphanUnverifiedNovelFold`), abstain from orphan `Mpnn3dOnly` scoring against that
    // rejected fragment so `dms_window`, `OrphanUnverifiedNovelFold`, and `DMS_WINDOW_UNALIGNED`
    // stay 100% mutually consistent.
    if query
        .candidate_seqs
        .is_some_and(roaring::RoaringBitmap::is_empty)
        || primary_chain.is_some_and(|ch| ch.cluster_id.is_none() && ch.surface_audit.is_none())
    {
        return Ok(None);
    }
    let (Some(models), Some(handoff)) = (mpnn_models, mpnn_handoff) else {
        return Ok(None);
    };
    let Some(p3d) = handoff.primary_3d.as_deref() else {
        return Ok(None);
    };
    if p3d.atoms0.is_empty() || p3d.atoms0.len() > pvault_3d::mpnn::MAX_MPNN_RESIDUES {
        return Ok(None);
    }
    let ref_residues = residues
        .batch_ref
        .filter(|r| !r.is_empty())
        .or_else(|| {
            (!handoff.cargo_residues.is_empty()).then_some(handoff.cargo_residues.as_slice())
        })
        .unwrap_or_else(|| p3d.active_3d_residues());
    let Some((overlaid_ref, ref_to_atom)) =
        mpnn::overlay_reference_onto_p3d_template(p3d, ref_residues)
    else {
        return Ok(None);
    };
    let atom_membrane_labels =
        pvault_3d::mpnn::build_atom_membrane_labels(ref_residues, &ref_to_atom, p3d.atoms0.len());
    let Some(eval) = handoff.mpnn_cache.eval_protein_mpnn(
        Some(models),
        p3d,
        &overlaid_ref,
        atom_membrane_labels.as_deref(),
    ) else {
        return Ok(None);
    };
    let ddg_out = eval.ddg;
    let buried_mask = mpnn::build_buried_core_atom_mask(p3d);
    let atom_reliability = handoff.mpnn_cache.build_atom_reliability_for_ref(
        p3d,
        ref_residues,
        &ref_to_atom,
        None,
        eval.provenance,
    );
    let indel_3d_sites = handoff.mpnn_cache.finalize_indel_3d_sites(
        p3d,
        &atom_reliability,
        Some(&ddg_out.ddg_log_odds),
    );
    let cofactor_blind_mask = handoff.mpnn_cache.cofactor_blind_atom_mask(p3d);
    let mpnn_model = if atom_membrane_labels.is_some() {
        "MembraneMPNN"
    } else {
        "ProteinMPNN"
    };
    let (batch_leaderboard_meta, batch_leaderboard) = eval_orphan_mpnn_batch_leaderboard(
        query,
        residues,
        ref_residues,
        &ref_to_atom,
        &ddg_out.ddg_log_odds,
        (
            &buried_mask,
            &indel_3d_sites,
            &atom_reliability,
            &cofactor_blind_mask,
            mpnn_model,
        ),
    )?;
    let redox_regime = resolve_dms_redox_regime(query.intent, primary_chain);
    let (dms_window, diag_outcomes) = eval_orphan_mpnn_dms_window(
        query.dms_span,
        residues.dms_frame,
        &Mpnn3dDmsEvalContext {
            p3d,
            ref_residues,
            ref_to_atom: &ref_to_atom,
            ddg_log_odds: &ddg_out.ddg_log_odds,
            cargo_cofactor_pocket_mask,
            site_safety: pvault_core::epistasis::EpistasisSiteSafetyContext {
                cofactor_blind_mpnn_atom_mask: (!cofactor_blind_mask.is_empty())
                    .then_some(&cofactor_blind_mask),
                redox_regime,
            },
        },
        primary_chain,
        dms_top_k,
    )?;

    Ok(Some(BatchAndDmsEvalOutcome {
        batch_leaderboard_meta,
        batch_leaderboard,
        dms_window,
        diag_outcomes,
    }))
}

fn eval_orphan_mpnn_dms_window(
    dms_span: Option<ConstructSpan1>,
    dms_frame: Option<DmsConstructFrame<'_>>,
    ctx: &Mpnn3dDmsEvalContext<'_>,
    primary_chain: Option<&ChainViabilityDto>,
    dms_top_k: usize,
) -> anyhow::Result<(
    Option<pvault_core::epistasis::WindowedDmsReport>,
    Vec<BatchDmsDiagOutcome>,
)> {
    let mut diag_outcomes = Vec::new();
    let dms_window = match dms_span {
        Some(span) => {
            let dms = evaluate_windowed_dms_mpnn_3d_only_in_frame(dms_frame, ctx, span, dms_top_k)?;
            if let Some(outcome) = BatchDmsDiagOutcome::from_dms_report(
                primary_chain.map(|c| c.chain_id),
                span,
                false,
                &dms,
            ) {
                diag_outcomes.push(outcome);
            }
            Some(dms)
        }
        None => None,
    };
    Ok((dms_window, diag_outcomes))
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

struct Mpnn3dDmsEvalContext<'a> {
    p3d: &'a pvault_query::service::discovery::PrecomputedCluster3d,
    ref_residues: &'a [Residue],
    ref_to_atom: &'a [Option<usize>],
    ddg_log_odds: &'a [[f32; 20]],
    cargo_cofactor_pocket_mask: Option<&'a [bool]>,
    site_safety: pvault_core::epistasis::EpistasisSiteSafetyContext<'a>,
}

fn evaluate_windowed_dms_mpnn_3d_only_in_frame(
    dms_frame: Option<DmsConstructFrame<'_>>,
    ctx: &Mpnn3dDmsEvalContext<'_>,
    requested_span: ConstructSpan1,
    dms_top_k: usize,
) -> anyhow::Result<WindowedDmsReport> {
    let Some(frame) = dms_frame.filter(|f| f.expressed_len > 0) else {
        return pvault_core::epistasis::scan_windowed_dms_mpnn_3d_only_with_safety(
            ctx.ref_residues,
            ctx.ref_to_atom,
            ctx.ddg_log_odds,
            (
                requested_span.start_1based(),
                requested_span.end_1based(),
                dms_top_k,
            ),
            ctx.cargo_cofactor_pocket_mask,
            ctx.site_safety,
        );
    };
    let mpnn_src = Some(pvault_core::epistasis::FitnessSource::Mpnn3dOnly);
    let Some(cargo_span) = frame.cargo_span_expressed else {
        return Ok(empty_unaligned_dms_report(requested_span, mpnn_src));
    };
    if frame.cargo_residues.is_empty() {
        return Ok(empty_unaligned_dms_report(requested_span, mpnn_src));
    }
    let inter_start = requested_span.start_1based().max(cargo_span.start_1based());
    let inter_end = requested_span.end_1based().min(cargo_span.end_1based());
    if inter_start > inter_end {
        return Ok(empty_unaligned_dms_report(requested_span, mpnn_src));
    }
    let cargo_shift = cargo_span.start_1based().saturating_sub(1);
    let local_start = inter_start.saturating_sub(cargo_shift);
    let local_end = inter_end.saturating_sub(cargo_shift);
    let owned_frame_to_atom: Option<Vec<Option<usize>>> =
        if frame.cargo_residues == ctx.ref_residues {
            None
        } else {
            let active_3d = ctx.p3d.active_3d_residues();
            let proj = pvault_core::types::FrameProjection::<
                pvault_core::types::Construct,
                pvault_core::types::ModelAtom,
            >::build(frame.cargo_residues, active_3d);
            Some(
                (0..frame.cargo_residues.len())
                    .map(|q| {
                        proj.project_raw_0based(q)
                            .map(pvault_core::types::Pos0::as_usize)
                            .filter(|&a| a < ctx.ddg_log_odds.len())
                    })
                    .collect(),
            )
        };
    let active_to_atom = owned_frame_to_atom.as_deref().unwrap_or(ctx.ref_to_atom);
    let local_dms = pvault_core::epistasis::scan_windowed_dms_mpnn_3d_only_with_safety(
        frame.cargo_residues,
        active_to_atom,
        ctx.ddg_log_odds,
        (local_start, local_end, dms_top_k),
        ctx.cargo_cofactor_pocket_mask,
        ctx.site_safety,
    )?;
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
        evaluated_double_mutants: 0,
        mutable_columns_count: 0,
        locked_columns_count: 0,
        locked_positions: Vec::new(),
        unaligned_positions: (requested_span.start_1based()..=requested_span.end_1based())
            .collect(),
        fitness_source,
        top_single_mutants: Vec::new(),
        top_double_mutants: Vec::new(),
        oxidizing_redox_cys_note: None,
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
        for m in &mut dms.top_single_mutants {
            if let Some(local_pos) = m.construct_pos {
                let exp_pos = pvault_core::types::ConstructPos1::new(
                    local_pos.get().saturating_add(cargo_shift),
                );
                m.construct_pos = exp_pos;
                let disp = exp_pos
                    .map(pvault_core::types::ConstructPos1::get)
                    .or_else(|| m.centroid_col.map(pvault_core::types::CentroidCol1::get))
                    .unwrap_or_else(|| local_pos.get());
                m.mutation_code = format!("{}{disp}{}", m.wt_aa, m.mut_aa);
            }
        }
        for dm in &mut dms.top_double_mutants {
            if let Some(local_i) = dm.construct_pos_i {
                dm.construct_pos_i = pvault_core::types::ConstructPos1::new(
                    local_i.get().saturating_add(cargo_shift),
                );
            }
            if let Some(local_j) = dm.construct_pos_j {
                dm.construct_pos_j = pvault_core::types::ConstructPos1::new(
                    local_j.get().saturating_add(cargo_shift),
                );
            }
            let disp_i = dm.construct_pos_i.map_or(
                dm.centroid_col_i.get(),
                pvault_core::types::ConstructPos1::get,
            );
            let disp_j = dm.construct_pos_j.map_or(
                dm.centroid_col_j.get(),
                pvault_core::types::ConstructPos1::get,
            );
            dm.mutation_code = format!(
                "{}{disp_i}{}+{}{disp_j}{}",
                dm.wt_i, dm.mut_i, dm.wt_j, dm.mut_j
            );
        }
    }
    dms
}

#[derive(Copy, Clone)]
struct DmsMpnnAlignment<'a> {
    batch_ref: Option<&'a [Residue]>,
    primary_3d: Option<&'a PrecomputedCluster3d>,
    mpnn_ctx: Option<pvault_core::epistasis::BatchMpnnContext<'a>>,
    redox_regime: pvault_core::epistasis::CompartmentRedoxRegime,
}

fn evaluate_windowed_dms_in_frame(
    h_table: &HoistedClusterEpistasisTable,
    dms_frame: Option<DmsConstructFrame<'_>>,
    cargo_cofactor_pocket_mask: Option<&[bool]>,
    requested_span: ConstructSpan1,
    dms_top_k: usize,
    mpnn: DmsMpnnAlignment<'_>,
) -> anyhow::Result<WindowedDmsReport> {
    let Some(frame) = dms_frame.filter(|f| f.expressed_len > 0) else {
        return h_table.scan_windowed_dms_with_safety(
            None,
            requested_span.start_1based(),
            requested_span.end_1based(),
            dms_top_k,
            pvault_core::epistasis::WindowedDmsScanOptions {
                extra_locked_construct_mask: None,
                mpnn_context: mpnn.mpnn_ctx,
                redox_regime: mpnn.redox_regime,
            },
        );
    };
    let Some(cargo_span) = frame.cargo_span_expressed else {
        return Ok(empty_unaligned_dms_report(requested_span, None));
    };
    if frame.cargo_residues.is_empty() {
        return Ok(empty_unaligned_dms_report(requested_span, None));
    }
    let inter_start = requested_span.start_1based().max(cargo_span.start_1based());
    let inter_end = requested_span.end_1based().min(cargo_span.end_1based());
    if inter_start > inter_end {
        return Ok(empty_unaligned_dms_report(requested_span, None));
    }
    let cargo_shift = cargo_span.start_1based().saturating_sub(1);
    let local_start = inter_start.saturating_sub(cargo_shift);
    let local_end = inter_end.saturating_sub(cargo_shift);
    let needs_reproj = mpnn.batch_ref != Some(frame.cargo_residues);
    let owned_cargo_to_atom: Option<Vec<Option<usize>>> = if needs_reproj {
        mpnn.mpnn_ctx.zip(mpnn.primary_3d).map(|(ctx, p3d)| {
            let active_3d = p3d.active_3d_residues();
            let proj = pvault_core::types::FrameProjection::<
                pvault_core::types::Construct,
                pvault_core::types::ModelAtom,
            >::build(frame.cargo_residues, active_3d);
            (0..frame.cargo_residues.len())
                .map(|q| {
                    proj.project_raw_0based(q)
                        .map(pvault_core::types::Pos0::as_usize)
                        .filter(|&a| a < ctx.ddg_log_odds.len())
                })
                .collect()
        })
    } else {
        None
    };
    let aligned_mpnn_ctx = mpnn.mpnn_ctx.map(|mut ctx| {
        if needs_reproj {
            ctx.ref_to_mpnn_atom = owned_cargo_to_atom.as_deref();
        }
        ctx
    });
    let local_dms = h_table.scan_windowed_dms_with_safety(
        Some(frame.cargo_residues),
        local_start,
        local_end,
        dms_top_k,
        pvault_core::epistasis::WindowedDmsScanOptions {
            extra_locked_construct_mask: cargo_cofactor_pocket_mask,
            mpnn_context: aligned_mpnn_ctx,
            redox_regime: mpnn.redox_regime,
        },
    )?;
    Ok(rebase_dms_report_to_expressed_frame(
        local_dms,
        requested_span,
        (inter_start, inter_end),
        cargo_shift,
    ))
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
/// per-terminus overhang eligibility flooring (`>= 15 aa` or terminal IDR/crop trim), and 3-tier
/// precedence (`RW-3`). Returns `None` when the entire cargo is a folded core (zero terminal
/// IDR attenuation).
pub(crate) fn derive_parent_folded_core_cargo_span(
    prepared: &frames::ValidPreparedChain,
    primary_chain: &ChainViabilityDto,
) -> Option<(usize, usize)> {
    const MIN_TRIM_PER_TERMINUS_AA: usize = 15;
    let cargo_len = prepared.cargo_chain.residues.len();
    if cargo_len < pvault_core::biophysics::MIN_MATURE_CORE_LEN {
        return None;
    }
    let eval_offset0 = prepared.builtin_fusion.map_or(0usize, |hit| {
        usize::from(hit.cargo_span_1based.start_1based().saturating_sub(1))
    });
    let batch_ref_offset0 = eval_offset0.saturating_add(usize::from(prepared.cargo_offset_in_eval));

    let crop_opt = primary_chain.soluble_core_crop.as_ref();
    let rebased_crop_span = crop_opt
        .filter(|c| c.crop_applied)
        .and_then(|c| c.recommended_span)
        .and_then(|sp| rebase_expressed_span_to_cargo_0based(sp, batch_ref_offset0, cargo_len));
    let mut rebased_idrs: Vec<(usize, usize)> = crop_opt
        .map(|c| {
            c.topology_spans
                .iter()
                .filter(|ts| ts.kind == TopologySpanKind::LowComplexityIdr)
                .filter_map(|ts| {
                    rebase_expressed_span_to_cargo_0based(ts.span, batch_ref_offset0, cargo_len)
                })
                .collect()
        })
        .unwrap_or_default();
    rebased_idrs.sort_unstable();

    let has_n_term_idr = rebased_idrs.iter().any(|&(lo, _)| lo == 0);
    let has_c_term_idr = rebased_idrs.iter().any(|&(_, hi)| hi + 1 == cargo_len);
    let crop_trims_n = rebased_crop_span.is_some_and(|(lo, _)| lo > 0);
    let crop_trims_c = rebased_crop_span.is_some_and(|(_, hi)| hi + 1 < cargo_len);
    let has_tighter_crop_or_idr = crop_trims_n || crop_trims_c || has_n_term_idr || has_c_term_idr;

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
            && has_tighter_crop_or_idr
        {
            continue;
        }
        dom_bounds = Some(match dom_bounds {
            Some((acc_lo, acc_hi)) => (acc_lo.min(lo), acc_hi.max(hi)),
            None => (lo, hi),
        });
    }
    if let Some((dom_lo, dom_hi)) = dom_bounds {
        let core_q_lo = if dom_lo >= MIN_TRIM_PER_TERMINUS_AA || crop_trims_n || has_n_term_idr {
            dom_lo
        } else {
            0
        };
        let c_tail = cargo_len.saturating_sub(1).saturating_sub(dom_hi);
        let core_q_hi = if c_tail >= MIN_TRIM_PER_TERMINUS_AA || crop_trims_c || has_c_term_idr {
            dom_hi
        } else {
            cargo_len - 1
        };
        if core_q_lo <= core_q_hi && (core_q_lo > 0 || core_q_hi + 1 < cargo_len) {
            return Some((core_q_lo, core_q_hi));
        }
    }

    // Tier 2: Rebased `soluble_core_crop.recommended_span` when `crop_applied == true`.
    if let Some((lo, hi)) = rebased_crop_span
        && lo <= hi
        && (lo > 0 || hi + 1 < cargo_len)
    {
        return Some((lo, hi));
    }

    // Tier 3: Complement of strictly terminal `LowComplexityIdr` spans touching 0 or cargo_len - 1.
    let mut n_idr_end = 0usize;
    for &(lo, hi) in &rebased_idrs {
        if lo <= n_idr_end {
            n_idr_end = n_idr_end.max(hi.saturating_add(1));
        }
    }
    let mut c_idr_start = cargo_len;
    for &(lo, hi) in rebased_idrs.iter().rev() {
        if hi.saturating_add(1) >= c_idr_start {
            c_idr_start = c_idr_start.min(lo);
        }
    }
    if n_idr_end < c_idr_start
        && (c_idr_start - n_idr_end) >= pvault_core::biophysics::MIN_MATURE_CORE_LEN
        && (n_idr_end > 0 || c_idr_start < cargo_len)
    {
        return Some((n_idr_end, c_idr_start - 1));
    }
    None
}

/// Projects a 0-based inclusive cargo-frame folded-core interval `[core_q_lo..=core_q_hi]` onto
/// aligned 0-based inclusive centroid column bounds `(core_first_col, core_last_col)` (`RW-3`).
pub(crate) fn project_cargo_span_to_centroid_cols(
    batch_ref: &[Residue],
    centroid: &[Residue],
    core_cargo_span: (usize, usize),
) -> Option<(usize, usize)> {
    let (core_q_lo, core_q_hi) = core_cargo_span;
    if batch_ref.is_empty() || centroid.is_empty() || core_q_lo > core_q_hi {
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
    first_col.zip(last_col)
}

#[cfg(test)]
mod wave2_periodic_and_composite_furin_tests {
    use super::*;
    use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
    use pvault_core::biophysics::LinkerClass;
    use pvault_core::types::{CanonicalSpan0, StructureSource};
    use std::sync::Arc;

    fn parse_res(s: &str) -> Vec<Residue> {
        s.bytes().filter_map(Residue::from_ascii).collect()
    }

    fn make_projected_domain(
        acc: &str,
        secondary_acc: Option<&str>,
        template_seq: &str,
        construct_res: &[Residue],
        s1: u16,
        e1: u16,
    ) -> (
        crate::dto::ProjectedDomainTemplateDto,
        crate::structural_model::ProjectedDomain3d,
    ) {
        let t_res = parse_res(template_seq);
        let pi = std::f32::consts::PI;
        let angles = vec![(-58.0_f32.to_radians(), -47.0_f32.to_radians(), pi); t_res.len()];
        let atoms = synthesize_ideal_backbone(&t_res, &angles);
        let mut frame = AnchoredTorsionFrame::from_cartesian(&t_res, &atoms, None).expect("frame");
        frame.quality_q = vec![20; t_res.len()];
        let len_u16 = u16::try_from(t_res.len()).expect("u16");
        let resolved = pvault_storage::p3d::ResolvedSequenceEnsemble3D {
            source: pvault_storage::p3d::EnsembleResolutionSource::LinkedStructureVault {
                chain_id: pvault_core::types::P3dChainId::new(0).expect("cid"),
            },
            structure_source: Some(StructureSource::WwPdb),
            license: None,
            chain_residues: t_res.clone(),
            ensemble: pvault_storage::p3d::StoredEnsemble3D {
                state0: frame,
                variant_deltas: Vec::new(),
            },
            states_3di: Some(pvault_3d::state3di::extract_3di_sequence(&atoms)),
            span: CanonicalSpan0::from_raw(0, len_u16),
            full_chain_len: Some(len_u16),
            termini: pvault_core::types::SequenceTermini::BOTH_INTACT,
            ref_segments: Vec::new(),
            seqres_n_lead: 0,
            seqres_c_tail: 0,
            mean_plddt: None,
            mean_b_factor: Some(20.0),
            resolution_angstroms: Some(1.8),
            primary_accession: Some(acc.to_owned()),
            secondary_accession: secondary_acc.map(str::to_owned),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        };
        let p3d = Arc::new(PrecomputedCluster3d {
            rep_residues: t_res.clone(),
            resolved_3d: resolved,
            atoms0: atoms,
        });
        let s0 = usize::from(s1 - 1);
        let e0 = usize::from(e1);
        let rmap = crate::structural_model::DomainResidueMap::contiguous(s0, e0);
        let local_slice = rmap.extract_residues(construct_res);
        let proj = crate::projection::AtomConstructProjection::build(&p3d, &local_slice);
        let span = ConstructSpan1::from_raw_1based(s1, e1).expect("span");
        let dto = crate::dto::ProjectedDomainTemplateDto {
            query_span: span,
            template_accession: acc.to_owned(),
            template_source: Some(StructureSource::WwPdb),
            identity_pct: 99,
            mapped_residues: u16::try_from(e0 - s0).unwrap_or(u16::MAX),
        };
        let topology = crate::structural_model::DomainTopologySpan::from_segments_0based(
            &[(s0, e0)],
            construct_res.len(),
        )
        .expect("topology");
        let dom = crate::structural_model::ProjectedDomain3d {
            topology,
            residue_map: rmap,
            template: p3d,
            projection: proj,
            vetted_cofactor_contacts: super::holo_propagate::VettedCofactorContactsBuf::default(),
            verified_cofactor_spans: Vec::new(),
            propagated_metal_cys_construct_indices: Vec::new(),
            provenance_segments: vec![dto.clone()],
            per_res_hse: Vec::new(),
            max_sap_8a: 0.0,
            atom_topo_mask: pvault_core::types::FrameMask::from_vec(vec![false; t_res.len()]),
            fold_authority: crate::crop_3d::GlobularFoldAuthority::GlobularCompact,
        };
        (dto, dom)
    }

    #[test]
    fn inv4_exact_interval_union_periodic_repeat_rejects_overlapping_double_count() {
        // p = 5, len = 47: three overlapping 15-aa exact periodic runs sharing 4-aa tails:
        // Run 1: [0..15) = "ABCDE"*3 (using valid AA "AGVLI"*3)
        // Run 2: [11..26) = "VLIAG"*3 -> overlaps [11..15) = 4 aa!
        // Wait: "AGVLIAGVLIAGVLI" (0..15) ends with "GVLI"; extend with "X" then 2 more runs:
        // Exact construction:
        //   0..15: "AGVLI" * 3  (15 aa, p=5)
        //  11..26: starts at 11 ("GVLI" + "D"), so 15..26 = "D" + "GVLID"*2 -> [11..26) = "GVLID"*3 (15 aa)
        //  22..37: starts at 22 ("VLID" + "K"), so 26..37 = "K" + "VLIDK"*2 -> [22..37) = "VLIDK"*3 (15 aa)
        //  37..47: 10 non-periodic aa "WYFHNMQPTC"
        // Naive sum = 15 + 15 + 15 = 45/47 (95.7% >= 80%), exact union = 37/47 (78.7% < 80%)!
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

        // Canonical synthetic linkers MUST detect with coverage_pct <= 100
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
        // Short (< 20 aa) and non-periodic globular sequences MUST abstain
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
    fn inv5_composite_chimera_furin_handles_5aa_slip_boundary_touch_same_gene_and_intent() {
        let dom1 = "MNIFEMLRIDEGLRLKIYKDTEGYYTIGIGHLLTKSPSLNAAKSELDKAIGRNTNGVITK";
        let dom2 = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYN";
        // Polyubiquitin-like template whose N-terminus ends in RLRGG (R exact-matches slipped R!)
        let polyubq_tpl = format!("RLRGG{dom2}");
        let seq = format!("{dom1}KRRKRR{dom2}");
        let res = parse_res(&seq);
        let d1_end = u16::try_from(dom1.len()).expect("u16");
        // Simulate 5-aa boundary slip where next starts 5 aa inside KRRKRR (`RRKRR` -> `RLRGG` has R==R!)
        let slipped_next_start = d1_end + 2;
        let seq_end = u16::try_from(seq.len()).expect("u16");
        let (dto1, p1) = make_projected_domain("5JDT_A", Some("P00720"), dom1, &res, 1, d1_end);
        let (dto2, p2) = make_projected_domain(
            "6Q00_A",
            Some("P0CG48"),
            &polyubq_tpl,
            &res,
            slipped_next_start,
            seq_end,
        );
        let mut linkers = Vec::new();
        screen_composite_chimera_secreted_furin_linkers(
            &res,
            &[dto1.clone(), dto2.clone()],
            &[p1, p2],
            ConstructCompartmentIntent::Secreted,
            None,
            &[],
            &mut linkers,
        );
        assert_eq!(
            linkers.len(),
            1,
            "5-aa R==R slip must trim to anchor and detect KRRKRR"
        );
        assert_eq!(linkers[0].sequence, "KRRKRR");
        assert_eq!(linkers[0].linker_class, LinkerClass::NaturalInterdomain);
        assert_eq!(
            linkers[0].protease_liability.as_deref(),
            Some(COMPOSITE_CHIMERA_FURIN_LIABILITY_LABEL)
        );

        // Same-gene multi-template natural protein (1N8Z_B + AF-P01857-F1 sharing P01857) MUST abstain
        let (sg1, sp1) = make_projected_domain("1N8Z_B", Some("P01857"), dom1, &res, 1, d1_end);
        let (sg2, sp2) = make_projected_domain(
            "AF-P01857-F1",
            Some("P01857"),
            dom2,
            &res,
            d1_end + 7,
            seq_end,
        );
        let mut same_gene_linkers = Vec::new();
        screen_composite_chimera_secreted_furin_linkers(
            &res,
            &[sg1, sg2],
            &[sp1, sp2],
            ConstructCompartmentIntent::Secreted,
            None,
            &[],
            &mut same_gene_linkers,
        );
        assert!(
            same_gene_linkers.is_empty(),
            "same-gene multi-template must abstain"
        );

        // Cytosolic intent and P1'=Pro (KRRKRP) MUST abstain
        let seq_pro = format!("{dom1}KRRKRP{dom2}");
        let res_pro = parse_res(&seq_pro);
        let (p_dto1, p_p1) =
            make_projected_domain("5JDT_A", Some("P00720"), dom1, &res_pro, 1, d1_end);
        let (p_dto2, p_p2) = make_projected_domain(
            "6Q00_A",
            Some("P0CG48"),
            dom2,
            &res_pro,
            d1_end + 7,
            seq_end,
        );
        let mut pro_linkers = Vec::new();
        screen_composite_chimera_secreted_furin_linkers(
            &res_pro,
            &[p_dto1, p_dto2],
            &[p_p1, p_p2],
            ConstructCompartmentIntent::Secreted,
            None,
            &[],
            &mut pro_linkers,
        );
        assert!(pro_linkers.is_empty(), "P1'=Pro must block Furin cleavage");
    }
}
