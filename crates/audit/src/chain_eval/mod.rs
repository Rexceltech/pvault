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
    classify_tm_helix_3d_slab_evidence,
};

pub(crate) use self::biology::{
    ChainBiologyClass, ChainCopyStoichiometry, ChainTopologyClass, IgBiologyClass,
    ResolvedSignalPeptide,
};
#[cfg(test)]
pub(crate) use self::clade_violations::{
    FitnessAnchoringMode, FitnessUnanchoredGuard, FitnessViolationSeverityCap,
    build_buried_structured_core_centroid_states, has_high_confidence_core_deletion,
};
#[cfg(test)]
pub(super) use self::diagnostics_view::{
    count_post_sp_mature_cysteines, evaluate_mature_buffer_and_boundary_caps_with_crop,
    filter_liability_motifs_to_bounds,
};
#[cfg(test)]
pub(super) use self::domain_cover::MultiDomainFitnessAccumulator;
#[cfg(test)]
pub(crate) use self::domain_cover::collect_unscored_out_of_domain_positions;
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
    OrganelleTargetingAbstention, OrganelleTargetingKind, OrganelleTargetingOutcome,
};
pub(crate) use self::outcomes::{
    ChainBayesianEvidence, CladeEvalOutcome, CropDecision, DeepCladeEvidence, DomainCompleteness,
    FitnessEvalOutcome, FitnessVerdict, InterchainDisulfideCoverage, LinkerEvalOutcome,
    MonomericSecretedCysGuardReason, ProssDeepCladeEvidence, ProtectedMonomericSecretedCys,
    RescueReportMeta, RescueTrackOutcome, ShallowCladeReason, SolubleCropAbstentionReason,
    SurfaceCysEval, SurfaceCysEvalContext, UnmodeledSecretedCysGuard, is_cppcp_or_igg_hinge_cys,
    is_in_ig_constant_or_tail,
};
#[cfg(test)]
pub(crate) use self::outcomes::{
    CladeAlignmentStats, CropAbstentionReason, CropReason, ReferenceAnchor,
};
pub(crate) use self::spine::{AssemblyInterfaceMaskInput, HeaderTemplatePin};
#[cfg(test)]
pub(crate) use pvault_core::types::ReferenceAccessionTier;

use self::diagnostics_view::{
    SingleTemplateRescueInput, assemble_and_finalize_chain_viability,
    evaluate_chain_mature_and_cropped_buffers, finalize_chain_evo_3d_surface_and_rescue,
};
use self::domain_cover::ChainDomainArchitecture;
#[cfg(not(test))]
use self::domain_cover::select_non_overlapping_domain_cover;
use self::frames::{CargoToExpressedFrame, ExpressedSpContext};
use self::motifs::{MotifMergePdomInputs, partition_and_merge_chain_motifs};
use super::diagnostics::{AuditDiagnosticCode, ChainTwoSliceDiagnostics, OrthologComplexContext};
use super::dto::{
    ChainSurfaceAuditDto, ChainViabilityDto, CofactorAnnotationDto, ConstructAuditQuery,
    ConstructDiagnosticItemDto, ConstructDomainSpanDto, ConstructTemplateMutationDto,
    OrthologBackupDto,
};
use super::linkers_orthologs::{
    BackupOrthologCollection, BackupOrthologQueryCtx, ChainVaultAnnotations,
    DomainEvalChainContext, IgClassifyInput, LabeledDomainSpan, PdomFamilySummary,
    PreDomakPdomResult, classify_ig_biology_class, is_native_cytoplasmic_nterm_aligned,
    is_pure_cytoplasm_compartment_hint, resolve_large_n_fusion_tag,
};
use super::rescue::{ProssRescueAbstention, SerpRescueAbstention};
use super::structural_model::ChainStructuralModel;
use super::surface_and_rescue::PrecomputedChainSpineCore;
use pvault_core::biophysics::{
    BiophysicsSummaryDto, BuiltInFusionTagHit, CleavageEvalOptions, CleavageMatureProfileDto,
    ConstructCompartmentIntent, ConstructDiagnosticCategory, ConstructDiagnosticSeverity,
    ConstructPreFlightStatus, CoreAnchorKind, ExtremeCTagPolicy, FusionTagTerminus,
    IsoelectricBufferAuditDto, MembraneNTermTopology, PredictedSpClampPolicy,
    SignalPeptideOverride, SignalPeptideProvenance, SolubleCoreCropDto,
    TerminalBoundaryCapAuditDto, TopologySpanKind, compute_soluble_core_crop_with_anchors_and_sp,
};
use pvault_core::epistasis::{
    BatchEvalOptions, BatchParentPolicy, ColumnEpistasisReport, ConstructBatchRankEntry,
    EpistasisGatingMode, MAX_CONSTRUCT_BATCH_SIZE,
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

#[derive(Default)]
pub(super) struct ChainEvolutionaryAnd3dExtras {
    pub(super) clade_outcome: CladeEvalOutcome,
    /// Single unified mutational `ΔE` fitness outcome covering MSA-only, `MsaPlusMpnn3d`, and
    /// standalone `Mpnn3dOnly` scoring (`INV-PR3-ANCHOR-COMPILE-TIME-1`).
    pub(super) fitness_outcome: FitnessEvalOutcome,
    pub(super) pross_outcome:
        RescueTrackOutcome<pvault_3d::ProssRescueMutationDto, ProssRescueAbstention>,
    pub(super) serp_outcome: RescueTrackOutcome<pvault_3d::SerpPatchDto, SerpRescueAbstention>,
    pub(super) rescue_meta: Option<RescueReportMeta>,
    pub(super) clade_neff: Option<f32>,
    pub(super) clade_profile: Option<CladeConservationProfile>,
    pub(super) aligned_query_cols: Option<Vec<Option<CentroidCol0>>>,
    pub(super) domain_evo_cache: Vec<CachedDomainEvoEntry>,
    /// Unified Stage 3 structural model (`0..=N` [`ProjectedDomain3d`] domains) acting as the
    /// exclusive single source of truth for primary template, surface/redox, holo-cofactors,
    /// pocket mask, experimental coverage flags, per-domain N-glyc 3D steric evidence, and
    /// composite linker/mutation gating (`RW-4`, `INV-PR1-STRUCTURAL-MODEL-SSOT-3`).
    pub(super) structural_model: ChainStructuralModel,
}

impl ChainEvolutionaryAnd3dExtras {
    #[inline]
    pub(super) fn resolved_fitness_outcome(&self) -> &FitnessEvalOutcome {
        &self.fitness_outcome
    }
}

/// Per-chain audit execution regime (`INV-AUDIT-SHORT-CIRCUIT-5`, `INV-W1A-X-GUARD-3LAYER-2`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum ChainAuditExecutionMode {
    /// Normal protein chain audited across 1D biophysics, homology, 3D, and evolutionary layers.
    FullProtein,
    /// Chain `< SYNCMER_BYPASS_QUERY_LEN` (`16 aa`) on a large unfiltered vault: runs fast $O(L)$
    /// 1D biophysics/cleavage/buffer/N-degron checks and skips homology/3D search cleanly.
    ShortPeptide1dOnly,
    /// Chain `< MIN_PROTEIN_AUDIT_PEPTIDE_LEN` (`10 aa`, e.g., single-residue `"M"`): flagged
    /// `TOO_SHORT_PEPTIDE` and short-circuits globular biophysics, topology, hydropathy, buffer/pI,
    /// homology, and 3D pipelines cleanly (`INV-P2-7-ULTRA-SHORT-PEPTIDE`).
    TooShortPeptideShortCircuit,
    /// Chain flagged `NUCLEOTIDE_LIKE_SEQUENCE`: short-circuits homology, 3D, motif/cofactor,
    /// and downstream biophysical diagnostics while preserving `InputValidation` diagnostics.
    NucleotideLikeShortCircuit,
    /// Chain flagged `AMBIGUOUS_RESIDUE_SEQUENCE`: short-circuits homology, 3D, motif/cofactor,
    /// and downstream biophysical diagnostics while preserving `InputValidation` diagnostics.
    AmbiguousSequenceShortCircuit,
}

impl ChainAuditExecutionMode {
    #[inline]
    pub(crate) const fn is_valid_protein(self) -> bool {
        matches!(self, Self::FullProtein | Self::ShortPeptide1dOnly)
    }

    #[inline]
    pub(crate) const fn is_short_circuit(self) -> bool {
        matches!(
            self,
            Self::TooShortPeptideShortCircuit
                | Self::NucleotideLikeShortCircuit
                | Self::AmbiguousSequenceShortCircuit
        )
    }

    /// Monotonic precedence rank for short-circuit conflict resolution (`INV-P2-7-ULTRA-SHORT-PEPTIDE`):
    /// `AmbiguousSequenceShortCircuit > NucleotideLikeShortCircuit > TooShortPeptideShortCircuit > ShortPeptide1dOnly > FullProtein`.
    #[inline]
    pub(crate) const fn precedence_rank(self) -> u8 {
        match self {
            Self::FullProtein => 0,
            Self::ShortPeptide1dOnly => 1,
            Self::TooShortPeptideShortCircuit => 2,
            Self::NucleotideLikeShortCircuit => 3,
            Self::AmbiguousSequenceShortCircuit => 4,
        }
    }
}

pub(crate) struct PrecomputedChainSpine {
    pub(super) matched_motifs: Vec<pvault_query::prosite::MatchedCatalogMotifDto>,
    pub(super) pre_resolved_3d: Option<std::sync::Arc<PrecomputedCluster3d>>,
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
    pub(super) execution_mode: ChainAuditExecutionMode,
    pub(super) stoichiometry: ComplexStoichiometryKind,
    pub(super) paired_tax_ids: &'a [TaxId],
    /// Full expressed construct sequence (`1..=L_exp`).
    pub(super) expressed_chain: &'a ParsedFastaChain,
    /// Cargo-frame evaluation chain (`1..=L_cargo`; identical to `expressed_chain` when
    /// `builtin_fusion.is_none()`).
    pub(super) chain: &'a ParsedFastaChain,
    pub(super) builtin_fusion: Option<BuiltInFusionTagHit>,
    pub(super) cluster_hits: &'a [TransitiveClusterHit],
    pub(super) exact_member_anchor: Option<crate::ExactMemberAnchor>,
    pub(super) explicit_parent: Option<&'a crate::dto::ResolvedParentChain>,
    pub(super) bundle_opt: Option<&'a SynthesizedMsaBundle>,
    pub(super) query: &'a ConstructAuditQuery<'a>,
    pub(super) cluster_pin: crate::ClusterPin,
    pub(super) seeded_unique_member_sid: Option<SeqId>,
    pub(super) spine: &'a PrecomputedChainSpine,
    pub(super) is_multi_copy_expressed_class: bool,
}

/// Builds a consistent short-circuit [`ChainViabilityDto`] for a `TOO_SHORT_PEPTIDE`,
/// `NUCLEOTIDE_LIKE_SEQUENCE`, or `AMBIGUOUS_RESIDUE_SEQUENCE` chain with `None` for all four
/// biophysical sub-audits (`cleavage_profile`, `buffer_audit`, `boundary_cap_audit`,
/// `soluble_core_crop`), eliminating synthetic `active_pi = 7.0` / `IsoelectricCrash` /
/// `NDegronStabilityTier::Stable` artifacts (`INV-W2A-NUCLEOTIDE-SHORT-CIRCUIT-5`,
/// `INV-W1A-X-GUARD-3LAYER-2`, `P1-9`).
pub(crate) fn build_short_circuit_chain_dto(
    idx: usize,
    chain: &ParsedFastaChain,
    mode: ChainAuditExecutionMode,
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
        signal_peptide_provenance: None,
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
        status: if mode == ChainAuditExecutionMode::TooShortPeptideShortCircuit {
            ConstructPreFlightStatus::Warning
        } else {
            ConstructPreFlightStatus::Error
        },
        liability_motifs: Vec::new(),
        compartment_hints: Vec::new(),
        cofactors: Vec::new(),
        backup_orthologs: Vec::new(),
        cleavage_profile: None,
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
    pub(super) soluble_core_crop: SolubleCoreCropDto,
    pub(super) crop_abstention_reason: Option<Cow<'static, str>>,
    pub(super) centroid_residues: Option<&'a [Residue]>,
    pub(super) intact_vault_ref: Option<(&'a [Residue], pvault_core::types::SequenceTermini)>,
    pub(super) domains: Vec<ConstructDomainSpanDto>,
    pub(super) template_mutations: Vec<ConstructTemplateMutationDto>,
    pub(super) linker_eval: LinkerEvalOutcome,
    pub(super) evo_3d: ChainEvolutionaryAnd3dExtras,
    pub(super) epistasis_gating_mode: Option<EpistasisGatingMode>,
    pub(super) epistasis: Option<ColumnEpistasisReport>,
    pub(super) cleavage_opts: CleavageEvalOptions,
    pub(super) biology: ChainBiologyClass,
    pub(super) bayesian_evidence: ChainBayesianEvidence,
    pub(super) organelle_outcome: OrganelleTargetingOutcome,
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
    pub(crate) biology: ChainBiologyClass,
    pub(crate) diagnostics: ChainTwoSliceDiagnostics,
    pub(crate) hoisted: Option<HoistedEpistasisTuple>,
    /// Expressed-frame verified 3D cofactor-pocket mask (`len == expressed_len`, `Some` iff at
    /// least one verified 3D cofactor-coordinating/pocket residue is marked `true`).
    pub(crate) expressed_cofactor_pocket_mask: Option<Vec<bool>>,
    pub(crate) mpnn_cache: mpnn::ChainMpnnCache,
    /// Authoritative primary 3D template handed off from `ChainStructuralModel` to downstream
    /// `PrimaryChainMpnnHandoff` (`INV-PR1-STRUCTURAL-MODEL-SSOT-3`).
    pub(crate) primary_3d: Option<std::sync::Arc<PrecomputedCluster3d>>,
}

pub(super) struct EvaluatedChainEvoCrop3d {
    pub(super) evo_3d: ChainEvolutionaryAnd3dExtras,
    pub(super) hoisted_tuple: Option<HoistedEpistasisTuple>,
    pub(super) soluble_core_crop: SolubleCoreCropDto,
    pub(super) crop_abstention_reason: Option<Cow<'static, str>>,
    pub(super) mpnn_cache: mpnn::ChainMpnnCache,
}

/// Optional MPNN weights and per-chain cache handoff for primary-chain batch & DMS evaluation.
pub(crate) struct BatchDmsMpnnInput<'a> {
    pub(crate) models: Option<&'a pvault_query::service::MpnnModelSet>,
    pub(crate) handoff: Option<&'a mut mpnn::PrimaryChainMpnnHandoff>,
}

fn populate_domains_and_linkers_from_composite_3d(
    cargo_residues: &[Residue],
    projected_domains: &[super::dto::ProjectedDomainTemplateDto],
    intent: ConstructCompartmentIntent,
    target_core_bounds: Option<ConstructSpan1>,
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
    if !ChainTopologyClass::has_outer_membrane_hint(compartment_hints) {
        compartment_hints.push("outer_membrane".to_owned());
    }
}

struct SingleChainPostCropState {
    frame: CargoToExpressedFrame,
    expressed_sp_ctx: Option<ExpressedSpContext>,
    raw_expressed_sp_override: SignalPeptideOverride,
    resolved_sp: ResolvedSignalPeptide,
    bio: BiophysicsSummaryDto,
    annotations: ChainVaultAnnotations,
    raw_cofactor_hints: Vec<String>,
    pre_domak_pdom: PreDomakPdomResult,
    cargo_cleavage_opts: CleavageEvalOptions,
    expressed_cleavage_opts: CleavageEvalOptions,
    rescued_tm_spans: Vec<[u16; 2]>,
    evo_crop: EvaluatedChainEvoCrop3d,
}

fn extract_expressed_sp_context(
    expressed_slice: PolypeptideSlice<'_>,
    expressed_sp_override: SignalPeptideOverride,
    cargo_residues: &[Residue],
    cargo_sp_override: SignalPeptideOverride,
    frame: CargoToExpressedFrame,
) -> ExpressedSpContext {
    let expressed_bio = BiophysicsSummaryDto::from_polypeptide_with_sp_override(
        expressed_slice,
        expressed_sp_override,
    );
    let expressed_crop =
        compute_soluble_core_crop_with_anchors_and_sp(expressed_slice, &[], expressed_sp_override);
    let mut cleavage_pos = expressed_crop.signal_peptide_cleavage_pos;
    let mut topology_span = expressed_crop
        .topology_spans
        .into_iter()
        .find(|s| s.kind == TopologySpanKind::SignalPeptide);
    let mut has_signal_peptide = expressed_bio.has_signal_peptide || cleavage_pos.is_some();
    let mut provenance = expressed_bio
        .signal_peptide_provenance
        .or_else(|| has_signal_peptide.then_some(SignalPeptideProvenance::Predicted));

    // P0-5 / INV-SEAM-4: When an N-terminal built-in fusion (e.g., MBP-TEV-SP-Cargo) precedes a
    // cargo-leading secretory signal peptide, `eval_chain` lacked `N_INTACT` so detect the buried
    // leader directly on the cargo N-terminus and project it into expressed coordinates.
    let cargo_curated_negative = matches!(
        cargo_sp_override,
        SignalPeptideOverride::Curated {
            has_signal_peptide: false,
            ..
        }
    );
    if !has_signal_peptide
        && frame.is_shifted()
        && !cargo_curated_negative
        && !cargo_residues.is_empty()
    {
        let cargo_full = PolypeptideSlice::full_length(cargo_residues);
        let cargo_crop =
            compute_soluble_core_crop_with_anchors_and_sp(cargo_full, &[], cargo_sp_override);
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
            provenance = Some(match cargo_sp_override {
                SignalPeptideOverride::Curated { .. } => SignalPeptideProvenance::Curated,
                SignalPeptideOverride::Predicted => SignalPeptideProvenance::Predicted,
            });
        }
    }
    ExpressedSpContext {
        has_signal_peptide,
        provenance,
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

/// Borrowed reference sequences for optional batch ranking (cargo frame) and windowed DMS
/// scanning (tag-masked cargo alignment projected to expressed-construct frame,
/// `INV-DMS-FRAME-PARITY-1`).
#[derive(Copy, Clone, Debug, Default)]
pub(crate) struct BatchDmsResidues<'a> {
    pub(crate) batch_ref: Option<&'a [Residue]>,
    pub(crate) dms_frame: Option<DmsConstructFrame<'a>>,
    pub(crate) parent_folded_core_cargo_span: Option<(usize, usize)>,
}

struct ChainDomainMotifEvalInput<'a> {
    input: &'a SingleChainAuditInput<'a>,
    annotations: &'a super::linkers_orthologs::ChainVaultAnnotations,
    bio: &'a BiophysicsSummaryDto,
    soluble_core_crop: &'a SolubleCoreCropDto,
    cleavage_profile: &'a CleavageMatureProfileDto,
    evo_3d: &'a ChainEvolutionaryAnd3dExtras,
    raw_membrane_n_term_topology: pvault_core::biophysics::MembraneNTermTopology,
    loop_sidedness_posteriors: &'a [pvault_core::biophysics::LoopSidednessPosterior],
}

/// Assembles the sorted, deduplicated, untruncated set of 1-based redox-occupied cysteines
/// (disulfide-bridged or 3D metal-coordinated) in the current evaluation frame
/// (`INV-COF-SSOT-REDOX-3`, `INV-1.3`).
pub(super) fn collect_chain_redox_occupied_cys_1based(
    per_res_redox: &[ConstructPos1],
    spine: &PrecomputedChainSpine,
    surface_audit: Option<&ChainSurfaceAuditDto>,
) -> Vec<ConstructPos1> {
    let mut occupied: Vec<ConstructPos1> = per_res_redox.to_vec();
    for anchor in &spine.core.anchors {
        if anchor.kind == CoreAnchorKind::DisulfideBridge {
            if let Some(p1) = ConstructPos1::new(anchor.core_start_pos()) {
                occupied.push(p1);
            }
            if let Some(p2) = ConstructPos1::new(anchor.core_end_pos()) {
                occupied.push(p2);
            }
        }
    }
    for (idx, &is_ss) in spine
        .interchain_disulfide_mask
        .as_bool_slice()
        .iter()
        .enumerate()
    {
        if is_ss && let Some(pos1) = idx.checked_add(1).and_then(ConstructPos1::try_from_usize) {
            occupied.push(pos1);
        }
    }
    for &q_idx in &spine.propagated_metal_cys_construct_indices {
        if let Some(pos1) = q_idx.checked_add(1).and_then(ConstructPos1::try_from_usize) {
            occupied.push(pos1);
        }
    }
    if let Some(sa) = surface_audit {
        for p in &sa.disulfide_pairs {
            occupied.push(p.res_i_1based);
            occupied.push(p.res_j_1based);
        }
        occupied.extend_from_slice(&sa.metal_coordinated_residues);
    }
    occupied.sort_unstable();
    occupied.dedup();
    occupied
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

fn apply_composite_domain_3d_outcome(
    evo_3d: &mut ChainEvolutionaryAnd3dExtras,
    composite: crate::composite_3d::CompositeDomain3dOutcome,
) {
    evo_3d.structural_model = composite.structural_model;
    evo_3d.pross_outcome = composite.pross_outcome;
    evo_3d.serp_outcome = composite.serp_outcome;
    evo_3d.rescue_meta = composite.rescue_meta;
}

#[derive(Copy, Clone)]
struct SpClampCropContext<'a> {
    frame: CargoToExpressedFrame,
    raw_expressed_sp_override: SignalPeptideOverride,
    suppress_native_c_tag: bool,
    domain_arch: &'a ChainDomainArchitecture<'a>,
    compartment_hints: &'a [String],
}

#[derive(Copy, Clone)]
struct ChainEvoCrop3dContext {
    topology_class: ChainTopologyClass,
    raw_membrane_n_term_topology: MembraneNTermTopology,
    has_signal_peptide: bool,
    ig_class: IgBiologyClass,
    pre_abstention_reason: Option<SolubleCropAbstentionReason>,
}

struct SingleTemplateSurface3dArgs<'a> {
    input: &'a SingleChainAuditInput<'a>,
    active_crop: &'a SolubleCoreCropDto,
    fold_authority: Option<crate::crop_3d::GlobularFoldAuthority>,
    crop_3d_ctx: ChainEvoCrop3dContext,
    hoisted: Option<&'a HoistedClusterEpistasisTable>,
    cleavage_opts: CleavageEvalOptions,
    labeled_domains: &'a [crate::linkers_orthologs::LabeledDomainSpan],
    mpnn_models: Option<&'a pvault_query::service::MpnnModelSet>,
}

fn evaluate_single_template_3d_surface_and_rescue<S: VaultStorage>(
    evo_3d: &mut ChainEvolutionaryAnd3dExtras,
    args: &SingleTemplateSurface3dArgs<'_>,
    mpnn_cache: &mut mpnn::ChainMpnnCache,
) {
    let SingleTemplateSurface3dArgs {
        input,
        active_crop,
        fold_authority,
        crop_3d_ctx,
        hoisted,
        cleavage_opts,
        labeled_domains,
        mpnn_models,
    } = *args;
    let chain_slice = input.chain.as_polypeptide_slice();
    let spine = input.spine;
    let msa_conservation = evo_3d
        .clade_profile
        .as_ref()
        .zip(evo_3d.aligned_query_cols.as_deref())
        .map(|(clade_profile, aligned_query_cols)| {
            super::surface_and_rescue::MsaAtomConservationCtx {
                clade_profile,
                aligned_query_cols,
            }
        });
    let surf_ctx = crate::AuditSvc::<S>::compute_chain_3d_surface_and_contacts_with_input(
        &super::surface_and_rescue::Chain3dSurfaceEvalInput {
            precomputed_3d: spine.pre_resolved_3d.as_deref(),
            construct_slice: chain_slice,
            intent: input.query.intent,
            spine_core: &spine.core,
            active_crop,
            quaternary_interface_mask: spine.quaternary_interface_mask.as_ref(),
            interchain_disulfide_mask: spine.interchain_disulfide_mask.as_ref(),
            msa_conservation,
            labeled_domains,
            cleavage_opts,
        },
    );
    finalize_chain_evo_3d_surface_and_rescue::<S>(
        evo_3d,
        SingleTemplateRescueInput {
            surf_ctx,
            fold_authority,
            antibody_ig_v: crop_3d_ctx.ig_class.is_antibody_ig_v(),
            topology_class: crop_3d_ctx.topology_class,
            hoisted_opt: hoisted,
            construct_slice: chain_slice,
            query: input.query,
            spine,
            mpnn_models,
        },
        mpnn_cache,
    );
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

struct ChainCleavageOptionBuildCtx<'a> {
    input: &'a SingleChainAuditInput<'a>,
    cargo_sp_override: SignalPeptideOverride,
    expressed_sp_override: SignalPeptideOverride,
    predicted_sp_clamp: PredictedSpClampPolicy,
    suppress_native_c_tag: bool,
    domain_arch: &'a ChainDomainArchitecture<'a>,
}

fn build_cargo_and_expressed_cleavage_options(
    ctx: &ChainCleavageOptionBuildCtx<'_>,
) -> (CleavageEvalOptions, CleavageEvalOptions) {
    let input = ctx.input;
    let expressed_slice = input.expressed_chain.as_polypeptide_slice();
    let cargo_c_tag_policy = if ctx.suppress_native_c_tag {
        ExtremeCTagPolicy::SuppressExactWildType
    } else {
        ExtremeCTagPolicy::Detect
    };
    let cargo_end0 = input.builtin_fusion.map_or(expressed_slice.len(), |hit| {
        usize::from(hit.cargo_span_1based.end_1based())
    });
    let expressed_c_tag_policy = if ctx.suppress_native_c_tag && cargo_end0 == expressed_slice.len()
    {
        ExtremeCTagPolicy::SuppressExactWildType
    } else {
        ExtremeCTagPolicy::Detect
    };
    let raw_large_n_fusion_tag = resolve_large_n_fusion_tag(
        input.builtin_fusion,
        expressed_slice,
        ctx.expressed_sp_override,
        &ctx.domain_arch.pre_domak_pdom().spans,
        ctx.domain_arch.domain_cover(),
    );
    let large_n_fusion_tag = raw_large_n_fusion_tag.map(|hit| {
        if input.builtin_fusion.is_some() {
            hit
        } else {
            peel_large_n_fusion_tag_hit(expressed_slice.residues(), hit)
        }
    });
    let cargo_cleavage_opts = CleavageEvalOptions {
        sp_override: ctx.cargo_sp_override,
        predicted_sp_clamp: ctx.predicted_sp_clamp,
        non_titratable_cys_masked: 0,
        c_tag_policy: cargo_c_tag_policy,
        large_n_fusion_tag: if input.builtin_fusion.is_some() {
            None
        } else {
            large_n_fusion_tag
        },
    };
    let expressed_cleavage_opts = CleavageEvalOptions {
        sp_override: ctx.expressed_sp_override,
        predicted_sp_clamp: ctx.predicted_sp_clamp,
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
        evo_crop: &EvaluatedChainEvoCrop3d,
    ) -> ChainNeffAndBufferState {
        let evo_3d = &evo_crop.evo_3d;
        let soluble_core_crop = &evo_crop.soluble_core_crop;
        let centroid_residues = evo_crop
            .hoisted_tuple
            .as_ref()
            .map(|(_, _, h)| h.centroid_residues.as_slice());
        let primary_clade_total_seqs = evo_3d
            .clade_profile
            .as_ref()
            .map(|p| p.total_cluster_seqs as usize);
        let (homolog_count, neff) = self.compute_chain_homolog_count_and_neff(
            input.cluster_hits,
            input.bundle_opt,
            target_cid,
            evo_3d.clade_neff,
            primary_clade_total_seqs,
            input.query.candidate_seqs,
        );
        let (cleavage_profile, buffer_audit, boundary_cap_audit, cropped_buffer_audit) =
            evaluate_chain_mature_and_cropped_buffers(
                input.expressed_chain.as_polypeptide_slice(),
                input.query.intent,
                expressed_cleavage_opts,
                input.builtin_fusion,
                evo_3d,
                soluble_core_crop,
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
    rescued_tm_spans: Vec<[u16; 2]>,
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
    pub(crate) rescued_tm_spans: &'a [[u16; 2]],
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
    if loop_c.flanking_kr_count < loop_n.flanking_kr_count {
        return (base_loops, base_n_term_topo);
    }
    let slab_3d = if spec
        .rescued_tm_spans
        .iter()
        .any(|&[rs, re]| rs == tm.span.start_1based() && re == tm.span.end_1based())
    {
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
    rescued_tm_spans: &[[u16; 2]],
    resolved_sp: ResolvedSignalPeptide,
    raw_expressed_sp_override: SignalPeptideOverride,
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
            expressed_sp_override: resolved_sp.effective_sp_override(raw_expressed_sp_override),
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
        ctx: &SpClampCropContext<'_>,
        resolved_sp: &mut ResolvedSignalPeptide,
        bio: &mut BiophysicsSummaryDto,
    ) -> ClampedSpBaseCrop {
        let frame = ctx.frame;
        let pre_domak_pdom = ctx.domain_arch.pre_domak_pdom();
        let spine = input.spine;
        let cargo_slice = input.chain.as_polypeptide_slice();
        let effective_cargo_sp_override = resolved_sp.effective_sp_override(spine.core.sp_override);
        let effective_expressed_sp_override =
            resolved_sp.effective_sp_override(ctx.raw_expressed_sp_override);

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
                    &pre_domak_pdom.spans,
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
                bio.signal_peptide_provenance = Some(SignalPeptideProvenance::Predicted);
                *resolved_sp = ResolvedSignalPeptide::Absent(SignalPeptideProvenance::Predicted);
                PredictedSpClampPolicy::Retracted
            }
        };
        let (cargo_cleavage_opts, expressed_cleavage_opts) =
            build_cargo_and_expressed_cleavage_options(&ChainCleavageOptionBuildCtx {
                input,
                cargo_sp_override: effective_cargo_sp_override,
                expressed_sp_override: effective_expressed_sp_override,
                predicted_sp_clamp: clamp_policy,
                suppress_native_c_tag: ctx.suppress_native_c_tag,
                domain_arch: ctx.domain_arch,
            });
        let initial_crop_sp_override = if matches!(
            clamp_outcome,
            super::crop_3d::PredictedSpClampOutcome::RetractedBelowMinLength { .. }
        ) {
            SignalPeptideOverride::curated_flag(false)
        } else {
            effective_cargo_sp_override
        };
        let init_res = self.resolve_initial_crop_and_tm_refutation(
            &spine::InitialCropTmSpec {
                construct_slice: cargo_slice,
                intent: input.query.intent,
                effective_sp_override: initial_crop_sp_override,
                top_hit: input.cluster_hits.first(),
                pre_domak_pdom,
                compartment_hints: ctx.compartment_hints,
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

/// INV-W1B-SP-CLAMP-1: clamps predicted (non-curated) SP strictly upstream against `.pdom` domain
/// starts and 3D structural disulfides, while excluding pre-protein Pfam HMMs (e.g. Somatotropin
/// `PF00103` starting at residue 9 on hGH `P01241`) when an experimental 3D structure models
/// `>= 40` downstream residues strictly after `cleavage_pos` with `1..=cleavage_pos` unmodeled.
fn evaluate_chain_predicted_sp_clamp(
    frame: CargoToExpressedFrame,
    resolved_sp: ResolvedSignalPeptide,
    cargo_len: usize,
    pdom_spans: &[LabeledDomainSpan],
    spine: &PrecomputedChainSpine,
) -> super::crop_3d::PredictedSpClampOutcome {
    if frame.is_shifted() {
        return super::crop_3d::PredictedSpClampOutcome::Unchanged;
    }
    let ResolvedSignalPeptide::Active {
        cleavage_pos,
        provenance: SignalPeptideProvenance::Predicted,
    } = resolved_sp
    else {
        return super::crop_3d::PredictedSpClampOutcome::Unchanged;
    };
    let len_u16 = u16::try_from(cargo_len).unwrap_or(u16::MAX);
    if experimental_3d_starts_after_sp(spine, cleavage_pos, cargo_len) {
        let filtered: Vec<LabeledDomainSpan> = pdom_spans
            .iter()
            .filter(|dom| !(dom.span[0] <= 15 && dom.span[0] < cleavage_pos.get()))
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
            bio.signal_peptide_provenance = Some(SignalPeptideProvenance::Predicted);
            *resolved_sp = ResolvedSignalPeptide::Absent(SignalPeptideProvenance::Predicted);
        }
        super::crop_3d::PredictedSpClampOutcome::Clamped {
            new_cleavage_pos, ..
        } => {
            bio.has_signal_peptide = true;
            bio.signal_peptide_provenance = Some(SignalPeptideProvenance::Predicted);
            *resolved_sp = ResolvedSignalPeptide::Active {
                cleavage_pos: new_cleavage_pos,
                provenance: SignalPeptideProvenance::Predicted,
            };
        }
        super::crop_3d::PredictedSpClampOutcome::Unchanged => {
            if !frame.is_shifted() && !resolved_sp.is_suppressed_cytoplasmic() {
                if base_crop.signal_peptide_cleavage_pos.is_some() {
                    bio.has_signal_peptide = true;
                }
                *resolved_sp = ResolvedSignalPeptide::from_raw_flags(
                    bio.has_signal_peptide,
                    base_crop.signal_peptide_cleavage_pos,
                    bio.signal_peptide_provenance,
                );
            }
        }
    }
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    fn resolve_chain_stage2_architecture_and_sp<'a>(
        self,
        input: &SingleChainAuditInput<'a>,
        expressed_poly: ExpressedPolypeptide<'_>,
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
        let (resolved_sp, bio) = self.resolve_upstream_signal_peptide_and_bio(
            input,
            expressed_poly,
            expressed_sp_ctx,
            &annotations,
            target_cid,
        );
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

    pub(super) fn evaluate_single_chain_audit(
        self,
        input: &SingleChainAuditInput<'_>,
    ) -> SingleChainAuditOutput {
        let expressed_poly = ExpressedPolypeptide::from_parsed_chain(input.expressed_chain);
        let frame = CargoToExpressedFrame::from_fusion(input.builtin_fusion, expressed_poly.len());
        let (raw_expressed_sp_override, expressed_sp_ctx) =
            resolve_expressed_sp_override_and_ctx(expressed_poly, input.chain, input.spine, frame);
        let (mut domain_arch, mut annotations, raw_cofactor_hints, mut resolved_sp, mut bio) = self
            .resolve_chain_stage2_architecture_and_sp(
                input,
                expressed_poly,
                expressed_sp_ctx.as_ref(),
            );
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
            &SpClampCropContext {
                frame,
                raw_expressed_sp_override,
                suppress_native_c_tag,
                domain_arch: &domain_arch,
                compartment_hints: &annotations.compartment_hints,
            },
            &mut resolved_sp,
            &mut bio,
        );
        let (_, raw_membrane_n_term_topology) = evaluate_loop_sidedness_for_chain(
            input,
            frame,
            &base_crop.topology_spans,
            &rescued_tm_spans,
            resolved_sp,
            raw_expressed_sp_override,
        );
        let evo_crop_ctx = build_chain_evo_crop_3d_context(
            input,
            &bio,
            &annotations,
            domain_arch.pre_domak_pdom(),
            resolved_sp,
            raw_membrane_n_term_topology,
            pre_abstention_reason,
        );
        let evo_crop = self.evaluate_chain_evolutionary_crop_and_3d(
            &ChainEvoCropEvalArgs {
                input,
                bio: &bio,
                annotations: &annotations,
                cleavage_opts: cargo_cleavage_opts,
            },
            &mut domain_arch,
            base_crop,
            evo_crop_ctx,
        );
        clear_unanchored_unaligned_annotations(
            input,
            &evo_crop.evo_3d.clade_outcome,
            &mut annotations,
        );
        let target_cid = input
            .cluster_pin
            .cluster_id()
            .or_else(|| annotations.cluster_id.and_then(ClusterId::new));
        self.finalize_single_chain_after_evo_crop(
            input,
            target_cid,
            top_hit,
            SingleChainPostCropState {
                frame,
                expressed_sp_ctx,
                raw_expressed_sp_override,
                resolved_sp,
                bio,
                annotations,
                raw_cofactor_hints,
                pre_domak_pdom: domain_arch.into_pre_domak_pdom(),
                cargo_cleavage_opts,
                expressed_cleavage_opts,
                rescued_tm_spans,
                evo_crop,
            },
        )
    }
}

/// Resolves expressed-frame SP override and optional fusion-shifted SP context (`INV-SEAM-1`).
fn resolve_expressed_sp_override_and_ctx(
    expressed_poly: ExpressedPolypeptide<'_>,
    chain: &ParsedFastaChain,
    spine: &PrecomputedChainSpine,
    frame: CargoToExpressedFrame,
) -> (SignalPeptideOverride, Option<ExpressedSpContext>) {
    let raw_expressed_sp_override = if frame.is_shifted() {
        SignalPeptideOverride::Predicted
    } else {
        spine.core.sp_override
    };
    let expressed_sp_ctx = frame.is_shifted().then(|| {
        extract_expressed_sp_context(
            expressed_poly.as_slice(),
            raw_expressed_sp_override,
            &chain.residues,
            spine.core.sp_override,
            frame,
        )
    });
    (raw_expressed_sp_override, expressed_sp_ctx)
}

/// Clears unanchored cluster/accession annotations when clade alignment rejected the candidate as
/// an unaligned mismatch (`P1-6`).
fn clear_unanchored_unaligned_annotations(
    input: &SingleChainAuditInput<'_>,
    clade_outcome: &CladeEvalOutcome,
    annotations: &mut ChainVaultAnnotations,
) {
    let is_explicitly_anchored = input.cluster_pin.is_pinned()
        || input.exact_member_anchor.is_some()
        || input.seeded_unique_member_sid.is_some();
    if !is_explicitly_anchored
        && matches!(clade_outcome, CladeEvalOutcome::UnalignedMismatch { .. })
    {
        annotations.cluster_id = None;
        annotations.family_name = None;
        annotations.matched_seq_id = None;
        annotations.matched_accession = None;
    }
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    fn resolve_upstream_signal_peptide_and_bio(
        self,
        input: &SingleChainAuditInput<'_>,
        expressed_poly: ExpressedPolypeptide<'_>,
        expressed_sp_ctx: Option<&ExpressedSpContext>,
        annotations: &ChainVaultAnnotations,
        target_cid: Option<ClusterId>,
    ) -> (ResolvedSignalPeptide, BiophysicsSummaryDto) {
        let cargo_slice = input.chain.as_polypeptide_slice();
        let spine = input.spine;
        let raw_bio = BiophysicsSummaryDto::from_polypeptide_with_sp_override(
            cargo_slice,
            spine.core.sp_override,
        );
        if let Some(sp_ctx) = expressed_sp_ctx {
            let sp = ResolvedSignalPeptide::from_raw_flags(
                sp_ctx.has_signal_peptide,
                sp_ctx.cleavage_pos,
                sp_ctx.provenance,
            );
            return (sp, raw_bio);
        }
        let raw_sp_pos = spine.core.soluble_core_crop.signal_peptide_cleavage_pos;
        let raw_sp = ResolvedSignalPeptide::from_raw_flags(
            raw_bio.has_signal_peptide || raw_sp_pos.is_some(),
            raw_sp_pos,
            raw_bio.signal_peptide_provenance,
        );
        let is_n_term_fusion = input
            .builtin_fusion
            .is_some_and(|h| h.terminus == FusionTagTerminus::NTerm);
        if input.query.intent == ConstructCompartmentIntent::Cytosolic
            && !is_n_term_fusion
            && let ResolvedSignalPeptide::Active {
                cleavage_pos,
                provenance: SignalPeptideProvenance::Predicted,
            } = raw_sp
            && is_pure_cytoplasm_compartment_hint(&annotations.compartment_hints)
            && self.is_native_cytoplasmic_nterm_matched(
                expressed_poly.residues(),
                annotations.matched_seq_id,
                target_cid,
            )
        {
            let mut suppressed_bio = BiophysicsSummaryDto::from_polypeptide_with_sp_override(
                cargo_slice,
                SignalPeptideOverride::curated_flag(false),
            );
            suppressed_bio.signal_peptide_provenance = None;
            return (
                ResolvedSignalPeptide::SuppressedCytoplasmic {
                    raw_cleavage_pos: cleavage_pos,
                },
                suppressed_bio,
            );
        }
        (raw_sp, raw_bio)
    }

    fn is_native_cytoplasmic_nterm_matched(
        self,
        expressed_residues: &[Residue],
        matched_seq_id: Option<u32>,
        target_cid: Option<ClusterId>,
    ) -> bool {
        let ref_seq = matched_seq_id
            .and_then(SeqId::new)
            .and_then(|sid| self.reader().decode_sequence(sid).ok())
            .or_else(|| {
                let cid = target_cid?;
                let meta = self.reader().cluster_meta(cid)?;
                let centroid_sid = SeqId::new(meta.first_seq_id)?;
                self.reader().decode_sequence(centroid_sid).ok()
            });
        ref_seq
            .as_deref()
            .is_some_and(|r| is_native_cytoplasmic_nterm_aligned(expressed_residues, r))
    }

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

struct FinalExpressedChainAssembly {
    frame: CargoToExpressedFrame,
    resolved_sp: ResolvedSignalPeptide,
    bio: BiophysicsSummaryDto,
    annotations: ChainVaultAnnotations,
    expressed_cleavage_opts: CleavageEvalOptions,
    raw_membrane_n_term_topology: pvault_core::biophysics::MembraneNTermTopology,
    loop_sidedness_posteriors: Vec<pvault_core::biophysics::LoopSidednessPosterior>,
    bayesian_evidence: ChainBayesianEvidence,
    buf_state: ChainNeffAndBufferState,
    evo_crop: EvaluatedChainEvoCrop3d,
}

enum BifurcatedDomainsState {
    PendingNonFusion {
        pre_domak_pdom: PreDomakPdomResult,
        raw_cofactor_hints: Vec<String>,
    },
    RebasedFusion {
        domains_and_linkers: super::linkers_orthologs::ChainDomainsAndLinkers,
        motifs: motifs::PartitionedChainMotifs,
        backup_orthologs: Vec<OrthologBackupDto>,
        ortholog_ctx: OrthologComplexContext,
        ig_class: IgBiologyClass,
    },
}

struct BifurcatedCargoPhaseInput<'a> {
    input: &'a SingleChainAuditInput<'a>,
    annotations: &'a ChainVaultAnnotations,
    bio: &'a BiophysicsSummaryDto,
    top_hit: Option<&'a TransitiveClusterHit>,
    frame: CargoToExpressedFrame,
    expressed_sp_ctx: Option<&'a ExpressedSpContext>,
    effective_has_sp: bool,
    cargo_cleavage_opts: CleavageEvalOptions,
    raw_membrane_n_term_topology: pvault_core::biophysics::MembraneNTermTopology,
    loop_sidedness_posteriors: &'a [pvault_core::biophysics::LoopSidednessPosterior],
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    fn evaluate_and_rebase_bifurcated_cargo_phase(
        self,
        args: &BifurcatedCargoPhaseInput<'_>,
        evo_crop: &mut EvaluatedChainEvoCrop3d,
        pre_domak_pdom: PreDomakPdomResult,
        raw_cofactor_hints: Vec<String>,
    ) -> BifurcatedDomainsState {
        if !args.frame.is_bifurcated() {
            return BifurcatedDomainsState::PendingNonFusion {
                pre_domak_pdom,
                raw_cofactor_hints,
            };
        }
        let cargo_bounds_cp =
            pvault_core::biophysics::evaluate_cleavage_and_mature_profile_with_options(
                args.input.chain.as_polypeptide_slice(),
                args.input.query.intent,
                args.cargo_cleavage_opts,
            );
        let mut cargo_bio_for_motifs = *args.bio;
        cargo_bio_for_motifs.has_signal_peptide = args.effective_has_sp;
        let (mut domains_and_linkers, mut motifs, ig_class) =
            Self::evaluate_chain_domains_and_motifs(
                &ChainDomainMotifEvalInput {
                    input: args.input,
                    annotations: args.annotations,
                    bio: &cargo_bio_for_motifs,
                    soluble_core_crop: &evo_crop.soluble_core_crop,
                    cleavage_profile: &cargo_bounds_cp,
                    evo_3d: &evo_crop.evo_3d,
                    raw_membrane_n_term_topology: args.raw_membrane_n_term_topology,
                    loop_sidedness_posteriors: args.loop_sidedness_posteriors,
                },
                pre_domak_pdom,
                raw_cofactor_hints,
            );
        let cargo_sp_len = evo_crop
            .soluble_core_crop
            .signal_peptide_cleavage_pos
            .map_or(0u32, |p| u32::from(p.get()));
        let cargo_mature_len = u32::try_from(args.input.chain.residues.len())
            .unwrap_or(u32::MAX)
            .saturating_sub(cargo_sp_len);
        let (backup_orthologs, ortholog_ctx) =
            self.resolve_chain_backup_orthologs_and_ctx(&ChainOrthologResolveArgs {
                top_hit: args.top_hit,
                chain_slice: args.input.chain.as_polypeptide_slice(),
                bio: args.bio,
                q_mature_len: cargo_mature_len,
                input: args.input,
                annotations: args.annotations,
                ig_class,
                has_omp_beta_barrel_pdom: domains_and_linkers
                    .pdom_summary
                    .has_outer_membrane_beta_barrel(),
            });

        // Phase B: total cargo-to-expressed coordinate rebasing + expressed SP injection.
        args.frame.rebase_cargo_crop_to_cloneable(
            &mut evo_crop.soluble_core_crop,
            args.expressed_sp_ctx,
            &args.input.expressed_chain.residues,
            args.input.builtin_fusion,
        );
        args.frame
            .rebase_crop_abstention_reason(&mut evo_crop.crop_abstention_reason);
        args.frame.rebase_evo_3d(&mut evo_crop.evo_3d);
        args.frame
            .rebase_domains_and_linkers(&mut domains_and_linkers);
        args.frame.rebase_motifs(&mut motifs);
        BifurcatedDomainsState::RebasedFusion {
            domains_and_linkers,
            motifs,
            backup_orthologs,
            ortholog_ctx,
            ig_class,
        }
    }

    fn resolve_domains_motifs_and_orthologs_phase_c(
        self,
        domains_state: BifurcatedDomainsState,
        args: &ChainDomainMotifEvalInput<'_>,
        top_hit: Option<&TransitiveClusterHit>,
    ) -> (
        super::linkers_orthologs::ChainDomainsAndLinkers,
        motifs::PartitionedChainMotifs,
        Vec<OrthologBackupDto>,
        OrthologComplexContext,
        IgBiologyClass,
    ) {
        match domains_state {
            BifurcatedDomainsState::RebasedFusion {
                mut domains_and_linkers,
                motifs,
                backup_orthologs,
                ortholog_ctx,
                ig_class,
            } => {
                if let Some(core) = args.cleavage_profile.target_core_span {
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
            BifurcatedDomainsState::PendingNonFusion {
                pre_domak_pdom,
                raw_cofactor_hints,
            } => {
                let (dl, m, ig_class) = Self::evaluate_chain_domains_and_motifs(
                    args,
                    pre_domak_pdom,
                    raw_cofactor_hints,
                );
                let sp_len = args
                    .soluble_core_crop
                    .signal_peptide_cleavage_pos
                    .map_or(0u32, |p| u32::from(p.get()));
                let q_mature_len = if args.cleavage_profile.mature_len > 0 {
                    let mat_len = u32::from(args.cleavage_profile.mature_len);
                    let mat_start = args
                        .cleavage_profile
                        .mature_span
                        .map_or(1u32, |s| u32::from(s.start_1based()));
                    if sp_len > 0 && mat_start == 1 {
                        mat_len.saturating_sub(sp_len)
                    } else {
                        mat_len
                    }
                } else {
                    u32::try_from(args.input.chain.residues.len())
                        .unwrap_or(u32::MAX)
                        .saturating_sub(sp_len)
                };
                let (orths, octx) =
                    self.resolve_chain_backup_orthologs_and_ctx(&ChainOrthologResolveArgs {
                        top_hit,
                        chain_slice: args.input.chain.as_polypeptide_slice(),
                        bio: args.bio,
                        q_mature_len,
                        input: args.input,
                        annotations: args.annotations,
                        ig_class,
                        has_omp_beta_barrel_pdom: dl.pdom_summary.has_outer_membrane_beta_barrel(),
                    });
                (dl, m, orths, octx, ig_class)
            }
        }
    }

    fn finalize_single_chain_after_evo_crop(
        self,
        input: &SingleChainAuditInput<'_>,
        target_cid: Option<ClusterId>,
        top_hit: Option<&TransitiveClusterHit>,
        state: SingleChainPostCropState,
    ) -> SingleChainAuditOutput {
        let SingleChainPostCropState {
            frame,
            expressed_sp_ctx,
            raw_expressed_sp_override,
            mut resolved_sp,
            mut bio,
            annotations,
            raw_cofactor_hints,
            pre_domak_pdom,
            cargo_cleavage_opts,
            expressed_cleavage_opts,
            rescued_tm_spans,
            mut evo_crop,
        } = state;

        let effective_has_sp = resolved_sp.is_active();
        let (loop_sidedness_posteriors, raw_membrane_n_term_topology) =
            evaluate_loop_sidedness_for_chain(
                input,
                frame,
                &evo_crop.soluble_core_crop.topology_spans,
                &rescued_tm_spans,
                resolved_sp,
                raw_expressed_sp_override,
            );
        let pre_rebase_tm_posterior = spine::evaluate_strongest_retained_tm_helix_posterior(
            &input.chain.residues,
            &evo_crop.soluble_core_crop.topology_spans,
            &rescued_tm_spans,
            &pre_domak_pdom,
            input.spine,
        );
        let domains_state = self.evaluate_and_rebase_bifurcated_cargo_phase(
            &BifurcatedCargoPhaseInput {
                input,
                annotations: &annotations,
                bio: &bio,
                top_hit,
                frame,
                expressed_sp_ctx: expressed_sp_ctx.as_ref(),
                effective_has_sp,
                cargo_cleavage_opts,
                raw_membrane_n_term_topology,
                loop_sidedness_posteriors: &loop_sidedness_posteriors,
            },
            &mut evo_crop,
            pre_domak_pdom,
            raw_cofactor_hints,
        );

        bio.longest_idr = evo_crop.soluble_core_crop.max_idr_span_len();
        reconcile_rebased_expressed_sp(
            expressed_sp_ctx.as_ref(),
            &evo_crop.soluble_core_crop,
            &mut bio,
            &mut resolved_sp,
        );
        let sp_vs_tm1_posterior = resolve_probabilistic_sp_vs_tm1_evidence(input, resolved_sp);
        let bayesian_evidence = ChainBayesianEvidence {
            sp_vs_tm1: sp_vs_tm1_posterior,
            strongest_tm_helix: (bio.tm_helices > 0)
                .then_some(pre_rebase_tm_posterior)
                .flatten(),
        };
        let mut buf_state = self.evaluate_chain_neff_and_buffer_state(
            input,
            target_cid,
            expressed_cleavage_opts,
            &evo_crop,
        );
        sync_rebased_sp_tag_into_cleavage(
            resolved_sp,
            &evo_crop.soluble_core_crop,
            &mut buf_state.cleavage_profile,
        );
        evo_crop
            .evo_3d
            .clade_outcome
            .reconcile_vault_homolog_count(buf_state.homolog_count);
        self.assemble_final_expressed_chain(
            input,
            top_hit,
            domains_state,
            FinalExpressedChainAssembly {
                frame,
                resolved_sp,
                bio,
                annotations,
                expressed_cleavage_opts,
                raw_membrane_n_term_topology,
                loop_sidedness_posteriors,
                bayesian_evidence,
                buf_state,
                evo_crop,
            },
        )
    }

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

    fn assemble_final_expressed_chain(
        self,
        input: &SingleChainAuditInput<'_>,
        top_hit: Option<&TransitiveClusterHit>,
        domains_state: BifurcatedDomainsState,
        mut assembly: FinalExpressedChainAssembly,
    ) -> SingleChainAuditOutput {
        let hoisted = assembly.evo_crop.hoisted_tuple.take();
        let centroid_residues = hoisted
            .as_ref()
            .map(|(_, _, h)| h.centroid_residues.as_slice());
        let (centroid_termini, matched_member_ref) =
            self.resolve_intact_vault_reference_member(&assembly.annotations, centroid_residues);
        let (domains_and_linkers, mut motifs, backup_orthologs, ortholog_ctx, ig_class) = self
            .resolve_domains_motifs_and_orthologs_phase_c(
                domains_state,
                &ChainDomainMotifEvalInput {
                    input,
                    annotations: &assembly.annotations,
                    bio: &assembly.bio,
                    soluble_core_crop: &assembly.evo_crop.soluble_core_crop,
                    cleavage_profile: &assembly.buf_state.cleavage_profile,
                    evo_3d: &assembly.evo_crop.evo_3d,
                    raw_membrane_n_term_topology: assembly.raw_membrane_n_term_topology,
                    loop_sidedness_posteriors: &assembly.loop_sidedness_posteriors,
                },
                top_hit,
            );
        let pdom_summary = domains_and_linkers.pdom_summary;
        if pdom_summary.has_outer_membrane_beta_barrel() && assembly.bio.tm_helices == 0 {
            push_outer_membrane_hint_if_absent(&mut assembly.annotations.compartment_hints);
        }
        let biology = ChainBiologyClass {
            topology: ChainTopologyClass::classify(&biology::ChainTopologyClassifyInput {
                tm_helices: assembly.bio.tm_helices,
                coiled_coils: assembly.bio.coiled_coils,
                residues: &input.chain.residues,
                has_omp_beta_barrel_pdom: pdom_summary.has_outer_membrane_beta_barrel(),
                compartment_hints: &assembly.annotations.compartment_hints,
            }),
            signal_peptide: assembly.resolved_sp,
            ig_class,
        };
        let cleared_cofactor_pocket_mask = apply_pure_antibody_substrate_gate(
            biology,
            assembly.bio.tm_helices,
            pdom_summary,
            &mut motifs.cofactors,
            &mut assembly.evo_crop.evo_3d.structural_model,
        );
        let super::linkers_orthologs::ChainDomainsAndLinkers {
            domains,
            inter_domain_linkers,
            template_mutations,
            ..
        } = domains_and_linkers;
        let linker_eval =
            LinkerEvalOutcome::from_domains_and_linkers(&domains, inter_domain_linkers);
        finalize_expressed_chain_output(
            input,
            assembly,
            PhaseCResolvedExtras {
                hoisted,
                centroid_termini,
                matched_member_ref,
                domains,
                template_mutations,
                motifs,
                backup_orthologs,
                ortholog_ctx,
                linker_eval,
                biology,
                cleared_cofactor_pocket_mask,
            },
        )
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

struct PhaseCResolvedExtras {
    hoisted: Option<HoistedEpistasisTuple>,
    centroid_termini: pvault_core::types::SequenceTermini,
    matched_member_ref: Option<(Vec<Residue>, pvault_core::types::SequenceTermini)>,
    domains: Vec<ConstructDomainSpanDto>,
    template_mutations: Vec<ConstructTemplateMutationDto>,
    motifs: motifs::PartitionedChainMotifs,
    backup_orthologs: Vec<OrthologBackupDto>,
    ortholog_ctx: OrthologComplexContext,
    linker_eval: LinkerEvalOutcome,
    biology: ChainBiologyClass,
    cleared_cofactor_pocket_mask: bool,
}

fn resolve_expressed_cofactor_masks<'a>(
    input: &'a SingleChainAuditInput<'_>,
    assembly: &FinalExpressedChainAssembly,
    cleared_cofactor_pocket_mask: bool,
) -> (std::borrow::Cow<'a, [bool]>, Option<Vec<bool>>) {
    if cleared_cofactor_pocket_mask {
        return (
            std::borrow::Cow::Owned(vec![false; input.expressed_chain.residues.len()]),
            None,
        );
    }
    let expanded_spine = assembly
        .frame
        .expand_frame_mask(input.spine.cofactor_pocket_mask.as_ref());
    let model_pocket_slice = assembly
        .evo_crop
        .evo_3d
        .structural_model
        .cofactor_pocket_mask
        .as_bool_slice();
    let expressed = extract_active_expressed_cofactor_mask(
        (!model_pocket_slice.is_empty()).then_some(model_pocket_slice),
        expanded_spine.as_ref(),
    );
    (expanded_spine, expressed)
}

fn finalize_expressed_chain_output(
    input: &SingleChainAuditInput<'_>,
    assembly: FinalExpressedChainAssembly,
    mut extras: PhaseCResolvedExtras,
) -> SingleChainAuditOutput {
    reconcile_3d_redox_free_dithiol_motifs(
        &mut extras.motifs.liability_motifs,
        &assembly
            .evo_crop
            .evo_3d
            .structural_model
            .redox_occupied_cys_1based,
    );
    let primary_3d = assembly.evo_crop.evo_3d.structural_model.primary_template();
    let centroid_residues = extras
        .hoisted
        .as_ref()
        .map(|(_, _, h)| h.centroid_residues.as_slice());
    let intact_vault_ref = select_intact_vault_ref(
        centroid_residues,
        extras.centroid_termini,
        extras.matched_member_ref.as_ref(),
    );
    let (epistasis_gating_mode, epistasis) = project_chain_epistasis_for_frame(
        extras.hoisted.as_ref(),
        input.query.include_epistasis,
        assembly.frame.is_bifurcated(),
        input.builtin_fusion,
    );
    let (expanded_spine_cofactor_mask, expressed_cofactor_pocket_mask) =
        resolve_expressed_cofactor_masks(input, &assembly, extras.cleared_cofactor_pocket_mask);
    let organelle_outcome =
        organelle::evaluate_corroborated_organelle_targeting(&organelle::OrganelleEvalInput {
            execution_mode: input.execution_mode,
            expressed_residues: &input.expressed_chain.residues,
            intent: input.query.intent,
            biology: extras.biology,
            cleavage_profile: &assembly.buf_state.cleavage_profile,
            builtin_fusion: input.builtin_fusion,
            frame: assembly.frame,
            structural_model: &assembly.evo_crop.evo_3d.structural_model,
            spine_projection: input.spine.core.projection.as_ref(),
            afdb_disorder_track: input.spine.core.afdb_disorder_track.as_ref(),
            domains: &extras.domains,
            compartment_hints: &assembly.annotations.compartment_hints,
        });
    let (mut chain_dto, mut chain_diags) = assemble_and_finalize_chain_viability(
        ChainViabilityBuildParts {
            input,
            bio: &assembly.bio,
            annotations: assembly.annotations,
            neff: assembly.buf_state.neff,
            homolog_count: assembly.buf_state.homolog_count,
            liability_motifs: extras.motifs.liability_motifs,
            cofactors: extras.motifs.cofactors,
            backup_orthologs: extras.backup_orthologs,
            ortholog_ctx: extras.ortholog_ctx,
            cleavage_profile: assembly.buf_state.cleavage_profile,
            buffer_audit: assembly.buf_state.buffer_audit,
            cropped_buffer_audit: assembly.buf_state.cropped_buffer_audit,
            boundary_cap_audit: assembly.buf_state.boundary_cap_audit,
            soluble_core_crop: assembly.evo_crop.soluble_core_crop,
            crop_abstention_reason: assembly.evo_crop.crop_abstention_reason,
            centroid_residues,
            intact_vault_ref,
            domains: extras.domains,
            template_mutations: extras.template_mutations,
            linker_eval: extras.linker_eval,
            evo_3d: assembly.evo_crop.evo_3d,
            epistasis_gating_mode,
            epistasis,
            cleavage_opts: assembly.expressed_cleavage_opts,
            biology: extras.biology,
            bayesian_evidence: assembly.bayesian_evidence,
            organelle_outcome,
            quaternary_interface_mask: assembly
                .frame
                .expand_frame_mask(input.spine.quaternary_interface_mask.as_ref()),
            cofactor_pocket_mask: expanded_spine_cofactor_mask,
        },
        &extras.motifs.nglyc_sites,
        assembly.raw_membrane_n_term_topology,
    );
    calibrate_posterior_sp_cys_diagnostics(
        input,
        assembly.frame,
        assembly.resolved_sp,
        assembly.raw_membrane_n_term_topology,
        &mut chain_dto,
        &mut chain_diags,
    );
    SingleChainAuditOutput {
        dto: chain_dto,
        biology: extras.biology,
        diagnostics: chain_diags,
        hoisted: extras.hoisted,
        expressed_cofactor_pocket_mask,
        mpnn_cache: assembly.evo_crop.mpnn_cache,
        primary_3d,
    }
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
            return build_pre_domak_pdom_from_reviewed_domains(&hint.domains);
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
            span: [dom.span.start_1based(), dom.span.end_1based()],
            family_name: (!label.is_empty()).then(|| label.to_owned()),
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
    }
}

struct SpCysSliceCalibrationCtx<'a> {
    chain_dto: &'a ChainViabilityDto,
    input: &'a SingleChainAuditInput<'a>,
    frame: CargoToExpressedFrame,
    resolved_sp: ResolvedSignalPeptide,
    raw_membrane_n_term_topology: MembraneNTermTopology,
    hmm_resolved: pvault_core::biophysics::ResolvedSignalPeptide,
    hmm: &'a pvault_core::biophysics::SignalPeptideHmmPosterior,
    sp_post: &'a pvault_core::biophysics::NTermSpVsTm1Posterior,
    tm_spans: &'a [(u16, u16)],
}

/// Evaluates the exact conditional Bayesian product-law posterior cleavage probability
/// $P_{\text{fused}}(C \ge \text{pos}_1 \mid X) = P_{\text{fused}}(\text{SP} \mid X) \cdot
/// \frac{P_{\text{hmm}}(C \ge \text{pos}_1 \mid X)}{P_{\text{hmm}}(\text{SP} \mid X)}$,
/// honoring authoritative curated Swiss-Prot cleavage coordinates, biochemical SPase-I `P1'/P2 == Pro`
/// exclusion, Hessa TM1 competition, and upstream `.pdom`/3D-disulfide SP retraction.
pub(crate) fn fused_sp_cys_cleavage_posterior(
    pos1: u16,
    resolved_sp: ResolvedSignalPeptide,
    hmm_resolved: pvault_core::biophysics::ResolvedSignalPeptide,
    hmm: &pvault_core::biophysics::SignalPeptideHmmPosterior,
    sp_post: &pvault_core::biophysics::NTermSpVsTm1Posterior,
) -> f32 {
    if resolved_sp.provenance() == Some(SignalPeptideProvenance::Curated) {
        let curated_end = resolved_sp
            .cleavage_pos()
            .map_or(0u16, pvault_core::types::Pos1::get);
        return if pos1 <= curated_end {
            1.0_f32
        } else {
            0.0_f32
        };
    }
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

fn is_expressed_pos_unmodeled_in_3d(
    pos1: u16,
    chain_dto: &ChainViabilityDto,
    input: &SingleChainAuditInput<'_>,
    frame: CargoToExpressedFrame,
) -> bool {
    let Some(surface_audit) = chain_dto.surface_audit.as_ref() else {
        return true;
    };
    if !surface_audit.projected_domains.is_empty() {
        return !surface_audit
            .projected_domains
            .iter()
            .any(|d| pos1 >= d.query_span.start_1based() && pos1 <= d.query_span.end_1based());
    }
    let Some(proj) = input.spine.core.projection.as_ref() else {
        return true;
    };
    let pos0 = usize::from(pos1.saturating_sub(1));
    let offset0 = frame.cargo_offset0();
    let Some(cargo_q0) = pos0.checked_sub(offset0) else {
        return true;
    };
    proj.construct_to_atom_usize(cargo_q0).is_none()
}

/// Resolves the probabilistic `SP-vs-TM1` posterior strictly for `Predicted` (non-curated,
/// non-retracted) signal-peptide evaluations (`INV-AUDIT-BAYESIAN-CALIBRATION-1`).
fn resolve_probabilistic_sp_vs_tm1_evidence(
    input: &SingleChainAuditInput<'_>,
    resolved_sp: ResolvedSignalPeptide,
) -> Option<pvault_core::biophysics::NTermSpVsTm1Posterior> {
    if !input.execution_mode.is_valid_protein()
        || resolved_sp.provenance() == Some(SignalPeptideProvenance::Curated)
        || resolved_sp.is_suppressed_cytoplasmic()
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

#[derive(Copy, Clone, Default)]
struct SpCysSliceCounts {
    high_sp_cys: usize,
    ambig_sp_cys: usize,
    /// Highest `p_cleaved` strictly in `(0.20, 0.50)` (tie-break lowest `pos1`).
    best_ambig: Option<(u16, f32)>,
    /// Highest `p_cleaved` strictly in `(0.0, 0.20]` (tie-break lowest `pos1`).
    best_low_pos: Option<(u16, f32)>,
}

#[inline]
fn update_best_sp_cys_candidate(slot: &mut Option<(u16, f32)>, pos1: u16, p_cleaved: f32) {
    let replace = match *slot {
        None => true,
        Some((cur_pos, cur_p)) => {
            p_cleaved.total_cmp(&cur_p).is_gt()
                || (p_cleaved.total_cmp(&cur_p).is_eq() && pos1 < cur_pos)
        }
    };
    if replace {
        *slot = Some((pos1, p_cleaved));
    }
}

fn count_posterior_sp_unmodeled_cys_in_slice(
    ctx: &SpCysSliceCalibrationCtx<'_>,
    slice_start1: u16,
    slice_end1: u16,
) -> SpCysSliceCounts {
    let residues = &ctx.input.expressed_chain.residues;
    let active_sp_end1 = ctx
        .resolved_sp
        .cleavage_pos()
        .map_or(0u16, pvault_core::types::Pos1::get);
    let mature_start1 = ctx
        .chain_dto
        .cleavage_profile
        .as_ref()
        .and_then(|cp| cp.mature_span)
        .map_or(1u16, |sp| sp.start_1based());
    let mature_end1 = ctx
        .chain_dto
        .cleavage_profile
        .as_ref()
        .and_then(|cp| cp.mature_span)
        .map_or(u16::try_from(residues.len()).unwrap_or(u16::MAX), |sp| {
            sp.end_1based()
        });
    let eff_start1 = slice_start1
        .max(mature_start1)
        .max(active_sp_end1.saturating_add(1));
    let eff_end1 = slice_end1.min(mature_end1);
    if eff_start1 > eff_end1 {
        return SpCysSliceCounts::default();
    }

    let mut counts = SpCysSliceCounts::default();
    for pos1 in eff_start1..=eff_end1 {
        let idx0 = usize::from(pos1 - 1);
        if residues.get(idx0).copied() != Some(Residue::C) {
            continue;
        }
        if !ctx.tm_spans.is_empty()
            && ctx.raw_membrane_n_term_topology != MembraneNTermTopology::Indeterminate
            && !motifs::is_position_lumenal_extracellular(
                pos1,
                ctx.tm_spans,
                ctx.raw_membrane_n_term_topology,
            )
        {
            continue;
        }
        if !is_expressed_pos_unmodeled_in_3d(pos1, ctx.chain_dto, ctx.input, ctx.frame) {
            continue;
        }
        let p_cleaved = fused_sp_cys_cleavage_posterior(
            pos1,
            ctx.resolved_sp,
            ctx.hmm_resolved,
            ctx.hmm,
            ctx.sp_post,
        );
        if p_cleaved >= pvault_core::biophysics::CHOW_LOW_COST_INFO_POSITIVE_MIN {
            counts.high_sp_cys += 1;
        } else if p_cleaved > pvault_core::biophysics::CHOW_CONFIDENT_NEGATIVE_MAX {
            counts.ambig_sp_cys += 1;
            if pos1 <= 64 {
                update_best_sp_cys_candidate(&mut counts.best_ambig, pos1, p_cleaved);
            }
        } else if p_cleaved > 0.0 && pos1 <= 64 {
            update_best_sp_cys_candidate(&mut counts.best_low_pos, pos1, p_cleaved);
        }
    }
    counts
}

fn apply_sp_cys_calibration_to_slice(
    ctx: &SpCysSliceCalibrationCtx<'_>,
    slice_start1: u16,
    slice_end1: u16,
    diags: &mut Vec<ConstructDiagnosticItemDto>,
) -> bool {
    let Some(odd_idx) = diags
        .iter()
        .position(|d| d.code == AuditDiagnosticCode::OddCysteineCountSecreted)
    else {
        return false;
    };
    let counts = count_posterior_sp_unmodeled_cys_in_slice(ctx, slice_start1, slice_end1);
    let high_sp_cys = counts.high_sp_cys;
    let ambig_sp_cys = counts.ambig_sp_cys;
    if high_sp_cys % 2 == 1 {
        diags.remove(odd_idx);
        if let Some(surf) = ctx.chain_dto.surface_audit.as_ref() {
            let has_other_3d_cys_issue = diags.iter().any(|d| {
                matches!(
                    d.code,
                    AuditDiagnosticCode::ExposedFreeCysteine3d
                        | AuditDiagnosticCode::DisulfideInCytosolic
                )
            });
            let has_3d_pass_or_skip = diags.iter().any(|d| {
                matches!(
                    d.code,
                    AuditDiagnosticCode::Surface3dAndCysPass
                        | AuditDiagnosticCode::Surface3dSkipped
                )
            });
            if !has_other_3d_cys_issue && !has_3d_pass_or_skip {
                if ctx.input.stoichiometry.is_multimer()
                    && !ctx.input.spine.has_shared_3d_co_complex
                    && surf.disulfide_pairs_total_count == 0
                    && surf.interchain_disulfide_cysteines_count == 0
                {
                    diags.push(ConstructDiagnosticItemDto::for_chain(
                        ctx.chain_dto,
                        ConstructDiagnosticSeverity::Skipped,
                        ConstructDiagnosticCategory::SurfaceAndDisulfide,
                        None,
                        AuditDiagnosticCode::Surface3dSkipped,
                        "No shared experimental 3D co-complex template spans this multimer; monomeric 3D free-Cys check abstained after excluding SP-cleaved N-terminal Cys.".to_owned(),
                    ));
                } else {
                    diags.push(ConstructDiagnosticItemDto::for_chain(
                        ctx.chain_dto,
                        ConstructDiagnosticSeverity::Pass,
                        ConstructDiagnosticCategory::SurfaceAndDisulfide,
                        None,
                        AuditDiagnosticCode::Surface3dAndCysPass,
                        "3D cysteine and disulfide parity verified after posterior exclusion of SP-cleaved N-terminal unmodeled cysteine(s).".to_owned(),
                    ));
                }
            }
        } else if !diags
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::Cysteine1dCountPass)
        {
            diags.push(ConstructDiagnosticItemDto::for_chain(
                ctx.chain_dto,
                ConstructDiagnosticSeverity::Pass,
                ConstructDiagnosticCategory::SurfaceAndDisulfide,
                None,
                AuditDiagnosticCode::Cysteine1dCountPass,
                "Even mature cysteine parity under oxidizing Secreted intent after posterior exclusion of SP-cleaved N-terminal cysteine(s).".to_owned(),
            ));
        }
        return true;
    }
    let is_probabilistic_sp = ctx.resolved_sp.provenance()
        != Some(SignalPeptideProvenance::Curated)
        && !ctx.resolved_sp.is_suppressed_cytoplasmic();
    if high_sp_cys == 0 && ambig_sp_cys % 2 == 1 {
        let diag = &mut diags[odd_idx];
        diag.severity = ConstructDiagnosticSeverity::Info;
        diag.message.push_str(
            " [Softened to Info: unmodeled N-terminal cysteine lies in the SignalP-HMM cleavage uncertainty band (0.20 < P_cleaved < 0.50).]",
        );
        if is_probabilistic_sp && let Some((pos1, p_cleaved)) = counts.best_ambig {
            let ev = pvault_core::biophysics::project_sp_cys_retained_diagnostic_evidence(
                ctx.sp_post,
                p_cleaved,
                pos1,
            );
            diag.posterior_probability = ev.posterior_probability;
            diag.evidence_terms = ev.evidence_terms;
        }
        return true;
    }
    if is_probabilistic_sp
        && let Some((pos1, p_cleaved)) = counts.best_ambig.or(counts.best_low_pos)
    {
        let ev = pvault_core::biophysics::project_sp_cys_retained_diagnostic_evidence(
            ctx.sp_post,
            p_cleaved,
            pos1,
        );
        let diag = &mut diags[odd_idx];
        diag.posterior_probability = ev.posterior_probability;
        diag.evidence_terms = ev.evidence_terms;
    }
    false
}

fn recompute_chain_status_from_raw_diags(
    diags: &[ConstructDiagnosticItemDto],
) -> ConstructPreFlightStatus {
    if diags
        .iter()
        .any(|d| d.severity == ConstructDiagnosticSeverity::Error)
    {
        ConstructPreFlightStatus::Error
    } else if diags
        .iter()
        .any(|d| d.severity == ConstructDiagnosticSeverity::Warning)
    {
        ConstructPreFlightStatus::Warning
    } else {
        ConstructPreFlightStatus::Pass
    }
}

/// Posterior-gates N-terminal unmodeled Cys in `ODD_CYSTEINE_COUNT_SECRETED` directly via
/// `SignalPeptideHmmPosterior::p_cleaved_before(cys_pos1)` (or curated cleavage pos) with zero
/// hardcoded residue windows across both `raw` and `full_post_crop` slices (`INV-S2A-3`).
fn calibrate_posterior_sp_cys_diagnostics(
    input: &SingleChainAuditInput<'_>,
    frame: CargoToExpressedFrame,
    resolved_sp: ResolvedSignalPeptide,
    raw_membrane_n_term_topology: MembraneNTermTopology,
    chain_dto: &mut ChainViabilityDto,
    chain_diags: &mut ChainTwoSliceDiagnostics,
) {
    if input.query.intent != ConstructCompartmentIntent::Secreted {
        return;
    }
    let has_odd_raw = chain_diags
        .raw
        .iter()
        .any(|d| d.code == AuditDiagnosticCode::OddCysteineCountSecreted);
    let has_odd_crop = chain_diags
        .full_post_crop
        .iter()
        .any(|d| d.code == AuditDiagnosticCode::OddCysteineCountSecreted);
    if !has_odd_raw && !has_odd_crop {
        return;
    }
    let (hmm_resolved, hmm, sp_post) =
        pvault_core::biophysics::resolve_signal_peptide_posterior_residues(
            input.expressed_chain.as_polypeptide_slice(),
            SignalPeptideOverride::Predicted,
        );
    let mut tm_spans: Vec<(u16, u16)> = chain_dto
        .soluble_core_crop
        .as_ref()
        .map_or(&[][..], |c| c.topology_spans.as_slice())
        .iter()
        .filter(|sp| sp.kind == TopologySpanKind::TransmembraneHelix)
        .map(|sp| (sp.span.start_1based(), sp.span.end_1based()))
        .collect();
    tm_spans.sort_unstable();
    let seq_len_u16 = u16::try_from(input.expressed_chain.residues.len()).unwrap_or(u16::MAX);
    let active_sp_pos = resolved_sp
        .cleavage_pos()
        .map_or(0u16, pvault_core::types::Pos1::get);
    let raw_changed = {
        let ctx = SpCysSliceCalibrationCtx {
            chain_dto,
            input,
            frame,
            resolved_sp,
            raw_membrane_n_term_topology,
            hmm_resolved,
            hmm: &hmm,
            sp_post: &sp_post,
            tm_spans: &tm_spans,
        };
        let mut changed = false;
        if has_odd_raw {
            changed |=
                apply_sp_cys_calibration_to_slice(&ctx, 1, seq_len_u16, &mut chain_diags.raw);
        }
        if has_odd_crop
            && let Some(crop_span) = chain_dto
                .soluble_core_crop
                .as_ref()
                .and_then(|c| c.recommended_span)
            && (crop_span.start_1based() == 1
                || (active_sp_pos > 0 && crop_span.start_1based() == active_sp_pos + 1))
        {
            let _ = apply_sp_cys_calibration_to_slice(
                &ctx,
                crop_span.start_1based(),
                crop_span.end_1based(),
                &mut chain_diags.full_post_crop,
            );
        }
        changed
    };
    if raw_changed {
        chain_dto.status = recompute_chain_status_from_raw_diags(&chain_diags.raw);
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

fn build_chain_evo_crop_3d_context(
    input: &SingleChainAuditInput<'_>,
    bio: &BiophysicsSummaryDto,
    annotations: &ChainVaultAnnotations,
    pre_domak_pdom: &super::linkers_orthologs::PreDomakPdomResult,
    resolved_sp: ResolvedSignalPeptide,
    raw_membrane_n_term_topology: pvault_core::biophysics::MembraneNTermTopology,
    pre_abstention_reason: Option<SolubleCropAbstentionReason>,
) -> ChainEvoCrop3dContext {
    let ig_cues = [
        (!input.is_multi_copy_expressed_class).then_some(input.chain.header.as_str()),
        annotations.family_name.as_deref(),
        annotations.matched_accession.as_deref(),
    ];
    ChainEvoCrop3dContext {
        topology_class: ChainTopologyClass::classify(&biology::ChainTopologyClassifyInput {
            tm_helices: bio.tm_helices,
            coiled_coils: bio.coiled_coils,
            residues: &input.chain.residues,
            has_omp_beta_barrel_pdom: pre_domak_pdom
                .family_summary
                .has_outer_membrane_beta_barrel(),
            compartment_hints: &annotations.compartment_hints,
        }),
        raw_membrane_n_term_topology,
        has_signal_peptide: resolved_sp.is_active(),
        ig_class: classify_ig_biology_class(&IgClassifyInput {
            pdom_summary: pre_domak_pdom.family_summary,
            domains: &[],
            matched_motifs: &input.spine.matched_motifs,
            residues: &input.chain.residues,
            annotation_cues: &ig_cues,
        }),
        pre_abstention_reason,
    }
}

fn refresh_evo_crop_3d_ctx_from_pdom(
    crop_3d_ctx: &mut ChainEvoCrop3dContext,
    input: &SingleChainAuditInput<'_>,
    bio: &BiophysicsSummaryDto,
    annotations: &ChainVaultAnnotations,
    pre_domak_pdom: &super::linkers_orthologs::PreDomakPdomResult,
) {
    let ig_cues = [
        (!input.is_multi_copy_expressed_class).then_some(input.chain.header.as_str()),
        annotations.family_name.as_deref(),
        annotations.matched_accession.as_deref(),
    ];
    crop_3d_ctx.topology_class =
        ChainTopologyClass::classify(&biology::ChainTopologyClassifyInput {
            tm_helices: bio.tm_helices,
            coiled_coils: bio.coiled_coils,
            residues: &input.chain.residues,
            has_omp_beta_barrel_pdom: pre_domak_pdom
                .family_summary
                .has_outer_membrane_beta_barrel(),
            compartment_hints: &annotations.compartment_hints,
        });
    crop_3d_ctx.ig_class = classify_ig_biology_class(&IgClassifyInput {
        pdom_summary: pre_domak_pdom.family_summary,
        domains: &[],
        matched_motifs: &input.spine.matched_motifs,
        residues: &input.chain.residues,
        annotation_cues: &ig_cues,
    });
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
        bio.signal_peptide_provenance = sp_ctx.provenance;
        let rebased_tm = soluble_core_crop
            .topology_spans
            .iter()
            .filter(|ts| ts.kind == TopologySpanKind::TransmembraneHelix)
            .count();
        bio.tm_helices = u8::try_from(rebased_tm).unwrap_or(u8::MAX);
    } else if let Some(shifted_sp) = soluble_core_crop.signal_peptide_cleavage_pos {
        let prov = bio
            .signal_peptide_provenance
            .unwrap_or(SignalPeptideProvenance::Predicted);
        bio.has_signal_peptide = true;
        bio.signal_peptide_provenance = Some(prov);
        *resolved_sp = ResolvedSignalPeptide::Active {
            cleavage_pos: shifted_sp,
            provenance: prov,
        };
    } else {
        bio.has_signal_peptide = false;
        bio.signal_peptide_provenance = sp_ctx.provenance;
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

struct ChainOrthologResolveArgs<'a> {
    top_hit: Option<&'a TransitiveClusterHit>,
    chain_slice: pvault_core::types::PolypeptideSlice<'a>,
    bio: &'a BiophysicsSummaryDto,
    q_mature_len: u32,
    input: &'a SingleChainAuditInput<'a>,
    annotations: &'a ChainVaultAnnotations,
    ig_class: IgBiologyClass,
    has_omp_beta_barrel_pdom: bool,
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

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    fn evaluate_chain_domains_and_motifs(
        args: &ChainDomainMotifEvalInput<'_>,
        pre_domak_pdom: PreDomakPdomResult,
        raw_cofactor_hints: Vec<String>,
    ) -> (
        super::linkers_orthologs::ChainDomainsAndLinkers,
        motifs::PartitionedChainMotifs,
        IgBiologyClass,
    ) {
        let mut domains_and_linkers = Self::finalize_chain_domains_and_linkers(
            args.input.chain,
            DomainEvalChainContext::from_audit(args.input, args.annotations),
            args.input.spine,
            pre_domak_pdom,
            args.cleavage_profile.target_core_span,
            args.evo_3d.structural_model.is_composite(),
        );
        // INV-W4A-9: When `.pdom` and single-template DOMAK yield `< 2` domains on a multi-domain
        // chimera whose composite 3D projection resolved `>= 2` non-overlapping 3D-mapped domains,
        // populate `domains[]` and re-evaluate cargo-frame `inter_domain_linkers` strictly prior
        // to bifurcated fusion rebasing (passing `None` for single-template 3D coordinates).
        if domains_and_linkers.domains.len() < 2
            && let Some(surf) = args.evo_3d.structural_model.surface_audit.as_ref()
            && surf.projected_domains.len() >= 2
        {
            populate_domains_and_linkers_from_composite_3d(
                &args.input.chain.residues,
                &surf.projected_domains,
                args.input.query.intent,
                args.cleavage_profile.target_core_span,
                &mut domains_and_linkers,
            );
        }
        let header_cue =
            (!args.input.is_multi_copy_expressed_class).then_some(args.input.chain.header.as_str());
        let ig_cues = [
            header_cue,
            args.annotations.family_name.as_deref(),
            args.annotations.matched_accession.as_deref(),
        ];
        let ig_class = classify_ig_biology_class(&IgClassifyInput {
            pdom_summary: domains_and_linkers.pdom_summary,
            domains: &domains_and_linkers.domains,
            matched_motifs: &args.input.spine.matched_motifs,
            residues: &args.input.chain.residues,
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
            args.input,
            args.bio,
            (args.soluble_core_crop, args.cleavage_profile),
            raw_cofactor_hints,
            args.evo_3d,
            &MotifMergePdomInputs {
                raw_membrane_n_term_topology: args.raw_membrane_n_term_topology,
                loop_sidedness_posteriors: args.loop_sidedness_posteriors,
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
        args: &ChainOrthologResolveArgs<'_>,
    ) -> (Vec<OrthologBackupDto>, OrthologComplexContext) {
        let query_is_omp_beta_barrel =
            ChainTopologyClass::classify(&biology::ChainTopologyClassifyInput {
                tm_helices: args.bio.tm_helices,
                coiled_coils: args.bio.coiled_coils,
                residues: args.chain_slice.residues(),
                has_omp_beta_barrel_pdom: args.has_omp_beta_barrel_pdom,
                compartment_hints: &args.annotations.compartment_hints,
            })
            .is_outer_membrane_beta_barrel();
        if args.ig_class.is_antibody_ig_v() || query_is_omp_beta_barrel {
            return (Vec::new(), OrthologComplexContext::MonomerOrHomomer);
        }
        // Strict `query_tax_id` provenance (`INV-6`): inherit query species TaxId ONLY from a
        // verified same-protein anchor (`exact_member_anchor` or `>= 98%` ID + `>= 90%` coverage)
        // so blind/remote queries never inherit a cross-species cluster centroid taxon.
        let has_verified_same_protein_anchor = args.input.exact_member_anchor.is_some()
            || args
                .top_hit
                .is_some_and(|h| h.pct_id_to_query >= 98 && h.cov_query >= 90);
        let query_tax_id = has_verified_same_protein_anchor
            .then_some(args.annotations.matched_seq_id)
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
        } = args
            .top_hit
            .map_or_else(BackupOrthologCollection::default, |h| {
                let paired_tax_ids = if args.input.stoichiometry.is_heteromer() {
                    args.input.paired_tax_ids
                } else {
                    &[]
                };
                self.collect_cluster_backup_orthologs(
                    h,
                    args.chain_slice,
                    BackupOrthologQueryCtx {
                        q_bio: args.bio,
                        q_mature_len: args.q_mature_len,
                        paired_tax_ids,
                        query_tax_id,
                        query_is_omp_beta_barrel,
                    },
                )
            });
        let ortholog_ctx = if args.input.stoichiometry.is_heteromer() {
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
                    header_agnostic: input.is_multi_copy_expressed_class,
                },
                &mut raw_cofactor_hints,
            );
        }
        (domain_cover, annotations, raw_cofactor_hints)
    }
}

struct ChainEvoCropEvalArgs<'a> {
    input: &'a SingleChainAuditInput<'a>,
    bio: &'a BiophysicsSummaryDto,
    annotations: &'a ChainVaultAnnotations,
    cleavage_opts: CleavageEvalOptions,
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    fn evaluate_chain_evolutionary_crop_and_3d(
        self,
        args: &ChainEvoCropEvalArgs<'_>,
        domain_arch: &mut ChainDomainArchitecture<'_>,
        base_crop: SolubleCoreCropDto,
        mut crop_3d_ctx: ChainEvoCrop3dContext,
    ) -> EvaluatedChainEvoCrop3d {
        let input = args.input;
        let chain = input.chain;
        let query = input.query;
        let spine = input.spine;
        let pre_resolved_3d = spine.pre_resolved_3d.as_deref();
        let evo_in = domain_cover::CladeEpistasisEvalInput {
            chain,
            query,
            cluster_pin: input.cluster_pin,
            explicit_parent: input.explicit_parent,
            exact_member_anchor: input.exact_member_anchor,
            pre_resolved_3d,
            vetted_contacts: spine.vetted_cofactor_contacts.as_ref(),
            vetted_primary_atom_contacts: spine.vetted_primary_atom_contacts.as_ref(),
            cleavage_opts: args.cleavage_opts,
        };
        let mut mpnn_cache =
            mpnn::ChainMpnnCache::with_p3d_reader(self.0.structure_vault().cloned());
        let (mut evo_3d, hoisted_tuple) =
            if domain_arch.domain_cover().len() > 1 && query.cluster_selector.is_none() {
                self.resolve_multidomain_clade_and_epistasis(&evo_in, domain_arch, &mut mpnn_cache)
            } else {
                self.resolve_chain_clade_and_epistasis(&evo_in, domain_arch, &mut mpnn_cache)
            };
        let chain_slice = chain.as_polypeptide_slice();
        let super::crop_3d::FourLayerCropOutcome {
            crop: soluble_core_crop,
            abstention_reason: crop_abstention_reason,
            fold_authority,
        } = super::crop_3d::resolve_4layer_3d_soluble_core_crop(
            &super::crop_3d::FourLayerCropInput {
                construct_slice: chain_slice,
                intent: query.intent,
                topology_class: crop_3d_ctx.topology_class,
                raw_membrane_n_term_topology: crop_3d_ctx.raw_membrane_n_term_topology,
                has_signal_peptide: crop_3d_ctx.has_signal_peptide,
                base_crop,
                pre_abstention_reason: crop_3d_ctx.pre_abstention_reason,
                spine,
                clade_profile: evo_3d.clade_profile.as_ref(),
                aligned_query_cols: evo_3d.aligned_query_cols.as_deref(),
                cleavage_opts: args.cleavage_opts,
            },
        );
        self.evaluate_stage3_structural_model_and_rescue(
            args,
            &Stage3CropAndHoist {
                soluble_core_crop: &soluble_core_crop,
                fold_authority,
                hoisted: hoisted_tuple.as_ref().map(|(_, _, h)| h),
            },
            domain_arch,
            &mut crop_3d_ctx,
            &mut evo_3d,
            &mut mpnn_cache,
        );
        EvaluatedChainEvoCrop3d {
            evo_3d,
            hoisted_tuple,
            soluble_core_crop,
            crop_abstention_reason,
            mpnn_cache,
        }
    }

    fn evaluate_stage3_structural_model_and_rescue(
        self,
        args: &ChainEvoCropEvalArgs<'_>,
        stage3: &Stage3CropAndHoist<'_>,
        domain_arch: &mut ChainDomainArchitecture<'_>,
        crop_3d_ctx: &mut ChainEvoCrop3dContext,
        evo_3d: &mut ChainEvolutionaryAnd3dExtras,
        mpnn_cache: &mut mpnn::ChainMpnnCache,
    ) {
        let input = args.input;
        let chain_slice = input.chain.as_polypeptide_slice();
        let query = input.query;
        let spine = input.spine;
        // Phase 3A: Template admission & pre-rescue `.pdom` backfill strictly BEFORE Phase 3B
        // surface/rescue evaluation so `topology_class` and `antibody_ig_v` are synchronized
        // across Stage 3B rescue and Stage 4 diagnostics (`Plan §1.3`).
        if let Some(admitted) = self.admit_multidomain_composite_domains(
            &crate::composite_3d::CompositeDomain3dAdmitInput {
                construct_slice: chain_slice,
                segments: domain_arch.segments(),
                domain_evo_cache: &evo_3d.domain_evo_cache,
                query,
                spine,
            },
        ) {
            let tpl_refs: Vec<(
                &PrecomputedCluster3d,
                &crate::structural_model::DomainResidueMap,
            )> = admitted
                .iter()
                .map(|d| (d.p3d.as_ref(), &d.residue_map))
                .collect();
            if self.backfill_pre_domak_pdom_from_3d_templates(
                chain_slice.residues(),
                spine,
                &tpl_refs,
                domain_arch.pre_domak_pdom_mut(),
            ) {
                refresh_evo_crop_3d_ctx_from_pdom(
                    crop_3d_ctx,
                    input,
                    args.bio,
                    args.annotations,
                    domain_arch.pre_domak_pdom(),
                );
            }
            let composite = self.evaluate_admitted_composite_domains(
                admitted,
                &crate::composite_3d::CompositeDomain3dEvalInput {
                    construct_slice: chain_slice,
                    query,
                    spine,
                    active_crop: stage3.soluble_core_crop,
                    cleavage_opts: args.cleavage_opts,
                    antibody_ig_v: crop_3d_ctx.ig_class.is_antibody_ig_v(),
                    topology_class: crop_3d_ctx.topology_class,
                    labeled_domains: &domain_arch.pre_domak_pdom().spans,
                },
            );
            apply_composite_domain_3d_outcome(evo_3d, composite);
        } else {
            if let Some(p3d) = spine.pre_resolved_3d.as_deref()
                && domain_arch.pre_domak_pdom().spans.is_empty()
            {
                let id_map = crate::structural_model::DomainResidueMap::identity(chain_slice.len());
                if self.backfill_pre_domak_pdom_from_3d_templates(
                    chain_slice.residues(),
                    spine,
                    &[(p3d, &id_map)],
                    domain_arch.pre_domak_pdom_mut(),
                ) {
                    refresh_evo_crop_3d_ctx_from_pdom(
                        crop_3d_ctx,
                        input,
                        args.bio,
                        args.annotations,
                        domain_arch.pre_domak_pdom(),
                    );
                }
            }
            evaluate_single_template_3d_surface_and_rescue::<S>(
                evo_3d,
                &SingleTemplateSurface3dArgs {
                    input,
                    active_crop: stage3.soluble_core_crop,
                    fold_authority: stage3.fold_authority,
                    crop_3d_ctx: *crop_3d_ctx,
                    hoisted: stage3.hoisted,
                    cleavage_opts: args.cleavage_opts,
                    labeled_domains: &domain_arch.pre_domak_pdom().spans,
                    mpnn_models: self.mpnn_models(),
                },
                mpnn_cache,
            );
        }
    }
}

struct Stage3CropAndHoist<'a> {
    soluble_core_crop: &'a SolubleCoreCropDto,
    fold_authority: Option<crate::crop_3d::GlobularFoldAuthority>,
    hoisted: Option<&'a HoistedClusterEpistasisTable>,
}

/// Cohesive outcome of optional batch construct ranking and windowed DMS evaluation,
/// carrying explicit `Skipped` diagnostics on graceful orphan/singleton degradation (`INV-W3A-4`).
#[derive(Clone, Debug, Default)]
pub(crate) struct BatchAndDmsEvalOutcome {
    pub(crate) batch_leaderboard: Option<Vec<ConstructBatchRankEntry>>,
    pub(crate) dms_window: Option<WindowedDmsReport>,
    pub(crate) skipped_diagnostics: Vec<ConstructDiagnosticItemDto>,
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
        "Retry against a deeper vault such as 'uniref30_2601' or supply an explicit multi-sequence cluster_id.".to_owned()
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

fn build_batch_dms_skipped_diagnostics(
    primary_chain: Option<&ChainViabilityDto>,
    query: &ConstructAuditQuery<'_>,
    sampled_rows: u16,
    is_uniref_or_metagenomic: bool,
) -> Vec<ConstructDiagnosticItemDto> {
    let vault = query
        .vault_name
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("active vault");
    let reason = if let Some(cid) = primary_chain.and_then(|c| c.cluster_id) {
        let homologs = primary_chain.map_or(0, |c| c.homolog_count);
        let neff = primary_chain.and_then(|c| c.neff).unwrap_or(1.0);
        format!(
            "matched cluster {cid} in vault '{vault}' is a singleton/empty clade ({homologs} homolog(s), Neff = {neff:.1}, {sampled_rows} sampled row(s))"
        )
    } else {
        format!(
            "no homologous multi-sequence cluster matched in vault '{vault}' (orphan/de novo sequence)"
        )
    };
    let remediation = format_deeper_vault_retry_hint(query.vault_name, is_uniref_or_metagenomic);
    let mut skipped = Vec::new();
    if query.batch_construct_seqs.is_some_and(|s| !s.is_empty()) {
        let msg = format!("Evolutionary batch construct ranking skipped because {reason}.");
        let diag = match primary_chain {
            Some(ch) => ConstructDiagnosticItemDto::for_chain(
                ch,
                ConstructDiagnosticSeverity::Skipped,
                ConstructDiagnosticCategory::EvolutionaryEpistasis,
                None,
                AuditDiagnosticCode::BatchRankingSkipped,
                msg,
            ),
            None => ConstructDiagnosticItemDto::for_complex(
                ConstructDiagnosticSeverity::Skipped,
                ConstructDiagnosticCategory::EvolutionaryEpistasis,
                AuditDiagnosticCode::BatchRankingSkipped,
                msg,
            ),
        }
        .with_remediation(remediation.clone());
        skipped.push(diag);
    }
    if let Some(span) = query.dms_span {
        let msg = format!(
            "Windowed in-silico DMS ({}..={}) skipped because {reason}.",
            span.start_1based(),
            span.end_1based()
        );
        let diag = match primary_chain {
            Some(ch) => ConstructDiagnosticItemDto::for_chain(
                ch,
                ConstructDiagnosticSeverity::Skipped,
                ConstructDiagnosticCategory::EvolutionaryEpistasis,
                Some(span),
                AuditDiagnosticCode::DmsSkipped,
                msg,
            ),
            None => ConstructDiagnosticItemDto::for_complex(
                ConstructDiagnosticSeverity::Skipped,
                ConstructDiagnosticCategory::EvolutionaryEpistasis,
                AuditDiagnosticCode::DmsSkipped,
                msg,
            ),
        }
        .with_remediation(remediation);
        skipped.push(diag);
    }
    skipped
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
                batch_leaderboard: None,
                dms_window: None,
                skipped_diagnostics: build_batch_dms_skipped_diagnostics(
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

        // INV-D2-GLOCAL-HMM-AND-CORE-DEL-7 & INV-W3A-3 & RW-3 & INV-INDEL-3D-PHYSICS-1: when
        // ranking batch candidates alongside a contextual primary construct, pass
        // `BatchParentPolicy::ContextualParent`, its clade-validated `aligned_centroid_envelope`,
        // 3D indel physics context, and its rebased folded-core centroid column span.
        let batch_leaderboard = match query.batch_construct_seqs {
            Some(seqs) if !seqs.is_empty() => {
                let batch_opts =
                    build_batch_eval_options(h_table, residues, mpnn_ctx, indel_3d_ctx);
                Some(h_table.evaluate_construct_batch_with_options(seqs, batch_opts)?)
            }
            _ => None,
        };
        // INV-DMS-FRAME-PARITY-1 & INV-W1C-6: `evaluate_windowed_dms_in_frame` aligns strictly
        // the tag-masked mature cargo slice against the centroid while accepting and reporting
        // coordinates in the submitted expressed-construct frame (`1..=L_exp`), emitting
        // `DMS_WINDOW_UNALIGNED` when the requested span lies inside a stripped tag.
        let mut skipped_diagnostics = Vec::new();
        let dms_window = match query.dms_span {
            Some(span) => {
                let dms = evaluate_windowed_dms_in_frame(
                    h_table,
                    residues.dms_frame,
                    cargo_cofactor_pocket_mask,
                    span,
                    dms_top_k,
                    mpnn_ctx,
                )?;
                append_dms_window_abstention_diagnostics(
                    primary_chain,
                    span,
                    query.include_epistasis,
                    &dms,
                    &mut skipped_diagnostics,
                );
                Some(dms)
            }
            None => None,
        };
        Ok(BatchAndDmsEvalOutcome {
            batch_leaderboard,
            dms_window,
            skipped_diagnostics,
        })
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
    mpnn_ctx: Option<pvault_core::epistasis::BatchMpnnContext<'a>>,
    indel_3d_ctx: Option<pvault_core::epistasis::Indel3dContext<'a>>,
) -> BatchEvalOptions<'a> {
    match residues.batch_ref.filter(|r| !r.is_empty()) {
        Some(parent) => BatchEvalOptions {
            parent_policy: BatchParentPolicy::ContextualParent(parent),
            reference_envelope: h_table.aligned_centroid_envelope(parent),
            mpnn_context: mpnn_ctx,
            indel_3d_context: indel_3d_ctx,
            parent_folded_core_cols: residues.parent_folded_core_cargo_span.and_then(|span| {
                project_cargo_span_to_centroid_cols(parent, &h_table.centroid_residues, span)
            }),
        },
        None => BatchEvalOptions {
            mpnn_context: mpnn_ctx,
            indel_3d_context: indel_3d_ctx,
            ..BatchEvalOptions::default()
        },
    }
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
    let mpnn_core_span = residues
        .batch_ref
        .is_some_and(|r| r == ref_residues)
        .then_some(residues.parent_folded_core_cargo_span)
        .flatten();
    let batch_leaderboard = match query.batch_construct_seqs {
        Some(seqs) if !seqs.is_empty() => Some(
            pvault_core::epistasis::evaluate_mpnn_3d_only_batch_with_3d_options(
                ref_residues,
                &ref_to_atom,
                &ddg_out.ddg_log_odds,
                seqs,
                pvault_core::epistasis::Mpnn3dOnlyOptions {
                    buried_core_atom_mask: (!buried_mask.is_empty())
                        .then_some(buried_mask.as_slice()),
                    parent_folded_core_span: mpnn_core_span,
                    indel_3d_sites: Some(&indel_3d_sites),
                },
            )?,
        ),
        _ => None,
    };

    let mut skipped_diagnostics = Vec::new();
    let dms_window = match query.dms_span {
        Some(span) => {
            let dms = evaluate_windowed_dms_mpnn_3d_only_in_frame(
                residues.dms_frame,
                &Mpnn3dDmsEvalContext {
                    p3d,
                    ref_residues,
                    ref_to_atom: &ref_to_atom,
                    ddg_log_odds: &ddg_out.ddg_log_odds,
                    cargo_cofactor_pocket_mask,
                },
                span,
                dms_top_k,
            )?;
            append_dms_window_abstention_diagnostics(
                primary_chain,
                span,
                false,
                &dms,
                &mut skipped_diagnostics,
            );
            Some(dms)
        }
        None => None,
    };

    Ok(Some(BatchAndDmsEvalOutcome {
        batch_leaderboard,
        dms_window,
        skipped_diagnostics,
    }))
}

struct Mpnn3dDmsEvalContext<'a> {
    p3d: &'a pvault_query::service::discovery::PrecomputedCluster3d,
    ref_residues: &'a [Residue],
    ref_to_atom: &'a [Option<usize>],
    ddg_log_odds: &'a [[f32; 20]],
    cargo_cofactor_pocket_mask: Option<&'a [bool]>,
}

fn evaluate_windowed_dms_mpnn_3d_only_in_frame(
    dms_frame: Option<DmsConstructFrame<'_>>,
    ctx: &Mpnn3dDmsEvalContext<'_>,
    requested_span: ConstructSpan1,
    dms_top_k: usize,
) -> anyhow::Result<WindowedDmsReport> {
    let Some(frame) = dms_frame.filter(|f| f.expressed_len > 0) else {
        return pvault_core::epistasis::scan_windowed_dms_mpnn_3d_only_with_extra_locks(
            ctx.ref_residues,
            ctx.ref_to_atom,
            ctx.ddg_log_odds,
            requested_span.start_1based(),
            requested_span.end_1based(),
            dms_top_k,
            ctx.cargo_cofactor_pocket_mask,
        );
    };
    let Some(cargo_span) = frame.cargo_span_expressed else {
        return Ok(empty_unaligned_dms_report(requested_span));
    };
    if frame.cargo_residues.is_empty() {
        return Ok(empty_unaligned_dms_report(requested_span));
    }
    let inter_start = requested_span.start_1based().max(cargo_span.start_1based());
    let inter_end = requested_span.end_1based().min(cargo_span.end_1based());
    if inter_start > inter_end {
        return Ok(empty_unaligned_dms_report(requested_span));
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
    let local_dms = pvault_core::epistasis::scan_windowed_dms_mpnn_3d_only_with_extra_locks(
        frame.cargo_residues,
        active_to_atom,
        ctx.ddg_log_odds,
        local_start,
        local_end,
        dms_top_k,
        ctx.cargo_cofactor_pocket_mask,
    )?;
    Ok(rebase_dms_report_to_expressed_frame(
        local_dms,
        requested_span,
        inter_start,
        cargo_shift,
    ))
}

fn empty_unaligned_dms_report(requested_span: ConstructSpan1) -> WindowedDmsReport {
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
        locked_columns_hex: Some("0x0000000000000000".to_owned()),
        fitness_source: None,
        top_single_mutants: Vec::new(),
        top_double_mutants: Vec::new(),
    }
}

fn rebase_dms_report_to_expressed_frame(
    mut dms: WindowedDmsReport,
    requested_span: ConstructSpan1,
    intersection_start_1based: u16,
    cargo_shift: u16,
) -> WindowedDmsReport {
    dms.target = pvault_core::epistasis::DmsWindowTarget::Construct {
        span: requested_span,
    };
    let bit_shift =
        u32::from(intersection_start_1based.saturating_sub(requested_span.start_1based()));
    if bit_shift > 0
        && let Some(ref mut hex_str) = dms.locked_columns_hex
    {
        let local_mask = u64::from_str_radix(
            hex_str
                .trim()
                .trim_start_matches("0x")
                .trim_start_matches("0X"),
            16,
        )
        .unwrap_or(0);
        let shifted_mask = if bit_shift < 64 {
            local_mask << bit_shift
        } else {
            0
        };
        *hex_str = format!("0x{shifted_mask:016x}");
    }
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

fn evaluate_windowed_dms_in_frame(
    h_table: &HoistedClusterEpistasisTable,
    dms_frame: Option<DmsConstructFrame<'_>>,
    cargo_cofactor_pocket_mask: Option<&[bool]>,
    requested_span: ConstructSpan1,
    dms_top_k: usize,
    mpnn_ctx: Option<pvault_core::epistasis::BatchMpnnContext<'_>>,
) -> anyhow::Result<WindowedDmsReport> {
    let Some(frame) = dms_frame.filter(|f| f.expressed_len > 0) else {
        return h_table.scan_windowed_dms_with_mpnn(
            None,
            requested_span.start_1based(),
            requested_span.end_1based(),
            dms_top_k,
            mpnn_ctx,
        );
    };
    let Some(cargo_span) = frame.cargo_span_expressed else {
        return Ok(empty_unaligned_dms_report(requested_span));
    };
    if frame.cargo_residues.is_empty() {
        return Ok(empty_unaligned_dms_report(requested_span));
    }
    let inter_start = requested_span.start_1based().max(cargo_span.start_1based());
    let inter_end = requested_span.end_1based().min(cargo_span.end_1based());
    if inter_start > inter_end {
        return Ok(empty_unaligned_dms_report(requested_span));
    }
    let cargo_shift = cargo_span.start_1based().saturating_sub(1);
    let local_start = inter_start.saturating_sub(cargo_shift);
    let local_end = inter_end.saturating_sub(cargo_shift);
    let local_dms = h_table.scan_windowed_dms_with_options(
        Some(frame.cargo_residues),
        local_start,
        local_end,
        dms_top_k,
        cargo_cofactor_pocket_mask,
        mpnn_ctx,
    )?;
    Ok(rebase_dms_report_to_expressed_frame(
        local_dms,
        requested_span,
        inter_start,
        cargo_shift,
    ))
}

fn append_dms_window_abstention_diagnostics(
    primary_chain: Option<&ChainViabilityDto>,
    span: ConstructSpan1,
    include_epistasis: bool,
    dms: &WindowedDmsReport,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let cat = ConstructDiagnosticCategory::EvolutionaryEpistasis;
    if dms.window_cols == 0 {
        let msg = format!(
            "Windowed in-silico DMS ({}..={}) mapped 0 aligned centroid columns (requested span lies inside an unaligned terminal tag, signal peptide, or insertion); 0 single/double mutants evaluated.",
            span.start_1based(),
            span.end_1based()
        );
        let diag = match primary_chain {
            Some(ch) => ConstructDiagnosticItemDto::for_chain(
                ch,
                ConstructDiagnosticSeverity::Skipped,
                cat,
                Some(span),
                AuditDiagnosticCode::DmsWindowUnaligned,
                msg,
            ),
            None => ConstructDiagnosticItemDto::for_complex(
                ConstructDiagnosticSeverity::Skipped,
                cat,
                AuditDiagnosticCode::DmsWindowUnaligned,
                msg,
            ),
        }
        .with_remediation(
            "Shift scan_mutagenesis_span onto the aligned mature domain core (see cleavage_profile.mature_span or domains[]).",
        );
        out.push(diag);
    } else if dms.top_single_mutants.is_empty() {
        let msg = if dms.locked_columns_count > 0 && dms.mutable_columns_count == 0 {
            format!(
                "Windowed in-silico DMS ({}..={}) evaluated 0 single mutants: all {} aligned column(s) in the requested window are locked/ultraconserved or cofactor-protected ({}/{} locked).",
                span.start_1based(),
                span.end_1based(),
                dms.window_cols,
                dms.locked_columns_count,
                dms.window_cols
            )
        } else {
            format!(
                "Windowed in-silico DMS ({}..={}) evaluated 0 scoreable single mutants across {} aligned window column(s).",
                span.start_1based(),
                span.end_1based(),
                dms.window_cols
            )
        };
        let diag = match primary_chain {
            Some(ch) => ConstructDiagnosticItemDto::for_chain(
                ch,
                ConstructDiagnosticSeverity::Skipped,
                cat,
                Some(span),
                AuditDiagnosticCode::DmsSkipped,
                msg,
            ),
            None => ConstructDiagnosticItemDto::for_complex(
                ConstructDiagnosticSeverity::Skipped,
                cat,
                AuditDiagnosticCode::DmsSkipped,
                msg,
            ),
        }
        .with_remediation(
            "Widen or shift scan_mutagenesis_span to include mutable (non-ultraconserved, non-cofactor-locked) positions.",
        );
        out.push(diag);
    } else if include_epistasis && dms.evaluated_double_mutants == 0 {
        let msg = format!(
            "Windowed in-silico DMS ({}..={}) evaluated {} single mutant(s) across {} aligned column(s), but 0 active epistatic double-mutant pairs fell inside the window (no positively coupled / 3D-contact-gated column pairs in span).",
            span.start_1based(),
            span.end_1based(),
            dms.evaluated_single_mutants,
            dms.window_cols
        );
        let diag = match primary_chain {
            Some(ch) => ConstructDiagnosticItemDto::for_chain(
                ch,
                ConstructDiagnosticSeverity::Info,
                cat,
                Some(span),
                AuditDiagnosticCode::DmsEpistasisNoActivePairs,
                msg,
            ),
            None => ConstructDiagnosticItemDto::for_complex(
                ConstructDiagnosticSeverity::Info,
                cat,
                AuditDiagnosticCode::DmsEpistasisNoActivePairs,
                msg,
            ),
        };
        out.push(diag);
    }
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
    prepared: &frames::PreparedChain,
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
