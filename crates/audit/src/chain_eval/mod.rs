//! Single-Chain Biophysical, Motif, Evolutionary, & 3D Audit Evaluation
//! (`pvault_query::service::audit::chain_eval`).

mod diagnostics_view;
mod domain_cover;
pub(crate) mod holo_propagate;
mod motifs;
mod spine;

#[cfg(test)]
pub(super) use self::diagnostics_view::{
    evaluate_mature_buffer_and_boundary_caps_with_crop, filter_liability_motifs_to_bounds,
};
#[cfg(test)]
pub(super) use self::domain_cover::MultiDomainFitnessAccumulator;
pub(crate) use self::domain_cover::{CachedDomainEvoEntry, compute_domain_cover_windows};
pub(super) use self::motifs::StructuredLiabilityMotif;
#[cfg(test)]
pub(super) use self::motifs::{
    ContextualMotifContext, PartitionedChainMotifs, partition_chain_motifs,
    scan_sequence_motifs_with_projected_3di,
};
pub(crate) use self::spine::AssemblyInterfaceMaskInput;

use self::diagnostics_view::{
    CargoToExpressedFrame, ExpressedSpContext, assemble_and_finalize_chain_viability,
    evaluate_chain_mature_and_cropped_buffers, finalize_chain_evo_3d_surface_and_rescue,
};
use self::domain_cover::select_non_overlapping_domain_cover;
use self::motifs::{MotifMergePdomInputs, partition_and_merge_chain_motifs};
use super::diagnostics::{
    ChainTwoSliceDiagnostics, CytoplasmicNTermAlignment, OrthologComplexContext,
};
use super::dto::{
    ChainSurfaceAuditDto, ChainViabilityDto, CofactorAnnotationDto, ConstructAuditQuery,
    ConstructColumnViolationDto, ConstructDiagnosticItemDto, ConstructDomainSpanDto,
    ConstructTemplateMutationDto, OrthologBackupDto,
};
use super::linkers_orthologs::{
    BackupOrthologCollection, BackupOrthologQueryCtx, ChainVaultAnnotations,
    DomainEvalChainContext, PreDomakPdomResult, is_authoritative_ig_domain_chain,
    is_native_cytoplasmic_nterm_aligned, is_pure_cytoplasm_compartment_hint,
    resolve_large_n_fusion_tag,
};
use super::surface_and_rescue::PrecomputedChainSpineCore;
use pvault_core::biophysics::{
    BiophysicsSummaryDto, BuiltInFusionTagHit, CleavageEvalOptions, CleavageMatureProfileDto,
    ConstructCompartmentIntent, ConstructDiagnosticCategory, ConstructDiagnosticSeverity,
    ConstructPreFlightStatus, ExtremeCTagPolicy, FusionTagTerminus, InterDomainLinkerAuditDto,
    IsoelectricBufferAuditDto, SignalPeptideOverride, SignalPeptideProvenance, SolubleCoreCropDto,
    TerminalBoundaryCapAuditDto, TopologySpanKind, compute_soluble_core_crop_with_anchors_and_sp,
};
use pvault_core::epistasis::{
    BatchEvalOptions, BatchParentPolicy, ColumnEpistasisReport, ConstructBatchRankEntry,
    ConstructFitnessSummary, EpistasisGatingMode, MAX_CONSTRUCT_BATCH_SIZE,
};
use pvault_core::types::{
    CentroidCol0, ClusterId, CofactorCode, ConstructSpan1, PolypeptideSlice, Residue, SeqId, TaxId,
};
use pvault_query::colabfold::{ParsedFastaChain, SynthesizedMsaBundle};
use pvault_query::reader::search::TransitiveClusterHit;
use pvault_query::reader::{
    CladeConservationProfile, HoistedClusterEpistasisTable, MAX_DMS_WINDOW_COLS, WindowedDmsReport,
};
use pvault_query::service::ConstructRescueReportDto;
use pvault_query::service::discovery::PrecomputedCluster3d;
use pvault_storage::backend::VaultStorage;
use std::borrow::Cow;

/// Fail-closed clade conservation evaluation state (`INV-SCI-EXTERNAL-ORACLE-1`).
///
/// Defaults to [`Self::NoCluster`] so empty/error early returns can never silently emit
/// `CLADE_CONSERVATION_PASS`.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub(crate) enum CladeConservationStatus {
    #[default]
    NoCluster,
    EmptyWhereFilter,
    UnalignedMismatch {
        aligned_pct_id: f32,
        aligned_cols: usize,
    },
    SingletonOrShallow {
        homolog_count: usize,
        neff: f32,
    },
    Evaluated {
        homolog_count: usize,
        neff: f32,
    },
}

impl CladeConservationStatus {
    pub(crate) const MIN_ALIGNED_IDENTITY_PCT: f32 = 15.0;

    #[must_use]
    pub(crate) fn from_alignment(
        aligned_cols: usize,
        aligned_pct_id: f32,
        homolog_count: usize,
        neff: f32,
    ) -> Self {
        if aligned_cols == 0 || aligned_pct_id < Self::MIN_ALIGNED_IDENTITY_PCT {
            Self::UnalignedMismatch {
                aligned_pct_id,
                aligned_cols,
            }
        } else if homolog_count < 2 || neff <= 1.5 {
            Self::SingletonOrShallow {
                homolog_count,
                neff,
            }
        } else {
            Self::Evaluated {
                homolog_count,
                neff,
            }
        }
    }
}

#[derive(Default)]
pub(super) struct ChainEvolutionaryAnd3dExtras {
    pub(super) violations: Vec<ConstructColumnViolationDto>,
    pub(super) construct_fitness: Option<ConstructFitnessSummary>,
    pub(super) fitness_abstained_pct_id: Option<f32>,
    pub(super) fitness_abstained_centroid: Option<String>,
    pub(super) fitness_abstained_shallow_neff: Option<f32>,
    pub(super) clade_conservation_status: CladeConservationStatus,
    pub(super) pross_abstention: Option<crate::surface_and_rescue::ProssRescueAbstention>,
    pub(super) serp_abstention: Option<crate::surface_and_rescue::SerpRescueAbstention>,
    pub(super) surface_audit: Option<ChainSurfaceAuditDto>,
    pub(super) raw_non_titratable_cys_masked: u16,
    pub(super) cropped_non_titratable_cys_masked: u16,
    pub(super) raw_tail_exposed_free_cysteines: Vec<pvault_3d::ExposedFreeCysDto>,
    pub(super) raw_tail_buried_free_cysteines_count: u16,
    pub(super) construct_rescue: Option<ConstructRescueReportDto>,
    pub(super) clade_neff: Option<f32>,
    pub(super) clade_profile: Option<CladeConservationProfile>,
    pub(super) aligned_query_cols: Option<Vec<Option<CentroidCol0>>>,
    pub(super) domain_evo_cache: Vec<CachedDomainEvoEntry>,
    pub(super) extra_verified_3d_cofactors: Vec<CofactorCode>,
    pub(super) extra_cofactor_pocket_mask: Option<Vec<bool>>,
}

/// Per-chain audit execution regime (`INV-AUDIT-SHORT-CIRCUIT-5`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum ChainAuditExecutionMode {
    /// Normal protein chain audited across 1D biophysics, homology, 3D, and evolutionary layers.
    FullProtein,
    /// Chain `< SYNCMER_BYPASS_QUERY_LEN` (`16 aa`) on a large unfiltered vault: runs fast $O(L)$
    /// 1D biophysics/cleavage/buffer/N-degron checks and skips homology/3D search cleanly.
    ShortPeptide1dOnly,
    /// Chain flagged `NUCLEOTIDE_LIKE_SEQUENCE`: short-circuits homology, 3D, motif/cofactor,
    /// and downstream biophysical diagnostics while preserving `InputValidation` diagnostics.
    NucleotideLikeShortCircuit,
}

impl ChainAuditExecutionMode {
    #[inline]
    pub(crate) const fn is_valid_protein(self) -> bool {
        !matches!(self, Self::NucleotideLikeShortCircuit)
    }
}

pub(crate) struct PrecomputedChainSpine {
    pub(super) matched_motifs: Vec<pvault_query::prosite::MatchedCatalogMotifDto>,
    pub(super) pre_resolved_3d: Option<std::sync::Arc<PrecomputedCluster3d>>,
    pub(super) core: PrecomputedChainSpineCore,
    pub(super) quaternary_interface_mask: Vec<bool>,
    pub(super) interchain_3d_mask: Vec<bool>,
    pub(super) interchain_disulfide_mask: Vec<bool>,
    pub(super) cofactor_pocket_mask: Vec<bool>,
    pub(super) verified_3d_cofactors: Vec<CofactorCode>,
}

impl PrecomputedChainSpine {
    pub(crate) fn empty_short_circuit(seq_len: usize) -> Self {
        Self {
            matched_motifs: Vec::new(),
            pre_resolved_3d: None,
            core: PrecomputedChainSpineCore::empty_short_circuit(),
            quaternary_interface_mask: vec![false; seq_len],
            interchain_3d_mask: Vec::new(),
            interchain_disulfide_mask: vec![false; seq_len],
            cofactor_pocket_mask: vec![false; seq_len],
            verified_3d_cofactors: Vec::new(),
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum ComplexStoichiometryKind {
    Monomer,
    Homomer,
    Heteromer,
}

impl ComplexStoichiometryKind {
    #[inline]
    pub(super) const fn is_multimer(self) -> bool {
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
    pub(super) bundle_opt: Option<&'a SynthesizedMsaBundle>,
    pub(super) query: &'a ConstructAuditQuery<'a>,
    pub(super) forced_cid: Option<ClusterId>,
    pub(super) seeded_unique_member_sid: Option<SeqId>,
    pub(super) spine: &'a PrecomputedChainSpine,
}

/// Builds a consistent short-circuit [`ChainViabilityDto`] for a `NUCLEOTIDE_LIKE_SEQUENCE`
/// chain with zero `\u0000` NUL bytes, non-misleading N-degron recommendation, and aligned
/// `expressed_pi == mature_pi == active_pi == 0.0` (`INV-W2A-NUCLEOTIDE-SHORT-CIRCUIT-5`).
pub(crate) fn build_nucleotide_short_circuit_chain_dto(
    idx: usize,
    chain: &ParsedFastaChain,
) -> ChainViabilityDto {
    let empty_poly = PolypeptideSlice::full_length(&[]);
    let mut cleavage_profile = pvault_core::biophysics::evaluate_cleavage_and_mature_profile(
        empty_poly,
        ConstructCompartmentIntent::Cytosolic,
    );
    "Skipped: sequence appears to be untranslated nucleotides."
        .clone_into(&mut cleavage_profile.mature_n_degron.recommendation);
    ChainViabilityDto {
        chain_id: u32::try_from(idx + 1).unwrap_or(1),
        identical_to_chain_id: None,
        header: chain.header.clone(),
        seq_len: chain.residues.len(),
        matched_accession: None,
        matched_seq_id: None,
        cluster_id: None,
        family_name: None,
        neff: 1.0,
        homolog_count: 0,
        has_signal_peptide: false,
        signal_peptide_provenance: None,
        signal_peptide_cleavage_pos: None,
        tm_helices: 0,
        coiled_coils: 0,
        longest_idr: 0,
        max_hydro_19: 0.0,
        gravy: 0.0,
        cys_count: 0,
        aliphatic_index: 0.0,
        net_charge_ph74: 0.0,
        protein_sol_score: None,
        status: ConstructPreFlightStatus::Error,
        liability_motifs: Vec::new(),
        compartment_hints: Vec::new(),
        cofactors: Vec::new(),
        backup_orthologs: Vec::new(),
        cleavage_profile,
        buffer_audit: IsoelectricBufferAuditDto::default(),
        cropped_buffer_audit: None,
        boundary_cap_audit: pvault_core::biophysics::evaluate_terminal_boundary_caps(
            empty_poly, 0, 0,
        ),
        soluble_core_crop: pvault_core::biophysics::compute_soluble_core_crop(empty_poly),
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
    pub(super) domains: Vec<ConstructDomainSpanDto>,
    pub(super) template_mutations: Vec<ConstructTemplateMutationDto>,
    pub(super) inter_domain_linkers: Vec<InterDomainLinkerAuditDto>,
    pub(super) evo_3d: ChainEvolutionaryAnd3dExtras,
    pub(super) epistasis_gating_mode: Option<EpistasisGatingMode>,
    pub(super) epistasis: Option<ColumnEpistasisReport>,
    pub(super) cleavage_opts: CleavageEvalOptions,
    pub(super) cytoplasmic_nterm_alignment: CytoplasmicNTermAlignment,
    pub(super) quaternary_interface_mask: Cow<'a, [bool]>,
    pub(super) cofactor_pocket_mask: Cow<'a, [bool]>,
}

pub(super) type HoistedEpistasisTuple = (
    EpistasisGatingMode,
    ColumnEpistasisReport,
    HoistedClusterEpistasisTable,
);

pub(super) struct EvaluatedChainEvoCrop3d {
    pub(super) evo_3d: ChainEvolutionaryAnd3dExtras,
    pub(super) hoisted_tuple: Option<HoistedEpistasisTuple>,
    pub(super) soluble_core_crop: SolubleCoreCropDto,
    pub(super) crop_abstention_reason: Option<Cow<'static, str>>,
}

fn push_outer_membrane_hint_if_absent(compartment_hints: &mut Vec<String>) {
    if !compartment_hints.iter().any(|h| {
        h.eq_ignore_ascii_case("outer_membrane") || h.eq_ignore_ascii_case("cell_outer_membrane")
    }) {
        compartment_hints.push("outer_membrane".to_owned());
    }
}

struct SingleChainPostCropState {
    frame: CargoToExpressedFrame,
    expressed_sp_ctx: Option<ExpressedSpContext>,
    effective_has_sp: bool,
    bio: BiophysicsSummaryDto,
    annotations: ChainVaultAnnotations,
    raw_cofactor_hints: Vec<String>,
    pre_domak_pdom: PreDomakPdomResult,
    expressed_cleavage_opts: CleavageEvalOptions,
    evo_crop: EvaluatedChainEvoCrop3d,
}

fn extract_expressed_sp_context(
    expressed_slice: PolypeptideSlice<'_>,
    expressed_sp_override: SignalPeptideOverride,
) -> ExpressedSpContext {
    let expressed_bio = BiophysicsSummaryDto::from_polypeptide_with_sp_override(
        expressed_slice,
        expressed_sp_override,
    );
    let expressed_crop =
        compute_soluble_core_crop_with_anchors_and_sp(expressed_slice, &[], expressed_sp_override);
    let cleavage_pos = expressed_crop.signal_peptide_cleavage_pos;
    let topology_span = expressed_crop
        .topology_spans
        .into_iter()
        .find(|s| s.kind == TopologySpanKind::SignalPeptide);
    let has_signal_peptide = expressed_bio.has_signal_peptide || cleavage_pos.is_some();
    let provenance = expressed_bio
        .signal_peptide_provenance
        .or_else(|| has_signal_peptide.then_some(SignalPeptideProvenance::Predicted));
    ExpressedSpContext {
        has_signal_peptide,
        provenance,
        cleavage_pos,
        topology_span,
    }
}

/// Borrowed reference sequences for optional batch ranking (cargo frame) and windowed DMS
/// scanning (submitted expressed-construct frame, `INV-DMS-FRAME-PARITY-1`).
#[derive(Copy, Clone, Debug, Default)]
pub(crate) struct BatchDmsResidues<'a> {
    pub(crate) batch_ref: Option<&'a [Residue]>,
    pub(crate) dms_base: Option<&'a [Residue]>,
}

struct ChainDomainMotifEvalInput<'a> {
    input: &'a SingleChainAuditInput<'a>,
    annotations: &'a super::linkers_orthologs::ChainVaultAnnotations,
    bio: &'a BiophysicsSummaryDto,
    soluble_core_crop: &'a SolubleCoreCropDto,
    cleavage_profile: &'a CleavageMatureProfileDto,
    evo_3d: &'a ChainEvolutionaryAnd3dExtras,
    raw_membrane_n_term_topology: pvault_core::biophysics::MembraneNTermTopology,
}

fn apply_composite_domain_3d_outcome(
    evo_3d: &mut ChainEvolutionaryAnd3dExtras,
    composite: crate::composite_3d::CompositeDomain3dOutcome,
) {
    evo_3d.surface_audit = Some(composite.surface_audit);
    evo_3d.raw_non_titratable_cys_masked = composite.raw_non_titratable_cys_masked;
    evo_3d.cropped_non_titratable_cys_masked = composite.cropped_non_titratable_cys_masked;
    evo_3d.raw_tail_exposed_free_cysteines = composite.raw_tail_exposed_free_cysteines;
    evo_3d.raw_tail_buried_free_cysteines_count = composite.raw_tail_buried_free_cysteines_count;
    evo_3d.extra_verified_3d_cofactors = composite.verified_3d_cofactors;
    evo_3d.extra_cofactor_pocket_mask = Some(composite.cofactor_pocket_mask);
    evo_3d.construct_rescue = composite.construct_rescue;
    evo_3d.pross_abstention = composite.pross_abstention;
    evo_3d.serp_abstention = composite.serp_abstention;
}

fn evaluate_single_template_3d_surface_and_rescue<S: VaultStorage>(
    evo_3d: &mut ChainEvolutionaryAnd3dExtras,
    input: &SingleChainAuditInput<'_>,
    active_crop: &SolubleCoreCropDto,
    fold_authority: Option<crate::crop_3d::GlobularFoldAuthority>,
    hoisted: Option<&HoistedClusterEpistasisTable>,
    cleavage_opts: CleavageEvalOptions,
) {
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
            quaternary_interface_mask: &spine.quaternary_interface_mask,
            interchain_disulfide_mask: &spine.interchain_disulfide_mask,
            msa_conservation,
            cleavage_opts,
        },
    );
    finalize_chain_evo_3d_surface_and_rescue::<S>(
        evo_3d,
        surf_ctx,
        fold_authority,
        hoisted,
        chain_slice,
        input.query,
        spine,
    );
}

fn build_cargo_and_expressed_cleavage_options(
    input: &SingleChainAuditInput<'_>,
    expressed_sp_override: SignalPeptideOverride,
    pre_domak_pdom: &PreDomakPdomResult,
    domain_cover: &[&TransitiveClusterHit],
) -> (CleavageEvalOptions, CleavageEvalOptions) {
    let expressed_slice = input.expressed_chain.as_polypeptide_slice();
    let is_exact_verbatim = input
        .exact_member_anchor
        .is_some_and(|a| a.match_frame == crate::ExactMemberMatchFrame::FullLengthVerbatim);
    let cargo_c_tag_policy = if is_exact_verbatim {
        ExtremeCTagPolicy::SuppressExactWildType
    } else {
        ExtremeCTagPolicy::Detect
    };
    let cargo_end0 = input.builtin_fusion.map_or(expressed_slice.len(), |hit| {
        usize::from(hit.cargo_span_1based.end_1based())
    });
    let expressed_c_tag_policy = if is_exact_verbatim && cargo_end0 == expressed_slice.len() {
        ExtremeCTagPolicy::SuppressExactWildType
    } else {
        ExtremeCTagPolicy::Detect
    };
    let large_n_fusion_tag = resolve_large_n_fusion_tag(
        input.builtin_fusion,
        expressed_slice,
        expressed_sp_override,
        &pre_domak_pdom.spans,
        domain_cover,
    );
    let cargo_cleavage_opts = CleavageEvalOptions {
        sp_override: input.spine.core.sp_override,
        non_titratable_cys_masked: 0,
        c_tag_policy: cargo_c_tag_policy,
        large_n_fusion_tag: if input.builtin_fusion.is_some() {
            None
        } else {
            large_n_fusion_tag
        },
    };
    let expressed_cleavage_opts = CleavageEvalOptions {
        sp_override: expressed_sp_override,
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

    pub(super) fn evaluate_single_chain_audit(
        self,
        input: &SingleChainAuditInput<'_>,
    ) -> (
        ChainViabilityDto,
        ChainTwoSliceDiagnostics,
        Option<HoistedEpistasisTuple>,
    ) {
        let chain = input.chain;
        let cargo_slice = chain.as_polypeptide_slice();
        let expressed_slice = input.expressed_chain.as_polypeptide_slice();
        let frame = CargoToExpressedFrame::from_fusion(
            input.builtin_fusion,
            input.expressed_chain.residues.len(),
        );
        let query = input.query;
        let spine = input.spine;
        let expressed_sp_override = if frame.is_shifted() {
            SignalPeptideOverride::Predicted
        } else {
            spine.core.sp_override
        };
        let expressed_sp_ctx = frame
            .is_shifted()
            .then(|| extract_expressed_sp_context(expressed_slice, expressed_sp_override));
        let mut bio = BiophysicsSummaryDto::from_polypeptide_with_sp_override(
            cargo_slice,
            spine.core.sp_override,
        );
        let effective_has_sp = expressed_sp_ctx
            .as_ref()
            .map_or(bio.has_signal_peptide, |s| s.has_signal_peptide);
        let (domain_cover, annotations, raw_cofactor_hints) =
            self.resolve_chain_cover_and_annotations(input);
        let target_cid = input
            .forced_cid
            .or_else(|| annotations.cluster_id.and_then(ClusterId::new));
        let top_hit = input.cluster_hits.first();

        // INV-D3-LARGE-FUSION-TAG-AND-CTAG-GUARD-5 & INV-W2A-PRESEARCH-FUSION-1: acyclic
        // pre-DOMAK `.pdom` resolution runs in cargo frame; Wave 1A built-in fusion takes
        // precedence over `.pdom`-backed fallback (which activates strictly when builtin_fusion is None).
        let pre_domak_pdom = self.resolve_pre_domak_pdom_domains(
            chain,
            DomainEvalChainContext::from_audit(input, &annotations),
            spine,
            &domain_cover,
        );
        let (cargo_cleavage_opts, expressed_cleavage_opts) =
            build_cargo_and_expressed_cleavage_options(
                input,
                expressed_sp_override,
                &pre_domak_pdom,
                &domain_cover,
            );

        let (base_crop, _tm_refuted) = self.resolve_initial_crop_and_tm_refutation(
            cargo_slice,
            query.intent,
            top_hit,
            spine,
            &mut bio,
        );
        let evo_crop = self.evaluate_chain_evolutionary_crop_and_3d(
            input,
            &domain_cover,
            target_cid,
            base_crop,
            cargo_cleavage_opts,
        );
        self.finalize_single_chain_after_evo_crop(
            input,
            target_cid,
            top_hit,
            SingleChainPostCropState {
                frame,
                expressed_sp_ctx,
                effective_has_sp,
                bio,
                annotations,
                raw_cofactor_hints,
                pre_domak_pdom,
                expressed_cleavage_opts,
                evo_crop,
            },
        )
    }
}

struct FinalExpressedChainAssembly {
    frame: CargoToExpressedFrame,
    bio: BiophysicsSummaryDto,
    annotations: ChainVaultAnnotations,
    expressed_cleavage_opts: CleavageEvalOptions,
    raw_membrane_n_term_topology: pvault_core::biophysics::MembraneNTermTopology,
    domains_state: BifurcatedDomainsState,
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
    raw_membrane_n_term_topology: pvault_core::biophysics::MembraneNTermTopology,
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
        let cargo_len_u16 = u16::try_from(args.input.chain.residues.len())
            .unwrap_or(u16::MAX)
            .max(1);
        let cargo_full_span = ConstructSpan1::from_raw_1based(1, cargo_len_u16);
        let cargo_bounds_cp = CleavageMatureProfileDto {
            mature_span: cargo_full_span,
            target_core_span: cargo_full_span,
            ..CleavageMatureProfileDto::default()
        };
        let mut cargo_bio_for_motifs = *args.bio;
        cargo_bio_for_motifs.has_signal_peptide = args.effective_has_sp;
        let (mut domains_and_linkers, mut motifs) = self.evaluate_chain_domains_and_motifs(
            &ChainDomainMotifEvalInput {
                input: args.input,
                annotations: args.annotations,
                bio: &cargo_bio_for_motifs,
                soluble_core_crop: &evo_crop.soluble_core_crop,
                cleavage_profile: &cargo_bounds_cp,
                evo_3d: &evo_crop.evo_3d,
                raw_membrane_n_term_topology: args.raw_membrane_n_term_topology,
            },
            pre_domak_pdom,
            raw_cofactor_hints,
        );
        let (backup_orthologs, ortholog_ctx) = self.resolve_chain_backup_orthologs_and_ctx(
            args.top_hit,
            args.input.chain.as_polypeptide_slice(),
            args.bio,
            args.input,
            &domains_and_linkers,
        );

        // Phase B: total cargo-to-expressed coordinate rebasing + expressed SP injection.
        args.frame
            .rebase_soluble_core_crop(&mut evo_crop.soluble_core_crop, args.expressed_sp_ctx);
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
    ) {
        match domains_state {
            BifurcatedDomainsState::RebasedFusion {
                mut domains_and_linkers,
                motifs,
                backup_orthologs,
                ortholog_ctx,
            } => {
                if let Some(core) = args.cleavage_profile.target_core_span {
                    domains_and_linkers.inter_domain_linkers.retain(|lnk| {
                        lnk.span.start_1based() >= core.start_1based()
                            && lnk.span.end_1based() <= core.end_1based()
                    });
                }
                (domains_and_linkers, motifs, backup_orthologs, ortholog_ctx)
            }
            BifurcatedDomainsState::PendingNonFusion {
                pre_domak_pdom,
                raw_cofactor_hints,
            } => {
                let (dl, m) = self.evaluate_chain_domains_and_motifs(
                    args,
                    pre_domak_pdom,
                    raw_cofactor_hints,
                );
                let (orths, octx) = self.resolve_chain_backup_orthologs_and_ctx(
                    top_hit,
                    args.input.chain.as_polypeptide_slice(),
                    args.bio,
                    args.input,
                    &dl,
                );
                (dl, m, orths, octx)
            }
        }
    }

    fn finalize_single_chain_after_evo_crop(
        self,
        input: &SingleChainAuditInput<'_>,
        target_cid: Option<ClusterId>,
        top_hit: Option<&TransitiveClusterHit>,
        state: SingleChainPostCropState,
    ) -> (
        ChainViabilityDto,
        ChainTwoSliceDiagnostics,
        Option<HoistedEpistasisTuple>,
    ) {
        let SingleChainPostCropState {
            frame,
            expressed_sp_ctx,
            effective_has_sp,
            mut bio,
            annotations,
            raw_cofactor_hints,
            pre_domak_pdom,
            expressed_cleavage_opts,
            mut evo_crop,
        } = state;

        let raw_membrane_n_term_topology =
            pvault_core::biophysics::predict_membrane_n_term_topology(
                &input.chain.residues,
                &evo_crop.soluble_core_crop.topology_spans,
                effective_has_sp,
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
                raw_membrane_n_term_topology,
            },
            &mut evo_crop,
            pre_domak_pdom,
            raw_cofactor_hints,
        );

        bio.longest_idr = evo_crop.soluble_core_crop.max_idr_span_len();
        if let Some(sp_ctx) = expressed_sp_ctx.as_ref() {
            bio.has_signal_peptide = sp_ctx.has_signal_peptide;
            bio.signal_peptide_provenance = sp_ctx.provenance;
        }
        let buf_state = self.evaluate_chain_neff_and_buffer_state(
            input,
            target_cid,
            expressed_cleavage_opts,
            &evo_crop,
        );
        self.assemble_final_expressed_chain(
            input,
            top_hit,
            FinalExpressedChainAssembly {
                frame,
                bio,
                annotations,
                expressed_cleavage_opts,
                raw_membrane_n_term_topology,
                domains_state,
                buf_state,
                evo_crop,
            },
        )
    }

    fn assemble_final_expressed_chain(
        self,
        input: &SingleChainAuditInput<'_>,
        top_hit: Option<&TransitiveClusterHit>,
        assembly: FinalExpressedChainAssembly,
    ) -> (
        ChainViabilityDto,
        ChainTwoSliceDiagnostics,
        Option<HoistedEpistasisTuple>,
    ) {
        let FinalExpressedChainAssembly {
            frame,
            bio,
            mut annotations,
            expressed_cleavage_opts,
            raw_membrane_n_term_topology,
            domains_state,
            buf_state,
            evo_crop,
        } = assembly;
        let EvaluatedChainEvoCrop3d {
            mut evo_3d,
            hoisted_tuple,
            soluble_core_crop,
            crop_abstention_reason,
        } = evo_crop;
        if frame.is_bifurcated()
            && let Some(rescue) = evo_3d.construct_rescue.as_mut()
        {
            rescue.n_degron_audit = buf_state.cleavage_profile.mature_n_degron.clone();
        }
        let centroid_residues = hoisted_tuple
            .as_ref()
            .map(|(_, _, h)| h.centroid_residues.as_slice());
        let (domains_and_linkers, motifs, backup_orthologs, ortholog_ctx) = self
            .resolve_domains_motifs_and_orthologs_phase_c(
                domains_state,
                &ChainDomainMotifEvalInput {
                    input,
                    annotations: &annotations,
                    bio: &bio,
                    soluble_core_crop: &soluble_core_crop,
                    cleavage_profile: &buf_state.cleavage_profile,
                    evo_3d: &evo_3d,
                    raw_membrane_n_term_topology,
                },
                top_hit,
            );
        if domains_and_linkers.pdom_has_outer_membrane_beta_barrel && bio.tm_helices == 0 {
            push_outer_membrane_hint_if_absent(&mut annotations.compartment_hints);
        }
        let cytoplasmic_nterm_alignment = self.resolve_chain_cytoplasmic_nterm_alignment(
            input,
            &bio,
            &soluble_core_crop,
            &annotations,
            centroid_residues,
        );
        let (epistasis_gating_mode, epistasis) =
            hoisted_tuple.as_ref().map_or((None, None), |(g, r, _)| {
                (Some(*g), input.query.include_epistasis.then(|| r.clone()))
            });
        let (chain_dto, chain_diags) = assemble_and_finalize_chain_viability(
            ChainViabilityBuildParts {
                input,
                bio: &bio,
                annotations,
                neff: buf_state.neff,
                homolog_count: buf_state.homolog_count,
                liability_motifs: motifs.liability_motifs,
                cofactors: motifs.cofactors,
                backup_orthologs,
                ortholog_ctx,
                cleavage_profile: buf_state.cleavage_profile,
                buffer_audit: buf_state.buffer_audit,
                cropped_buffer_audit: buf_state.cropped_buffer_audit,
                boundary_cap_audit: buf_state.boundary_cap_audit,
                soluble_core_crop,
                crop_abstention_reason,
                centroid_residues,
                domains: domains_and_linkers.domains,
                template_mutations: domains_and_linkers.template_mutations,
                inter_domain_linkers: domains_and_linkers.inter_domain_linkers,
                evo_3d,
                epistasis_gating_mode,
                epistasis,
                cleavage_opts: expressed_cleavage_opts,
                cytoplasmic_nterm_alignment,
                quaternary_interface_mask: frame
                    .expand_bool_mask(&input.spine.quaternary_interface_mask),
                cofactor_pocket_mask: frame.expand_bool_mask(&input.spine.cofactor_pocket_mask),
            },
            &motifs.nglyc_spans,
            raw_membrane_n_term_topology,
        );
        (chain_dto, chain_diags, hoisted_tuple)
    }

    fn resolve_chain_cytoplasmic_nterm_alignment(
        self,
        input: &SingleChainAuditInput<'_>,
        bio: &BiophysicsSummaryDto,
        soluble_core_crop: &SolubleCoreCropDto,
        annotations: &ChainVaultAnnotations,
        centroid_residues: Option<&[Residue]>,
    ) -> CytoplasmicNTermAlignment {
        if input
            .builtin_fusion
            .is_some_and(|h| h.terminus == FusionTagTerminus::NTerm)
        {
            return CytoplasmicNTermAlignment::UnverifiedOrExogenous;
        }
        self.resolve_cytoplasmic_nterm_alignment(
            input.query.intent,
            bio,
            soluble_core_crop,
            annotations,
            &input.expressed_chain.residues,
            centroid_residues,
        )
    }
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    fn resolve_cytoplasmic_nterm_alignment(
        self,
        intent: pvault_core::biophysics::ConstructCompartmentIntent,
        bio: &BiophysicsSummaryDto,
        soluble_core_crop: &SolubleCoreCropDto,
        annotations: &ChainVaultAnnotations,
        query_residues: &[Residue],
        centroid_residues: Option<&[Residue]>,
    ) -> CytoplasmicNTermAlignment {
        if intent != pvault_core::biophysics::ConstructCompartmentIntent::Cytosolic
            || bio.signal_peptide_provenance
                != Some(pvault_core::biophysics::SignalPeptideProvenance::Predicted)
            || soluble_core_crop.signal_peptide_cleavage_pos.is_none()
            || !is_pure_cytoplasm_compartment_hint(&annotations.compartment_hints)
        {
            return CytoplasmicNTermAlignment::UnverifiedOrExogenous;
        }
        let decoded_ref = annotations
            .matched_seq_id
            .and_then(SeqId::new)
            .and_then(|sid| self.reader().decode_sequence(sid).ok());
        let Some(ref_seq) = decoded_ref.as_deref().or(centroid_residues) else {
            return CytoplasmicNTermAlignment::UnverifiedOrExogenous;
        };
        if is_native_cytoplasmic_nterm_aligned(query_residues, ref_seq) {
            CytoplasmicNTermAlignment::NativeHomologAligned
        } else {
            CytoplasmicNTermAlignment::UnverifiedOrExogenous
        }
    }

    fn evaluate_chain_domains_and_motifs(
        self,
        args: &ChainDomainMotifEvalInput<'_>,
        pre_domak_pdom: PreDomakPdomResult,
        raw_cofactor_hints: Vec<String>,
    ) -> (
        super::linkers_orthologs::ChainDomainsAndLinkers,
        motifs::PartitionedChainMotifs,
    ) {
        let domains_and_linkers = self.finalize_chain_domains_and_linkers(
            args.input.chain,
            DomainEvalChainContext::from_audit(args.input, args.annotations),
            args.input.spine,
            pre_domak_pdom,
            args.cleavage_profile.target_core_span,
        );
        let motifs = partition_and_merge_chain_motifs(
            args.input,
            args.bio,
            (args.soluble_core_crop, args.cleavage_profile),
            raw_cofactor_hints,
            args.evo_3d,
            &MotifMergePdomInputs {
                raw_membrane_n_term_topology: args.raw_membrane_n_term_topology,
                pdom_sea_spans: &domains_and_linkers.pdom_sea_spans,
                pdom_cofactors: &domains_and_linkers.pdom_cofactors,
            },
        );
        (domains_and_linkers, motifs)
    }

    fn resolve_chain_backup_orthologs_and_ctx(
        self,
        top_hit: Option<&TransitiveClusterHit>,
        chain_slice: pvault_core::types::PolypeptideSlice<'_>,
        bio: &BiophysicsSummaryDto,
        input: &SingleChainAuditInput<'_>,
        domains_and_linkers: &super::linkers_orthologs::ChainDomainsAndLinkers,
    ) -> (Vec<OrthologBackupDto>, OrthologComplexContext) {
        if is_authoritative_ig_domain_chain(
            domains_and_linkers.pdom_has_ig_domain,
            &domains_and_linkers.domains,
            &input.spine.matched_motifs,
            &input.chain.residues,
        ) {
            return (Vec::new(), OrthologComplexContext::MonomerOrHomomer);
        }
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
                    paired_tax_ids,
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
        let domain_cover = if input.forced_cid.is_some() {
            Vec::new()
        } else {
            select_non_overlapping_domain_cover(input.cluster_hits)
        };
        let mut raw_cofactor_hints = Vec::new();
        let annotations = self.resolve_chain_vault_annotations(
            input.chain,
            input.cluster_hits.first(),
            input.forced_cid,
            input.seeded_unique_member_sid,
            input.exact_member_anchor.map(|a| a.seq_id),
            &mut raw_cofactor_hints,
        );
        for &sec_hit in domain_cover.iter().skip(1) {
            let _ = self.resolve_chain_vault_annotations(
                input.chain,
                Some(sec_hit),
                None,
                None,
                None,
                &mut raw_cofactor_hints,
            );
        }
        (domain_cover, annotations, raw_cofactor_hints)
    }

    fn evaluate_chain_evolutionary_crop_and_3d(
        self,
        input: &SingleChainAuditInput<'_>,
        domain_cover: &[&TransitiveClusterHit],
        target_cid: Option<ClusterId>,
        base_crop: SolubleCoreCropDto,
        cleavage_opts: CleavageEvalOptions,
    ) -> EvaluatedChainEvoCrop3d {
        let chain = input.chain;
        let query = input.query;
        let spine = input.spine;
        let pre_resolved_3d = spine.pre_resolved_3d.as_deref();
        let raw_contacts = pre_resolved_3d.map_or(&[][..], |p| {
            p.resolved_3d.cofactor_contact_positions.as_slice()
        });
        let (mut evo_3d, hoisted_tuple) =
            if domain_cover.len() > 1 && query.cluster_selector.is_none() {
                self.resolve_multidomain_clade_and_epistasis(
                    chain,
                    domain_cover,
                    query,
                    pre_resolved_3d,
                    raw_contacts,
                )
            } else {
                self.resolve_chain_clade_and_epistasis(
                    chain,
                    target_cid,
                    query,
                    pre_resolved_3d,
                    raw_contacts,
                )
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
                base_crop,
                spine,
                clade_profile: evo_3d.clade_profile.as_ref(),
                aligned_query_cols: evo_3d.aligned_query_cols.as_deref(),
                cleavage_opts,
            },
        );

        if let Some(composite) = self.try_evaluate_multidomain_composite_3d(
            &crate::composite_3d::CompositeDomain3dInput {
                construct_slice: chain_slice,
                domain_cover,
                domain_evo_cache: &evo_3d.domain_evo_cache,
                query,
                spine,
                active_crop: &soluble_core_crop,
                cleavage_opts,
            },
        ) {
            apply_composite_domain_3d_outcome(&mut evo_3d, composite);
        } else {
            evaluate_single_template_3d_surface_and_rescue::<S>(
                &mut evo_3d,
                input,
                &soluble_core_crop,
                fold_authority,
                hoisted_tuple.as_ref().map(|(_, _, h)| h),
                cleavage_opts,
            );
        }
        EvaluatedChainEvoCrop3d {
            evo_3d,
            hoisted_tuple,
            soluble_core_crop,
            crop_abstention_reason,
        }
    }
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
            let _ = pvault_core::epistasis::parse_labeled_construct_sequence(raw.as_ref(), idx)?;
        }
    }
    if let Some(span) = query.dms_span {
        let width = span.len_u16();
        if width > MAX_DMS_WINDOW_COLS {
            anyhow::bail!(
                "scan_mutagenesis_span width {width} exceeds maximum allowed ({MAX_DMS_WINDOW_COLS} positions)"
            );
        }
        let non_empty_dms_base = residues.dms_base.filter(|r| !r.is_empty());
        let (frame_len, frame_label) = if let Some(base) = non_empty_dms_base {
            (base.len(), "construct")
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
        let neff = primary_chain.map_or(1.0, |c| c.neff);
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
                "BATCH_RANKING_SKIPPED",
                msg,
            ),
            None => ConstructDiagnosticItemDto::for_complex(
                ConstructDiagnosticSeverity::Skipped,
                ConstructDiagnosticCategory::EvolutionaryEpistasis,
                "BATCH_RANKING_SKIPPED",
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
                "DMS_SKIPPED",
                msg,
            ),
            None => ConstructDiagnosticItemDto::for_complex(
                ConstructDiagnosticSeverity::Skipped,
                ConstructDiagnosticCategory::EvolutionaryEpistasis,
                "DMS_SKIPPED",
                msg,
            ),
        }
        .with_remediation(remediation);
        skipped.push(diag);
    }
    skipped
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    pub(super) fn evaluate_optional_batch_and_dms(
        residues: BatchDmsResidues<'_>,
        hoisted: Option<&HoistedClusterEpistasisTable>,
        primary_chain: Option<&ChainViabilityDto>,
        query: &ConstructAuditQuery<'_>,
        is_uniref_or_metagenomic: bool,
    ) -> anyhow::Result<BatchAndDmsEvalOutcome> {
        if query.batch_construct_seqs.is_none() && query.dms_span.is_none() {
            return Ok(BatchAndDmsEvalOutcome::default());
        }
        validate_optional_batch_and_dms_inputs(residues, hoisted, primary_chain, query)?;

        let sampled_rows = hoisted.map_or(0, |h| h.sampled_rows);
        let Some(h_table) = hoisted.filter(|h| h.sampled_rows >= 2) else {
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
        let dms_top_k = query
            .dms_top_k
            .unwrap_or(query.top_k)
            .clamp(1, usize::from(MAX_DMS_WINDOW_COLS) * 19);
        // INV-D2-GLOCAL-HMM-AND-CORE-DEL-7 & INV-W3A-3: when ranking batch candidates alongside a
        // contextual primary construct, pass `BatchParentPolicy::ContextualParent` and its
        // clade-validated `aligned_centroid_envelope` so Mode 1 anchors variants while divergent
        // ortholog panels fall back cleanly to Mode 2 (`effect_class: None`).
        let batch_leaderboard = match query.batch_construct_seqs {
            Some(seqs) if !seqs.is_empty() => {
                let batch_opts = match residues.batch_ref.filter(|r| !r.is_empty()) {
                    Some(parent) => BatchEvalOptions {
                        parent_policy: BatchParentPolicy::ContextualParent(parent),
                        reference_envelope: h_table.aligned_centroid_envelope(parent),
                    },
                    None => BatchEvalOptions::default(),
                };
                Some(h_table.evaluate_construct_batch_with_options(seqs, batch_opts)?)
            }
            _ => None,
        };
        // INV-DMS-FRAME-PARITY-1: `scan_windowed_dms` operates in the submitted expressed-construct
        // coordinate frame (`1..=L_exp`), projecting cargo columns via `FrameProjection` while
        // safely skipping unaligned fusion-tag overhangs.
        let dms_window = match query.dms_span {
            Some(span) => Some(h_table.scan_windowed_dms(
                residues.dms_base,
                span.start_1based(),
                span.end_1based(),
                dms_top_k,
            )?),
            None => None,
        };
        Ok(BatchAndDmsEvalOutcome {
            batch_leaderboard,
            dms_window,
            skipped_diagnostics: Vec::new(),
        })
    }
}
