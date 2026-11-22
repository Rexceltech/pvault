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
    assemble_and_finalize_chain_viability, evaluate_chain_mature_and_cropped_buffers,
    finalize_chain_evo_3d_surface_and_rescue,
};
use self::domain_cover::select_non_overlapping_domain_cover;
use self::motifs::{MotifMergePdomInputs, partition_and_merge_chain_motifs};
use super::diagnostics::{CytoplasmicNTermAlignment, OrthologComplexContext};
use super::dto::{
    ChainSurfaceAuditDto, ChainViabilityDto, CofactorAnnotationDto, ConstructAuditQuery,
    ConstructColumnViolationDto, ConstructDiagnosticItemDto, ConstructDomainSpanDto,
    ConstructTemplateMutationDto, OrthologBackupDto,
};
use super::linkers_orthologs::{
    BackupOrthologCollection, BackupOrthologQueryCtx, ChainVaultAnnotations,
    DomainEvalChainContext, PreDomakPdomResult, detect_deterministic_large_n_fusion_tag,
    is_authoritative_ig_domain_chain, is_native_cytoplasmic_nterm_aligned,
    is_pure_cytoplasm_compartment_hint,
};
use super::surface_and_rescue::PrecomputedChainSpineCore;
use pvault_core::biophysics::{
    BiophysicsSummaryDto, CleavageEvalOptions, CleavageMatureProfileDto, ExtremeCTagPolicy,
    InterDomainLinkerAuditDto, IsoelectricBufferAuditDto, SolubleCoreCropDto,
    TerminalBoundaryCapAuditDto,
};
use pvault_core::epistasis::{
    ColumnEpistasisReport, ConstructBatchRankEntry, ConstructFitnessSummary, EpistasisGatingMode,
};
use pvault_core::types::{CentroidCol0, ClusterId, CofactorCode, Residue, SeqId, TaxId};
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
    pub(super) chain: &'a ParsedFastaChain,
    pub(super) cluster_hits: &'a [TransitiveClusterHit],
    pub(super) exact_member_anchor: Option<crate::ExactMemberAnchor>,
    pub(super) bundle_opt: Option<&'a SynthesizedMsaBundle>,
    pub(super) query: &'a ConstructAuditQuery<'a>,
    pub(super) forced_cid: Option<ClusterId>,
    pub(super) seeded_unique_member_sid: Option<SeqId>,
    pub(super) spine: &'a PrecomputedChainSpine,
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
    bio: BiophysicsSummaryDto,
    annotations: ChainVaultAnnotations,
    raw_cofactor_hints: Vec<String>,
    pre_domak_pdom: PreDomakPdomResult,
    cleavage_opts: CleavageEvalOptions,
    evo_crop: EvaluatedChainEvoCrop3d,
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

struct ChainNeffAndBufferState {
    homolog_count: usize,
    neff: f32,
    cleavage_profile: CleavageMatureProfileDto,
    buffer_audit: IsoelectricBufferAuditDto,
    boundary_cap_audit: TerminalBoundaryCapAuditDto,
    cropped_buffer_audit: Option<IsoelectricBufferAuditDto>,
    raw_membrane_n_term_topology: pvault_core::biophysics::MembraneNTermTopology,
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    fn evaluate_chain_neff_and_buffer_state(
        self,
        input: &SingleChainAuditInput<'_>,
        target_cid: Option<ClusterId>,
        cleavage_opts: CleavageEvalOptions,
        evo_crop: &EvaluatedChainEvoCrop3d,
        bio: &mut BiophysicsSummaryDto,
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
                input.chain.as_polypeptide_slice(),
                input.query.intent,
                cleavage_opts,
                evo_3d,
                soluble_core_crop,
                centroid_residues,
            );
        bio.longest_idr = soluble_core_crop.max_idr_span_len();
        let raw_membrane_n_term_topology =
            pvault_core::biophysics::predict_membrane_n_term_topology(
                &input.chain.residues,
                &soluble_core_crop.topology_spans,
                bio.has_signal_peptide,
            );
        ChainNeffAndBufferState {
            homolog_count,
            neff,
            cleavage_profile,
            buffer_audit,
            boundary_cap_audit,
            cropped_buffer_audit,
            raw_membrane_n_term_topology,
        }
    }

    pub(super) fn evaluate_single_chain_audit(
        self,
        input: &SingleChainAuditInput<'_>,
    ) -> (
        ChainViabilityDto,
        Vec<ConstructDiagnosticItemDto>,
        Option<HoistedEpistasisTuple>,
    ) {
        let chain = input.chain;
        let chain_slice = chain.as_polypeptide_slice();
        let query = input.query;
        let spine = input.spine;
        let mut bio = BiophysicsSummaryDto::from_polypeptide_with_sp_override(
            chain_slice,
            spine.core.sp_override,
        );
        let (domain_cover, annotations, raw_cofactor_hints) =
            self.resolve_chain_cover_and_annotations(input);
        let target_cid = input
            .forced_cid
            .or_else(|| annotations.cluster_id.and_then(ClusterId::new));
        let top_hit = input.cluster_hits.first();

        // INV-D3-LARGE-FUSION-TAG-AND-CTAG-GUARD-5: acyclic pre-DOMAK `.pdom` resolution hoisted
        // ahead of cropping, 3D surface evaluation, and cleavage/buffer profiling so large
        // N-terminal fusion tags (`SUMO`/`MBP`/`GST`) and verbatim exact-WT `C-tag` guards apply
        // uniformly across all downstream cleavage evaluations.
        let pre_domak_pdom = self.resolve_pre_domak_pdom_domains(
            chain,
            DomainEvalChainContext::from_audit(input, &annotations),
            spine,
            &domain_cover,
        );
        let c_tag_policy = if input
            .exact_member_anchor
            .is_some_and(|a| a.match_frame == crate::ExactMemberMatchFrame::FullLengthVerbatim)
        {
            ExtremeCTagPolicy::SuppressExactWildType
        } else {
            ExtremeCTagPolicy::Detect
        };
        let large_n_fusion_tag = detect_deterministic_large_n_fusion_tag(
            chain_slice,
            spine.core.sp_override,
            &pre_domak_pdom.spans,
            &domain_cover,
        );
        let cleavage_opts = CleavageEvalOptions {
            sp_override: spine.core.sp_override,
            non_titratable_cys_masked: 0,
            c_tag_policy,
            large_n_fusion_tag,
        };

        let (base_crop, _tm_refuted) = self.resolve_initial_crop_and_tm_refutation(
            chain_slice,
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
            cleavage_opts,
        );
        self.finalize_single_chain_after_evo_crop(
            input,
            target_cid,
            top_hit,
            SingleChainPostCropState {
                bio,
                annotations,
                raw_cofactor_hints,
                pre_domak_pdom,
                cleavage_opts,
                evo_crop,
            },
        )
    }

    fn finalize_single_chain_after_evo_crop(
        self,
        input: &SingleChainAuditInput<'_>,
        target_cid: Option<ClusterId>,
        top_hit: Option<&TransitiveClusterHit>,
        state: SingleChainPostCropState,
    ) -> (
        ChainViabilityDto,
        Vec<ConstructDiagnosticItemDto>,
        Option<HoistedEpistasisTuple>,
    ) {
        let SingleChainPostCropState {
            mut bio,
            mut annotations,
            raw_cofactor_hints,
            pre_domak_pdom,
            cleavage_opts,
            evo_crop,
        } = state;
        let buf_state = self.evaluate_chain_neff_and_buffer_state(
            input,
            target_cid,
            cleavage_opts,
            &evo_crop,
            &mut bio,
        );
        let EvaluatedChainEvoCrop3d {
            evo_3d,
            hoisted_tuple,
            soluble_core_crop,
            crop_abstention_reason,
        } = evo_crop;
        let centroid_residues = hoisted_tuple
            .as_ref()
            .map(|(_, _, h)| h.centroid_residues.as_slice());

        let (domains_and_linkers, motifs) = self.evaluate_chain_domains_and_motifs(
            &ChainDomainMotifEvalInput {
                input,
                annotations: &annotations,
                bio: &bio,
                soluble_core_crop: &soluble_core_crop,
                cleavage_profile: &buf_state.cleavage_profile,
                evo_3d: &evo_3d,
                raw_membrane_n_term_topology: buf_state.raw_membrane_n_term_topology,
            },
            pre_domak_pdom,
            raw_cofactor_hints,
        );
        if domains_and_linkers.pdom_has_outer_membrane_beta_barrel && bio.tm_helices == 0 {
            push_outer_membrane_hint_if_absent(&mut annotations.compartment_hints);
        }
        let (backup_orthologs, ortholog_ctx) = self.resolve_chain_backup_orthologs_and_ctx(
            top_hit,
            input.chain.as_polypeptide_slice(),
            &bio,
            input,
            &domains_and_linkers,
        );
        let cytoplasmic_nterm_alignment = self.resolve_cytoplasmic_nterm_alignment(
            input.query.intent,
            &bio,
            &soluble_core_crop,
            &annotations,
            &input.chain.residues,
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
                cleavage_opts,
                cytoplasmic_nterm_alignment,
            },
            &motifs.nglyc_spans,
            buf_state.raw_membrane_n_term_topology,
        );
        (chain_dto, chain_diags, hoisted_tuple)
    }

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

    pub(super) fn evaluate_optional_batch_and_dms(
        base_residues: Option<&[Residue]>,
        hoisted: Option<&HoistedClusterEpistasisTable>,
        primary_chain: Option<&ChainViabilityDto>,
        query: &ConstructAuditQuery<'_>,
    ) -> anyhow::Result<(
        Option<Vec<ConstructBatchRankEntry>>,
        Option<WindowedDmsReport>,
    )> {
        if query.batch_construct_seqs.is_none() && query.dms_span.is_none() {
            return Ok((None, None));
        }
        let sampled_rows = hoisted.map_or(0, |h| h.sampled_rows);
        let Some(h_table) = hoisted.filter(|h| h.sampled_rows >= 2) else {
            let vault = query.vault_name.unwrap_or("active vault");
            if let Some(cid) = primary_chain.and_then(|c| c.cluster_id) {
                let homologs = primary_chain.map_or(0, |c| c.homolog_count);
                let neff = primary_chain.map_or(1.0, |c| c.neff);
                anyhow::bail!(
                    "Matched cluster {cid} in vault '{vault}' is a singleton/empty clade ({homologs} homolog(s), Neff = {neff:.1}, {sampled_rows} sampled row(s)) and cannot support evolutionary batch/DMS scoring; retry against a deeper vault such as 'uniref30_2601' or supply an explicit multi-sequence cluster_id"
                );
            }
            anyhow::bail!(
                "No homologous cluster matched in vault '{vault}' for batch/DMS construct evaluation; retry against a deeper vault such as 'uniref30_2601' or supply an explicit cluster_id"
            );
        };
        let dms_top_k = query
            .dms_top_k
            .unwrap_or(query.top_k)
            .clamp(1, usize::from(MAX_DMS_WINDOW_COLS) * 19);
        // INV-D2-GLOCAL-HMM-AND-CORE-DEL-7: when ranking batch candidates alongside a known
        // primary construct, anchor glocal overhang exclusion on the primary construct's fixed
        // aligned centroid envelope (chunk-invariant, preserving full deletion penalties inside).
        let batch_leaderboard = match query.batch_construct_seqs {
            Some(seqs) if !seqs.is_empty() => {
                let ref_env = base_residues.and_then(|res| h_table.aligned_centroid_envelope(res));
                Some(h_table.evaluate_construct_batch_with_reference_envelope(seqs, ref_env)?)
            }
            _ => None,
        };
        let dms_window = match query.dms_span {
            Some(span) => Some(h_table.scan_windowed_dms(
                base_residues,
                span.start_1based(),
                span.end_1based(),
                dms_top_k,
            )?),
            None => None,
        };
        Ok((batch_leaderboard, dms_window))
    }
}
