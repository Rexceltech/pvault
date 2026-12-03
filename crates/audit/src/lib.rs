//! Unified Pre-Flight Construct Audit & Wet-Lab Developability Engine
//! (`pvault_audit`).
//!
//! Consolidates 1D biophysical profiling, pre-/post-cleavage mature tag stripping, N-degron
//! half-life stability, pH 7.4 isoelectric buffer crash detection, coil/3D-gated chemical
//! degradation motifs, terminal boundary cap checks, 3D surface (`HSE-up` / `SAP-8Å` / `Cys`
//! redox) auditing, `PROSS`/`SERp` rescue, multimer species/operon pairing, and PDB novelty
//! into a single fast pre-flight pass (`INV-AUDIT-NO-A3M-1`, `INV-AUDIT-DEVELOPABILITY-2`,
//! `INV-AUDIT-PARITY-3`).

mod chain_eval;
mod coherence;
mod crop_3d;
mod diagnostics;
mod dna;
mod domak_3d;
mod dto;
mod fasta_input;
mod linkers_orthologs;
mod multimer;
mod projection;
mod rescue;
mod search_seed;
mod sibling_assembly;
mod stage0;
mod structural_model;
mod surface_and_rescue;
mod terminal_arch;
mod variants;

#[cfg(test)]
mod proptest_dna_roundtrip;
#[cfg(test)]
mod proptest_frames_multimer;
#[cfg(test)]
mod proptest_metamorphic;
#[cfg(test)]
mod tests;

pub use chain_eval::outcomes::{
    CropDecision, CropReason, DisulfideClass, DisulfideRedoxContext, TagCassetteOutcome,
    classify_disulfide_pair, classify_disulfide_pair_with_context,
};
pub use coherence::{CoherenceViolation, CoherenceViolationKind, check_report_coherence};
pub use diagnostics::{AuditIssueCode, AuditPassCode, AuditSkippedCode};
pub use dna::{ChainDnaReportDto, ConstructDnaReportDto};
pub use domak_3d::{Domak3dInput, segment_domains_domak_3d};
pub use dto::{
    AuditChecksSummaryDto, AuditDetailLevel, AuditIssueDto, AuditIssueSeverity, AuditPolicyContext,
    AuditTargetKind, ChainPassedChecksDto, ChainResolvedCodesDto, ChainSurfaceAuditDto,
    ChainViabilityDto, CofactorAnnotationDto, CofactorProvenance, ComplexViabilityReportDto,
    ConstructAuditDefaults, ConstructAuditQuery, ConstructAuditReportDto,
    ConstructColumnViolationDto, ConstructDefectKind, ConstructDomainSource,
    ConstructDomainSpanDto, ConstructNoveltyStatus, ConstructTemplateMutationDto,
    DEFAULT_MAX_ACTIVE_COLS, DiagnosticActionKind, DnaEmitMode, DomainAttributionDto,
    EpistasisResolutionInput, PdbSubunitMappingDto, PostCropDeltaDto, ProjectedDomainTemplateDto,
    SharedPdbAssemblyDto, SkippedCheckDto, SynthesizedConstructVariantDto, SynthesizedVariantKind,
    VariantMutationDto, VaultLabel, opt_structure_source_wire,
};
pub use fasta_input::{
    ChainDnaTranslationRecord, MAX_AUDIT_CHAINS, MAX_AUDIT_RESIDUES, MAX_DNA_INPUT_BP_PER_CHAIN,
    MAX_DNA_INPUT_TOTAL_BP, TolerantParsedChains, is_accession_like_sequence_token,
    parse_audit_chains_tolerant, parse_audit_chains_tolerant_with_dna,
};
pub use multimer::is_o2_labile_fes_hint;
pub use pvault_core::types::CofactorClass;
pub use rescue::{ClusterRescueEvalSpec, ProssRescueAbstention};
pub use search_seed::ClusterPin;
pub use stage0::{is_stage0_invalid_batch_entry, validate_audit_request_stage0};
pub use surface_and_rescue::{Cluster3dConstructEvalRequest, PreparedCluster3dConstructAudit};
pub use variants::{
    VariantSynthesisContext, synthesize_variant_panel_from_components,
    synthesize_variant_panel_with_context,
};

#[cfg(test)]
pub(crate) use search_seed::{
    AuditPass2FlankPolicy, has_significant_pass1_hit, merge_pass2_domain_hits,
    rebase_and_gate_pass2_hit, rescale_pass2_e_value_for_full_query_len,
};
pub(crate) use search_seed::{
    EmptyChainSeedSpec, ExactAnchorClusterScope, ExactMemberAnchor, ExactMemberMatchFrame,
    MAX_MODAL_BATCH_SEED_SAMPLES, ParsedBatchCandidate, Pass1CoverUncoveredPlan,
};

use chain_eval::frames::{
    CassetteStripKind, EXTREME_CTAG_EPEA, EvaluatedChainKind, PreparedChainState,
    TemplateCatalogBuildInput, ValidPreparedChain, is_flush_conserved_cterm_epea,
    is_low_complexity_sequence, peel_builtin_n_fusion_hit,
};
use chain_eval::{
    AssemblyInterfaceMaskInput, BatchDmsResidues, ComplexStoichiometryKind, SingleChainAuditInput,
    build_short_circuit_chain_dto,
};
use diagnostics::input_and_suite::{
    InputValidationFinding, emit_batch_dms_diag_outcomes,
    emit_batch_heterogeneous_families_warning, emit_batch_validation_findings,
    emit_input_validation_findings,
};
use diagnostics::{
    CheckEmission, ComplexOptOutCollapseMask, DiagnosticSink,
    dedup_all_reconciled_post_crop_diagnostics, emit_complex_opt_out_skipped_diagnostics,
    partition_check_emissions,
};
use dto::{ResolvedParentChain, ResolvedParentSource};
use fasta_input::{ChainIngressClass, MIN_PROTEIN_AUDIT_PEPTIDE_LEN, finalize_normalized_report};
use multimer::MultimerPairingContext;
use pvault_core::biophysics::{
    BuiltInFusionTagHit, ConstructPreFlightStatus, ExtremeCTagPolicy, MIN_MATURE_CORE_LEN,
    SignalPeptideOverride, detect_builtin_fusion_tag,
    scan_terminal_engineering_cassettes_with_policy,
};
use pvault_core::epistasis::trim_bom_and_whitespace;
use pvault_core::search::HomologSearchPassMode;
#[cfg(test)]
use pvault_core::types::ConstructSpan1;
use pvault_core::types::{ClusterId, Residue, SeqId};
use pvault_query::StructureVaultSearchExt;
use pvault_query::colabfold::{
    ColabFoldEnvMode, ColabFoldSearchMode, ColabFoldTemplateMode, MultimerChainTaxInput,
    MultimerPairingSummary, MultimerPairingWithTaxa, ParalogPairingStrategy, ParsedFastaChain,
    SynthesizedMsaBundle, SynthesizedPairedMsa, collect_paired_species_summary_and_taxa_from_hits,
};
use pvault_query::reader::{
    CladeConservationProfile, HoistedClusterEpistasisTable, MsaSubsamplingMode, VaultLookupExt,
    VaultSearchExt,
};
use pvault_query::service::colabfold::{
    ChainClusterHitCsr, ChainStructuralHitCsr, ColabFoldArchiveBundle, ColabFoldAuditContext,
    ColabFoldSynthesisOptions, boost_shared_quaternary_template_hits,
};
use pvault_query::service::{ConstructRescueReportDto, VaultGroup, VaultService};
use pvault_storage::backend::VaultStorage;
use roaring::RoaringBitmap;
use sibling_assembly::{
    SequenceEquivalencePartition, SubunitEquivalenceClass, SubunitEquivalencePartition,
};
use stage0::{
    BatchValidationFinding, BatchValidationResult, bind_resolved_parents_to_prepared_chains,
    parse_fasta_parent_chains, try_parse_raw_aa_parent_chains, validate_batch_and_dms_request,
    validate_parent_chain_length,
};

/// Combined `ColabFold` MSA/template archive bundle and pre-flight complex viability audit.
#[derive(Clone, Debug)]
pub struct AuditedColabFoldBundle {
    pub bundle: ColabFoldArchiveBundle,
    pub viability: ComplexViabilityReportDto,
}

/// Extension trait exposing `audit_construct`, 3D surface/rescue evaluation, and viability-audited
/// `ColabFold` synthesis on [`VaultService`].
pub trait VaultAuditExt<S: VaultStorage> {
    /// Executes the unified fast pre-flight Construct Audit (`INV-AUDIT-NO-A3M-1`) without
    /// synthesizing `.a3m` member strings, environmental MSA expansions, `.cif` coordinates, or `.tar.gz` archives.
    fn audit_construct(
        &self,
        query: &ConstructAuditQuery<'_>,
    ) -> anyhow::Result<ConstructAuditReportDto>;

    /// Executes the unified fast pre-flight Construct Audit with an initial [`ClusterPin`]
    /// provenance (`INV-SEAM-PIN-2`). Explicit `query.cluster_selector` takes precedence as
    /// [`ClusterPin::UserExplicit`]; otherwise `initial_pin` (e.g.
    /// [`ClusterPin::AutoSeededForSuite`] from multi-vault suite routing) is honored without
    /// blocking Phase C solved-PDB template reconciliation.
    fn audit_construct_with_cluster_pin(
        &self,
        query: &ConstructAuditQuery<'_>,
        initial_pin: ClusterPin,
    ) -> anyhow::Result<ConstructAuditReportDto>;

    /// Executes the unified fast pre-flight Construct Audit reusing an already-parsed
    /// [`TolerantParsedChains`] from Stage 0 (`INV-AUDIT-ADT-TRUST-4`), avoiding duplicate
    /// FASTA/DNA parsing across MCP and REST adapters.
    fn audit_construct_with_parsed_chains(
        &self,
        query: &ConstructAuditQuery<'_>,
        initial_pin: ClusterPin,
        parsed: TolerantParsedChains,
    ) -> anyhow::Result<ConstructAuditReportDto>;

    /// Evaluates the unified wet-lab construct rescue & expression advisor report (`E16` PROSS/SolubleMPNN
    /// surface solubilization, `E18` `SERp` crystallization patch advisor, and `E19` multi-branch
    /// N-Degron & `MAP` half-life audit).
    fn evaluate_construct_rescue_report(
        &self,
        cluster_id: ClusterId,
        construct_residues: &[Residue],
        clade_profile: &CladeConservationProfile,
        hoisted: &HoistedClusterEpistasisTable,
        max_mutations: usize,
        max_patches: usize,
    ) -> ConstructRescueReportDto;

    /// Evaluates 3D PROSS/SERp rescue for `spec` with explicit compartment isolation.
    fn evaluate_construct_rescue_report_for_intent(
        &self,
        spec: &ClusterRescueEvalSpec<'_>,
    ) -> ConstructRescueReportDto;

    /// Executes a unified single-pass 3D surface, cofactor, and optional PROSS/SERp rescue evaluation
    /// for a cluster-scoped construct (`INV-AUDIT-PARITY-3`).
    fn evaluate_cluster_3d_surface_and_rescue(
        &self,
        req: &Cluster3dConstructEvalRequest<'_>,
    ) -> PreparedCluster3dConstructAudit;

    /// Computes a [`ComplexViabilityReportDto`] from a [`ColabFoldAuditContext`].
    fn build_complex_viability_report(
        &self,
        audit_ctx: &ColabFoldAuditContext,
    ) -> ComplexViabilityReportDto;

    /// Synthesizes a `ColabFold` archive bundle alongside its [`ComplexViabilityReportDto`].
    fn synthesize_colabfold_with_viability(
        &self,
        fasta_q: &str,
        mode: ColabFoldSearchMode,
        max_seqs: core::num::NonZeroU32,
        pairing_strategy: ParalogPairingStrategy,
    ) -> anyhow::Result<AuditedColabFoldBundle>;

    /// Synthesizes a `ColabFold` archive bundle with explicit [`MsaSubsamplingMode`] alongside
    /// its [`ComplexViabilityReportDto`].
    fn synthesize_colabfold_with_viability_subsampling(
        &self,
        fasta_q: &str,
        mode: ColabFoldSearchMode,
        max_seqs: core::num::NonZeroU32,
        pairing_strategy: ParalogPairingStrategy,
        subsampling: MsaSubsamplingMode,
    ) -> anyhow::Result<AuditedColabFoldBundle>;

    /// Synthesizes a `ColabFold` archive bundle with explicit [`ColabFoldSynthesisOptions`]
    /// alongside its [`ComplexViabilityReportDto`].
    fn synthesize_colabfold_with_viability_options(
        &self,
        fasta_q: &str,
        opts: ColabFoldSynthesisOptions,
    ) -> anyhow::Result<AuditedColabFoldBundle>;
}

/// Extension trait exposing viability-audited `ColabFold` synthesis on [`VaultGroup`].
pub trait VaultGroupAuditExt<S: VaultStorage> {
    /// Synthesizes a `ColabFold` archive bundle with explicit [`ColabFoldSynthesisOptions`] across
    /// this vault group alongside its [`ComplexViabilityReportDto`].
    fn synthesize_colabfold_with_viability_options(
        &self,
        fasta_q: &str,
        opts: ColabFoldSynthesisOptions,
    ) -> anyhow::Result<AuditedColabFoldBundle>;
}

impl<S: VaultStorage> VaultAuditExt<S> for VaultService<S> {
    fn audit_construct(
        &self,
        query: &ConstructAuditQuery<'_>,
    ) -> anyhow::Result<ConstructAuditReportDto> {
        AuditSvc(self).audit_construct_with_cluster_pin(query, ClusterPin::None)
    }

    fn audit_construct_with_cluster_pin(
        &self,
        query: &ConstructAuditQuery<'_>,
        initial_pin: ClusterPin,
    ) -> anyhow::Result<ConstructAuditReportDto> {
        AuditSvc(self).audit_construct_with_cluster_pin(query, initial_pin)
    }

    fn audit_construct_with_parsed_chains(
        &self,
        query: &ConstructAuditQuery<'_>,
        initial_pin: ClusterPin,
        parsed: TolerantParsedChains,
    ) -> anyhow::Result<ConstructAuditReportDto> {
        AuditSvc(self).audit_construct_with_cluster_pin_and_parsed(query, initial_pin, Some(parsed))
    }

    fn evaluate_construct_rescue_report(
        &self,
        cluster_id: ClusterId,
        construct_residues: &[Residue],
        clade_profile: &CladeConservationProfile,
        hoisted: &HoistedClusterEpistasisTable,
        max_mutations: usize,
        max_patches: usize,
    ) -> ConstructRescueReportDto {
        AuditSvc(self).evaluate_construct_rescue_report(
            cluster_id,
            construct_residues,
            clade_profile,
            hoisted,
            max_mutations,
            max_patches,
        )
    }

    fn evaluate_construct_rescue_report_for_intent(
        &self,
        spec: &ClusterRescueEvalSpec<'_>,
    ) -> ConstructRescueReportDto {
        AuditSvc(self).evaluate_construct_rescue_report_for_intent(spec)
    }

    fn evaluate_cluster_3d_surface_and_rescue(
        &self,
        req: &Cluster3dConstructEvalRequest<'_>,
    ) -> PreparedCluster3dConstructAudit {
        AuditSvc(self).evaluate_cluster_3d_surface_and_rescue(req)
    }

    fn build_complex_viability_report(
        &self,
        audit_ctx: &ColabFoldAuditContext,
    ) -> ComplexViabilityReportDto {
        AuditSvc(self).build_complex_viability_report_with_options(
            audit_ctx,
            ParalogPairingStrategy::BestIdentity,
            HomologSearchPassMode::TwoPassAdaptive,
        )
    }

    fn synthesize_colabfold_with_viability(
        &self,
        fasta_q: &str,
        mode: ColabFoldSearchMode,
        max_seqs: core::num::NonZeroU32,
        pairing_strategy: ParalogPairingStrategy,
    ) -> anyhow::Result<AuditedColabFoldBundle> {
        self.synthesize_colabfold_with_viability_subsampling(
            fasta_q,
            mode,
            max_seqs,
            pairing_strategy,
            MsaSubsamplingMode::default(),
        )
    }

    fn synthesize_colabfold_with_viability_subsampling(
        &self,
        fasta_q: &str,
        mode: ColabFoldSearchMode,
        max_seqs: core::num::NonZeroU32,
        pairing_strategy: ParalogPairingStrategy,
        subsampling: MsaSubsamplingMode,
    ) -> anyhow::Result<AuditedColabFoldBundle> {
        let env_mode = if self.env_vaults().is_empty() || mode == ColabFoldSearchMode::PairedOnly {
            ColabFoldEnvMode::PrimaryOnly
        } else {
            ColabFoldEnvMode::IncludeEnvDb
        };
        self.synthesize_colabfold_with_viability_options(
            fasta_q,
            ColabFoldSynthesisOptions {
                mode,
                env_mode,
                template_mode: ColabFoldTemplateMode::M8AndCif,
                max_seqs,
                pairing_strategy,
                subsampling,
                pass_mode: HomologSearchPassMode::TwoPassForced,
            },
        )
    }

    fn synthesize_colabfold_with_viability_options(
        &self,
        fasta_q: &str,
        opts: ColabFoldSynthesisOptions,
    ) -> anyhow::Result<AuditedColabFoldBundle> {
        let (bundle, audit_ctx) = self.synthesize_colabfold_with_audit_context(fasta_q, opts)?;
        let viability = AuditSvc(self).build_complex_viability_report_with_options(
            &audit_ctx,
            opts.pairing_strategy,
            opts.pass_mode,
        );
        Ok(AuditedColabFoldBundle { bundle, viability })
    }
}

impl<S: VaultStorage> VaultGroupAuditExt<S> for VaultGroup<S> {
    fn synthesize_colabfold_with_viability_options(
        &self,
        fasta_q: &str,
        opts: ColabFoldSynthesisOptions,
    ) -> anyhow::Result<AuditedColabFoldBundle> {
        let (_, svc) = self.primary_service_with_env()?;
        svc.synthesize_colabfold_with_viability_options(fasta_q, opts)
    }
}

pub(crate) struct AuditSvc<'a, S: VaultStorage>(pub(crate) &'a VaultService<S>);

impl<S: VaultStorage> Copy for AuditSvc<'_, S> {}
impl<S: VaultStorage> Clone for AuditSvc<'_, S> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<S: VaultStorage> core::ops::Deref for AuditSvc<'_, S> {
    type Target = VaultService<S>;

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.0
    }
}

impl<'a, S: VaultStorage> AuditSvc<'a, S> {
    /// Returns a cloned `Arc<TaxPvtaxView>` from either the primary sequence vault or the attached
    /// `.p3d` structure vault (`INV-3D-MONOMER-EXOGENOUS-GUARD-1`).
    #[inline]
    #[must_use]
    pub(crate) fn active_taxonomy_arc(
        self,
    ) -> Option<std::sync::Arc<pvault_storage::taxonomy::TaxPvtaxView>> {
        self.reader().metadata().taxonomy().cloned().or_else(|| {
            self.structure_vault()
                .and_then(|p3d| p3d.metadata().taxonomy().cloned())
        })
    }

    /// Returns a borrowed `&TaxPvtaxView` from either the primary sequence vault or the attached
    /// `.p3d` structure vault (`INV-3D-MONOMER-EXOGENOUS-GUARD-1`).
    #[inline]
    #[must_use]
    pub(crate) fn active_taxonomy_view(self) -> Option<&'a pvault_storage::taxonomy::TaxPvtaxView> {
        let svc = self.0;
        svc.reader()
            .metadata()
            .taxonomy()
            .map(std::sync::Arc::as_ref)
            .or_else(|| {
                svc.structure_vault()
                    .and_then(|p3d| p3d.metadata().taxonomy().map(std::sync::Arc::as_ref))
            })
    }

    /// Builds a [`pvault_query::service::structure3d::TemplateRankingPolicy`] when a `.p3d`
    /// structure vault is attached (`INV-3D-MONOMER-EXOGENOUS-GUARD-1`).
    #[inline]
    #[must_use]
    pub(crate) fn template_ranking_policy(
        self,
        monomer_pref: pvault_query::service::structure3d::MonomerAssemblyPreference,
    ) -> Option<pvault_query::service::structure3d::TemplateRankingPolicy<'a>> {
        let p3d = self.0.structure_vault().map(std::sync::Arc::as_ref)?;
        Some(
            pvault_query::service::structure3d::TemplateRankingPolicy::new(
                p3d,
                self.active_taxonomy_view(),
                monomer_pref,
            ),
        )
    }
}

/// Cohesive input request for [`AuditSvc::build_construct_audit_report_core`] (`INV-SEAM-5`),
/// replacing legacy parallel-slice `AuditCoreInput` / `NormalizedChainSet` views.
#[derive(Copy, Clone)]
pub(crate) struct AuditCoreRequest<'a> {
    pub(crate) prepared: &'a [PreparedChainState],
    pub(crate) primary_clusters: &'a ChainClusterHitCsr,
    pub(crate) exact_member_anchors: &'a [Option<ExactMemberAnchor>],
    pub(crate) resolved_parents: &'a [Option<ResolvedParentChain>],
    pub(crate) primary_bundles: &'a [SynthesizedMsaBundle],
    pub(crate) per_chain_hits: &'a ChainStructuralHitCsr,
    pub(crate) paired_msa: Option<&'a SynthesizedPairedMsa>,
    pub(crate) precomputed_paired: Option<&'a MultimerPairingWithTaxa>,
    pub(crate) query: &'a ConstructAuditQuery<'a>,
    pub(crate) cluster_pin: ClusterPin,
    pub(crate) explicit_pin_mismatch: Option<&'a search_seed::ExplicitClusterPinMismatch>,
    pub(crate) seeded_unique_member_sid: Option<SeqId>,
    pub(crate) seeded_from_parent: bool,
    pub(crate) input_findings: &'a [InputValidationFinding],
    pub(crate) batch_findings: &'a [BatchValidationFinding],
    pub(crate) dna_translations: &'a [ChainDnaTranslationRecord],
    pub(crate) invalid_entry_indices: &'a [usize],
}

/// Applies fact-normalized detail projection and summary DNA compaction onto an existing
/// [`ConstructAuditReportDto`] (`RW-14`, `INV-W1B-6`), enabling lossless artifact exporters
/// (e.g., CLI `--emit-dna-gb` / `--emit-dna-csv` under `--detail summary`) to run at `Standard`,
/// write files losslessly, and then deterministically project to `Summary`.
pub fn project_report_for_detail(
    report: &mut ConstructAuditReportDto,
    detail: AuditDetailLevel,
    include_curves: bool,
) {
    finalize_normalized_report(report, detail, include_curves);
}

#[inline]
fn assert_stage5_report_coherence(
    report: &ConstructAuditReportDto,
    cluster_pin: ClusterPin,
    boundary: &str,
) {
    debug_assert!(
        coherence::check_report_coherence(report).is_empty(),
        "INV-SEAM-COHERENCE-HOOK-1: Stage-5 coherence violation at {boundary} (pin={cluster_pin:?}): {:?}",
        coherence::check_report_coherence(report)
    );
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    fn resolve_single_token_vault_parent(
        self,
        token: &str,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> anyhow::Result<Option<ResolvedParentChain>> {
        let reader = self.reader();
        let meta = reader.metadata();
        let tenant_allows = |sid: SeqId| {
            self.universe_mask().is_none_or(|u| u.contains(sid.get()))
                && candidate_seqs.is_none_or(|c| c.contains(sid.get()))
        };
        let mut resolved: Option<(SeqId, String)> = None;
        if let Some(sid) = meta.lookup_accession(token)
            && tenant_allows(sid)
        {
            let acc = meta.get_accession(sid).unwrap_or_else(|_| token.to_owned());
            resolved = Some((sid, acc));
        }
        if resolved.is_none()
            && let Some(lim) = std::num::NonZeroU32::new(16)
        {
            for (sid, acc) in meta.lookup_accession_stem_fast(token, lim) {
                if tenant_allows(sid) {
                    resolved = Some((sid, acc));
                    break;
                }
            }
        }
        let Some((sid, accession)) = resolved else {
            return Ok(None);
        };
        let residues = reader.decode_sequence(sid)?;
        validate_parent_chain_length(&accession, residues.len())?;
        let cluster_id = reader.index_view().cluster_id_for_seq(sid);
        Ok(Some(ResolvedParentChain {
            label: accession.clone(),
            residues,
            source: ResolvedParentSource::VaultSequence {
                seq_id: sid,
                cluster_id,
                accession,
            },
        }))
    }

    fn resolve_single_token_p3d_parent(
        self,
        token: &str,
    ) -> anyhow::Result<Option<ResolvedParentChain>> {
        let Some(p3d) = self.structure_vault() else {
            return Ok(None);
        };
        let Some(chain_id) = p3d.resolve_primary_chain_id_for_selector(token) else {
            return Ok(None);
        };
        let accession = SeqId::new(chain_id.get())
            .and_then(|sid| p3d.metadata().get_accession(sid).ok())
            .unwrap_or_else(|| token.to_owned());
        let residues = p3d.unpack_chain_residues(chain_id)?;
        validate_parent_chain_length(&accession, residues.len())?;
        Ok(Some(ResolvedParentChain {
            label: accession.clone(),
            residues,
            source: ResolvedParentSource::P3dTemplate {
                chain_id,
                accession,
            },
        }))
    }

    fn resolve_explicit_parent_chains(
        self,
        query: &ConstructAuditQuery<'_>,
    ) -> anyhow::Result<Vec<ResolvedParentChain>> {
        let Some(raw) = query
            .parent
            .map(trim_bom_and_whitespace)
            .filter(|s| !s.is_empty())
        else {
            return Ok(Vec::new());
        };
        // (a) FASTA record(s)
        if raw.starts_with('>') {
            return parse_fasta_parent_chains(raw);
        }
        let is_single_token = !raw.contains(':') && !raw.bytes().any(|b| b.is_ascii_whitespace());
        if is_single_token {
            // (b) Vault accession (exact then stem, honoring tenant mask)
            if let Some(vault_parent) =
                self.resolve_single_token_vault_parent(raw, query.candidate_seqs)?
            {
                return Ok(vec![vault_parent]);
            }
            // (c) `.p3d` chain selector (zero-coordinate residue unpack)
            if let Some(p3d_parent) = self.resolve_single_token_p3d_parent(raw)? {
                return Ok(vec![p3d_parent]);
            }
        }
        // (d) Raw valid IUPAC amino-acid sequence (single-chain or ':'-separated multi-chain)
        if let Some(parsed) = try_parse_raw_aa_parent_chains(raw) {
            return parsed;
        }
        // (e) Fail closed with actionable error
        let preview: String = raw.chars().take(48).collect();
        anyhow::bail!(
            "Could not resolve parent '{preview}': not found as a vault or .p3d accession and not a valid amino-acid sequence (supply FASTA, a valid vault/.p3d accession, or >= {MIN_PROTEIN_AUDIT_PEPTIDE_LEN} IUPAC amino-acid residues <= {MAX_AUDIT_RESIDUES} aa)"
        )
    }

    fn validate_dna_and_parse_chains(
        query: &ConstructAuditQuery<'_>,
    ) -> anyhow::Result<TolerantParsedChains> {
        if query.emit_dna.is_enabled() || query.avoid_enzymes.is_some() {
            pvault_core::dna::resolve_avoid_enzymes(query.avoid_enzymes)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
        }
        let transl_table =
            pvault_core::dna::DnaTranslTable::from_effective_host(query.policy().effective_host);
        Ok(parse_audit_chains_tolerant_with_dna(
            query.fasta_or_seq,
            query.dna_input_mode,
            transl_table,
        ))
    }

    /// Executes the unified fast pre-flight Construct Audit (`INV-AUDIT-NO-A3M-1`) without
    /// synthesizing `.a3m` member strings, environmental MSA expansions, `.cif` coordinates, or `.tar.gz` archives.
    #[cfg(test)]
    pub(crate) fn audit_construct(
        self,
        query: &ConstructAuditQuery<'_>,
    ) -> anyhow::Result<ConstructAuditReportDto> {
        self.audit_construct_with_cluster_pin(query, ClusterPin::None)
    }

    fn resolve_initial_cluster_pin(
        self,
        query_selector: Option<pvault_query::reader::ClusterSelector<'_>>,
        initial_pin: ClusterPin,
    ) -> anyhow::Result<ClusterPin> {
        if let Some(sel) = query_selector {
            return Ok(ClusterPin::UserExplicit(
                self.reader().resolve_cluster(sel)?,
            ));
        }
        if let Some(cid) = initial_pin.cluster_id() {
            let _ = self
                .reader()
                .resolve_cluster(pvault_query::reader::ClusterSelector::ById(cid))?;
        }
        Ok(initial_pin)
    }

    fn build_effective_audit_query<'q>(
        query: &ConstructAuditQuery<'q>,
        sanitized_vault: Option<&'q str>,
        cluster_pin: ClusterPin,
        candidate_seqs: Option<&'q RoaringBitmap>,
    ) -> ConstructAuditQuery<'q> {
        let mut effective = query.clone();
        effective.vault_name = sanitized_vault;
        effective.candidate_seqs = candidate_seqs;
        if effective.cluster_selector.is_none()
            && let Some(cid) = cluster_pin.user_explicit_id()
        {
            effective.cluster_selector = Some(pvault_query::reader::ClusterSelector::ById(cid));
        }
        effective
    }

    fn resolve_mutations_wt_template(
        self,
        raw_parents: &[ResolvedParentChain],
        parsed: &TolerantParsedChains,
        cluster_pin: ClusterPin,
    ) -> anyhow::Result<Vec<Residue>> {
        if !raw_parents.is_empty() {
            anyhow::ensure!(
                raw_parents.len() == 1,
                "mutations requires a single-chain parent (got {} chains)",
                raw_parents.len()
            );
            return Ok(raw_parents[0].residues.clone());
        }
        if !parsed.chains.is_empty() {
            anyhow::ensure!(
                parsed.chains.len() == 1,
                "mutations requires a single-chain target (got {} chains)",
                parsed.chains.len()
            );
            let has_short_circuit = parsed
                .chain_ingress
                .first()
                .is_some_and(|c| !matches!(c, ChainIngressClass::ValidProtein));
            anyhow::ensure!(
                !has_short_circuit && !parsed.chains[0].residues.is_empty(),
                "mutations requires a valid single-chain protein template (got short-circuited or empty sequence; pass translate_dna=true for coding DNA)"
            );
            return Ok(parsed.chains[0].residues.clone());
        }
        if let Some(cid) = cluster_pin.cluster_id()
            && let Some(meta) = self.reader().cluster_meta(cid)
            && let Some(centroid_sid) = SeqId::new(meta.first_seq_id)
        {
            return self.reader().decode_sequence(centroid_sid);
        }
        anyhow::bail!(
            "mutations requires a single-chain parent (accession, FASTA, or AA sequence), valid single-chain protein sequence, or explicit cluster"
        )
    }

    fn materialize_query_mutations(
        self,
        query: &ConstructAuditQuery<'_>,
        raw_parents: &[ResolvedParentChain],
        parsed: &TolerantParsedChains,
        cluster_pin: ClusterPin,
    ) -> anyhow::Result<Option<Vec<String>>> {
        if query.mutations.is_some() && query.batch_construct_seqs.is_some() {
            anyhow::bail!("Specify either mutations or construct_seqs, not both");
        }
        let Some(raw_muts) = query.mutations else {
            return Ok(None);
        };
        let wt_template = self.resolve_mutations_wt_template(raw_parents, parsed, cluster_pin)?;
        pvault_core::epistasis::materialize_mutation_specs(raw_muts, &wt_template)
            .map(Some)
            .map_err(|e| anyhow::anyhow!("{e}"))
    }

    /// Executes the unified fast pre-flight Construct Audit with explicit [`ClusterPin`]
    /// provenance (`INV-SEAM-PIN-2`, `INV-SEAM-COHERENCE-HOOK-1`).
    pub(crate) fn audit_construct_with_cluster_pin(
        self,
        query: &ConstructAuditQuery<'_>,
        initial_pin: ClusterPin,
    ) -> anyhow::Result<ConstructAuditReportDto> {
        self.audit_construct_with_cluster_pin_and_parsed(query, initial_pin, None)
    }

    fn apply_explicit_cluster_pin_homology_gate(
        self,
        prepared: &[PreparedChainState],
        seeded_from_cluster_centroid: bool,
        cluster_pin: ClusterPin,
        search_outcome: &mut search_seed::ChainAuditSearchOutcome,
    ) -> (ClusterPin, Option<search_seed::ExplicitClusterPinMismatch>) {
        if prepared.len() == 1
            && prepared[0].is_full_protein()
            && let ClusterPin::UserExplicit(cid) = cluster_pin
        {
            let pinned_family = self
                .reader()
                .family_for_cluster(cid)
                .map(|(_, name)| name.into_owned())
                .filter(|n| !n.is_empty());
            if let search_seed::ResolvedClusterMatch::UnrelatedExplicitPin(mismatch) =
                search_seed::ResolvedClusterMatch::classify(
                    cluster_pin,
                    seeded_from_cluster_centroid,
                    search_outcome.clusters.hits_for_chain(0).first(),
                    pinned_family,
                )
            {
                let mut empty_csr = ChainClusterHitCsr::with_chain_capacity(1);
                empty_csr.push_chain_hits(Vec::new());
                search_outcome.clusters = empty_csr;
                if let Some(slot) = search_outcome.exact_member_anchors.first_mut() {
                    *slot = None;
                }
                return (ClusterPin::None, Some(mismatch));
            }
        }
        (cluster_pin, None)
    }

    pub(crate) fn audit_construct_with_cluster_pin_and_parsed(
        self,
        query: &ConstructAuditQuery<'_>,
        initial_pin: ClusterPin,
        pre_parsed: Option<TolerantParsedChains>,
    ) -> anyhow::Result<ConstructAuditReportDto> {
        validate_audit_request_stage0(query)?;
        let sanitized_vault = query.vault_name.and_then(VaultLabel::sanitize);
        let raw_parents = self.resolve_explicit_parent_chains(query)?;
        let raw_is_empty = trim_bom_and_whitespace(query.fasta_or_seq).is_empty();
        let mut parsed = match pre_parsed {
            Some(existing) => existing,
            None => Self::validate_dna_and_parse_chains(query)?,
        };
        let mut cluster_pin =
            self.resolve_initial_cluster_pin(query.cluster_selector, initial_pin)?;

        let materialized_mutations =
            self.materialize_query_mutations(query, &raw_parents, &parsed, cluster_pin)?;
        let mut pre_query = query.clone();
        if let Some(ref mat) = materialized_mutations {
            pre_query.batch_construct_seqs = Some(mat.as_slice());
        }

        let BatchValidationResult {
            sampled_candidates: sampled_batch_candidates,
            entry_findings: batch_entry_findings,
            invalid_entry_indices,
        } = validate_batch_and_dms_request(&pre_query)?;
        let mut seeded_unique_member_sid: Option<SeqId> = None;
        let (seeded_from_parent, seeded_from_cluster_centroid) = match self
            .seed_or_bail_on_empty_chains(
                EmptyChainSeedSpec {
                    query: &pre_query,
                    raw_is_empty,
                    sampled_batch_candidates: &sampled_batch_candidates,
                    raw_parents: &raw_parents,
                },
                &mut cluster_pin,
                &mut seeded_unique_member_sid,
                &mut parsed,
            )? {
            search_seed::EmptyChainSeedOutcome::EarlyEmptyReport(report) => {
                return Ok(Self::finalize_empty_seeded_report(*report, sanitized_vault));
            }
            search_seed::EmptyChainSeedOutcome::Ready {
                seeded_from_parent,
                seeded_from_cluster_centroid,
            } => (seeded_from_parent, seeded_from_cluster_centroid),
        };
        ensure_single_chain_for_batch_or_dms(&pre_query, parsed.chains.len())?;

        let effective_query = Self::build_effective_audit_query(
            &pre_query,
            sanitized_vault.as_deref(),
            cluster_pin,
            seeded_unique_member_sid.map_or(pre_query.candidate_seqs, |_| self.0.universe_mask()),
        );
        let prepared = self.prepare_chain_states_for_audit(
            &parsed,
            cluster_pin,
            seeded_unique_member_sid,
            effective_query.candidate_seqs,
        )?;
        let resolved_parents = bind_resolved_parents_to_prepared_chains(&prepared, raw_parents)?;
        let cargo_chains: Vec<ParsedFastaChain> =
            prepared.iter().map(|p| p.cargo_chain().clone()).collect();
        let mut search_outcome = self.search_audit_chain_clusters_prepared(
            &prepared,
            cluster_pin,
            seeded_unique_member_sid,
            effective_query.pass_mode,
            effective_query.candidate_seqs,
        )?;
        let (effective_cluster_pin, explicit_pin_mismatch) = self
            .apply_explicit_cluster_pin_homology_gate(
                &prepared,
                seeded_from_cluster_centroid,
                cluster_pin,
                &mut search_outcome,
            );
        let per_chain_hits =
            self.collect_audit_p3d_novelty_hits(&prepared, &cargo_chains, &search_outcome.clusters);
        let paired_with_taxa = self.compute_audit_multimer_pairing(
            &cargo_chains,
            &prepared,
            &search_outcome.clusters,
            effective_query.pairing_strategy,
        );

        self.build_construct_audit_report_core(AuditCoreRequest {
            prepared: &prepared,
            primary_clusters: &search_outcome.clusters,
            exact_member_anchors: &search_outcome.exact_member_anchors,
            resolved_parents: &resolved_parents,
            primary_bundles: &[],
            per_chain_hits: &per_chain_hits,
            paired_msa: None,
            precomputed_paired: paired_with_taxa.as_ref(),
            query: &effective_query,
            cluster_pin: effective_cluster_pin,
            explicit_pin_mismatch: explicit_pin_mismatch.as_ref(),
            seeded_unique_member_sid,
            seeded_from_parent,
            input_findings: &parsed.findings,
            batch_findings: &batch_entry_findings,
            dna_translations: &parsed.dna_translations,
            invalid_entry_indices: &invalid_entry_indices,
        })
    }

    fn finalize_empty_seeded_report(
        mut report: ConstructAuditReportDto,
        sanitized_vault: Option<VaultLabel>,
    ) -> ConstructAuditReportDto {
        report.vault = sanitized_vault.map(VaultLabel::into_string);
        assert_stage5_report_coherence(&report, ClusterPin::None, "empty_report");
        report
    }

    fn prepare_chain_states_for_audit(
        self,
        parsed: &TolerantParsedChains,
        cluster_pin: ClusterPin,
        seeded_unique_member_sid: Option<SeqId>,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> anyhow::Result<Vec<PreparedChainState>> {
        let view = self.reader().index_view();
        let bounded_scan = pvault_query::reader::search::is_bounded_cluster_scan_scope(
            &view,
            candidate_seqs,
            pvault_storage::syncmer_index::SYNCMER_SHORTLIST_GATE,
        );
        let anchored_chain0 = cluster_pin.is_pinned() || seeded_unique_member_sid.is_some();
        let is_monomer = parsed.chains.len() == 1;
        let mut items = Vec::with_capacity(parsed.chains.len());
        for (idx, chain) in parsed.chains.iter().enumerate() {
            let ingress = parsed
                .chain_ingress
                .get(idx)
                .copied()
                .unwrap_or(ChainIngressClass::ValidProtein);
            match ingress {
                ChainIngressClass::ShortCircuited(reason) => {
                    if chain.residues.is_empty() {
                        anyhow::bail!("Query sequence cannot be empty");
                    }
                    if chain.residues.len() > MAX_AUDIT_RESIDUES {
                        anyhow::bail!(
                            "Query length ({}) exceeds maximum ({MAX_AUDIT_RESIDUES})",
                            chain.residues.len()
                        );
                    }
                    items.push(PreparedChainState::ShortCircuited {
                        expressed_chain: chain.clone(),
                        reason,
                    });
                }
                ChainIngressClass::ValidProtein => {
                    let is_short_1d = !bounded_scan
                        && chain.residues.len() < pvault_core::search::SYNCMER_BYPASS_QUERY_LEN
                        && !(idx == 0 && anchored_chain0);
                    if is_short_1d {
                        if chain.residues.is_empty() {
                            anyhow::bail!("Query sequence cannot be empty");
                        }
                        if chain.residues.len() > MAX_AUDIT_RESIDUES {
                            anyhow::bail!(
                                "Query length ({}) exceeds maximum ({MAX_AUDIT_RESIDUES})",
                                chain.residues.len()
                            );
                        }
                        items.push(PreparedChainState::ShortPeptide1d(Box::new(
                            ValidPreparedChain::from_raw(chain.clone()),
                        )));
                    } else {
                        let forced_cid = cluster_pin.for_chain(idx, is_monomer).cluster_id();
                        let valid = self.prepare_valid_full_protein_chain(
                            chain,
                            forced_cid,
                            candidate_seqs,
                        )?;
                        items.push(PreparedChainState::FullProtein(Box::new(valid)));
                    }
                }
            }
        }
        Ok(items)
    }

    fn is_native_conserved_cterm_epea_pre_search(
        self,
        cand_with_epea: &[Residue],
        forced_cid: Option<ClusterId>,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> bool {
        if !cand_with_epea.ends_with(&EXTREME_CTAG_EPEA) {
            return false;
        }
        let reader = self.reader();
        if reader
            .find_exact_centroid_seq_id(cand_with_epea, candidate_seqs)
            .is_some()
            || reader
                .find_exact_member_in_compact_vault(cand_with_epea, candidate_seqs)
                .is_some()
        {
            return true;
        }
        let cid = forced_cid.or_else(|| {
            reader
                .search_audit_homologous_clusters(
                    cand_with_epea,
                    None,
                    HomologSearchPassMode::SinglePassFast,
                    candidate_seqs,
                )
                .into_iter()
                .find(|h| h.cov_query >= 50 && h.pct_id_aligned >= 30)
                .map(|h| h.cluster_id)
        });
        let Some(cid) = cid else {
            return false;
        };
        if let Some(meta) = reader.cluster_meta(cid)
            && let Some(centroid_sid) = SeqId::new(meta.first_seq_id)
            && let Ok(centroid_seq) = reader.decode_sequence(centroid_sid)
            && is_flush_conserved_cterm_epea(cand_with_epea, &centroid_seq)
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
            if is_flush_conserved_cterm_epea(cand_with_epea, &scratch) {
                flush_matches += 1;
            }
        }
        decoded >= 2 && flush_matches >= 2 && flush_matches.saturating_mul(2) >= decoded
    }

    fn resolve_builtin_fusion_eval_chain(
        chain: &ParsedFastaChain,
    ) -> (ParsedFastaChain, Option<BuiltInFusionTagHit>) {
        let Some(hit) = detect_builtin_fusion_tag(
            chain.as_polypeptide_slice(),
            SignalPeptideOverride::Predicted,
        )
        .map(|raw_hit| peel_builtin_n_fusion_hit(&chain.residues, raw_hit)) else {
            return (chain.clone(), None);
        };
        let s0 = usize::from(hit.cargo_span_1based.start_1based().saturating_sub(1));
        let e0 = usize::from(hit.cargo_span_1based.end_1based()).min(chain.residues.len());
        if e0 > s0
            && let Some(cargo_poly) = chain.as_polypeptide_slice().subslice(s0..e0)
        {
            (
                ParsedFastaChain {
                    chain_id: chain.chain_id,
                    header: chain.header.clone(),
                    raw_header: chain.raw_header.clone(),
                    residues: cargo_poly.residues().to_vec(),
                    termini: cargo_poly.termini(),
                },
                Some(hit),
            )
        } else {
            (chain.clone(), None)
        }
    }

    fn resolve_eval_chain_search_cargo_bounds(
        self,
        eval_chain: &ParsedFastaChain,
        forced_cid: Option<ClusterId>,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> (usize, usize, bool) {
        let eval_len = eval_chain.residues.len();
        let intact_n = eval_chain.termini.has_intact_n_term();
        let outer_sp = intact_n
            .then(|| {
                pvault_core::biophysics::resolve_construct_sp_cleavage_end(
                    eval_chain.as_polypeptide_slice(),
                    SignalPeptideOverride::Predicted,
                )
            })
            .flatten();
        let mf_alpha_strip_end = intact_n
            .then(|| {
                pvault_core::biophysics::recombinant_mf_alpha_cargo_strip_offset(
                    &eval_chain.residues,
                )
            })
            .flatten()
            .unwrap_or(0);
        let has_terminal_epea = eval_chain.residues.ends_with(&EXTREME_CTAG_EPEA);
        let scan_with_epea = scan_terminal_engineering_cassettes_with_policy(
            &eval_chain.residues,
            outer_sp,
            ExtremeCTagPolicy::Detect,
        );
        let search_bounds = scan_with_epea.search_cargo_bounds(&eval_chain.residues);
        let n_s0 = search_bounds.start.max(mf_alpha_strip_end).min(eval_len);
        let blocked_n_scar =
            search_bounds.blocked_n_p1_prime_scar && search_bounds.start >= mf_alpha_strip_end;
        let c_e0_with_epea = search_bounds.end.min(eval_len).max(n_s0);
        let c_e0 = if has_terminal_epea
            && matches!(
                scan_with_epea.c_protease,
                pvault_core::biophysics::ProteaseSiteStatus::None
            ) {
            let scan_no_epea = scan_terminal_engineering_cassettes_with_policy(
                &eval_chain.residues,
                outer_sp,
                ExtremeCTagPolicy::SuppressExactWildType,
            );
            let c_e0_no_epea = scan_no_epea
                .search_cargo_bounds(&eval_chain.residues)
                .end
                .min(eval_len)
                .max(n_s0);
            if c_e0_with_epea < c_e0_no_epea
                && self.is_native_conserved_cterm_epea_pre_search(
                    &eval_chain.residues[n_s0..c_e0_no_epea],
                    forced_cid,
                    candidate_seqs,
                )
            {
                c_e0_no_epea
            } else {
                c_e0_with_epea
            }
        } else {
            c_e0_with_epea
        };
        (n_s0, c_e0, blocked_n_scar)
    }

    fn prepare_valid_full_protein_chain(
        self,
        chain: &ParsedFastaChain,
        forced_cid: Option<ClusterId>,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> anyhow::Result<ValidPreparedChain> {
        if chain.residues.is_empty() {
            anyhow::bail!("Query sequence cannot be empty");
        }
        if chain.residues.len() > MAX_AUDIT_RESIDUES {
            anyhow::bail!(
                "Query length ({}) exceeds maximum ({MAX_AUDIT_RESIDUES})",
                chain.residues.len()
            );
        }
        let (eval_chain, builtin_fusion) = Self::resolve_builtin_fusion_eval_chain(chain);
        let eval_len = eval_chain.residues.len();
        // P0-1: Strip BOTH cleavable and sterically blocked (`P1' == Pro`) terminal affinity/protease
        // cassettes (plus recombinant non-native yeast MFα prepro leaders) on `search_cargo` while
        // leaving `expressed_chain`, `mature_span`, and `BLOCKED_PROTEASE_CLEAVAGE_SITE` untouched.
        let (n_s0, c_e0, blocked_n_scar) =
            self.resolve_eval_chain_search_cargo_bounds(&eval_chain, forced_cid, candidate_seqs);
        let can_strip =
            (n_s0 > 0 || c_e0 < eval_len) && c_e0.saturating_sub(n_s0) >= MIN_MATURE_CORE_LEN;
        let (cargo_residues, cargo_offset_in_eval, cassette_strip_kind, blocked_n_p1_prime_scar) =
            if can_strip {
                (
                    eval_chain.residues[n_s0..c_e0].to_vec(),
                    u16::try_from(n_s0).unwrap_or(u16::MAX),
                    CassetteStripKind::from_flags(n_s0 > 0, c_e0 < eval_len),
                    blocked_n_scar,
                )
            } else {
                (
                    eval_chain.residues.clone(),
                    0,
                    CassetteStripKind::None,
                    false,
                )
            };
        let cargo_chain = ParsedFastaChain {
            chain_id: chain.chain_id,
            header: chain.header.clone(),
            raw_header: chain.raw_header.clone(),
            residues: cargo_residues,
            termini: chain.termini,
        };
        Ok(ValidPreparedChain {
            expressed_chain: chain.clone(),
            eval_chain,
            cargo_chain,
            cargo_offset_in_eval,
            cassette_strip_kind,
            blocked_n_p1_prime_scar,
            builtin_fusion,
        })
    }

    pub(crate) fn build_complex_viability_report_with_options(
        self,
        audit_ctx: &ColabFoldAuditContext,
        pairing_strategy: ParalogPairingStrategy,
        pass_mode: HomologSearchPassMode,
    ) -> ComplexViabilityReportDto {
        let mut default_q = ConstructAuditQuery::new("");
        default_q.pairing_strategy = pairing_strategy;
        default_q.pass_mode = pass_mode;
        let prepared: Vec<PreparedChainState> = audit_ctx
            .parsed_chains
            .iter()
            .cloned()
            .map(PreparedChainState::from_raw_full)
            .collect();
        self.build_construct_audit_report_core(AuditCoreRequest {
            prepared: &prepared,
            primary_clusters: &audit_ctx.primary_clusters,
            exact_member_anchors: &[],
            resolved_parents: &[],
            primary_bundles: &audit_ctx.primary_bundles,
            per_chain_hits: &audit_ctx.per_chain_hits,
            paired_msa: audit_ctx.paired_msa.as_ref(),
            precomputed_paired: None,
            query: &default_q,
            cluster_pin: ClusterPin::None,
            explicit_pin_mismatch: None,
            seeded_unique_member_sid: None,
            seeded_from_parent: false,
            input_findings: &[],
            batch_findings: &[],
            dna_translations: &[],
            invalid_entry_indices: &[],
        })
        .unwrap_or_default()
    }
}

fn merge_pooled_p3d_hits(
    base: &mut Vec<pvault_storage::p3d::P3dStructuralSearchHitDto>,
    extras: Vec<pvault_storage::p3d::P3dStructuralSearchHitDto>,
) {
    if extras.is_empty() {
        return;
    }
    for hit in extras {
        if hit.pct_id_1d < 40 || hit.cov_query < 50 {
            continue;
        }
        if !base
            .iter()
            .any(|existing| existing.chain_id == hit.chain_id)
        {
            base.push(hit);
        }
    }
    base.sort_by(|a, b| {
        b.pct_id_1d
            .cmp(&a.pct_id_1d)
            .then_with(|| b.cov_query.cmp(&a.cov_query))
            .then_with(|| b.tm_score.total_cmp(&a.tm_score))
            .then_with(|| a.chain_id.cmp(&b.chain_id))
    });
}

impl<S: VaultStorage> AuditSvc<'_, S> {
    fn collect_audit_p3d_novelty_hits(
        self,
        prepared: &[PreparedChainState],
        cargo_chains: &[ParsedFastaChain],
        primary_clusters: &ChainClusterHitCsr,
    ) -> ChainStructuralHitCsr {
        let Some(p3d) = self.structure_vault() else {
            return ChainStructuralHitCsr::default();
        };
        let n = prepared.len();
        let valid_protein_count = prepared.iter().filter(|p| p.is_valid_protein()).count();
        let is_multimer = valid_protein_count >= 2;
        let cargo_partition =
            SubunitEquivalencePartition::from_prepared_chains(prepared).cargo_core_classes;
        let mut hit_slots: Vec<Vec<pvault_storage::p3d::P3dStructuralSearchHitDto>> =
            vec![Vec::new(); n];

        for class in cargo_partition.classes() {
            let active_members: Vec<usize> = class
                .member_indices
                .iter()
                .copied()
                .filter(|&idx| {
                    prepared[idx].is_full_protein()
                        && !is_low_complexity_sequence(&cargo_chains[idx].residues)
                })
                .collect();
            if active_members.is_empty() {
                continue;
            }
            if class.is_multi_copy() {
                // INV-SEAM-5 / RW-13: pool member-header `.p3d` chain IDs deterministically across
                // ALL active members of the `cargo_core_class`, then evaluate per exact distinct
                // `cargo_chain.residues` sub-group so 1-aa `Met1`-delta copies never share
                // mismatched-length `query_span` coordinates while staying permutation-invariant.
                let mut member_header_cids: Vec<pvault_core::types::P3dChainId> = Vec::new();
                for &m in &active_members {
                    if let Some(tok) = cargo_chains[m].header.split_ascii_whitespace().next()
                        && let Some(cid) = p3d.resolve_primary_chain_id_for_selector(tok)
                    {
                        member_header_cids.push(cid);
                    }
                }
                member_header_cids.sort_unstable_by_key(|c| c.get());
                member_header_cids.dedup();
                let exact_subgroups =
                    sibling_assembly::group_indices_by_exact_residues(&active_members, |idx| {
                        cargo_chains[idx].residues.as_slice()
                    });
                for (sub_rep_idx, sub_members) in exact_subgroups {
                    let rep_residues = &cargo_chains[sub_rep_idx].residues;
                    let mut pooled_hits = self.resolve_audit_p3d_novelty_hits(
                        p3d,
                        "",
                        rep_residues,
                        primary_clusters.hits_for_chain(sub_rep_idx),
                        is_multimer,
                    );
                    let missing_cids: Vec<pvault_core::types::P3dChainId> = member_header_cids
                        .iter()
                        .copied()
                        .filter(|cid| !pooled_hits.iter().any(|h| h.chain_id == cid.get()))
                        .collect();
                    if !missing_cids.is_empty() {
                        let extra = p3d.evaluate_direct_template_candidates_with_3di(
                            rep_residues,
                            None,
                            &missing_cids,
                        );
                        merge_pooled_p3d_hits(&mut pooled_hits, extra);
                    }
                    for &m in sub_members.iter().skip(1) {
                        hit_slots[m].clone_from(&pooled_hits);
                    }
                    hit_slots[sub_rep_idx] = pooled_hits;
                }
            } else {
                let rep_idx = active_members[0];
                let rep_chain = &cargo_chains[rep_idx];
                let q_id = rep_chain
                    .header
                    .split_ascii_whitespace()
                    .next()
                    .unwrap_or("query");
                hit_slots[rep_idx] = self.resolve_audit_p3d_novelty_hits(
                    p3d,
                    q_id,
                    &rep_chain.residues,
                    primary_clusters.hits_for_chain(rep_idx),
                    is_multimer,
                );
            }
        }

        let mut per_chain_hits = ChainStructuralHitCsr::with_chain_capacity(n);
        for hits in hit_slots {
            per_chain_hits.push_chain_hits(hits);
        }
        if is_multimer {
            self.augment_multimer_hits_with_cluster_pdb_intersection(
                p3d,
                prepared,
                cargo_chains,
                primary_clusters,
                &mut per_chain_hits,
            );
            boost_shared_quaternary_template_hits(&mut per_chain_hits);
        }
        per_chain_hits
    }

    fn compute_audit_multimer_pairing(
        self,
        chains: &[ParsedFastaChain],
        prepared: &[PreparedChainState],
        primary_clusters: &ChainClusterHitCsr,
        pairing_strategy: pvault_query::colabfold::ParalogPairingStrategy,
    ) -> Option<MultimerPairingWithTaxa> {
        let valid_indices: Vec<usize> = (0..chains.len())
            .filter(|&idx| {
                prepared
                    .get(idx)
                    .is_none_or(PreparedChainState::is_valid_protein)
            })
            .collect();
        if valid_indices.len() < 2 {
            return None;
        }
        let unique_valid_orig_indices: Vec<usize> = if valid_indices.len() == chains.len() {
            let partition = SequenceEquivalencePartition::from_cargo_chains(chains);
            if partition.is_pure_homomer() {
                return None;
            }
            partition.unique_rep_indices
        } else {
            let valid_chains: Vec<ParsedFastaChain> = valid_indices
                .iter()
                .map(|&idx| chains[idx].clone())
                .collect();
            let partition = SequenceEquivalencePartition::from_cargo_chains(&valid_chains);
            if partition.is_pure_homomer() {
                return None;
            }
            partition
                .unique_rep_indices
                .into_iter()
                .map(|sub_idx| valid_indices[sub_idx])
                .collect()
        };
        let tax_inputs: Vec<MultimerChainTaxInput<'_>> = unique_valid_orig_indices
            .iter()
            .map(|&idx| {
                let c = &chains[idx];
                MultimerChainTaxInput {
                    header: if c.raw_header.is_empty() {
                        &c.header
                    } else {
                        &c.raw_header
                    },
                    query_len: u16::try_from(c.residues.len()).unwrap_or(u16::MAX),
                    hits: primary_clusters.hits_for_chain(idx),
                }
            })
            .collect();
        Some(collect_paired_species_summary_and_taxa_from_hits(
            self.reader(),
            &tax_inputs,
            pairing_strategy,
        ))
    }

    fn resolve_mixed_stoichiometry_reduced_clusters_pairing(
        self,
        input: &AuditCoreRequest<'_>,
        eval_chains: &[ParsedFastaChain],
        valid_indices: &[usize],
        valid_partition: &SequenceEquivalencePartition,
        shared_pdb_assemblies: &[SharedPdbAssemblyDto],
    ) -> Option<MultimerPairingWithTaxa> {
        let rep_orig_indices: Vec<usize> = valid_partition
            .unique_rep_indices
            .iter()
            .map(|&sub_idx| valid_indices[sub_idx])
            .collect();
        let rep_prepared: Vec<PreparedChainState> = rep_orig_indices
            .iter()
            .map(|&orig_idx| input.prepared[orig_idx].clone())
            .collect();
        let rep_outcome = self
            .search_audit_chain_clusters_prepared(
                &rep_prepared,
                ClusterPin::None,
                None,
                input.query.pass_mode,
                input.query.candidate_seqs,
            )
            .ok()?;
        let tax_inputs: Vec<MultimerChainTaxInput<'_>> = rep_orig_indices
            .iter()
            .enumerate()
            .map(|(rep_slot, &orig_idx)| {
                let c = &eval_chains[orig_idx];
                MultimerChainTaxInput {
                    header: if c.raw_header.is_empty() {
                        &c.header
                    } else {
                        &c.raw_header
                    },
                    query_len: u16::try_from(c.residues.len()).unwrap_or(u16::MAX),
                    hits: rep_outcome.clusters.hits_for_chain(rep_slot),
                }
            })
            .collect();
        let mut guarded = collect_paired_species_summary_and_taxa_from_hits(
            self.reader(),
            &tax_inputs,
            input.query.pairing_strategy,
        );
        let per_unique_hits: Vec<_> = (0..rep_orig_indices.len())
            .map(|rep_slot| rep_outcome.clusters.hits_for_chain(rep_slot))
            .collect();
        self.apply_p1_9_clade_breadth_pairing_guard(
            &per_unique_hits,
            shared_pdb_assemblies,
            valid_indices,
            valid_partition,
            &mut guarded,
        );
        Some(guarded)
    }

    fn materialize_paired_msa_with_taxa(
        self,
        p_msa: &SynthesizedPairedMsa,
        unique_count: usize,
    ) -> MultimerPairingWithTaxa {
        let mut paired_tax_ids = Vec::with_capacity(p_msa.slab.rows.len());
        for row in &p_msa.slab.rows {
            paired_tax_ids.push(row.tax_id);
        }
        paired_tax_ids.sort_unstable();
        paired_tax_ids.dedup();
        let (paired_species_count, operon_pair_count) =
            self.count_paired_and_operon_rows(Some(p_msa));
        let total_chains = u8::try_from(unique_count.max(1)).unwrap_or(u8::MAX);
        MultimerPairingWithTaxa {
            summary: MultimerPairingSummary {
                paired_species_count,
                operon_pair_count,
                max_subset_chains_paired: if paired_species_count > 0 {
                    total_chains
                } else {
                    0
                },
                total_chains,
            },
            paired_tax_ids,
        }
    }

    fn apply_p1_9_guard_resolving_hits(
        self,
        input: &AuditCoreRequest<'_>,
        ctx: &P19GuardCtx<'_>,
        guarded: &mut MultimerPairingWithTaxa,
    ) {
        if guarded.summary.paired_species_count == 0 || guarded.summary.operon_pair_count > 0 {
            return;
        }
        if input.primary_clusters.num_chains() >= ctx.eval_chains.len() {
            let per_unique_hits = collect_unique_orig_hits(
                input.primary_clusters,
                ctx.valid_indices,
                ctx.valid_partition,
            );
            self.apply_p1_9_clade_breadth_pairing_guard(
                &per_unique_hits,
                ctx.shared_pdb_assemblies,
                ctx.valid_indices,
                ctx.valid_partition,
                guarded,
            );
            return;
        }
        let rep_orig_indices: Vec<usize> = ctx
            .valid_partition
            .unique_rep_indices
            .iter()
            .map(|&sub_idx| ctx.valid_indices[sub_idx])
            .collect();
        let rep_prepared: Vec<PreparedChainState> = rep_orig_indices
            .iter()
            .map(|&orig_idx| input.prepared[orig_idx].clone())
            .collect();
        if let Ok(rep_outcome) = self.search_audit_chain_clusters_prepared(
            &rep_prepared,
            ClusterPin::None,
            None,
            input.query.pass_mode,
            input.query.candidate_seqs,
        ) {
            let per_unique_hits: Vec<_> = (0..rep_prepared.len())
                .map(|rep_slot| rep_outcome.clusters.hits_for_chain(rep_slot))
                .collect();
            self.apply_p1_9_clade_breadth_pairing_guard(
                &per_unique_hits,
                ctx.shared_pdb_assemblies,
                ctx.valid_indices,
                ctx.valid_partition,
                guarded,
            );
        }
    }

    fn resolve_effective_pairing_and_taxa(
        self,
        input: &AuditCoreRequest<'_>,
        eval_chains: &[ParsedFastaChain],
        valid_indices: &[usize],
        valid_partition: &SequenceEquivalencePartition,
        shared_pdb_assemblies: &[SharedPdbAssemblyDto],
    ) -> Option<MultimerPairingSummary> {
        if valid_indices.len() < 2 || valid_partition.unique_count() < 2 {
            return None;
        }
        let guard_ctx = P19GuardCtx {
            eval_chains,
            valid_indices,
            valid_partition,
            shared_pdb_assemblies,
        };

        if let Some(pre) = input.precomputed_paired {
            let mut guarded = pre.clone();
            self.apply_p1_9_guard_resolving_hits(input, &guard_ctx, &mut guarded);
            return Some(guarded.summary);
        }

        if valid_partition.is_mixed_stoichiometry() {
            let mixed = if input.primary_clusters.num_chains() >= eval_chains.len() {
                self.compute_audit_multimer_pairing(
                    eval_chains,
                    input.prepared,
                    input.primary_clusters,
                    input.query.pairing_strategy,
                )
                .map(|mut guarded| {
                    self.apply_p1_9_guard_resolving_hits(input, &guard_ctx, &mut guarded);
                    guarded
                })
            } else {
                self.resolve_mixed_stoichiometry_reduced_clusters_pairing(
                    input,
                    eval_chains,
                    valid_indices,
                    valid_partition,
                    shared_pdb_assemblies,
                )
            };
            if let Some(guarded) = mixed {
                return Some(guarded.summary);
            }
        }

        if let Some(p_msa) = input.paired_msa {
            let mut guarded =
                self.materialize_paired_msa_with_taxa(p_msa, valid_partition.unique_count());
            self.apply_p1_9_guard_resolving_hits(input, &guard_ctx, &mut guarded);
            return Some(guarded.summary);
        }
        None
    }
}

struct ValidProteinSubsetSummary {
    valid_indices: Vec<usize>,
    all_chains_valid: bool,
    valid_partition_owned: Option<SequenceEquivalencePartition>,
    stoichiometry: ComplexStoichiometryKind,
}

impl ValidProteinSubsetSummary {
    fn from_prepared(
        prepared: &[PreparedChainState],
        full_cargo_partition: &SequenceEquivalencePartition,
    ) -> Self {
        let valid_indices: Vec<usize> = (0..prepared.len())
            .filter(|&idx| prepared[idx].is_valid_protein())
            .collect();
        let all_chains_valid = valid_indices.len() == prepared.len();
        let valid_partition_owned = (!all_chains_valid && !valid_indices.is_empty()).then(|| {
            SubunitEquivalencePartition::from_prepared_subset(prepared, &valid_indices)
                .cargo_core_classes
        });
        let valid_protein_count = valid_indices.len();
        let valid_unique_count = if valid_protein_count == 0 {
            0
        } else {
            valid_partition_owned
                .as_ref()
                .unwrap_or(full_cargo_partition)
                .unique_count()
        };
        let stoichiometry = if valid_protein_count <= 1 {
            ComplexStoichiometryKind::Monomer
        } else if valid_unique_count > 1 {
            ComplexStoichiometryKind::Heteromer
        } else {
            ComplexStoichiometryKind::Homomer
        };
        Self {
            valid_indices,
            all_chains_valid,
            valid_partition_owned,
            stoichiometry,
        }
    }

    fn partition<'a>(
        &'a self,
        full_partition: &'a SequenceEquivalencePartition,
    ) -> &'a SequenceEquivalencePartition {
        self.valid_partition_owned
            .as_ref()
            .unwrap_or(full_partition)
    }

    fn unique_count(&self, full_partition: &SequenceEquivalencePartition) -> usize {
        if self.valid_indices.is_empty() {
            0
        } else {
            self.partition(full_partition).unique_count()
        }
    }
}

/// Typed Stage 3→4 per-chain evaluation summary constructed directly from frozen Stage 1/2/3
/// producer state so [`AuditSvc::finalize_complex_level_evaluation`] never reads fields back off
/// serialized wire `&[ChainViabilityDto]` (`RW-9`, `INV-W0-2`, `INV-W4-3`,
/// `INV-AUDIT-WRITEONLY-SINK-1`).
#[derive(Clone, Debug)]
pub(crate) struct ChainEvaluatedSummary {
    pub(crate) chain_id: u32,
    pub(crate) identical_to_chain_id: Option<u32>,
    pub(crate) seq_len: usize,
    pub(crate) has_homologous_cluster: bool,
    pub(crate) biology: chain_eval::ChainBiologyClass,
    pub(crate) cleavage_mechanism: pvault_core::biophysics::CleavageMechanism,
    pub(crate) primary_template_source: Option<pvault_core::types::StructureSource>,
    pub(crate) primary_template_accession: Option<String>,
    pub(crate) buffer_audit: Option<pvault_core::biophysics::IsoelectricBufferAuditDto>,
    pub(crate) cropped_buffer_audit: Option<pvault_core::biophysics::IsoelectricBufferAuditDto>,
    pub(crate) has_truncated_globular_domain: bool,
    pub(crate) organelle_skip: chain_eval::organelle::OrganelleSkipFlags,
    pub(crate) compartment_hints: Vec<String>,
    pub(crate) oxidizing_3d_disulfides: Option<u16>,
    pub(crate) cofactors: Vec<dto::CofactorAnnotationDto>,
}

/// Typed Stage 4–5 view separating canonical evaluated chains from identical duplicate copies,
/// retiring ad-hoc `identical_to_chain_id.is_some()` skips across `coherence.rs` and `diagnostics/`.
#[derive(Copy, Clone, Debug)]
pub(crate) enum EvaluatedChainRef<'a, T> {
    Unique(&'a T),
    IdenticalCopy,
}

impl ChainEvaluatedSummary {
    /// Classifies this summary into [`EvaluatedChainRef::Unique`] or
    /// [`EvaluatedChainRef::IdenticalCopy`].
    #[inline]
    #[must_use]
    pub(crate) const fn as_evaluated_ref(&self) -> EvaluatedChainRef<'_, Self> {
        match self.identical_to_chain_id {
            Some(_) => EvaluatedChainRef::IdenticalCopy,
            None => EvaluatedChainRef::Unique(self),
        }
    }

    pub(crate) fn for_copy(&self, chain_id: u32, rep_chain_id: u32) -> Self {
        Self {
            chain_id,
            identical_to_chain_id: Some(rep_chain_id),
            seq_len: self.seq_len,
            has_homologous_cluster: self.has_homologous_cluster,
            biology: self.biology,
            cleavage_mechanism: self.cleavage_mechanism,
            primary_template_source: self.primary_template_source,
            primary_template_accession: self.primary_template_accession.clone(),
            buffer_audit: self.buffer_audit,
            cropped_buffer_audit: self.cropped_buffer_audit,
            has_truncated_globular_domain: self.has_truncated_globular_domain,
            organelle_skip: self.organelle_skip,
            compartment_hints: self.compartment_hints.clone(),
            oxidizing_3d_disulfides: self.oxidizing_3d_disulfides,
            cofactors: self.cofactors.clone(),
        }
    }

    pub(crate) fn short_circuit(chain_id: u32, identical_to_chain_id: Option<u32>) -> Self {
        Self {
            chain_id,
            identical_to_chain_id,
            seq_len: 0,
            has_homologous_cluster: false,
            biology: chain_eval::ChainBiologyClass::default(),
            cleavage_mechanism: pvault_core::biophysics::CleavageMechanism::None,
            primary_template_source: None,
            primary_template_accession: None,
            buffer_audit: None,
            cropped_buffer_audit: None,
            has_truncated_globular_domain: false,
            organelle_skip: chain_eval::organelle::OrganelleSkipFlags::NONE,
            compartment_hints: Vec::new(),
            oxidizing_3d_disulfides: None,
            cofactors: Vec::new(),
        }
    }
}

struct ComplexEvalInputs<'a> {
    audit: &'a AuditCoreRequest<'a>,
    valid_subset: &'a ValidProteinSubsetSummary,
    full_partition: &'a SequenceEquivalencePartition,
    effective_paired_counts: Option<MultimerPairingSummary>,
    chain_summaries: &'a [ChainEvaluatedSummary],
    opt_out_collapse_mask: ComplexOptOutCollapseMask,
}

struct ReportDiagnosticOutputs<'a> {
    raw_sink: &'a mut DiagnosticSink,
    pre_dedup_post_crop_sink: &'a mut DiagnosticSink,
    cropped_chain_ids: &'a mut Vec<u32>,
}

struct ComplexEvalOutcome {
    pairing_eval: multimer::ComplexPairingEvaluation,
    cofactors: Vec<dto::CofactorAnnotationDto>,
    post_crop_diagnostics: Vec<CheckEmission>,
    post_crop_resolved_codes: Vec<ChainResolvedCodesDto>,
}

/// P0-3b: Downgrades monomer `AlreadySolved` -> `HomologComplexKnown` whenever DOMAK 3D detected a
/// truncated globular fold (`ChainEvaluatedSummary::has_truncated_globular_domain`), updating
/// `novelty_note` and clearing `monomer_assembly_outcome` without inspecting wire diagnostics.
fn downgrade_truncated_monomer_novelty(
    stoichiometry: ComplexStoichiometryKind,
    valid_summaries: &[ChainEvaluatedSummary],
    novelty_eval: &mut multimer::PdbNoveltyEvaluation,
) {
    if stoichiometry != ComplexStoichiometryKind::Monomer
        || novelty_eval.novelty_status != ConstructNoveltyStatus::AlreadySolved
        || !valid_summaries
            .iter()
            .any(|s| s.has_truncated_globular_domain)
    {
        return;
    }
    novelty_eval.novelty_status = ConstructNoveltyStatus::HomologComplexKnown;
    novelty_eval.monomer_assembly_outcome = multimer::MonomerAssemblyOutcome::None;
    let tpl_label = novelty_eval
        .shared_pdb_assemblies
        .first()
        .map(|a| format!("PDB {}", a.pdb_id))
        .or_else(|| {
            valid_summaries.first().and_then(|s| {
                let acc = s.primary_template_accession.as_deref()?;
                let src_tag = s
                    .primary_template_source
                    .map_or("template", pvault_core::types::StructureSource::as_str);
                Some(format!("{src_tag} {acc}"))
            })
        })
        .unwrap_or_else(|| "experimental PDB template".to_owned());
    novelty_eval.novelty_note = format!(
        "Truncated globular construct aligns to full-length {tpl_label}, which covers the intact reference fold rather than this severed fragment."
    );
}

impl<S: VaultStorage> AuditSvc<'_, S> {
    fn finalize_complex_level_evaluation(
        self,
        ctx: &ComplexEvalInputs<'_>,
        novelty_eval: &mut multimer::PdbNoveltyEvaluation,
        out: &mut ReportDiagnosticOutputs<'_>,
    ) -> ComplexEvalOutcome {
        if ctx.valid_subset.valid_indices.is_empty() {
            return ComplexEvalOutcome {
                pairing_eval: multimer::ComplexPairingEvaluation {
                    compartment_conflict: false,
                    compartment_summary: String::new(),
                    paired_species_count: 0,
                    operon_pair_count: 0,
                    diag_outcome: multimer::ComplexPairingDiagOutcome::MonomerSkipped {
                        chain_id: None,
                    },
                },
                cofactors: Vec::new(),
                post_crop_diagnostics: Vec::new(),
                post_crop_resolved_codes: Vec::new(),
            };
        }
        let valid_summaries_owned = (!ctx.valid_subset.all_chains_valid).then(|| {
            ctx.valid_subset
                .valid_indices
                .iter()
                .map(|&idx| ctx.chain_summaries[idx].clone())
                .collect::<Vec<_>>()
        });
        let valid_summaries: &[ChainEvaluatedSummary] = valid_summaries_owned
            .as_deref()
            .unwrap_or(ctx.chain_summaries);
        let policy = ctx.audit.query.policy();
        diagnostics::complex_buffer::emit_multimer_buffer_and_colysis_diagnostics(
            valid_summaries,
            ctx.valid_subset.stoichiometry,
            policy,
            out.raw_sink,
            out.pre_dedup_post_crop_sink,
        );
        diagnostics::multimer::emit_complex_membrane_intent_diagnostics(
            valid_summaries,
            ctx.valid_subset.stoichiometry,
            &novelty_eval.shared_pdb_assemblies,
            out.cropped_chain_ids,
            policy,
            out.raw_sink,
            out.pre_dedup_post_crop_sink,
        );
        diagnostics::multimer::emit_deferred_organelle_skipped_diagnostics(
            valid_summaries,
            ctx.opt_out_collapse_mask,
            out.cropped_chain_ids,
            out.raw_sink,
            out.pre_dedup_post_crop_sink,
        );
        // INV-PR3-RW9-INLINE-COLYSIS-PH-6, INV-PR3-RW19-POST-CROP-DELTA-10 & INV-AUDIT-WRITEONLY-SINK-1:
        // Deduplicate per-chain pre-dedup post_crop diagnostics strictly AFTER deferred multimer
        // buffer + complex co-lysis pH diagnostics have been emitted into both sinks, and strictly
        // BEFORE non-buffer complex/novelty-phase diagnostics (such as `PDB_NATIVE_HOMOOLIGOMER_INFO`
        // or `MULTIMER_PAIRING_SKIPPED` carrying `chain_id: Some(1)`) are appended to `out.raw_sink`.
        let (post_crop_diagnostics, post_crop_resolved_codes) =
            dedup_all_reconciled_post_crop_diagnostics(
                out.raw_sink,
                std::mem::take(out.pre_dedup_post_crop_sink),
            );
        let pairing_ctx = MultimerPairingContext {
            vault_name: ctx.audit.query.vault_name,
            is_uniref_vault: self.is_uniref_or_metagenomic_vault(ctx.audit.query.vault_name),
            has_paralog_competition: !novelty_eval.paralog_competitions.is_empty(),
            unique_subunit_count: ctx.valid_subset.unique_count(ctx.full_partition),
            total_chain_count: ctx.valid_subset.valid_indices.len(),
            shared_pdb_assemblies: &novelty_eval.shared_pdb_assemblies,
            valid_indices: &ctx.valid_subset.valid_indices,
            valid_partition: Some(ctx.valid_subset.partition(ctx.full_partition)),
        };
        let pairing_eval = self.evaluate_complex_pairing_and_compartments(
            valid_summaries,
            ctx.audit.paired_msa,
            ctx.effective_paired_counts,
            pairing_ctx,
        );
        diagnostics::multimer::emit_complex_pairing_diagnostic(&pairing_eval, out.raw_sink);
        let cofactors = Self::collect_complex_cofactors_aggregated(valid_summaries);
        diagnostics::multimer::emit_complex_cofactor_diagnostics(
            &cofactors,
            policy.effective_host,
            out.raw_sink,
        );
        downgrade_truncated_monomer_novelty(
            ctx.valid_subset.stoichiometry,
            valid_summaries,
            novelty_eval,
        );
        let allow_novel_target_pass = !valid_summaries.is_empty()
            && valid_summaries.iter().all(|s| {
                s.biology.complexity.is_normal()
                    && s.seq_len >= 50
                    && (s.has_homologous_cluster || s.primary_template_source.is_some())
            });
        diagnostics::multimer::emit_pdb_novelty_and_assembly_diagnostics(
            novelty_eval,
            allow_novel_target_pass,
            out.raw_sink,
        );
        ComplexEvalOutcome {
            pairing_eval,
            cofactors,
            post_crop_diagnostics,
            post_crop_resolved_codes,
        }
    }

    fn finalize_optional_primary_batch_and_dms(
        self,
        input: &AuditCoreRequest<'_>,
        primary_hoisted: Option<&HoistedClusterEpistasisTable>,
        primary_cofactor_pocket_mask: Option<&[bool]>,
        primary_chain: Option<&ChainViabilityDto>,
        primary_mpnn_handoff: Option<&mut chain_eval::mpnn::PrimaryChainMpnnHandoff>,
    ) -> anyhow::Result<chain_eval::BatchAndDmsEvalOutcome> {
        let has_explicit_primary = !trim_bom_and_whitespace(input.query.fasta_or_seq).is_empty()
            || input.seeded_unique_member_sid.is_some()
            || input.seeded_from_parent;
        let primary_prepared = has_explicit_primary
            .then(|| {
                input
                    .prepared
                    .first()
                    .and_then(PreparedChainState::as_valid_chain)
            })
            .flatten();
        let primary_parent_ref = input
            .resolved_parents
            .first()
            .and_then(Option::as_ref)
            .map(|p| p.residues.as_slice());
        let explicit_primary_cargo = primary_parent_ref
            .or_else(|| primary_prepared.map(|p| p.cargo_chain.residues.as_slice()));
        let expressed_primary_ref = primary_parent_ref
            .or_else(|| primary_prepared.map(|p| p.expressed_chain.residues.as_slice()));
        let batch_ref_matches_primary_cargo = input.seeded_from_parent
            || primary_parent_ref.is_none()
            || primary_prepared
                .is_some_and(|p| primary_parent_ref == Some(p.cargo_chain.residues.as_slice()));
        let parent_folded_core_cargo_span = if batch_ref_matches_primary_cargo {
            primary_prepared
                .zip(primary_chain)
                .and_then(|(p, c)| chain_eval::derive_parent_folded_core_cargo_span(p, c))
        } else {
            None
        };
        let (dms_frame, cargo_cofactor_pocket_mask) = match primary_prepared {
            Some(p) => {
                let (frame, mask) =
                    build_dms_construct_frame(p, primary_chain, primary_cofactor_pocket_mask);
                (Some(frame), mask)
            }
            None => (None, None),
        };
        let batch_site_track = primary_mpnn_handoff.as_deref().and_then(|handoff| {
            let track = &handoff.site_track;
            if track.entries.is_empty() {
                return None;
            }
            let p = primary_prepared?;
            // Preserve the expressed-frame 3D site track whenever batch ranking uses the
            // expressed primary construct (both `parent=<tagged>` and `sequence=<tagged>`,
            // `INV-AUDIT-ADT-TRUST-5`, `INV-BATCH-3AXIS-SITE-CTX-1`).
            if expressed_primary_ref == Some(p.expressed_chain.residues.as_slice())
                && track.entries.len() == p.expressed_chain.residues.len()
            {
                return Some(track.clone());
            }
            let batch_ref = explicit_primary_cargo?;
            if batch_ref == p.cargo_chain.residues.as_slice() {
                let eval_offset0 = p.builtin_fusion.map_or(0usize, |hit| {
                    usize::from(hit.cargo_span_1based.start_1based().saturating_sub(1))
                });
                let s0 = eval_offset0.saturating_add(usize::from(p.cargo_offset_in_eval));
                let e0 = s0.saturating_add(batch_ref.len());
                if e0 <= track.entries.len() {
                    return Some(pvault_core::epistasis::PerResidue3dSiteTrack {
                        entries: track.entries[s0..e0].to_vec(),
                    });
                }
            }
            None
        });
        let is_uniref_or_metagenomic = self.is_uniref_or_metagenomic_vault(input.query.vault_name);
        Self::evaluate_optional_batch_and_dms_with_cofactor_locks(
            BatchDmsResidues {
                batch_ref: explicit_primary_cargo,
                expressed_batch_ref: expressed_primary_ref,
                dms_frame,
                parent_folded_core_cargo_span,
                site_track: batch_site_track.as_ref(),
                invalid_entry_indices: input.invalid_entry_indices,
                explicit_pin_mismatch: input.explicit_pin_mismatch,
            },
            cargo_cofactor_pocket_mask,
            primary_hoisted,
            primary_chain,
            input.query,
            is_uniref_or_metagenomic,
            chain_eval::BatchDmsMpnnInput {
                models: self.mpnn_models(),
                handoff: primary_mpnn_handoff,
            },
        )
    }

    fn resolve_catalog_novelty_and_spines(
        self,
        input: &AuditCoreRequest<'_>,
        cargo_chains: &[ParsedFastaChain],
        cargo_partition: &SequenceEquivalencePartition,
    ) -> (
        multimer::PdbNoveltyEvaluation,
        Vec<chain_eval::PrecomputedChainSpine>,
    ) {
        // INV-W4C-TEMPLATE-CATALOG-3 & INV-SEAM-5 (Phase A -> Phase B -> Stage-5 Novelty -> Phase C):
        // Resolve primary/disorder 3D templates and experimental candidate `.p3d` chain IDs once
        // per `cargo_partition` class, union them into the Stage-5 novelty hit pool, evaluate
        // novelty on `cargo_chains`, then hand the pre-resolved catalog to `precompute_chain_spines`.
        let template_catalog = self.resolve_chain_template_catalog(&TemplateCatalogBuildInput {
            prepared: input.prepared,
            cargo_chains,
            cargo_partition,
            primary_clusters: input.primary_clusters,
            exact_member_anchors: input.exact_member_anchors,
            per_chain_hits: input.per_chain_hits,
            cluster_pin: input.cluster_pin,
        });
        let has_catalog_exp = template_catalog
            .entries
            .iter()
            .flatten()
            .any(|e| !e.experimental_cids.is_empty());
        let active_tax = self.active_taxonomy_view();
        let effective_hits: std::borrow::Cow<'_, ChainStructuralHitCsr> = if has_catalog_exp
            && let Some(p3d) = self.structure_vault()
            && let Some(merged) = Self::union_resolved_template_catalog_into_novelty_hits(
                p3d,
                active_tax,
                input.prepared,
                cargo_chains,
                &template_catalog,
                input.per_chain_hits,
            ) {
            std::borrow::Cow::Owned(merged)
        } else {
            std::borrow::Cow::Borrowed(input.per_chain_hits)
        };

        // INV-3 & INV-AUDIT-SHORT-CIRCUIT-5: Stage-5 PDB novelty runs BEFORE spine masking over
        // strictly valid protein chains while preserving original 1-based `chain_id` indices.
        let novelty_eval = Self::evaluate_stage5_pdb_novelty_for_valid_chains(
            cargo_chains,
            effective_hits.as_ref(),
            self.structure_vault().map(std::sync::Arc::as_ref),
            active_tax,
            input.prepared,
        );
        let chain_spines = self.precompute_chain_spines(
            &AssemblyInterfaceMaskInput {
                prepared: input.prepared,
                novelty_status: novelty_eval.novelty_status,
                shared_pdb_assemblies: &novelty_eval.shared_pdb_assemblies,
                resolved_assembly_chains: &novelty_eval.resolved_assembly_chains,
                partition: cargo_partition,
                per_chain_hits: effective_hits.as_ref(),
                template_catalog: Some(&template_catalog),
            },
            input.primary_clusters,
            input.exact_member_anchors,
            input.cluster_pin,
        );
        (novelty_eval, chain_spines)
    }

    pub(crate) fn build_construct_audit_report_core(
        self,
        input: AuditCoreRequest<'_>,
    ) -> anyhow::Result<ConstructAuditReportDto> {
        let mut raw_sink = DiagnosticSink::new();
        let mut pre_dedup_post_crop_sink = DiagnosticSink::new();
        let mut cropped_chain_ids = Vec::new();
        let mut chains = Vec::with_capacity(input.prepared.len());
        let mut chain_summaries = Vec::with_capacity(input.prepared.len());
        let mut primary_hoisted: Option<HoistedClusterEpistasisTable> = None;
        let mut primary_mpnn_handoff: Option<chain_eval::mpnn::PrimaryChainMpnnHandoff> = None;

        let partitions = PreparedAuditPartitions::from_prepared(input.prepared);
        let cargo_classes = &partitions.partition.cargo_core_classes;
        let expressed_classes = &partitions.partition.expressed_identity_classes;
        let valid_subset = ValidProteinSubsetSummary::from_prepared(input.prepared, cargo_classes);
        let opt_out_collapse_mask = ComplexOptOutCollapseMask::from_prepared_and_policy(
            input.prepared,
            expressed_classes.unique_count(),
            input.query.policy(),
        );

        let (mut novelty_eval, chain_spines) = self.resolve_catalog_novelty_and_spines(
            &input,
            &partitions.cargo_chains,
            cargo_classes,
        );
        let effective_paired_counts = self.resolve_effective_pairing_and_taxa(
            &input,
            &partitions.cargo_chains,
            &valid_subset.valid_indices,
            valid_subset.partition(cargo_classes),
            &novelty_eval.shared_pdb_assemblies,
        );
        let mut diag_out = ReportDiagnosticOutputs {
            raw_sink: &mut raw_sink,
            pre_dedup_post_crop_sink: &mut pre_dedup_post_crop_sink,
            cropped_chain_ids: &mut cropped_chain_ids,
        };
        let primary_cofactor_pocket_mask = self.evaluate_all_audit_chains(
            &input,
            &AuditChainsEvalContext {
                partition: expressed_classes,
                cargo_partition: cargo_classes,
                chain_spines: &chain_spines,
                stoichiometry: valid_subset.stoichiometry,
                opt_out_collapse_mask,
            },
            &mut AuditChainsEvalOutputs {
                chains: &mut chains,
                chain_summaries: &mut chain_summaries,
                diag_out: &mut diag_out,
                primary_hoisted: &mut primary_hoisted,
                primary_mpnn_handoff: &mut primary_mpnn_handoff,
            },
        );

        reconcile_shared_pdb_assembly_coverage_with_chains(
            &chains,
            &mut novelty_eval.shared_pdb_assemblies,
        );
        let complex_eval = self.finalize_complex_level_evaluation(
            &ComplexEvalInputs {
                audit: &input,
                valid_subset: &valid_subset,
                full_partition: cargo_classes,
                effective_paired_counts,
                chain_summaries: &chain_summaries,
                opt_out_collapse_mask,
            },
            &mut novelty_eval,
            &mut diag_out,
        );

        let batch_dms = self.finalize_optional_primary_batch_and_dms(
            &input,
            primary_hoisted.as_ref(),
            primary_cofactor_pocket_mask.as_deref(),
            chains.first(),
            primary_mpnn_handoff.as_mut(),
        )?;
        finalize_diagnostics_and_assemble_report(
            &input,
            batch_dms,
            NormalizedReportAssembly {
                novelty_eval,
                pairing_eval: complex_eval.pairing_eval,
                cofactors: complex_eval.cofactors,
                chains,
                batch_dms: chain_eval::BatchAndDmsEvalOutcome::default(),
                raw_sink,
                non_dup_chain_count: expressed_classes.unique_count(),
                opt_out_collapse_mask,
                post_crop_diagnostics: complex_eval.post_crop_diagnostics,
                post_crop_resolved_codes: complex_eval.post_crop_resolved_codes,
                cropped_chain_ids,
            },
        )
    }

    fn populate_short_circuit_class_slots(
        prepared: &[PreparedChainState],
        class: &sibling_assembly::SubunitEquivalenceClass,
        rep_chain: &ParsedFastaChain,
        rep_reason: chain_eval::ShortCircuitReason,
        chain_slots: &mut [Option<ChainViabilityDto>],
        summary_slots: &mut [Option<ChainEvaluatedSummary>],
    ) {
        let rep_idx = class.rep_idx;
        let rep_dto = build_short_circuit_chain_dto(rep_idx, rep_chain, rep_reason);
        let rep_chain_id = rep_dto.chain_id;
        for &m in &class.member_indices {
            if m == rep_idx {
                continue;
            }
            let (m_chain, m_reason) = match &prepared[m] {
                PreparedChainState::ShortCircuited {
                    expressed_chain,
                    reason,
                } => (expressed_chain, *reason),
                other => (other.expressed_chain(), rep_reason),
            };
            let mut copy = build_short_circuit_chain_dto(m, m_chain, m_reason);
            copy.identical_to_chain_id = Some(rep_chain_id);
            summary_slots[m] = Some(ChainEvaluatedSummary::short_circuit(
                copy.chain_id,
                Some(rep_chain_id),
            ));
            chain_slots[m] = Some(copy);
        }
        summary_slots[rep_idx] = Some(ChainEvaluatedSummary::short_circuit(rep_chain_id, None));
        chain_slots[rep_idx] = Some(rep_dto);
    }
}

/// Mutable output buffers collected across Stage 3 per-chain evaluation (`INV-SEAM-5`).
pub(crate) struct AuditChainsEvalOutputs<'a, 'd> {
    pub(crate) chains: &'a mut Vec<ChainViabilityDto>,
    pub(crate) chain_summaries: &'a mut Vec<ChainEvaluatedSummary>,
    pub(crate) diag_out: &'a mut ReportDiagnosticOutputs<'d>,
    pub(crate) primary_hoisted: &'a mut Option<HoistedClusterEpistasisTable>,
    pub(crate) primary_mpnn_handoff: &'a mut Option<chain_eval::mpnn::PrimaryChainMpnnHandoff>,
}

fn drain_evaluated_chain_slots(
    prepared: &[PreparedChainState],
    chain_slots: Vec<Option<ChainViabilityDto>>,
    summary_slots: Vec<Option<ChainEvaluatedSummary>>,
    chains: &mut Vec<ChainViabilityDto>,
    chain_summaries: &mut Vec<ChainEvaluatedSummary>,
) {
    chains.reserve(prepared.len());
    chain_summaries.reserve(prepared.len());
    for (idx, (slot, sum_slot)) in chain_slots.into_iter().zip(summary_slots).enumerate() {
        let dto = slot.unwrap_or_else(|| {
            let reason = match &prepared[idx] {
                PreparedChainState::ShortCircuited { reason, .. } => *reason,
                _ => chain_eval::ShortCircuitReason::TooShortPeptide,
            };
            build_short_circuit_chain_dto(idx, prepared[idx].expressed_chain(), reason)
        });
        let summary = sum_slot.unwrap_or_else(|| {
            ChainEvaluatedSummary::short_circuit(dto.chain_id, dto.identical_to_chain_id)
        });
        chains.push(dto);
        chain_summaries.push(summary);
    }
}

impl<S: VaultStorage> AuditSvc<'_, S> {
    fn build_single_chain_audit_input<'b>(
        input: &'b AuditCoreRequest<'b>,
        eval_ctx: &'b AuditChainsEvalContext<'b>,
        class: &SubunitEquivalenceClass,
        chain_kind: EvaluatedChainKind,
        rep_valid: &'b ValidPreparedChain,
    ) -> SingleChainAuditInput<'b> {
        let rep_idx = class.rep_idx;
        let is_monomer = input.prepared.len() == 1;
        SingleChainAuditInput {
            idx: rep_idx,
            chain_kind,
            stoichiometry: eval_ctx.stoichiometry,
            opt_out_collapse_mask: eval_ctx.opt_out_collapse_mask,
            expressed_chain: &rep_valid.expressed_chain,
            chain: &rep_valid.eval_chain,
            search_cargo_residues: &rep_valid.cargo_chain.residues,
            builtin_fusion: rep_valid.builtin_fusion,
            cluster_hits: input.primary_clusters.hits_for_chain(rep_idx),
            exact_member_anchor: input.exact_member_anchors.get(rep_idx).copied().flatten(),
            explicit_parent: input.resolved_parents.get(rep_idx).and_then(Option::as_ref),
            bundle_opt: input.primary_bundles.get(rep_idx),
            query: input.query,
            cluster_pin: input.cluster_pin.for_chain(rep_idx, is_monomer),
            explicit_pin_mismatch: (rep_idx == 0 && is_monomer)
                .then_some(input.explicit_pin_mismatch)
                .flatten(),
            seeded_unique_member_sid: (rep_idx == 0 && is_monomer)
                .then_some(input.seeded_unique_member_sid)
                .flatten(),
            spine: &eval_ctx.chain_spines[rep_idx],
            is_multi_copy_expressed_class: class.is_multi_copy()
                || eval_ctx
                    .cargo_partition
                    .class_for_chain(rep_idx)
                    .is_some_and(SubunitEquivalenceClass::is_multi_copy),
        }
    }

    /// Evaluates every expressed-sequence equivalence class in `eval_ctx.partition` ONCE on its
    /// canonical representative and projects the resulting [`ChainViabilityDto`] and
    /// [`ChainEvaluatedSummary`] bit-identically onto every duplicate copy (`INV-SEAM-5`,
    /// `INV-AUDIT-CHAIN-OUTCOME-TYPESTATE-2`), eliminating post-hoc `spines_share_3d_eval_state`
    /// heuristics and making short-circuited Stage 2–4 entry unrepresentable at compile time.
    fn evaluate_all_audit_chains(
        self,
        input: &AuditCoreRequest<'_>,
        eval_ctx: &AuditChainsEvalContext<'_>,
        out: &mut AuditChainsEvalOutputs<'_, '_>,
    ) -> Option<Vec<bool>> {
        let n = input.prepared.len();
        let mut chain_slots: Vec<Option<ChainViabilityDto>> = vec![None; n];
        let mut summary_slots: Vec<Option<ChainEvaluatedSummary>> = vec![None; n];
        let mut primary_cofactor_pocket_mask: Option<Vec<bool>> = None;

        for class in eval_ctx.partition.classes() {
            let rep_idx = class.rep_idx;
            let (chain_kind, rep_valid) = match &input.prepared[rep_idx] {
                PreparedChainState::ShortCircuited {
                    expressed_chain,
                    reason,
                } => {
                    Self::populate_short_circuit_class_slots(
                        input.prepared,
                        class,
                        expressed_chain,
                        *reason,
                        &mut chain_slots,
                        &mut summary_slots,
                    );
                    continue;
                }
                PreparedChainState::ShortPeptide1d(v) => {
                    (EvaluatedChainKind::ShortPeptide1d, v.as_ref())
                }
                PreparedChainState::FullProtein(v) => (EvaluatedChainKind::FullProtein, v.as_ref()),
            };

            let single_input =
                Self::build_single_chain_audit_input(input, eval_ctx, class, chain_kind, rep_valid);
            let chain_eval::SingleChainAuditOutput {
                dto: rep_dto,
                summary: rep_summary,
                diagnostics: rep_diags,
                hoisted: hoisted_opt,
                expressed_cofactor_pocket_mask,
                mpnn_cache,
                primary_3d,
                site_track,
            } = self.evaluate_single_chain_audit(&single_input);
            if rep_idx == 0 {
                if let Some((_, _, h_table)) = hoisted_opt {
                    *out.primary_hoisted = Some(h_table);
                }
                *out.primary_mpnn_handoff = Some(chain_eval::mpnn::PrimaryChainMpnnHandoff {
                    mpnn_cache,
                    primary_3d,
                    cargo_residues: rep_valid.cargo_chain.residues.clone(),
                    site_track,
                });
                primary_cofactor_pocket_mask = expressed_cofactor_pocket_mask;
            }
            let rep_was_cropped = rep_diags.has_post_crop;
            out.diag_out.raw_sink.extend_from_sink(rep_diags.raw);
            out.diag_out
                .pre_dedup_post_crop_sink
                .extend_from_sink(rep_diags.full_post_crop);
            if rep_was_cropped {
                out.diag_out.cropped_chain_ids.push(rep_dto.chain_id);
            }

            populate_evaluated_class_slots(
                &mut EvaluatedClassSlotTargets {
                    prepared: input.prepared,
                    cropped_chain_ids: out.diag_out.cropped_chain_ids,
                    chain_slots: &mut chain_slots,
                    summary_slots: &mut summary_slots,
                },
                class,
                rep_dto,
                rep_summary,
                rep_was_cropped,
            );
        }

        drain_evaluated_chain_slots(
            input.prepared,
            chain_slots,
            summary_slots,
            out.chains,
            out.chain_summaries,
        );
        primary_cofactor_pocket_mask
    }
}

struct P19GuardCtx<'a> {
    eval_chains: &'a [ParsedFastaChain],
    valid_indices: &'a [usize],
    valid_partition: &'a SequenceEquivalencePartition,
    shared_pdb_assemblies: &'a [SharedPdbAssemblyDto],
}

fn collect_unique_orig_hits<'a>(
    clusters: &'a ChainClusterHitCsr,
    valid_indices: &[usize],
    valid_partition: &SequenceEquivalencePartition,
) -> Vec<&'a [pvault_query::reader::TransitiveClusterHit]> {
    valid_partition
        .unique_rep_indices
        .iter()
        .map(|&sub_idx| clusters.hits_for_chain(valid_indices[sub_idx]))
        .collect()
}

/// Canonical two-tier equivalence partitions (`INV-SEAM-5`, `INV-W2A-PARTITION-SEPARATION-4`,
/// `RW-13`):
/// 1. `partition.cargo_core_classes`: Phase A template catalog, Stage-5 novelty, stoichiometry,
///    multimer pairing, and symmetric cargo-aligned spine quaternary mask union.
/// 2. `partition.expressed_identity_classes`: single full evaluation per identical expressed
///    class with bit-identical `identical_to_chain_id` copy projection.
struct PreparedAuditPartitions {
    cargo_chains: Vec<ParsedFastaChain>,
    partition: SubunitEquivalencePartition,
}

impl PreparedAuditPartitions {
    fn from_prepared(prepared: &[PreparedChainState]) -> Self {
        let cargo_chains: Vec<ParsedFastaChain> =
            prepared.iter().map(|p| p.cargo_chain().clone()).collect();
        let partition = SubunitEquivalencePartition::from_prepared_chains(prepared);
        Self {
            cargo_chains,
            partition,
        }
    }
}

pub(crate) struct AuditChainsEvalContext<'a> {
    pub(crate) partition: &'a SequenceEquivalencePartition,
    pub(crate) cargo_partition: &'a SequenceEquivalencePartition,
    pub(crate) chain_spines: &'a [chain_eval::PrecomputedChainSpine],
    pub(crate) stoichiometry: ComplexStoichiometryKind,
    pub(crate) opt_out_collapse_mask: ComplexOptOutCollapseMask,
}

/// Reconciles `shared_pdb_assemblies[].subunit_mappings[].cov_query` (and `max_cov_query`)
/// against each matching chain's `surface_audit.template_coverage_pct` when the PDB chain
/// accession matches, preventing conflicting coverage percentages in the same report
/// (`INV-TRUST-PDB-COV-PARITY-1`).
fn reconcile_shared_pdb_assembly_coverage_with_chains(
    chains: &[ChainViabilityDto],
    assemblies: &mut [SharedPdbAssemblyDto],
) {
    if chains.is_empty() || assemblies.is_empty() {
        return;
    }
    let resolve_chain = |cid: u32| -> Option<&ChainViabilityDto> {
        let ch = chains.iter().find(|c| c.chain_id == cid)?;
        ch.identical_to_chain_id
            .and_then(|rep_id| chains.iter().find(|c| c.chain_id == rep_id))
            .or(Some(ch))
    };
    for asm in assemblies {
        let mut updated = false;
        for m in &mut asm.subunit_mappings {
            if let Some(ch) = resolve_chain(m.query_chain_id)
                && let Some(sa) = ch.surface_audit.as_ref()
                && sa.template_accession.as_deref() == Some(m.template_accession.as_str())
                && let Some(cov_pct) = sa.template_coverage_pct
                && m.cov_query != cov_pct
            {
                m.cov_query = cov_pct;
                updated = true;
            }
        }
        if updated {
            asm.max_cov_query = asm
                .subunit_mappings
                .iter()
                .map(|m| m.cov_query)
                .max()
                .unwrap_or(0);
        }
    }
}

fn project_copy_chain_dto(
    rep_dto: &ChainViabilityDto,
    _rep_header: &str,
    copy_idx: usize,
    copy_header: &str,
) -> ChainViabilityDto {
    let mut copy = rep_dto.clone();
    copy.chain_id = u32::try_from(copy_idx + 1).unwrap_or(1);
    copy_header.clone_into(&mut copy.header);
    copy.identical_to_chain_id = Some(rep_dto.chain_id);
    copy
}

/// Constructs a tag-masked [`chain_eval::DmsConstructFrame`] in expressed 1-based coordinates by
/// intersecting `prepared`'s stripped cargo span with `primary_chain.cleavage_profile.mature_span`
/// whenever N- or C-terminal proteolytic/signal-peptide cleavage occurred (`INV-DMS-FRAME-PARITY-1`,
/// `INV-DMS-COFACTOR-LOCK-1`, `coherence.rs` Rule 8).
fn build_dms_construct_frame<'a>(
    prepared: &'a ValidPreparedChain,
    primary_chain: Option<&ChainViabilityDto>,
    expressed_cofactor_pocket_mask: Option<&'a [bool]>,
) -> (chain_eval::DmsConstructFrame<'a>, Option<&'a [bool]>) {
    let expressed = prepared.expressed_chain.residues.as_slice();
    let expressed_len = expressed.len();
    if expressed_len == 0 {
        return (
            chain_eval::DmsConstructFrame {
                expressed_len: 0,
                cargo_residues: &[],
                cargo_span_expressed: None,
            },
            None,
        );
    }
    let eval_offset0 = prepared.builtin_fusion.map_or(0usize, |hit| {
        usize::from(hit.cargo_span_1based.start_1based().saturating_sub(1))
    });
    let mut s0 = eval_offset0
        .saturating_add(usize::from(prepared.cargo_offset_in_eval))
        .min(expressed_len);
    let mut e0 = s0
        .saturating_add(prepared.cargo_chain.residues.len())
        .min(expressed_len);
    if let Some(cp) = primary_chain.and_then(|c| c.cleavage_profile.as_ref())
        && (cp.cleavage_pos.is_some() || cp.c_cleavage_pos.is_some())
        && let Some(mature_span) = cp.mature_span
    {
        let m_s0 = usize::from(mature_span.start_1based().saturating_sub(1)).min(expressed_len);
        let m_e0 = usize::from(mature_span.end_1based()).min(expressed_len);
        s0 = s0.max(m_s0);
        e0 = e0.min(m_e0);
    }
    let cargo_span_expressed = (e0 > s0)
        .then(|| {
            let start1 = u16::try_from(s0.saturating_add(1)).ok()?;
            let end1 = u16::try_from(e0).ok()?;
            pvault_core::types::ConstructSpan1::from_raw_1based(start1, end1)
        })
        .flatten();
    let (cargo_residues, cargo_cofactor_pocket_mask) = if cargo_span_expressed.is_some() {
        let pocket_slice = expressed_cofactor_pocket_mask
            .filter(|m| m.len() == expressed_len)
            .and_then(|m| m.get(s0..e0));
        (&expressed[s0..e0], pocket_slice)
    } else {
        (&[][..], None)
    };
    (
        chain_eval::DmsConstructFrame {
            expressed_len,
            cargo_residues,
            cargo_span_expressed,
        },
        cargo_cofactor_pocket_mask,
    )
}

struct NormalizedReportAssembly {
    novelty_eval: multimer::PdbNoveltyEvaluation,
    pairing_eval: multimer::ComplexPairingEvaluation,
    cofactors: Vec<CofactorAnnotationDto>,
    chains: Vec<ChainViabilityDto>,
    batch_dms: chain_eval::BatchAndDmsEvalOutcome,
    raw_sink: DiagnosticSink,
    non_dup_chain_count: usize,
    opt_out_collapse_mask: ComplexOptOutCollapseMask,
    post_crop_diagnostics: Vec<CheckEmission>,
    post_crop_resolved_codes: Vec<ChainResolvedCodesDto>,
    cropped_chain_ids: Vec<u32>,
}

fn ensure_single_chain_for_batch_or_dms(
    query: &ConstructAuditQuery<'_>,
    chain_count: usize,
) -> anyhow::Result<()> {
    if chain_count >= 2 && (query.batch_construct_seqs.is_some() || query.dms_span.is_some()) {
        anyhow::bail!(
            "Batch construct ranking and windowed DMS scanning require a single-chain target (got {chain_count} chains)"
        );
    }
    Ok(())
}

struct EvaluatedClassSlotTargets<'a> {
    prepared: &'a [PreparedChainState],
    cropped_chain_ids: &'a mut Vec<u32>,
    chain_slots: &'a mut [Option<ChainViabilityDto>],
    summary_slots: &'a mut [Option<ChainEvaluatedSummary>],
}

fn populate_evaluated_class_slots(
    targets: &mut EvaluatedClassSlotTargets<'_>,
    class: &SubunitEquivalenceClass,
    rep_dto: ChainViabilityDto,
    rep_summary: ChainEvaluatedSummary,
    rep_was_cropped: bool,
) {
    let rep_idx = class.rep_idx;
    let rep_chain_id = rep_summary.chain_id;
    for &m in &class.member_indices {
        if m == rep_idx {
            continue;
        }
        let copy = project_copy_chain_dto(
            &rep_dto,
            &rep_dto.header,
            m,
            &targets.prepared[m].expressed_chain().header,
        );
        if rep_was_cropped {
            targets.cropped_chain_ids.push(copy.chain_id);
        }
        targets.summary_slots[m] = Some(rep_summary.for_copy(copy.chain_id, rep_chain_id));
        targets.chain_slots[m] = Some(copy);
    }
    targets.summary_slots[rep_idx] = Some(rep_summary);
    targets.chain_slots[rep_idx] = Some(rep_dto);
}

fn finalize_diagnostics_and_assemble_report(
    input: &AuditCoreRequest<'_>,
    batch_dms: chain_eval::BatchAndDmsEvalOutcome,
    mut parts: NormalizedReportAssembly,
) -> anyhow::Result<ConstructAuditReportDto> {
    emit_batch_dms_diag_outcomes(&batch_dms.diag_outcomes, &mut parts.raw_sink);
    if let Some(ref entries) = batch_dms.batch_leaderboard {
        emit_batch_heterogeneous_families_warning(entries, &mut parts.raw_sink);
    }
    emit_input_validation_findings(input.input_findings, &mut parts.raw_sink);
    emit_batch_validation_findings(input.batch_findings, &mut parts.raw_sink);
    emit_complex_opt_out_skipped_diagnostics(
        parts.non_dup_chain_count,
        parts.opt_out_collapse_mask,
        input.query.policy(),
        &mut parts.raw_sink,
    );
    let mut dna_report = dna::build_construct_dna_report(
        input.query,
        input.prepared,
        &parts.chains,
        input.dna_translations,
    )?;
    if let Some(ref mut dna) = dna_report {
        diagnostics::dna::emit_dna_synthesis_hazard_diagnostics(
            dna,
            &parts.chains,
            &mut parts.raw_sink,
        );
        if input.query.detail == AuditDetailLevel::Summary {
            dna::compact_dna_report_for_summary(dna);
        }
    }
    parts.batch_dms = batch_dms;
    Ok(assemble_and_finalize_audit_report(
        input.query,
        input.cluster_pin,
        parts,
        dna_report,
    ))
}

fn assemble_and_finalize_audit_report(
    query: &ConstructAuditQuery<'_>,
    cluster_pin: ClusterPin,
    mut parts: NormalizedReportAssembly,
    dna_report: Option<ConstructDnaReportDto>,
) -> ConstructAuditReportDto {
    let (issues, checks) = partition_check_emissions(parts.raw_sink.into_emissions());
    parts.cropped_chain_ids.sort_unstable();
    parts.cropped_chain_ids.dedup();
    let post_crop = if parts.cropped_chain_ids.is_empty()
        && parts.post_crop_diagnostics.is_empty()
        && parts.post_crop_resolved_codes.is_empty()
    {
        None
    } else {
        let (pc_issues, pc_checks) = partition_check_emissions(parts.post_crop_diagnostics);
        Some(PostCropDeltaDto {
            issues: pc_issues,
            resolved_codes: parts.post_crop_resolved_codes,
            checks: pc_checks,
            evaluated_chain_ids: parts.cropped_chain_ids,
        })
    };

    let mut report = ConstructAuditReportDto {
        vault: query
            .vault_name
            .and_then(VaultLabel::sanitize)
            .map(VaultLabel::into_string),
        status: ConstructPreFlightStatus::Unverified,
        error_count: 0,
        warning_count: 0,
        info_count: 0,
        skipped_count: 0,
        pass_count: 0,
        intent: query.intent,
        host: query.host,
        novelty_status: parts.novelty_eval.novelty_status,
        paired_species_count: parts.pairing_eval.paired_species_count,
        operon_pair_count: parts.pairing_eval.operon_pair_count,
        compartment_conflict: parts.pairing_eval.compartment_conflict,
        compartment_summary: parts.pairing_eval.compartment_summary,
        cofactors: parts.cofactors,
        shared_pdb_assemblies: multimer::select_subset_diverse_wire_assemblies(
            parts.novelty_eval.shared_pdb_assemblies,
            multimer::MAX_WIRE_SHARED_PDB_ASSEMBLIES,
        ),
        issues,
        checks,
        post_crop,
        chains: parts.chains,
        batch_leaderboard_meta: parts.batch_dms.batch_leaderboard_meta,
        batch_leaderboard: parts.batch_dms.batch_leaderboard,
        dms_window: parts.batch_dms.dms_window,
        dna: dna_report,
    };
    finalize_normalized_report(&mut report, query.detail, query.include_curves);
    assert_stage5_report_coherence(&report, cluster_pin, "assemble_and_finalize_audit_report");
    report
}
