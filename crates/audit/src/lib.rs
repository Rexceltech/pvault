//! Unified Pre-Flight Construct Audit & Factual Developability Engine (`pvault_audit`).
//!
//! Consolidates deterministic 1D biophysical profiling, exact mass, pre-/post-cleavage mature tag
//! stripping, pH 7.4 isoelectric buffer curves, 3D surface (`HSE-up` / `SAP-8Å` / `Cys` redox)
//! observations, DNA translation/codon optimization, evolutionary fitness & DMS/batch scoring,
//! multimer species/operon pairing, and PDB novelty into a single fast pre-flight pass
//! (`INV-AUDIT-NO-A3M-1`, `INV-AUDIT-DEVELOPABILITY-2`, `INV-AUDIT-PARITY-3`).

mod audit_ledger;
mod chain_eval;
mod cys_partition;
mod diagnostics;
mod dna;
mod domak_3d;
mod dto;
mod fasta_input;
mod linkers_orthologs;
pub mod mass_spec;
mod multimer;
mod parent_input;
mod projection;
mod search_seed;
mod sibling_assembly;
mod solved_tier;
mod stage0;
mod structural_model;
mod surface_and_rescue;
mod terminal_arch;
pub mod vep_landscape;
pub mod vep_optimize;

#[cfg(test)]
mod proptest_dna_roundtrip;
#[cfg(test)]
mod proptest_frames_multimer;
#[cfg(test)]
mod proptest_metamorphic;
#[cfg(test)]
mod proptest_wave9_p3d;
#[cfg(test)]
mod tests;

pub use audit_ledger::{
    AuditCheckModality, AuditCheckStatus, AuditChecksLedgerDto, AuditScope, TemplateCaveatKind,
};
pub use chain_eval::pvtopo::{
    StandaloneMembraneSlab3d, StandalonePvTopoHybridOutcome,
    evaluate_pvtopo_rm177_hybrid_standalone,
};
pub use chain_eval::spine::span_contradicted_by_beta_barrel_spans;
pub use diagnostics::{AuditConflictCode, AuditObservationCode, AuditSkippedCode};
pub use dna::{ChainDnaReportDto, ConstructDnaReportDto};
pub use dto::{
    AuditConflictDto, AuditDetailLevel, AuditObservationDto, AuditTargetKind, ChainSurfaceAuditDto,
    ChainViabilityDto, CleavageMatureProfileDto, CofactorAnnotationDto, CofactorEvidenceTier,
    CofactorProvenance, ComplexViabilityReportDto, ConstructAuditDefaults, ConstructAuditQuery,
    ConstructAuditReportDto, ConstructDomainSource, ConstructDomainSpanDto, ConstructNoveltyStatus,
    CovalentComplexBufferComponentDto, DiagnosticActionKind, DnaEmitMode, DomainCoverageTier,
    EpistasisContactSource, EpistasisResolutionInput, EvidenceCoverageDto, HomologyCoverageTier,
    MAX_FINDING_SPANS, MembraneAssociationKindDto, MembraneAssociationScoreDto, MsaSourceKind,
    PdbSubunitMappingDto, ProjectedDomainTemplateDto, SharedPdbAssemblyDto, SkippedCheckDto,
    Structure3dCoverageTier, SubcellularCompartmentDto, SubcellularCompartmentScoreDto,
    SubcellularLocalizationDto, TmOrientation, VaultLabel, opt_structure_source_wire,
};
pub use fasta_input::{
    ChainDnaTranslationRecord, MAX_AUDIT_CHAINS, TolerantParsedChains, parse_audit_chains_tolerant,
    parse_audit_chains_tolerant_with_dna,
};
pub use mass_spec::{
    ChainMassSpecReportDto, ConstructMassSpecQuery, ConstructMassSpecReportDto,
    compact_mass_spec_report_for_summary,
};
pub use parent_input::ParentInputKind;
pub use pvault_core::biophysics::ConstructCompartmentIntent;
pub use pvault_core::types::CofactorClass;
pub use search_seed::ClusterPin;
pub use stage0::{is_stage0_invalid_batch_entry, validate_audit_request_stage0};

pub(crate) use fasta_input::MAX_AUDIT_RESIDUES;

#[cfg(test)]
pub(crate) use chain_eval::holo_propagate::is_o2_labile_fes_hint;
#[cfg(test)]
pub(crate) use chain_eval::outcomes::{
    DisulfideClass, DisulfideRedoxContext, TagCassetteOutcome, classify_disulfide_pair_with_context,
};
#[cfg(test)]
pub(crate) use dto::AuditPolicyContext;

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
    CassetteStripKind, ConservedCtermEpeaCache, EXTREME_CTAG_EPEA, EvaluatedChainKind,
    PreparedChainState, TemplateCatalogBuildInput, ValidPreparedChain,
    has_cluster_conserved_cterm_epea, is_low_complexity_sequence, peel_builtin_n_fusion_hit,
};
use chain_eval::{
    AssemblyInterfaceMaskInput, BatchDmsResidues, ComplexStoichiometryKind, SingleChainAuditInput,
    VaultDepthClass, build_short_circuit_chain_dto,
};
use diagnostics::input_and_suite::{
    emit_batch_dms_diag_outcomes, emit_batch_heterogeneous_families_obs,
    emit_batch_validation_findings, emit_prematerialized_input_findings,
};
use diagnostics::{DiagnosticSink, partition_check_emissions};
use dto::{ResolvedParentChain, ResolvedParentSource};
use fasta_input::{ChainIngressClass, finalize_normalized_report};
use multimer::MultimerPairingContext;
use pvault_core::biophysics::{
    BuiltInFusionTagHit, ExtremeCTagPolicy, MIN_MATURE_CORE_LEN, SignalPeptideOverride,
    detect_builtin_fusion_tag, scan_terminal_engineering_cassettes_with_policy,
};
use pvault_core::epistasis::trim_bom_and_whitespace;
use pvault_core::search::HomologSearchPassMode;
#[cfg(test)]
use pvault_core::types::ConstructSpan1;
use pvault_core::types::{ClusterId, Residue, SeqId};
use pvault_query::StructureVaultSearchExt;
use pvault_query::colabfold::{
    MultimerChainTaxInput, MultimerPairingSummary, MultimerPairingWithTaxa, ParalogPairingStrategy,
    ParsedFastaChain, SynthesizedMsaBundle, SynthesizedPairedMsa,
    collect_paired_species_summary_and_taxa_from_hits,
};
use pvault_query::reader::{HoistedClusterEpistasisTable, VaultLookupExt, VaultSearchExt};
use pvault_query::service::VaultService;
use pvault_query::service::colabfold::{
    ChainClusterHitCsr, ChainStructuralHitCsr, ColabFoldArchiveBundle, ColabFoldAuditContext,
    ColabFoldSynthesisOptions, boost_shared_quaternary_template_hits,
};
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

/// Extension trait exposing `audit_construct`, 3D rescue evaluation, and viability-audited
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

    /// Synthesizes a `ColabFold` archive bundle with explicit [`ColabFoldSynthesisOptions`]
    /// alongside its [`ComplexViabilityReportDto`].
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

struct EvalCargoSearchBounds {
    n_s0: usize,
    c_e0: usize,
    n_p1_prime_scar: pvault_core::biophysics::NProteaseP1PrimeScar,
    conserved_cterm_epea_cache: Option<ConservedCtermEpeaCache>,
}

/// Cohesive input request for [`AuditSvc::build_construct_audit_report_core`] (`INV-SEAM-5`),
/// replacing legacy parallel-slice `AuditCoreInput` / `NormalizedChainSet` views.
#[derive(Copy, Clone)]
pub(crate) struct AuditCoreRequest<'a> {
    pub(crate) prepared: &'a [PreparedChainState],
    pub(crate) precomputed_partitions: Option<&'a PreparedAuditPartitions>,
    pub(crate) primary_clusters: &'a ChainClusterHitCsr,
    pub(crate) exact_member_anchors: &'a [Option<ExactMemberAnchor>],
    pub(crate) pass1_reuse_provenance: &'a [search_seed::Stage1Pass1ReuseProvenance],
    pub(crate) resolved_parents: &'a [Option<ResolvedParentChain>],
    pub(crate) primary_bundles: &'a [std::sync::Arc<SynthesizedMsaBundle>],
    pub(crate) per_chain_hits: &'a ChainStructuralHitCsr,
    pub(crate) unrebased_cargo_cov_query:
        Option<&'a std::collections::BTreeMap<(u32, pvault_core::types::P3dChainId), u8>>,
    pub(crate) paired_msa: Option<&'a SynthesizedPairedMsa>,
    pub(crate) precomputed_paired: Option<&'a MultimerPairingWithTaxa>,
    pub(crate) query: &'a ConstructAuditQuery<'a>,
    pub(crate) cluster_pin: ClusterPin,
    pub(crate) explicit_pin_mismatch: Option<&'a search_seed::ExplicitClusterPinMismatch>,
    pub(crate) seeded_unique_member_sid: Option<SeqId>,
    pub(crate) seeded_from_parent: bool,
    pub(crate) input_conflicts: &'a [AuditConflictDto],
    pub(crate) input_observations: &'a [AuditObservationDto],
    pub(crate) batch_findings: &'a [BatchValidationFinding],
    pub(crate) dna_translations: &'a [ChainDnaTranslationRecord],
    pub(crate) avoid_enzymes: &'a [pvault_core::dna::RestrictionSiteSpec],
    pub(crate) invalid_entry_indices: &'a [usize],
    pub(crate) explicit_batch_edits:
        Option<&'a [pvault_core::epistasis::ExplicitParentEditAlignment]>,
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

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    fn try_upgrade_domain_sliced_vault_parent(
        self,
        accession: &str,
        pa_acc: &pvault_storage::p3d::AccessionDomainQuery<'_>,
        slice_start1: u16,
        slice_end1: u16,
        vault_residues: &[Residue],
    ) -> Option<Vec<Residue>> {
        let expected_slice_len = usize::from(slice_end1.saturating_sub(slice_start1)) + 1;
        if vault_residues.len() != expected_slice_len {
            return None;
        }
        let p3d = self.structure_vault()?;
        let full = p3d
            .stitch_canonical_reference_residues(accession)
            .or_else(|| p3d.stitch_canonical_reference_residues(pa_acc.stem_without_range))?;
        if full.len() <= vault_residues.len()
            || full.len() < usize::from(slice_end1)
            || validate_parent_chain_length(pa_acc.stem_without_range, full.len()).is_err()
        {
            return None;
        }
        let start0 = usize::from(slice_start1.saturating_sub(1));
        let end0 = usize::from(slice_end1);
        let matches = full[start0..end0]
            .iter()
            .zip(vault_residues.iter())
            .filter(|&(a, b)| a == b)
            .count();
        // Require >= 90% positional residue identity across the exact domain slice to guard
        // against isoform or cross-paralog mismatch.
        if matches.saturating_mul(10) < expected_slice_len.saturating_mul(9) {
            return None;
        }
        Some(full)
    }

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
        let mut residues = reader.decode_sequence(sid)?;
        validate_parent_chain_length(&accession, residues.len())?;
        let cluster_id = reader.index_view().cluster_id_for_seq(sid);
        let pa_token = pvault_storage::p3d::AccessionDomainQuery::parse(token);
        let pa_acc = pvault_storage::p3d::AccessionDomainQuery::parse(&accession);
        let mut label = accession.clone();
        let mut domain_slice_span = None;
        if pa_token.domain_range_1based.is_none()
            && let Some((s1, e1)) = pa_acc.domain_range_1based
        {
            if let Some(full_canon) = self.try_upgrade_domain_sliced_vault_parent(
                &accession,
                &pa_acc,
                s1.get(),
                e1.get(),
                &residues,
            ) {
                residues = full_canon;
                pa_acc.stem_without_range.clone_into(&mut label);
            } else {
                domain_slice_span =
                    pvault_core::types::CanonicalSpan1::from_raw_1based(s1.get(), e1.get());
            }
        }
        Ok(Some(ResolvedParentChain {
            label,
            residues,
            source: ResolvedParentSource::VaultSequence {
                seq_id: sid,
                cluster_id,
                accession,
            },
            domain_slice_span,
        }))
    }

    fn resolve_single_token_p3d_parent(
        self,
        token: &str,
    ) -> anyhow::Result<Option<ResolvedParentChain>> {
        let Some(p3d) = self.structure_vault() else {
            return Ok(None);
        };
        let Some(resolved) = p3d.resolve_canonical_parent_for_token(token)? else {
            return Ok(None);
        };
        validate_parent_chain_length(&resolved.accession, resolved.residues.len())?;
        Ok(Some(ResolvedParentChain {
            label: resolved.accession.clone(),
            residues: resolved.residues,
            source: ResolvedParentSource::P3dTemplate {
                chain_id: resolved.chain_id,
                accession: resolved.accession,
            },
            domain_slice_span: None,
        }))
    }

    fn resolve_explicit_parent_chains(
        self,
        query: &ConstructAuditQuery<'_>,
        query_chains: &[ParsedFastaChain],
    ) -> anyhow::Result<Vec<ResolvedParentChain>> {
        let Some(raw) = query
            .parent
            .map(trim_bom_and_whitespace)
            .filter(|s| !s.is_empty())
        else {
            return Ok(Vec::new());
        };
        match parent_input::ParentInputKind::classify(raw) {
            parent_input::ParentInputKind::StagedHandle(raw_handle) => {
                let parsed_ref = parent_input::parse_parent_staged_handle(raw_handle)?;
                let effective_chain = pvault_query::service::merge_chain_selectors(
                    query.parent_chain,
                    parsed_ref.chain,
                )?;
                let resolver = query.staged_structure_resolver.ok_or_else(|| {
                    anyhow::anyhow!(
                        "Staged parent structure handle '{}' cannot be resolved because no StagedStructureResolver is attached in this execution mode",
                        parsed_ref.handle
                    )
                })?;
                let bundle = resolver.resolve_staged_structure(parsed_ref.handle)?;
                parent_input::select_staged_structure_parent_chains(
                    &bundle,
                    effective_chain,
                    query_chains,
                )
            }
            parent_input::ParentInputKind::InlineStructureText(inline_text) => {
                let clean_chain =
                    pvault_query::service::merge_chain_selectors(query.parent_chain, None)?;
                let parsed =
                    pvault_3d::pdb_ingest::parse_inline_structure_chains(inline_text, None)?;
                parent_input::select_inline_structure_parent_chains(
                    &parsed,
                    clean_chain,
                    query_chains,
                )
            }
            parent_input::ParentInputKind::InlineFasta(fasta_text) => {
                parse_fasta_parent_chains(fasta_text)
            }
            parent_input::ParentInputKind::LocalStructurePath { path, .. } => {
                anyhow::bail!(
                    "Local structure file path '{path}' cannot be read directly in remote/engine audit mode; pass inline .pdb/.cif coordinate text, stage via POST /api/v1/structures/stage -> '@s_<16-hex>', or if you meant a .p3d archive accession pass e.g. '1QYS_A'"
                )
            }
            parent_input::ParentInputKind::SingleTokenAccession(token) => {
                if let Some(vault_parent) =
                    self.resolve_single_token_vault_parent(token, query.candidate_seqs)?
                {
                    return Ok(vec![vault_parent]);
                }
                if let Some(p3d_parent) = self.resolve_single_token_p3d_parent(token)? {
                    return Ok(vec![p3d_parent]);
                }
                if let Some(parsed) = try_parse_raw_aa_parent_chains(token) {
                    return parsed;
                }
                let preview: String = token.chars().take(48).collect();
                anyhow::bail!(
                    "Could not resolve parent '{preview}': accession not found in vault or .p3d and not a valid bare canonical 20-AA sequence (supply a valid vault/.p3d accession, inline .pdb/.cif coordinates, '@s_<16-hex>' staged handle, '>header\\nSEQUENCE' FASTA, or a >= {} aa canonical 20-AA sequence <= {MAX_AUDIT_RESIDUES} aa)",
                    stage0::MIN_BARE_RAW_PARENT_AA_LEN
                )
            }
            parent_input::ParentInputKind::BareRawSequence(raw_seq) => {
                if let Some(parsed) = try_parse_raw_aa_parent_chains(raw_seq) {
                    return parsed;
                }
                let preview: String = raw_seq.chars().take(48).collect();
                anyhow::bail!(
                    "Could not resolve parent '{preview}': not a valid bare canonical 20-AA sequence (supply a valid vault/.p3d accession, inline .pdb/.cif coordinates, '@s_<16-hex>' staged handle, '>header\\nSEQUENCE' FASTA, or a >= {} aa canonical 20-AA sequence <= {MAX_AUDIT_RESIDUES} aa)",
                    stage0::MIN_BARE_RAW_PARENT_AA_LEN
                )
            }
        }
    }

    fn resolve_validated_avoid_enzymes(
        query: &ConstructAuditQuery<'_>,
    ) -> anyhow::Result<Vec<pvault_core::dna::RestrictionSiteSpec>> {
        if query.emit_dna.is_enabled() || query.avoid_enzymes.is_some() {
            pvault_core::dna::resolve_avoid_enzymes(query.avoid_enzymes)
                .map_err(|e| anyhow::anyhow!("{e}"))
        } else {
            Ok(Vec::new())
        }
    }

    fn parse_chains_for_audit(query: &ConstructAuditQuery<'_>) -> TolerantParsedChains {
        let transl_table = pvault_core::dna::DnaTranslTable::from_requested_host(query.host);
        parse_audit_chains_tolerant_with_dna(query.fasta_or_seq, query.dna_input_mode, transl_table)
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
    ) -> anyhow::Result<Option<pvault_core::epistasis::MaterializedMutationBatch>> {
        let Some(raw_muts) = query.mutations else {
            return Ok(None);
        };
        let wt_template = self.resolve_mutations_wt_template(raw_parents, parsed, cluster_pin)?;
        pvault_core::epistasis::materialize_mutation_specs_with_edits(raw_muts, &wt_template)
            .map(Some)
            .map_err(|e| anyhow::anyhow!("{e}"))
    }

    /// Executes the unified fast pre-flight Construct Audit with explicit [`ClusterPin`]
    /// provenance (`INV-SEAM-PIN-2`, `INV-SEAM-COHERENCE-HOOK-1`).
    fn audit_construct_with_cluster_pin(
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
                .explicit_family_for_cluster(cid)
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

    fn audit_construct_with_cluster_pin_and_parsed(
        self,
        query: &ConstructAuditQuery<'_>,
        initial_pin: ClusterPin,
        pre_parsed: Option<TolerantParsedChains>,
    ) -> anyhow::Result<ConstructAuditReportDto> {
        validate_audit_request_stage0(query)?;
        let sanitized_vault = query.vault_name.and_then(VaultLabel::sanitize);
        let raw_is_empty = trim_bom_and_whitespace(query.fasta_or_seq).is_empty();
        let avoid_enzymes = Self::resolve_validated_avoid_enzymes(query)?;
        let mut parsed = pre_parsed.unwrap_or_else(|| Self::parse_chains_for_audit(query));
        // INV-W14B-DNA-FAIL-CLOSED-6: Abort immediately on any explicit-DNA Stage-0 rejection
        // STRICTLY BEFORE parent matching, `materialize_query_mutations`, and `seed_or_bail_on_empty_chains`.
        if let Some(ref dna_err) = parsed.dna_fail_closed_error {
            anyhow::bail!("{dna_err}");
        }
        let raw_parents = self.resolve_explicit_parent_chains(query, &parsed.chains)?;
        let mut cluster_pin =
            self.resolve_initial_cluster_pin(query.cluster_selector, initial_pin)?;

        let materialized_mutations =
            self.materialize_query_mutations(query, &raw_parents, &parsed, cluster_pin)?;
        let mut pre_query = query.clone();
        if let Some(ref mat) = materialized_mutations {
            pre_query.batch_construct_seqs = Some(mat.records.as_slice());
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
        let stage1 = self.prepare_search_and_pair_audit_chains(
            &parsed,
            &effective_query,
            raw_parents,
            cluster_pin,
            seeded_unique_member_sid,
            seeded_from_cluster_centroid,
        )?;
        self.build_construct_audit_report_core(&AuditCoreRequest {
            prepared: &stage1.prepared,
            precomputed_partitions: Some(&stage1.partitions),
            primary_clusters: &stage1.search_outcome.clusters,
            exact_member_anchors: &stage1.search_outcome.exact_member_anchors,
            pass1_reuse_provenance: &stage1.search_outcome.pass1_reuse_provenance,
            resolved_parents: &stage1.resolved_parents,
            primary_bundles: &[],
            per_chain_hits: &stage1.per_chain_hits,
            unrebased_cargo_cov_query: Some(&stage1.unrebased_cargo_cov_query),
            paired_msa: None,
            precomputed_paired: stage1.paired_with_taxa.as_ref(),
            query: &effective_query,
            cluster_pin: stage1.effective_cluster_pin,
            explicit_pin_mismatch: stage1.explicit_pin_mismatch.as_ref(),
            seeded_unique_member_sid,
            seeded_from_parent,
            input_conflicts: &parsed.conflicts,
            input_observations: &parsed.observations,
            batch_findings: &batch_entry_findings,
            dna_translations: &parsed.dna_translations,
            avoid_enzymes: &avoid_enzymes,
            invalid_entry_indices: &invalid_entry_indices,
            explicit_batch_edits: materialized_mutations
                .as_ref()
                .map(|m| m.alignments.as_slice()),
        })
    }

    fn prepare_search_and_pair_audit_chains(
        self,
        parsed: &TolerantParsedChains,
        effective_query: &ConstructAuditQuery<'_>,
        raw_parents: Vec<ResolvedParentChain>,
        cluster_pin: ClusterPin,
        seeded_unique_member_sid: Option<SeqId>,
        seeded_from_cluster_centroid: bool,
    ) -> anyhow::Result<PreparedStage1SearchState> {
        let prepared = self.prepare_chain_states_for_audit(
            parsed,
            cluster_pin,
            seeded_unique_member_sid,
            effective_query.candidate_seqs,
        )?;
        let partitions = PreparedAuditPartitions::from_prepared(&prepared);
        let resolved_parents = bind_resolved_parents_to_prepared_chains(
            prepared.len(),
            &partitions.partition,
            raw_parents,
        )?;
        let mut search_outcome = self.search_audit_chain_clusters_prepared(
            &prepared,
            &resolved_parents,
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
        let (per_chain_hits, unrebased_cargo_cov_query) = self.collect_audit_p3d_novelty_hits(
            &prepared,
            &partitions,
            &search_outcome.clusters,
            effective_query.intent,
            effective_query.host,
        );
        let paired_with_taxa = self.compute_audit_multimer_pairing(
            &partitions.cargo_chains,
            &prepared,
            &partitions.partition.cargo_core_classes,
            &search_outcome.clusters,
            effective_query.pairing_strategy,
        );
        Ok(PreparedStage1SearchState {
            prepared,
            partitions,
            resolved_parents,
            search_outcome,
            effective_cluster_pin,
            explicit_pin_mismatch,
            per_chain_hits,
            unrebased_cargo_cov_query,
            paired_with_taxa,
        })
    }

    fn finalize_empty_seeded_report(
        mut report: ConstructAuditReportDto,
        sanitized_vault: Option<VaultLabel>,
    ) -> ConstructAuditReportDto {
        report.vault = sanitized_vault.map(VaultLabel::into_string);
        report
    }

    fn validate_chain_residue_len(len: usize) -> anyhow::Result<()> {
        if len == 0 {
            anyhow::bail!("Query sequence cannot be empty");
        }
        if len > MAX_AUDIT_RESIDUES {
            anyhow::bail!("Query length ({len}) exceeds maximum ({MAX_AUDIT_RESIDUES})");
        }
        Ok(())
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
                    if reason != crate::chain_eval::ShortCircuitReason::LeadingInternalStopCodon {
                        Self::validate_chain_residue_len(chain.residues.len())?;
                    }
                    items.push(PreparedChainState::ShortCircuited {
                        expressed_chain: chain.clone(),
                        reason,
                    });
                }
                ChainIngressClass::ValidProtein => {
                    Self::validate_chain_residue_len(chain.residues.len())?;
                    let coord_map = parsed.coord_maps.get(idx).cloned().unwrap_or_else(|| {
                        fasta_input::RawToExpressedCoordMap::identity(chain.residues.len())
                    });
                    let is_short_1d = !bounded_scan
                        && chain.residues.len() < pvault_core::search::SYNCMER_BYPASS_QUERY_LEN
                        && !(idx == 0 && anchored_chain0);
                    if is_short_1d {
                        items.push(PreparedChainState::ShortPeptide1d(Box::new(
                            ValidPreparedChain::from_raw_with_coord_map(chain.clone(), coord_map),
                        )));
                    } else {
                        let forced_cid = cluster_pin.for_chain(idx, is_monomer).cluster_id();
                        let valid = self.prepare_valid_full_protein_chain(
                            chain,
                            coord_map,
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

    fn evaluate_native_conserved_cterm_epea_pre_search(
        self,
        cand_with_epea: &[Residue],
        forced_cid: Option<ClusterId>,
        candidate_seqs: Option<&RoaringBitmap>,
        matches_full_eval_chain: bool,
    ) -> (bool, Option<ConservedCtermEpeaCache>) {
        if !cand_with_epea.ends_with(&EXTREME_CTAG_EPEA) {
            return (false, None);
        }
        let reader = self.reader();
        if reader
            .find_exact_centroid_seq_id(cand_with_epea, candidate_seqs)
            .is_some()
            || reader
                .find_exact_member_in_compact_vault(cand_with_epea, candidate_seqs)
                .is_some()
        {
            return (true, None);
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
            return (false, None);
        };
        let conserved = has_cluster_conserved_cterm_epea(reader, cand_with_epea, cid);
        let cache = matches_full_eval_chain.then_some(ConservedCtermEpeaCache {
            cluster_id: cid,
            conserved,
        });
        (conserved, cache)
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
    ) -> EvalCargoSearchBounds {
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
        let n_p1_prime_scar = if search_bounds.start >= mf_alpha_strip_end {
            search_bounds.n_p1_prime_scar
        } else {
            pvault_core::biophysics::NProteaseP1PrimeScar::None
        };
        let c_e0_with_epea = search_bounds.end.min(eval_len).max(n_s0);
        let mut conserved_cterm_epea_cache = None;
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
            if c_e0_with_epea < c_e0_no_epea {
                let matches_full_eval_chain = n_s0 == 0 && c_e0_no_epea == eval_len;
                let (conserved, cache) = self.evaluate_native_conserved_cterm_epea_pre_search(
                    &eval_chain.residues[n_s0..c_e0_no_epea],
                    forced_cid,
                    candidate_seqs,
                    matches_full_eval_chain,
                );
                conserved_cterm_epea_cache = cache;
                if conserved {
                    c_e0_no_epea
                } else {
                    c_e0_with_epea
                }
            } else {
                c_e0_with_epea
            }
        } else {
            c_e0_with_epea
        };
        EvalCargoSearchBounds {
            n_s0,
            c_e0,
            n_p1_prime_scar,
            conserved_cterm_epea_cache,
        }
    }

    fn prepare_valid_full_protein_chain(
        self,
        chain: &ParsedFastaChain,
        coord_map: fasta_input::RawToExpressedCoordMap,
        forced_cid: Option<ClusterId>,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> anyhow::Result<ValidPreparedChain> {
        Self::validate_chain_residue_len(chain.residues.len())?;
        let (eval_chain, builtin_fusion) = Self::resolve_builtin_fusion_eval_chain(chain);
        let eval_len = eval_chain.residues.len();
        // P0-1: Strip BOTH cleavable and sterically blocked (`P1' == Pro`) terminal affinity/protease
        // cassettes (plus recombinant non-native yeast MFα prepro leaders) on `search_cargo` while
        // leaving `expressed_chain`, `mature_span`, and `BLOCKED_PROTEASE_CLEAVAGE_SITE` untouched.
        let EvalCargoSearchBounds {
            n_s0,
            c_e0,
            n_p1_prime_scar: detected_n_scar,
            conserved_cterm_epea_cache,
        } = self.resolve_eval_chain_search_cargo_bounds(&eval_chain, forced_cid, candidate_seqs);
        let can_strip =
            (n_s0 > 0 || c_e0 < eval_len) && c_e0.saturating_sub(n_s0) >= MIN_MATURE_CORE_LEN;
        let (cargo_residues, cargo_offset_in_eval, cassette_strip_kind, n_p1_prime_scar) =
            if can_strip {
                (
                    eval_chain.residues[n_s0..c_e0].to_vec(),
                    u16::try_from(n_s0).unwrap_or(u16::MAX),
                    CassetteStripKind::from_flags(n_s0 > 0, c_e0 < eval_len),
                    detected_n_scar,
                )
            } else {
                (
                    eval_chain.residues.clone(),
                    0,
                    CassetteStripKind::None,
                    pvault_core::biophysics::NProteaseP1PrimeScar::None,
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
            n_p1_prime_scar,
            builtin_fusion,
            conserved_cterm_epea_cache,
            coord_map,
        })
    }

    fn build_complex_viability_report_with_options(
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
        self.build_construct_audit_report_core(&AuditCoreRequest {
            prepared: &prepared,
            precomputed_partitions: None,
            primary_clusters: &audit_ctx.primary_clusters,
            exact_member_anchors: &[],
            pass1_reuse_provenance: &[],
            resolved_parents: &[],
            primary_bundles: &audit_ctx.primary_bundles,
            per_chain_hits: &audit_ctx.per_chain_hits,
            unrebased_cargo_cov_query: None,
            paired_msa: audit_ctx.paired_msa.as_ref(),
            precomputed_paired: None,
            query: &default_q,
            cluster_pin: ClusterPin::None,
            explicit_pin_mismatch: None,
            seeded_unique_member_sid: None,
            seeded_from_parent: false,
            input_conflicts: &[],
            input_observations: &[],
            batch_findings: &[],
            dna_translations: &[],
            avoid_enzymes: &[],
            invalid_entry_indices: &[],
            explicit_batch_edits: None,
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
        let tm_a = a.tm_score.filter(|v| v.is_finite()).unwrap_or(-1.0);
        let tm_b = b.tm_score.filter(|v| v.is_finite()).unwrap_or(-1.0);
        b.pct_id_1d
            .cmp(&a.pct_id_1d)
            .then_with(|| b.cov_query.cmp(&a.cov_query))
            .then_with(|| tm_b.total_cmp(&tm_a))
            .then_with(|| a.chain_id.cmp(&b.chain_id))
    });
}

struct MultiCopyNoveltyHitsCtx<'a> {
    p3d: &'a pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
    cargo_chains: &'a [ParsedFastaChain],
    primary_clusters: &'a ChainClusterHitCsr,
    novelty_core_spans: &'a [Option<pvault_core::types::ConstructSpan1>],
    is_multimer: bool,
}

/// Records pre-rebase `cargo_chain`-frame `cov_query` entries into `table` strictly before any
/// optimistic SP core-span rebasing mutates `hit.cov_query`
/// (`INV-W14B-MTP-ABSTENTION-AND-COVERAGE-PARITY-5`).
pub(crate) fn record_unrebased_cargo_cov_query(
    table: &mut std::collections::BTreeMap<(u32, pvault_core::types::P3dChainId), u8>,
    chain_idx0: usize,
    hits: &[pvault_storage::p3d::P3dStructuralSearchHitDto],
) {
    let chain_id_1based = u32::try_from(chain_idx0.saturating_add(1)).unwrap_or(u32::MAX);
    for hit in hits {
        if let Some(cid) = pvault_core::types::P3dChainId::new(hit.chain_id) {
            table.entry((chain_id_1based, cid)).or_insert(hit.cov_query);
        }
    }
}

struct PendingMultimerTmSubgroup {
    rep_idx: usize,
    members: Vec<usize>,
    q_id: String,
    seed_hint_cids: Vec<pvault_core::types::P3dChainId>,
    batch: Vec<pvault_storage::p3d::P3dStructuralSearchHitDto>,
}

impl<S: VaultStorage> AuditSvc<'_, S> {
    fn populate_multi_copy_novelty_hits(
        self,
        ctx: &MultiCopyNoveltyHitsCtx<'_>,
        active_members: &[usize],
        hit_slots: &mut [Vec<pvault_storage::p3d::P3dStructuralSearchHitDto>],
        unrebased_cargo_cov_query: &mut std::collections::BTreeMap<
            (u32, pvault_core::types::P3dChainId),
            u8,
        >,
    ) {
        // INV-SEAM-5 / RW-13: pool member-header `.p3d` chain IDs deterministically across
        // ALL active members of the `cargo_core_class`, then evaluate per exact distinct
        // `cargo_chain.residues` sub-group so 1-aa `Met1`-delta copies never share
        // mismatched-length `query_span` coordinates while staying permutation-invariant.
        let mut member_header_cids: Vec<pvault_core::types::P3dChainId> = Vec::new();
        for &m in active_members {
            if let Some(tok) = ctx.cargo_chains[m].header.split_ascii_whitespace().next()
                && let Some(cid) = ctx.p3d.resolve_primary_chain_id_for_selector(tok)
            {
                member_header_cids.push(cid);
            }
        }
        member_header_cids.sort_unstable_by_key(|c| c.get());
        member_header_cids.dedup();
        let exact_subgroups =
            sibling_assembly::group_indices_by_exact_residues(active_members, |idx| {
                ctx.cargo_chains[idx].residues.as_slice()
            });
        for (sub_rep_idx, sub_members) in exact_subgroups {
            let rep_residues = &ctx.cargo_chains[sub_rep_idx].residues;
            let mut pooled_hits = self.resolve_audit_p3d_novelty_hits(
                ctx.p3d,
                "",
                rep_residues,
                ctx.primary_clusters.hits_for_chain(sub_rep_idx),
                ctx.is_multimer,
            );
            let missing_cids: Vec<pvault_core::types::P3dChainId> = member_header_cids
                .iter()
                .copied()
                .filter(|cid| !pooled_hits.iter().any(|h| h.chain_id == cid.get()))
                .collect();
            if !missing_cids.is_empty() {
                let extra = ctx.p3d.evaluate_direct_template_candidates_with_3di(
                    rep_residues,
                    None,
                    &missing_cids,
                );
                merge_pooled_p3d_hits(&mut pooled_hits, extra);
            }
            for &m in &sub_members {
                record_unrebased_cargo_cov_query(unrebased_cargo_cov_query, m, &pooled_hits);
            }
            if let Some(core_span) = ctx.novelty_core_spans[sub_rep_idx] {
                rebase_structural_hits_cov_query_to_core_span(&mut pooled_hits, core_span);
            }
            for &m in sub_members.iter().skip(1) {
                hit_slots[m].clone_from(&pooled_hits);
            }
            hit_slots[sub_rep_idx] = pooled_hits;
        }
    }

    fn collect_audit_p3d_novelty_hits(
        self,
        prepared: &[PreparedChainState],
        partitions: &PreparedAuditPartitions,
        primary_clusters: &ChainClusterHitCsr,
        intent: ConstructCompartmentIntent,
        host: Option<pvault_core::biophysics::ExpressionHost>,
    ) -> (
        ChainStructuralHitCsr,
        std::collections::BTreeMap<(u32, pvault_core::types::P3dChainId), u8>,
    ) {
        let mut unrebased_cargo_cov_query = std::collections::BTreeMap::new();
        let Some(p3d) = self.structure_vault() else {
            return (ChainStructuralHitCsr::default(), unrebased_cargo_cov_query);
        };
        let n = prepared.len();
        let valid_protein_count = prepared.iter().filter(|p| p.is_valid_protein()).count();
        let is_multimer = valid_protein_count >= 2;
        let cargo_chains = partitions.cargo_chains.as_slice();
        let novelty_core_spans =
            resolve_cargo_novelty_target_core_spans(prepared, cargo_chains, intent, host);
        let multi_ctx = MultiCopyNoveltyHitsCtx {
            p3d,
            cargo_chains,
            primary_clusters,
            novelty_core_spans: &novelty_core_spans,
            is_multimer,
        };
        let cargo_partition = &partitions.partition.cargo_core_classes;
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
                self.populate_multi_copy_novelty_hits(
                    &multi_ctx,
                    &active_members,
                    &mut hit_slots,
                    &mut unrebased_cargo_cov_query,
                );
            } else {
                let rep_idx = active_members[0];
                let rep_chain = &cargo_chains[rep_idx];
                let q_id = rep_chain
                    .header
                    .split_ascii_whitespace()
                    .next()
                    .unwrap_or("query");
                let mut hits = self.resolve_audit_p3d_novelty_hits(
                    p3d,
                    q_id,
                    &rep_chain.residues,
                    primary_clusters.hits_for_chain(rep_idx),
                    is_multimer,
                );
                record_unrebased_cargo_cov_query(&mut unrebased_cargo_cov_query, rep_idx, &hits);
                if let Some(core_span) = novelty_core_spans[rep_idx] {
                    rebase_structural_hits_cov_query_to_core_span(&mut hits, core_span);
                }
                hit_slots[rep_idx] = hits;
            }
        }

        let mut per_chain_hits = ChainStructuralHitCsr::with_chain_capacity(n);
        for hits in hit_slots {
            per_chain_hits.push_chain_hits(hits);
        }
        if is_multimer {
            self.augment_multimer_hits_with_cluster_pdb_intersection(
                &multimer::MultimerClusterPdbAugmentInput {
                    p3d,
                    prepared,
                    chains: cargo_chains,
                    primary_clusters,
                    novelty_core_spans: &novelty_core_spans,
                },
                &mut per_chain_hits,
                &mut unrebased_cargo_cov_query,
            );
            self.backfill_multimer_shared_assembly_tm_scores(
                p3d,
                prepared,
                cargo_chains,
                primary_clusters,
                &mut per_chain_hits,
            );
            boost_shared_quaternary_template_hits(&mut per_chain_hits);
        }
        (per_chain_hits, unrebased_cargo_cov_query)
    }

    /// Selects up to `max_pdbs` multi-chain shared experimental PDB IDs ranked by chain count,
    /// summed query coverage, and best resolution.
    fn select_top_shared_multimer_pdb_ids(
        valid_indices: &[usize],
        per_chain_hits: &ChainStructuralHitCsr,
        max_pdbs: usize,
    ) -> std::collections::BTreeSet<[u8; 4]> {
        let mut pdb_stats: std::collections::BTreeMap<[u8; 4], (usize, u32, u16)> =
            std::collections::BTreeMap::new();
        for &c_idx in valid_indices {
            let mut per_pdb_best: std::collections::BTreeMap<[u8; 4], (u8, u16)> =
                std::collections::BTreeMap::new();
            for hit in per_chain_hits.hits_for_chain(c_idx) {
                let Some(pdb_id) = multimer::parse_experimental_pdb_id_4(
                    pvault_query::service::colabfold::hit_raw_accession_source(hit),
                    hit.chain_id,
                ) else {
                    continue;
                };
                let res_x100 = hit
                    .resolution_angstroms
                    .filter(|r| r.is_finite() && *r > 0.0)
                    .map_or(u16::MAX, |r| {
                        #[expect(
                            clippy::cast_possible_truncation,
                            clippy::cast_sign_loss,
                            reason = "positive finite resolution clamped to <= 650.0 A fits in u16 when scaled by 100"
                        )]
                        {
                            (r.min(650.0) * 100.0).round() as u16
                        }
                    });
                per_pdb_best
                    .entry(pdb_id)
                    .and_modify(|(best_cov, best_res)| {
                        *best_cov = (*best_cov).max(hit.cov_query);
                        *best_res = (*best_res).min(res_x100);
                    })
                    .or_insert((hit.cov_query, res_x100));
            }
            for (pdb_id, (cov, res_x100)) in per_pdb_best {
                pdb_stats
                    .entry(pdb_id)
                    .and_modify(|(cnt, sum_cov, best_res)| {
                        *cnt += 1;
                        *sum_cov = sum_cov.saturating_add(u32::from(cov));
                        *best_res = (*best_res).min(res_x100);
                    })
                    .or_insert((1, u32::from(cov), res_x100));
            }
        }
        let mut shared_pdbs: Vec<([u8; 4], usize, u32, u16)> = pdb_stats
            .into_iter()
            .filter(|(_, (cnt, _, _))| *cnt >= 2)
            .map(|(pdb_id, (cnt, sum_cov, best_res))| (pdb_id, cnt, sum_cov, best_res))
            .collect();
        shared_pdbs.sort_unstable_by(|a, b| {
            b.1.cmp(&a.1)
                .then_with(|| b.2.cmp(&a.2))
                .then_with(|| a.3.cmp(&b.3))
                .then_with(|| a.0.cmp(&b.0))
        });
        shared_pdbs.truncate(max_pdbs);
        shared_pdbs
            .into_iter()
            .map(|(pdb_id, _, _, _)| pdb_id)
            .collect()
    }

    /// Collects one bounded representative batch (`<= members.len()` hits per selected PDB) for
    /// each exact-sequence subgroup so redundant asymmetric-unit copies are not re-superposed.
    fn collect_pending_multimer_tm_subgroup(
        rep_idx: usize,
        members: Vec<usize>,
        cargo_chains: &[ParsedFastaChain],
        per_chain_hits: &ChainStructuralHitCsr,
        selected_pdbs: &std::collections::BTreeSet<[u8; 4]>,
    ) -> Option<PendingMultimerTmSubgroup> {
        let per_pdb_cap = members.len().max(1);
        let mut by_pdb: std::collections::BTreeMap<
            [u8; 4],
            Vec<pvault_storage::p3d::P3dStructuralSearchHitDto>,
        > = std::collections::BTreeMap::new();
        let mut seen_cids: std::collections::BTreeSet<u32> = std::collections::BTreeSet::new();
        let mut seed_hint_cids: Vec<pvault_core::types::P3dChainId> = Vec::new();
        for &m in &members {
            for hit in per_chain_hits.hits_for_chain(m) {
                if let Some(cid) = pvault_core::types::P3dChainId::new(hit.chain_id)
                    && !seed_hint_cids.contains(&cid)
                {
                    seed_hint_cids.push(cid);
                }
                if hit.tm_score.is_none()
                    && let Some(pdb_id) = multimer::parse_experimental_pdb_id_4(
                        pvault_query::service::colabfold::hit_raw_accession_source(hit),
                        hit.chain_id,
                    )
                    && selected_pdbs.contains(&pdb_id)
                    && seen_cids.insert(hit.chain_id)
                {
                    by_pdb.entry(pdb_id).or_default().push(hit.clone());
                }
            }
        }
        let mut batch: Vec<pvault_storage::p3d::P3dStructuralSearchHitDto> = Vec::new();
        for mut pdb_hits in by_pdb.into_values() {
            pdb_hits.sort_unstable_by(|a, b| {
                b.cov_query
                    .cmp(&a.cov_query)
                    .then_with(|| b.pct_id_1d.cmp(&a.pct_id_1d))
                    .then_with(|| b.alignment_score.cmp(&a.alignment_score))
                    .then_with(|| a.chain_id.cmp(&b.chain_id))
            });
            pdb_hits.truncate(per_pdb_cap);
            batch.extend(pdb_hits);
        }
        if batch.is_empty() {
            return None;
        }
        let q_id = cargo_chains[rep_idx]
            .header
            .split_ascii_whitespace()
            .next()
            .unwrap_or("query")
            .to_owned();
        Some(PendingMultimerTmSubgroup {
            rep_idx,
            members,
            q_id,
            seed_hint_cids,
            batch,
        })
    }

    /// Backfills authentic Kabsch `tm_score` onto the top `<= 16` multi-chain shared PDB
    /// assemblies across both `direct_cids` and cluster-PDB-intersection hits in a single
    /// flattened parallel pass (`INV-AUDIT-1-0-FREEZE-1`).
    fn backfill_multimer_shared_assembly_tm_scores(
        self,
        p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
        prepared: &[PreparedChainState],
        cargo_chains: &[ParsedFastaChain],
        primary_clusters: &ChainClusterHitCsr,
        per_chain_hits: &mut ChainStructuralHitCsr,
    ) {
        const MAX_MULTIMER_TM_BACKFILL_PDBS: usize = 16;
        #[derive(Copy, Clone)]
        struct BackfilledTm {
            tm_score: Option<f32>,
            rmsd: Option<f32>,
            fold_class: Option<pvault_3d::FoldSimilarityClass>,
            fold_prob: Option<f32>,
        }
        let valid_indices: Vec<usize> = (0..cargo_chains.len())
            .filter(|&i| prepared[i].is_full_protein() && !cargo_chains[i].residues.is_empty())
            .collect();
        if valid_indices.len() < 2 {
            return;
        }
        let selected_pdbs = Self::select_top_shared_multimer_pdb_ids(
            &valid_indices,
            per_chain_hits,
            MAX_MULTIMER_TM_BACKFILL_PDBS,
        );
        if selected_pdbs.is_empty() {
            return;
        }

        let exact_subgroups =
            sibling_assembly::group_indices_by_exact_residues(&valid_indices, |idx| {
                cargo_chains[idx].residues.as_slice()
            });
        let mut pending: Vec<PendingMultimerTmSubgroup> = Vec::with_capacity(exact_subgroups.len());
        for (rep_idx, members) in exact_subgroups {
            if let Some(subgroup) = Self::collect_pending_multimer_tm_subgroup(
                rep_idx,
                members,
                cargo_chains,
                per_chain_hits,
                &selected_pdbs,
            ) {
                pending.push(subgroup);
            }
        }
        if pending.is_empty() {
            return;
        }
        let mut reqs: Vec<pvault_query::service::colabfold::AuditTmBackfillChain<'_>> = pending
            .iter_mut()
            .map(|p| pvault_query::service::colabfold::AuditTmBackfillChain {
                q_id: &p.q_id,
                query_residues: &cargo_chains[p.rep_idx].residues,
                matched_clusters: primary_clusters.hits_for_chain(p.rep_idx),
                seed_hint_cids: &p.seed_hint_cids,
                hits: &mut p.batch,
            })
            .collect();
        self.backfill_audit_chains_kabsch_tm_scores(p3d, &mut reqs);
        for subgroup in pending {
            let computed: std::collections::BTreeMap<u32, BackfilledTm> = subgroup
                .batch
                .into_iter()
                .filter(|h| h.tm_score.is_some())
                .map(|h| {
                    (
                        h.chain_id,
                        BackfilledTm {
                            tm_score: h.tm_score,
                            rmsd: h.superposed_rmsd_angstroms,
                            fold_class: h.fold_similarity_class,
                            fold_prob: h.fold_probability,
                        },
                    )
                })
                .collect();
            if computed.is_empty() {
                continue;
            }
            for &m in &subgroup.members {
                for hit in per_chain_hits.hits_for_chain_mut(m) {
                    if hit.tm_score.is_none()
                        && let Some(&bf) = computed.get(&hit.chain_id)
                    {
                        hit.tm_score = bf.tm_score;
                        hit.superposed_rmsd_angstroms = bf.rmsd;
                        hit.fold_similarity_class = bf.fold_class;
                        hit.fold_probability = bf.fold_prob;
                    }
                }
            }
        }
    }

    fn compute_audit_multimer_pairing(
        self,
        chains: &[ParsedFastaChain],
        prepared: &[PreparedChainState],
        full_cargo_partition: &SequenceEquivalencePartition,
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
            if full_cargo_partition.is_pure_homomer() {
                return None;
            }
            full_cargo_partition.unique_rep_indices.clone()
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

    fn search_unique_rep_clusters(
        self,
        input: &AuditCoreRequest<'_>,
        valid_indices: &[usize],
        valid_partition: &SequenceEquivalencePartition,
    ) -> Option<(Vec<usize>, search_seed::ChainAuditSearchOutcome)> {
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
                &[],
                ClusterPin::None,
                None,
                input.query.pass_mode,
                input.query.candidate_seqs,
            )
            .ok()?;
        Some((rep_orig_indices, rep_outcome))
    }

    fn resolve_mixed_stoichiometry_reduced_clusters_pairing(
        self,
        input: &AuditCoreRequest<'_>,
        eval_chains: &[ParsedFastaChain],
        valid_indices: &[usize],
        valid_partition: &SequenceEquivalencePartition,
        shared_pdb_assemblies: &[SharedPdbAssemblyDto],
    ) -> Option<MultimerPairingWithTaxa> {
        let (rep_orig_indices, rep_outcome) =
            self.search_unique_rep_clusters(input, valid_indices, valid_partition)?;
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
        // Count and collect taxa strictly from complete M-of-M rows so partial `pairgreedy`
        // subcomplex rows never fabricate full-complex paired counts or pollute absent chains'
        // backup-ortholog taxon sets (`INV-CF-AUDIT-COMPLETE-VS-GREEDY-8`).
        let mut paired_tax_ids = Vec::with_capacity(p_msa.slab.rows.len());
        for (row_idx, row) in p_msa.slab.rows.iter().enumerate() {
            if p_msa.slab.is_complete_row(row_idx) {
                paired_tax_ids.push(row.tax_id);
            }
        }
        paired_tax_ids.sort_unstable();
        paired_tax_ids.dedup();
        let (paired_species_count, operon_pair_count) =
            self.count_paired_and_operon_rows(Some(p_msa));
        let total_chains = u8::try_from(unique_count.max(1)).unwrap_or(u8::MAX);
        let max_subset_chains_paired = if paired_species_count > 0 {
            total_chains
        } else {
            p_msa
                .slab
                .max_unique_chains_paired(&p_msa.chain_unique_seq_indices)
                .min(total_chains)
        };
        MultimerPairingWithTaxa {
            summary: MultimerPairingSummary {
                paired_species_count,
                operon_pair_count,
                max_subset_chains_paired,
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
        if let Some((rep_orig_indices, rep_outcome)) =
            self.search_unique_rep_clusters(input, ctx.valid_indices, ctx.valid_partition)
        {
            let per_unique_hits: Vec<_> = (0..rep_orig_indices.len())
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
        full_cargo_partition: &SequenceEquivalencePartition,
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
                    full_cargo_partition,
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

/// Closed 1-byte single-authority summary of severe globular domain truncation and primary
/// template length provenance on [`ChainEvaluatedSummary`] (`INV-W11-CLEAVED-PDB-GUARD-4`).
///
/// Driven strictly by [`chain_eval::DomainCompleteness::is_severe_globular_truncation`] so
/// `TRUNCATED_GLOBULAR_DOMAIN`, `evidence_coverage.structure_3d: Partial`, and
/// `reconcile_post_stage2_novelty` share one SSOT predicate, and makes
/// `InteriorSseDeletion + CleavedOrSplitFragment` unrepresentable at compile time.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum SevereGlobularTruncationSummary {
    /// No severe globular domain truncation (`!domain_completeness.is_severe_globular_truncation()`).
    #[default]
    None = 1,
    /// Internal SSE deletion on an otherwise full-length fold; high `cov_target >= 85%` on an
    /// intact crystal NEVER implies a cleaved/split PDB template.
    InteriorSseDeletion = 2,
    /// Severe length-shortening truncation (`TruncatedPdom` or `TruncatedTemplateFallback`) whose
    /// Stage-3 primary template is a full-length reference.
    LengthShortenedFullLengthTemplate = 3,
    /// Severe length-shortening truncation (`TruncatedPdom`) whose Stage-3 primary template is
    /// itself a cleaved/split fragment (`cov_target >= 85%` or `polymer_len < family_p50_aa`).
    LengthShortenedCleavedTemplate = 4,
}

const _: () = assert!(core::mem::size_of::<SevereGlobularTruncationSummary>() == 1);
const _: () = assert!(core::mem::size_of::<Option<SevereGlobularTruncationSummary>>() == 1);

impl SevereGlobularTruncationSummary {
    #[inline]
    #[must_use]
    pub(crate) const fn is_severe(self) -> bool {
        !matches!(self, Self::None)
    }
}

/// Typed Stage 3→4 per-chain evaluation summary constructed directly from frozen Stage 1/2/3
/// producer state so [`AuditSvc::finalize_complex_level_evaluation`] never reads fields back off
/// serialized wire `&[ChainViabilityDto]` (`RW-9`, `INV-W0-2`, `INV-W4-3`,
/// `INV-AUDIT-WRITEONLY-SINK-1`).
/// Closed 1-byte reason for post-Stage-2 `AlreadySolved` novelty downgrade
/// (`INV-W14B-PARENT-3D-ANCHOR-SSOT-1`, `INV-W14B-HOST-LEADER-NO-CLEAVE-4`,
/// `INV-W15A-EXACT-100-SOLVED-3`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum AlreadySolvedDowngradeReason {
    MutatedExplicitParent = 1,
    HostIncompatibleLeader = 2,
    AmbiguousResidues = 3,
}

const _: () = assert!(core::mem::size_of::<AlreadySolvedDowngradeReason>() == 1);
const _: () = assert!(core::mem::size_of::<Option<AlreadySolvedDowngradeReason>>() == 1);

/// Typed per-chain marker carried when pre-novelty optimistically stripped a predicted SP that
/// Stage 1 subsequently withheld (`cleavage_mechanism != EndogenousSignalPeptidase`;
/// `INV-W14B-MTP-ABSTENTION-AND-COVERAGE-PARITY-5`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct WithheldOptimisticSpReconcile {
    /// Populated strictly when `primary_template_source.is_some_and(StructureSource::is_experimental)`.
    pub(crate) primary_exp_surface_cov_pct: Option<u8>,
}

/// Cohesive per-chain post-Stage-2 novelty reconciliation state carried on
/// [`ChainEvaluatedSummary`] without adding scalar `bool` fields (`INV-W14B-PARENT-3D-ANCHOR-SSOT-1`,
/// `INV-W14B-HOST-LEADER-NO-CLEAVE-4`, `INV-W14B-MTP-ABSTENTION-AND-COVERAGE-PARITY-5`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct ChainNoveltyReconcileState {
    pub(crate) downgrade_reason: Option<AlreadySolvedDowngradeReason>,
    pub(crate) withheld_optimistic_sp: Option<WithheldOptimisticSpReconcile>,
}

/// Decoupled truncated-Pfam label separating severe `< 50%` severed-fragment novelty suppression
/// from `50%..79%` severe-truncation display labels (`INV-F1-SEVERED-PFAM-LABEL-2`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum TruncatedPfamLabel {
    /// `< 50%` of `max(family_p50_aa, canon_len_aa)`: drives BOTH `TRUNCATED_GLOBULAR_DOMAIN`
    /// display and `NovelMonomer` suppression in `multimer/complex_novelty.rs`.
    SevereBelowHalf(String),
    /// `>= 50%` while `is_severe_globular_truncation()` holds: drives `TRUNCATED_GLOBULAR_DOMAIN`
    /// display label only without emitting a false `"< 50%"` novelty suppression.
    SevereAboveHalf(String),
}

impl TruncatedPfamLabel {
    #[inline]
    #[must_use]
    pub(crate) fn display_label(&self) -> &str {
        match self {
            Self::SevereBelowHalf(s) | Self::SevereAboveHalf(s) => s.as_str(),
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn below_half_label(&self) -> Option<&str> {
        match self {
            Self::SevereBelowHalf(s) => Some(s.as_str()),
            Self::SevereAboveHalf(_) => None,
        }
    }
}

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
    pub(crate) primary_template_p3d_chain_id: Option<pvault_core::types::P3dChainId>,
    pub(crate) severe_globular_truncation: SevereGlobularTruncationSummary,
    pub(crate) has_excised_active_site_or_disulfide: bool,
    pub(crate) novelty_reconcile: ChainNoveltyReconcileState,
    pub(crate) truncated_pfam_label: Option<TruncatedPfamLabel>,
    pub(crate) composite_pdb_domain_count: u8,
    pub(crate) composite_pdb_coverage_pct: u8,
    pub(crate) compartment_hints: Vec<String>,
    pub(crate) oxidizing_3d_disulfides: Option<u16>,
    pub(crate) disulfide_redox: chain_eval::outcomes::DisulfideRedoxAuthority,
    pub(crate) cofactors: Vec<dto::CofactorAnnotationDto>,
    pub(crate) buffer_audit: Option<pvault_core::biophysics::IsoelectricBufferAuditDto>,
    pub(crate) buffer_ionizable_ambiguous: pvault_core::biophysics::IonizableAmbiguousMask,
    pub(crate) covalent_charge_input: Option<pvault_core::biophysics::CovalentChainChargeInput>,
    pub(crate) membrane_zero_tm_policy: chain_eval::MembraneZeroTmPolicy,
    /// Authoritative topology predictor source (`Pvtopo01V3` vs `SignalpHmm`) threaded into
    /// deferred multimer `NO_TM_IN_MEMBRANE_INTENT` diagnostics (`INV-W1-PVTOPO-TM-AUTHORITY-3`).
    pub(crate) topology_predictor_source: pvault_core::biophysics::NtermEvidenceSource,
    pub(crate) interchain_disulfide_cys_count: u16,
    pub(crate) template_caveats: Vec<audit_ledger::TemplateCaveatKind>,
    pub(crate) cofactor_audit_state: diagnostics::multimer::ChainCofactorAuditState,
}

/// Typed Stage 4–5 view separating canonical evaluated chains from identical duplicate copies,
/// retiring ad-hoc `identical_to_chain_id.is_some()` skips across `diagnostics/`.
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
            primary_template_p3d_chain_id: self.primary_template_p3d_chain_id,
            severe_globular_truncation: self.severe_globular_truncation,
            has_excised_active_site_or_disulfide: self.has_excised_active_site_or_disulfide,
            novelty_reconcile: self.novelty_reconcile,
            truncated_pfam_label: self.truncated_pfam_label.clone(),
            composite_pdb_domain_count: self.composite_pdb_domain_count,
            composite_pdb_coverage_pct: self.composite_pdb_coverage_pct,
            compartment_hints: self.compartment_hints.clone(),
            oxidizing_3d_disulfides: self.oxidizing_3d_disulfides,
            disulfide_redox: self.disulfide_redox,
            cofactors: self.cofactors.clone(),
            buffer_audit: self.buffer_audit,
            buffer_ionizable_ambiguous: self.buffer_ionizable_ambiguous,
            covalent_charge_input: self.covalent_charge_input,
            membrane_zero_tm_policy: self.membrane_zero_tm_policy,
            topology_predictor_source: self.topology_predictor_source,
            interchain_disulfide_cys_count: self.interchain_disulfide_cys_count,
            template_caveats: self.template_caveats.clone(),
            cofactor_audit_state: self.cofactor_audit_state,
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
            primary_template_p3d_chain_id: None,
            severe_globular_truncation: SevereGlobularTruncationSummary::None,
            has_excised_active_site_or_disulfide: false,
            novelty_reconcile: ChainNoveltyReconcileState::default(),
            truncated_pfam_label: None,
            composite_pdb_domain_count: 0,
            composite_pdb_coverage_pct: 0,
            compartment_hints: Vec::new(),
            oxidizing_3d_disulfides: None,
            disulfide_redox: chain_eval::outcomes::DisulfideRedoxAuthority::No3dSurface,
            cofactors: Vec::new(),
            buffer_audit: None,
            buffer_ionizable_ambiguous: pvault_core::biophysics::IonizableAmbiguousMask::EMPTY,
            covalent_charge_input: None,
            membrane_zero_tm_policy: chain_eval::MembraneZeroTmPolicy::ConflictSwitchToCytosolic,
            topology_predictor_source: pvault_core::biophysics::NtermEvidenceSource::SignalpHmm,
            interchain_disulfide_cys_count: 0,
            template_caveats: Vec::new(),
            cofactor_audit_state: diagnostics::multimer::ChainCofactorAuditState::default(),
        }
    }
}

struct ComplexEvalInputs<'a> {
    audit: &'a AuditCoreRequest<'a>,
    vault_depth: VaultDepthClass,
    valid_subset: &'a ValidProteinSubsetSummary,
    full_partition: &'a SequenceEquivalencePartition,
    expressed_partition: &'a SequenceEquivalencePartition,
    covalent_disulfide_edges: &'a [(usize, usize)],
    effective_paired_counts: Option<MultimerPairingSummary>,
    chain_summaries: &'a [ChainEvaluatedSummary],
}

struct ComplexEvalOutcome {
    pairing_eval: multimer::ComplexPairingEvaluation,
    cofactors: Vec<dto::CofactorAnnotationDto>,
    buffer_eval: diagnostics::multimer::ComplexBufferEvalOutcome,
}

impl<S: VaultStorage> AuditSvc<'_, S> {
    fn finalize_complex_level_evaluation(
        self,
        ctx: &ComplexEvalInputs<'_>,
        novelty_eval: &mut multimer::PdbNoveltyEvaluation,
        raw_sink: &mut DiagnosticSink,
    ) -> ComplexEvalOutcome {
        if ctx.valid_subset.valid_indices.is_empty() {
            return ComplexEvalOutcome {
                pairing_eval: multimer::ComplexPairingEvaluation {
                    compartment_conflict: false,
                    compartment_summary: String::new(),
                    paired_species_count: 0,
                    operon_pair_count: 0,
                    diag_outcome: multimer::ComplexPairingDiagOutcome::MonomerSkipped,
                },
                cofactors: Vec::new(),
                buffer_eval: diagnostics::multimer::ComplexBufferEvalOutcome::default(),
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
        diagnostics::multimer::emit_complex_membrane_intent_diagnostics(
            valid_summaries,
            ctx.valid_subset.stoichiometry,
            &novelty_eval.shared_pdb_assemblies,
            policy,
            raw_sink,
        );
        let buffer_eval = diagnostics::multimer::emit_complex_isoelectric_and_buffer_diagnostics(
            &diagnostics::multimer::ComplexBufferEvalInput {
                chain_summaries: ctx.chain_summaries,
                valid_indices: &ctx.valid_subset.valid_indices,
                stoichiometry: ctx.valid_subset.stoichiometry,
                cargo_core_classes: ctx.full_partition,
                expressed_identity_classes: ctx.expressed_partition,
                covalent_disulfide_edges: ctx.covalent_disulfide_edges,
                intent: policy.intent,
            },
            raw_sink,
        );
        let pairing_ctx = MultimerPairingContext {
            vault_name: ctx.audit.query.vault_name,
            vault_depth: ctx.vault_depth,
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
        diagnostics::multimer::emit_complex_pairing_diagnostic(&pairing_eval, raw_sink);
        let cofactors = Self::collect_complex_cofactors_aggregated(valid_summaries);
        let chain_cofactor_states: Vec<(u32, diagnostics::multimer::ChainCofactorAuditState)> =
            valid_summaries
                .iter()
                .filter_map(|s| match s.as_evaluated_ref() {
                    EvaluatedChainRef::Unique(u) => Some((u.chain_id, u.cofactor_audit_state)),
                    EvaluatedChainRef::IdenticalCopy => None,
                })
                .collect();
        diagnostics::multimer::emit_complex_cofactor_diagnostics(
            &cofactors,
            &chain_cofactor_states,
            raw_sink,
        );
        multimer::reconcile_post_stage2_novelty(
            ctx.valid_subset.stoichiometry,
            valid_summaries,
            novelty_eval,
        );
        diagnostics::multimer::emit_pdb_novelty_and_assembly_diagnostics(novelty_eval, raw_sink);
        ComplexEvalOutcome {
            pairing_eval,
            cofactors,
            buffer_eval,
        }
    }

    fn finalize_optional_primary_batch_and_dms(
        self,
        input: &AuditCoreRequest<'_>,
        vault_depth: VaultDepthClass,
        primary_hoisted: Option<&HoistedClusterEpistasisTable>,
        primary_cofactor_pocket_mask: Option<&[bool]>,
        primary_chain: Option<&ChainViabilityDto>,
        primary_vep_handoff: Option<&mut chain_eval::pvvep::PrimaryChainVepHandoff>,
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
        let batch_site_track = primary_vep_handoff.as_deref().and_then(|handoff| {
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
                let s0 = p.cargo_offset_in_expressed();
                let e0 = s0.saturating_add(batch_ref.len());
                if e0 <= track.entries.len() {
                    return Some(track.slice_range(s0, e0));
                }
            }
            None
        });
        self.evaluate_optional_batch_and_dms_with_cofactor_locks(
            BatchDmsResidues {
                batch_ref: explicit_primary_cargo,
                expressed_batch_ref: expressed_primary_ref,
                dms_frame,
                parent_folded_core_cargo_span,
                site_track: batch_site_track.as_ref(),
                invalid_entry_indices: input.invalid_entry_indices,
                explicit_pin_mismatch: input.explicit_pin_mismatch,
                explicit_edits: input.explicit_batch_edits,
            },
            primary_hoisted,
            primary_chain,
            input.query,
            vault_depth,
            chain_eval::BatchDmsVepInput {
                model: self.vep_model(),
                handoff: primary_vep_handoff,
                cargo_cofactor_pocket_mask,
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
        chain_eval::spine::PrecomputedChainSpines,
    ) {
        let novelty_core_spans = resolve_cargo_novelty_target_core_spans(
            input.prepared,
            cargo_chains,
            input.query.intent,
            input.query.host,
        );
        let mut unrebased_cargo_cov_query =
            input.unrebased_cargo_cov_query.cloned().unwrap_or_else(|| {
                let mut seeded = std::collections::BTreeMap::new();
                for idx in 0..input.per_chain_hits.num_chains() {
                    record_unrebased_cargo_cov_query(
                        &mut seeded,
                        idx,
                        input.per_chain_hits.hits_for_chain(idx),
                    );
                }
                seeded
            });
        let parent_anchored_targets: Vec<Option<chain_eval::frames::ParentAnchoredTemplateTarget>> =
            cargo_chains
                .iter()
                .enumerate()
                .map(|(idx, cargo_chain)| {
                    if !input
                        .prepared
                        .get(idx)
                        .is_some_and(PreparedChainState::is_full_protein)
                    {
                        return None;
                    }
                    let explicit_parent = input.resolved_parents.get(idx).and_then(Option::as_ref);
                    chain_eval::frames::build_parent_anchored_template_target(
                        input.seeded_from_parent,
                        cargo_chain,
                        explicit_parent,
                    )
                })
                .collect();
        let rebased_input_hits: std::borrow::Cow<'_, ChainStructuralHitCsr> =
            rebase_csr_hits_cov_query_for_core_spans(input.per_chain_hits, &novelty_core_spans);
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
            per_chain_hits: rebased_input_hits.as_ref(),
            cluster_pin: input.cluster_pin,
            parent_anchored_targets: &parent_anchored_targets,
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
                &multimer::NoveltyCatalogUnionInput {
                    p3d,
                    tax_opt: active_tax,
                    prepared: input.prepared,
                    cargo_chains,
                    catalog: &template_catalog,
                    per_chain_hits: rebased_input_hits.as_ref(),
                    novelty_core_spans: &novelty_core_spans,
                },
                &mut unrebased_cargo_cov_query,
            ) {
            std::borrow::Cow::Owned(merged)
        } else {
            rebased_input_hits
        };

        // INV-3 & INV-AUDIT-SHORT-CIRCUIT-5: Stage-5 PDB novelty runs BEFORE spine masking over
        // strictly valid protein chains while preserving original 1-based `chain_id` indices.
        let mut novelty_eval = Self::evaluate_stage5_pdb_novelty_for_valid_chains(
            cargo_chains,
            effective_hits.as_ref(),
            self.structure_vault().map(std::sync::Arc::as_ref),
            active_tax,
            input.prepared,
        );
        novelty_eval.unrebased_cargo_cov_query = unrebased_cargo_cov_query;
        let chain_spines = self.precompute_chain_spines(
            &AssemblyInterfaceMaskInput {
                prepared: input.prepared,
                novelty_status: novelty_eval.novelty_status,
                shared_pdb_assemblies: &novelty_eval.shared_pdb_assemblies,
                resolved_assembly_chains: &novelty_eval.resolved_assembly_chains,
                partition: cargo_partition,
                per_chain_hits: effective_hits.as_ref(),
                template_catalog: Some(&template_catalog),
                pass1_reuse_provenance: input.pass1_reuse_provenance,
                parent_anchored_targets: &parent_anchored_targets,
                novelty_core_spans: &novelty_core_spans,
            },
            input.primary_clusters,
            input.exact_member_anchors,
            input.cluster_pin,
        );
        (novelty_eval, chain_spines)
    }

    pub(crate) fn build_construct_audit_report_core(
        self,
        input: &AuditCoreRequest<'_>,
    ) -> anyhow::Result<ConstructAuditReportDto> {
        let mut raw_sink = DiagnosticSink::new();
        let mut chains = Vec::with_capacity(input.prepared.len());
        let mut chain_summaries = Vec::with_capacity(input.prepared.len());
        let mut primary_hoisted: Option<HoistedClusterEpistasisTable> = None;
        let mut primary_vep_handoff: Option<chain_eval::pvvep::PrimaryChainVepHandoff> = None;

        let vault_depth = self.classify_vault_depth(input.query.vault_name);
        let owned_partitions = input
            .precomputed_partitions
            .is_none()
            .then(|| PreparedAuditPartitions::from_prepared(input.prepared));
        let partitions = input
            .precomputed_partitions
            .or(owned_partitions.as_ref())
            .ok_or_else(|| anyhow::anyhow!("audit partitions missing"))?;
        let cargo_classes = &partitions.partition.cargo_core_classes;
        let expressed_classes = &partitions.partition.expressed_identity_classes;
        let valid_subset = ValidProteinSubsetSummary::from_prepared(input.prepared, cargo_classes);

        let (mut novelty_eval, precomputed_spines) =
            self.resolve_catalog_novelty_and_spines(input, &partitions.cargo_chains, cargo_classes);
        let chain_spines = precomputed_spines.spines;
        let covalent_disulfide_edges = precomputed_spines.covalent_disulfide_edges;
        let effective_paired_counts = self.resolve_effective_pairing_and_taxa(
            input,
            &partitions.cargo_chains,
            cargo_classes,
            &valid_subset.valid_indices,
            valid_subset.partition(cargo_classes),
            &novelty_eval.shared_pdb_assemblies,
        );
        let primary_cofactor_pocket_mask = self.evaluate_all_audit_chains(
            input,
            &AuditChainsEvalContext {
                partition: expressed_classes,
                cargo_partition: cargo_classes,
                chain_spines: &chain_spines,
                stoichiometry: valid_subset.stoichiometry,
                vault_depth,
            },
            &mut AuditChainsEvalOutputs {
                chains: &mut chains,
                chain_summaries: &mut chain_summaries,
                raw_sink: &mut raw_sink,
                primary_hoisted: &mut primary_hoisted,
                primary_vep_handoff: &mut primary_vep_handoff,
            },
        );

        let complex_eval = self.finalize_complex_level_evaluation(
            &ComplexEvalInputs {
                audit: input,
                vault_depth,
                valid_subset: &valid_subset,
                full_partition: cargo_classes,
                expressed_partition: expressed_classes,
                covalent_disulfide_edges: &covalent_disulfide_edges,
                effective_paired_counts,
                chain_summaries: &chain_summaries,
            },
            &mut novelty_eval,
            &mut raw_sink,
        );
        clear_covalent_member_precipitation_flags(
            &mut chains,
            &complex_eval
                .buffer_eval
                .clear_precipitation_flag_rep_indices,
        );

        let batch_dms = self.finalize_optional_primary_batch_and_dms(
            input,
            vault_depth,
            primary_hoisted.as_ref(),
            primary_cofactor_pocket_mask.as_deref(),
            chains.first(),
            primary_vep_handoff.as_mut(),
        )?;
        let assembly = NormalizedReportAssembly::from_eval_stages(
            input,
            self.structure_vault().map(std::sync::Arc::as_ref),
            novelty_eval,
            complex_eval,
            (chains, &chain_summaries, raw_sink),
        );
        Ok(finalize_diagnostics_and_assemble_report(
            input,
            self.topo_model(),
            batch_dms,
            assembly,
        ))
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
pub(crate) struct AuditChainsEvalOutputs<'a> {
    pub(crate) chains: &'a mut Vec<ChainViabilityDto>,
    pub(crate) chain_summaries: &'a mut Vec<ChainEvaluatedSummary>,
    pub(crate) raw_sink: &'a mut DiagnosticSink,
    pub(crate) primary_hoisted: &'a mut Option<HoistedClusterEpistasisTable>,
    pub(crate) primary_vep_handoff: &'a mut Option<chain_eval::pvvep::PrimaryChainVepHandoff>,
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
        vep_status: &'b pvault_query::service::VepRuntimeStatus,
        topo_status: &'b pvault_query::service::TopoRuntimeStatus,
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
            vault_depth: eval_ctx.vault_depth,
            expressed_chain: &rep_valid.expressed_chain,
            coord_map: &rep_valid.coord_map,
            chain: &rep_valid.eval_chain,
            search_cargo_residues: &rep_valid.cargo_chain.residues,
            builtin_fusion: rep_valid.builtin_fusion,
            n_p1_prime_scar: rep_valid.n_p1_prime_scar,
            conserved_cterm_epea_cache: rep_valid.conserved_cterm_epea_cache,
            cluster_hits: input.primary_clusters.hits_for_chain(rep_idx),
            exact_member_anchor: input.exact_member_anchors.get(rep_idx).copied().flatten(),
            pass1_reuse_provenance: input
                .pass1_reuse_provenance
                .get(rep_idx)
                .copied()
                .unwrap_or(search_seed::Stage1Pass1ReuseProvenance::Ineligible),
            explicit_parent: input.resolved_parents.get(rep_idx).and_then(Option::as_ref),
            bundle_opt: input
                .primary_bundles
                .get(rep_idx)
                .map(std::sync::Arc::as_ref),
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
            vep_status,
            topo_status,
        }
    }

    fn evaluate_single_audit_class(
        self,
        input: &AuditCoreRequest<'_>,
        eval_ctx: &AuditChainsEvalContext<'_>,
        class: &SubunitEquivalenceClass,
    ) -> EvaluatedAuditClassOutcome {
        let rep_idx = class.rep_idx;
        let (chain_kind, rep_valid) = match &input.prepared[rep_idx] {
            PreparedChainState::ShortCircuited { .. } => {
                return EvaluatedAuditClassOutcome::ShortCircuited;
            }
            PreparedChainState::ShortPeptide1d(v) => {
                (EvaluatedChainKind::ShortPeptide1d, v.as_ref())
            }
            PreparedChainState::FullProtein(v) => (EvaluatedChainKind::FullProtein, v.as_ref()),
        };

        let single_input = Self::build_single_chain_audit_input(
            self.vep_status(),
            self.topo_status(),
            input,
            eval_ctx,
            class,
            chain_kind,
            rep_valid,
        );
        let chain_eval::SingleChainAuditOutput {
            dto: rep_dto,
            summary: rep_summary,
            diagnostics: rep_diags,
            hoisted: hoisted_opt,
            expressed_cofactor_pocket_mask,
            vep_cache,
            primary_3d,
            primary_cluster_id,
            pinned_seq_id,
            site_track,
            layer2_ctx,
        } = self.evaluate_single_chain_audit(&single_input);
        let primary_carry = if rep_idx == 0 {
            Some(Box::new(PrimaryChainEvalCarry {
                hoisted: hoisted_opt.map(|(_, _, h)| h),
                vep_handoff: chain_eval::pvvep::PrimaryChainVepHandoff {
                    vep_cache,
                    primary_3d,
                    primary_cluster_id,
                    pinned_seq_id,
                    cargo_residues: rep_valid.cargo_chain.residues.clone(),
                    site_track,
                    layer2_ctx,
                },
                expressed_cofactor_pocket_mask,
            }))
        } else {
            // INV-6: Drop non-primary heavy buffers inside the Rayon worker closure before
            // returning so collected multi-chain heap stays bounded at O(1 VEP cache + K DTOs).
            drop((
                hoisted_opt,
                vep_cache,
                primary_3d,
                site_track,
                layer2_ctx,
                expressed_cofactor_pocket_mask,
            ));
            None
        };
        EvaluatedAuditClassOutcome::Evaluated(Box::new(EvaluatedAuditClassData {
            rep_dto,
            rep_summary,
            rep_diags,
            primary_carry,
        }))
    }

    /// Evaluates every expressed-sequence equivalence class in `eval_ctx.partition` ONCE on its
    /// canonical representative (in parallel via Rayon when `classes.len() > 1`, draining in
    /// deterministic class-index order for bit-identical parity; `INV-6`) and projects the
    /// resulting [`ChainViabilityDto`] and [`ChainEvaluatedSummary`] bit-identically onto every
    /// duplicate copy (`INV-SEAM-5`, `INV-AUDIT-CHAIN-OUTCOME-TYPESTATE-2`), eliminating post-hoc
    /// `spines_share_3d_eval_state` heuristics and making short-circuited Stage 2–4 entry
    /// unrepresentable at compile time.
    fn evaluate_all_audit_chains(
        self,
        input: &AuditCoreRequest<'_>,
        eval_ctx: &AuditChainsEvalContext<'_>,
        out: &mut AuditChainsEvalOutputs<'_>,
    ) -> Option<Vec<bool>> {
        let n = input.prepared.len();
        let mut chain_slots: Vec<Option<ChainViabilityDto>> = vec![None; n];
        let mut summary_slots: Vec<Option<ChainEvaluatedSummary>> = vec![None; n];
        let mut primary_cofactor_pocket_mask: Option<Vec<bool>> = None;

        let classes = eval_ctx.partition.classes();
        let outcomes: Vec<EvaluatedAuditClassOutcome> = if classes.len() > 1 {
            use rayon::prelude::*;
            #[cfg(test)]
            let forced_gemme = chain_eval::forced_full_gemme_counter_snapshot();
            classes
                .par_iter()
                .map(|class| {
                    #[cfg(test)]
                    {
                        chain_eval::with_forced_full_gemme_counter(forced_gemme.clone(), || {
                            self.evaluate_single_audit_class(input, eval_ctx, class)
                        })
                    }
                    #[cfg(not(test))]
                    {
                        self.evaluate_single_audit_class(input, eval_ctx, class)
                    }
                })
                .collect()
        } else {
            classes
                .iter()
                .map(|class| self.evaluate_single_audit_class(input, eval_ctx, class))
                .collect()
        };

        for (class, outcome) in classes.iter().zip(outcomes) {
            match outcome {
                EvaluatedAuditClassOutcome::ShortCircuited => {
                    if let PreparedChainState::ShortCircuited {
                        expressed_chain,
                        reason,
                    } = &input.prepared[class.rep_idx]
                    {
                        Self::populate_short_circuit_class_slots(
                            input.prepared,
                            class,
                            expressed_chain,
                            *reason,
                            &mut chain_slots,
                            &mut summary_slots,
                        );
                    }
                }
                EvaluatedAuditClassOutcome::Evaluated(data) => {
                    let EvaluatedAuditClassData {
                        rep_dto,
                        rep_summary,
                        rep_diags,
                        primary_carry,
                    } = *data;
                    if let Some(carry) = primary_carry {
                        if let Some(h_table) = carry.hoisted {
                            *out.primary_hoisted = Some(h_table);
                        }
                        *out.primary_vep_handoff = Some(carry.vep_handoff);
                        primary_cofactor_pocket_mask = carry.expressed_cofactor_pocket_mask;
                    }
                    out.raw_sink.extend_from_sink(rep_diags);
                    populate_evaluated_class_slots(
                        &mut EvaluatedClassSlotTargets {
                            prepared: input.prepared,
                            chain_slots: &mut chain_slots,
                            summary_slots: &mut summary_slots,
                        },
                        class,
                        rep_dto,
                        rep_summary,
                    );
                }
            }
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

struct PrimaryChainEvalCarry {
    hoisted: Option<HoistedClusterEpistasisTable>,
    vep_handoff: chain_eval::pvvep::PrimaryChainVepHandoff,
    expressed_cofactor_pocket_mask: Option<Vec<bool>>,
}

struct EvaluatedAuditClassData {
    rep_dto: ChainViabilityDto,
    rep_summary: ChainEvaluatedSummary,
    rep_diags: DiagnosticSink,
    primary_carry: Option<Box<PrimaryChainEvalCarry>>,
}

enum EvaluatedAuditClassOutcome {
    ShortCircuited,
    Evaluated(Box<EvaluatedAuditClassData>),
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
pub(crate) struct PreparedAuditPartitions {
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
    pub(crate) vault_depth: VaultDepthClass,
}

/// Owned Stage-1 chain preparation, search, novelty-hit, and multimer-pairing state passed into
/// [`AuditSvc::build_construct_audit_report_core`].
struct PreparedStage1SearchState {
    prepared: Vec<PreparedChainState>,
    partitions: PreparedAuditPartitions,
    resolved_parents: Vec<Option<ResolvedParentChain>>,
    search_outcome: search_seed::ChainAuditSearchOutcome,
    effective_cluster_pin: ClusterPin,
    explicit_pin_mismatch: Option<search_seed::ExplicitClusterPinMismatch>,
    per_chain_hits: ChainStructuralHitCsr,
    unrebased_cargo_cov_query:
        std::collections::BTreeMap<(u32, pvault_core::types::P3dChainId), u8>,
    paired_with_taxa: Option<MultimerPairingWithTaxa>,
}

/// Resolves the post-SP mature target-core span (`1-based` inclusive inside `cargo_chain`) via
/// the exact Stage-2 `resolve_cleavage_bounds_with_options(..., SignalPeptideOverride::Predicted)`
/// SSOT (`INV-W4C-SP-COV-SSOT-5`, `INV-P3B-HONEST-1D-SP-NO-OVERRIDE-2`).
///
/// Returns `Some(span)` strictly when endogenous Signal Peptidase I cleavage is active for
/// `intent` (`Secreted | Membrane`), strips a non-zero N-terminal prefix (`core_s0 > 0`), and
/// retains `>= MIN_MATURE_CORE_LEN` residues; returns `None` under `Cytosolic` or when no
/// endogenous SP is cleaved.
pub(crate) fn resolve_cargo_novelty_target_core_span(
    cargo_chain: &ParsedFastaChain,
    intent: ConstructCompartmentIntent,
    host: Option<pvault_core::biophysics::ExpressionHost>,
) -> Option<pvault_core::types::ConstructSpan1> {
    if !matches!(
        intent,
        ConstructCompartmentIntent::Secreted | ConstructCompartmentIntent::Membrane
    ) {
        return None;
    }
    let bounds = pvault_core::biophysics::resolve_cleavage_bounds_with_options(
        cargo_chain.as_polypeptide_slice(),
        intent,
        pvault_core::biophysics::CleavageEvalOptions {
            host,
            ..pvault_core::biophysics::CleavageEvalOptions::default()
        },
    )?;
    if bounds.n_cleavage_mechanism
        != pvault_core::biophysics::CleavageMechanism::EndogenousSignalPeptidase
    {
        return None;
    }
    let seq_len = cargo_chain.residues.len().min(usize::from(u16::MAX));
    let core_s0 = bounds.core_s0.min(seq_len);
    let core_e0 = bounds.core_e0.min(seq_len).max(core_s0);
    if core_s0 == 0
        || core_e0.saturating_sub(core_s0) < pvault_core::biophysics::MIN_MATURE_CORE_LEN
    {
        return None;
    }
    let s1 = u16::try_from(core_s0.saturating_add(1)).ok()?;
    let e1 = u16::try_from(core_e0).ok()?;
    pvault_core::types::ConstructSpan1::from_raw_1based(s1, e1)
}

fn resolve_cargo_novelty_target_core_spans(
    prepared: &[PreparedChainState],
    cargo_chains: &[ParsedFastaChain],
    intent: ConstructCompartmentIntent,
    host: Option<pvault_core::biophysics::ExpressionHost>,
) -> Vec<Option<pvault_core::types::ConstructSpan1>> {
    if !matches!(
        intent,
        ConstructCompartmentIntent::Secreted | ConstructCompartmentIntent::Membrane
    ) {
        return vec![None; cargo_chains.len()];
    }
    cargo_chains
        .iter()
        .enumerate()
        .map(|(idx, chain)| {
            prepared
                .get(idx)
                .is_some_and(PreparedChainState::is_full_protein)
                .then(|| resolve_cargo_novelty_target_core_span(chain, intent, host))
                .flatten()
        })
        .collect()
}

/// Idempotently rebases a structural search hit's `cov_query` onto the post-cleavage target-core
/// denominator `core_span` while leaving `hit.query_span` strictly in `cargo_chain` 1-based
/// coordinates (`INV-W4C-SP-COV-SSOT-5`).
/// Counts exact aligned query residues (`M`/`=`/`X` CIGAR operations) falling inside
/// `[core_start_1based, core_end_1based]` (`1-based` inclusive), following MMseqs2/SAM/PAF
/// polarity (`M`/`=`/`X` advances query+target, `I` advances query only, `D` advances target
/// only). Returns `None` if `cigar` is empty or malformed so callers fall back to span overlap.
fn count_cigar_aligned_query_residues_in_span(
    cigar: &str,
    query_start_1based: usize,
    core_start_1based: usize,
    core_end_1based: usize,
) -> Option<usize> {
    if cigar.is_empty() {
        return None;
    }
    let mut q_pos = query_start_1based;
    let mut aligned_in_core = 0usize;
    let mut run_len = 0usize;
    let mut saw_digit = false;
    let mut saw_op = false;
    for b in cigar.bytes() {
        if b.is_ascii_digit() {
            run_len = run_len
                .checked_mul(10)?
                .checked_add(usize::from(b - b'0'))?;
            saw_digit = true;
            continue;
        }
        if !saw_digit || run_len == 0 {
            return None;
        }
        saw_op = true;
        match b {
            b'M' | b'=' | b'X' => {
                let run_end = q_pos.checked_add(run_len - 1)?;
                if run_end >= core_start_1based && core_end_1based >= q_pos {
                    let ov_s = q_pos.max(core_start_1based);
                    let ov_e = run_end.min(core_end_1based);
                    aligned_in_core = aligned_in_core.saturating_add(ov_e - ov_s + 1);
                }
                q_pos = q_pos.checked_add(run_len)?;
            }
            b'I' => {
                q_pos = q_pos.checked_add(run_len)?;
            }
            b'D' | b'N' => {}
            _ => return None,
        }
        run_len = 0;
        saw_digit = false;
    }
    if saw_digit || !saw_op {
        return None;
    }
    Some(aligned_in_core)
}

#[inline]
pub(crate) fn rebase_structural_hit_cov_query_to_core_span(
    hit: &mut pvault_storage::p3d::P3dStructuralSearchHitDto,
    core_span: pvault_core::types::ConstructSpan1,
) {
    let q_s = usize::from(hit.query_span.start_1based());
    let q_e = usize::from(hit.query_span.end_1based());
    let c_s = usize::from(core_span.start_1based());
    let c_e = usize::from(core_span.end_1based());
    let aligned_in_core = count_cigar_aligned_query_residues_in_span(&hit.cigar, q_s, c_s, c_e)
        .unwrap_or_else(|| {
            let overlap = if q_e >= c_s && c_e >= q_s {
                q_e.min(c_e) - q_s.max(c_s) + 1
            } else {
                0
            };
            let aligned_cols =
                usize::from(hit.matches_1d).saturating_add(usize::from(hit.mismatches_1d));
            let bound = if aligned_cols > 0 {
                aligned_cols
            } else {
                hit.aln_len as usize
            };
            overlap.min(bound)
        });
    let core_len = core_span.len();
    hit.cov_query =
        u8::try_from(((aligned_in_core.saturating_mul(100)) / core_len).min(100)).unwrap_or(100);
}

#[inline]
pub(crate) fn rebase_structural_hits_cov_query_to_core_span(
    hits: &mut [pvault_storage::p3d::P3dStructuralSearchHitDto],
    core_span: pvault_core::types::ConstructSpan1,
) {
    for hit in hits {
        rebase_structural_hit_cov_query_to_core_span(hit, core_span);
    }
}

fn rebase_csr_hits_cov_query_for_core_spans<'a>(
    per_chain_hits: &'a ChainStructuralHitCsr,
    core_spans: &[Option<pvault_core::types::ConstructSpan1>],
) -> std::borrow::Cow<'a, ChainStructuralHitCsr> {
    let any_active = core_spans
        .iter()
        .enumerate()
        .any(|(idx, sp)| sp.is_some() && !per_chain_hits.hits_for_chain(idx).is_empty());
    if !any_active {
        return std::borrow::Cow::Borrowed(per_chain_hits);
    }
    let mut rebuilt = ChainStructuralHitCsr::with_chain_capacity(per_chain_hits.num_chains());
    for idx in 0..per_chain_hits.num_chains() {
        let mut hits = per_chain_hits.hits_for_chain(idx).to_vec();
        if let Some(core_span) = core_spans.get(idx).copied().flatten() {
            rebase_structural_hits_cov_query_to_core_span(&mut hits, core_span);
        }
        rebuilt.push_chain_hits(hits);
    }
    std::borrow::Cow::Owned(rebuilt)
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
    let mut s0 = prepared.cargo_offset_in_expressed().min(expressed_len);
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
    complex_buffer_audit: Option<pvault_core::biophysics::IsoelectricBufferAuditDto>,
    covalent_complex_components: Vec<dto::CovalentComplexBufferComponentDto>,
    chains: Vec<ChainViabilityDto>,
    raw_sink: DiagnosticSink,
    template_caveats: Vec<audit_ledger::TemplateCaveatKind>,
    any_experimental_cofactor_authority: bool,
    apo_predicted_cofactor_authority: audit_ledger::ApoPredictedCofactorAuthority,
    mass_spec_report: Option<ConstructMassSpecReportDto>,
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
    chain_slots: &'a mut [Option<ChainViabilityDto>],
    summary_slots: &'a mut [Option<ChainEvaluatedSummary>],
}

fn populate_evaluated_class_slots(
    targets: &mut EvaluatedClassSlotTargets<'_>,
    class: &SubunitEquivalenceClass,
    rep_dto: ChainViabilityDto,
    rep_summary: ChainEvaluatedSummary,
) {
    let rep_idx = class.rep_idx;
    let rep_chain_id = rep_summary.chain_id;
    let rep_seq_len = rep_dto.seq_len;
    for &m in &class.member_indices {
        if m == rep_idx {
            continue;
        }
        let copy_chain_id = u32::try_from(m + 1).unwrap_or(1);
        let copy = ChainViabilityDto::new_stub(
            copy_chain_id,
            Some(rep_chain_id),
            targets.prepared[m].expressed_chain().header.clone(),
            rep_seq_len,
            rep_dto.evidence_coverage,
        );
        targets.summary_slots[m] = Some(rep_summary.for_copy(copy_chain_id, rep_chain_id));
        targets.chain_slots[m] = Some(copy);
    }
    targets.summary_slots[rep_idx] = Some(rep_summary);
    targets.chain_slots[rep_idx] = Some(rep_dto);
}

fn collect_report_template_caveats_and_cofactor_authority(
    chain_summaries: &[ChainEvaluatedSummary],
) -> (
    Vec<audit_ledger::TemplateCaveatKind>,
    bool,
    audit_ledger::ApoPredictedCofactorAuthority,
) {
    let mut caveats: Vec<audit_ledger::TemplateCaveatKind> = chain_summaries
        .iter()
        .flat_map(|s| s.template_caveats.iter().copied())
        .collect();
    caveats.sort_unstable();
    caveats.dedup();
    let any_experimental_cofactor_authority = chain_summaries
        .iter()
        .any(|s| s.cofactor_audit_state.has_experimental_apo_authority());
    let apo_predicted_cofactor_authority =
        audit_ledger::ApoPredictedCofactorAuthority::from_chain_summaries(chain_summaries);
    (
        caveats,
        any_experimental_cofactor_authority,
        apo_predicted_cofactor_authority,
    )
}

/// INV-W8-9 & INV-W2-BUFFER-FAIL-CLOSED-4: Keep `chains[i].buffer_audit` strictly per-chain
/// (preserving factual monomer `active_pi` and `net_charge_ph74`) while clearing
/// `in_precipitation_zone = false` on canonical members of a safe or abstained multi-chain
/// covalent component so individual chains never contradict `complex_buffer_audit` or covalent
/// `BUFFER_CHECK_SKIPPED`.
fn clear_covalent_member_precipitation_flags(
    chains: &mut [ChainViabilityDto],
    rep_indices: &[usize],
) {
    for &rep_idx in rep_indices {
        if let Some(ch) = chains.get_mut(rep_idx)
            && ch.identical_to_chain_id.is_none()
            && let Some(ref mut buf) = ch.buffer_audit
        {
            buf.in_precipitation_zone = false;
        }
    }
}

impl NormalizedReportAssembly {
    fn from_eval_stages(
        input: &AuditCoreRequest<'_>,
        p3d_reader: Option<&pvault_storage::p3d::StructureVaultReader>,
        novelty_eval: multimer::PdbNoveltyEvaluation,
        complex_eval: ComplexEvalOutcome,
        chain_outputs: (
            Vec<ChainViabilityDto>,
            &[ChainEvaluatedSummary],
            DiagnosticSink,
        ),
    ) -> Self {
        let (chains, chain_summaries, raw_sink) = chain_outputs;
        let (
            template_caveats,
            any_experimental_cofactor_authority,
            apo_predicted_cofactor_authority,
        ) = collect_report_template_caveats_and_cofactor_authority(chain_summaries);
        let mass_spec_report = mass_spec::build_construct_mass_spec_report(
            input.query,
            input.prepared,
            &chains,
            chain_summaries,
            p3d_reader,
        );
        Self {
            novelty_eval,
            pairing_eval: complex_eval.pairing_eval,
            cofactors: complex_eval.cofactors,
            complex_buffer_audit: complex_eval.buffer_eval.complex_buffer_audit,
            covalent_complex_components: complex_eval.buffer_eval.covalent_complex_components,
            chains,
            raw_sink,
            template_caveats,
            any_experimental_cofactor_authority,
            apo_predicted_cofactor_authority,
            mass_spec_report,
        }
    }
}

fn finalize_diagnostics_and_assemble_report(
    input: &AuditCoreRequest<'_>,
    topo_model: Option<&pvault_query::service::MappedPvTopoModel>,
    batch_dms: chain_eval::BatchAndDmsEvalOutcome,
    mut parts: NormalizedReportAssembly,
) -> ConstructAuditReportDto {
    emit_batch_dms_diag_outcomes(&batch_dms.diag_outcomes, &mut parts.raw_sink);
    if let Some(ref entries) = batch_dms.batch_leaderboard {
        emit_batch_heterogeneous_families_obs(entries, &mut parts.raw_sink);
    }
    emit_prematerialized_input_findings(
        input.input_conflicts,
        input.input_observations,
        &mut parts.raw_sink,
    );
    emit_batch_validation_findings(input.batch_findings, &mut parts.raw_sink);
    diagnostics::emit_secreted_signal_peptide_deleted_conflicts(
        input,
        topo_model,
        &mut parts.raw_sink,
    );
    diagnostics::emit_host_compatibility_skipped(input.query.host, &mut parts.raw_sink);
    let valid_1d_count = input
        .prepared
        .iter()
        .filter(|p| p.is_valid_protein())
        .count();
    if valid_1d_count > 0 {
        for (idx, prep) in input.prepared.iter().enumerate() {
            if !prep.is_valid_protein() {
                let cid = u32::try_from(idx.saturating_add(1)).unwrap_or(1);
                if input.query.host.is_some() {
                    parts.raw_sink.emit_skipped_chain(
                        cid,
                        AuditSkippedCode::HostCompatibilitySkipped,
                        "Chain failed Stage-0 sequence validation; expression host compatibility check skipped.",
                    );
                }
                parts.raw_sink.emit_skipped_chain(
                    cid,
                    AuditSkippedCode::CleavageCheckSkipped,
                    "Chain failed Stage-0 sequence validation; protease cleavage and termini checks skipped.",
                );
                parts.raw_sink.emit_skipped_chain(
                    cid,
                    AuditSkippedCode::TopologyCheckSkipped,
                    "Chain failed Stage-0 sequence validation; 1D/3D topology and fold checks skipped.",
                );
                parts.raw_sink.emit_skipped_chain(
                    cid,
                    AuditSkippedCode::Surface3dSkipped,
                    "Chain failed Stage-0 sequence validation; 3D surface and disulfide checks skipped.",
                );
                parts.raw_sink.emit_skipped_chain(
                    cid,
                    AuditSkippedCode::CofactorCheckSkipped,
                    "Chain failed Stage-0 sequence validation; cofactor and metal coordination checks skipped.",
                );
                parts.raw_sink.emit_skipped_chain(
                    cid,
                    AuditSkippedCode::BufferCheckSkipped,
                    "Chain failed Stage-0 sequence validation; 1D isoelectric point and buffer solubility checks skipped.",
                );
                parts.raw_sink.emit_skipped_chain(
                    cid,
                    AuditSkippedCode::EpistasisFitnessSkipped,
                    "Chain failed Stage-0 sequence validation; homology search and evolutionary fitness scoring skipped.",
                );
            }
        }
    }
    let mut dna_report = dna::build_construct_dna_report(
        input.query,
        input.prepared,
        &parts.chains,
        input.dna_translations,
        input.avoid_enzymes,
    );
    if let Some(ref mut dna) = dna_report {
        diagnostics::dna::emit_dna_synthesis_hazard_diagnostics(
            dna,
            &parts.chains,
            input.avoid_enzymes,
            &mut parts.raw_sink,
        );
    }
    assemble_and_finalize_audit_report(input, parts, batch_dms, dna_report)
}

fn assemble_and_finalize_audit_report(
    input: &AuditCoreRequest<'_>,
    parts: NormalizedReportAssembly,
    batch_dms: chain_eval::BatchAndDmsEvalOutcome,
    dna_report: Option<ConstructDnaReportDto>,
) -> ConstructAuditReportDto {
    let query = input.query;
    let valid_1d_chain_count = input
        .prepared
        .iter()
        .filter(|p| p.is_valid_protein())
        .count();
    let full_protein_chain_count = input
        .prepared
        .iter()
        .filter(|p| p.is_full_protein())
        .count();
    let scope = if batch_dms.batch_leaderboard.is_some() {
        audit_ledger::AuditScope::BatchFitnessOnly
    } else if valid_1d_chain_count == 0 {
        audit_ledger::AuditScope::AbortedAmbiguousInput
    } else if full_protein_chain_count == 0 {
        audit_ledger::AuditScope::OneDBiophysicsOnly
    } else if parts.chains.len() >= 2 {
        audit_ledger::AuditScope::MultimerConstructFull
    } else {
        audit_ledger::AuditScope::SingleConstructFull
    };
    let (conflicts, mut observations, skipped) =
        partition_check_emissions(parts.raw_sink.into_emissions());
    let mut dna_report = dna_report;
    if let Some(ref mut dna) = dna_report {
        let mut post_dna_sink = DiagnosticSink::new();
        diagnostics::dna::reconcile_dna_readiness_against_biological_conflicts(
            dna,
            &parts.chains,
            &conflicts,
            &mut post_dna_sink,
        );
        let (_, dna_obs, _) = partition_check_emissions(post_dna_sink.into_emissions());
        observations.extend(dna_obs);
    }
    let mut chains = parts.chains;
    if let Some(primary_chain) = chains.first_mut()
        && batch_dms.stage4_msa_source.is_some()
    {
        primary_chain.msa_neff = batch_dms.stage4_msa_neff;
        primary_chain.msa_neff_basis = batch_dms
            .stage4_msa_neff
            .map(|_| pvault_core::types::NeffBasisKind::RawSampleEkebergPool);
        primary_chain.msa_pool_rows = batch_dms.stage4_msa_pool_rows;
        if primary_chain.msa_source != Some(MsaSourceKind::PinnedCluster) {
            primary_chain.msa_source = batch_dms.stage4_msa_source;
        }
    }
    let mut report = ConstructAuditReportDto {
        vault: query.vault_name.map(str::to_owned),
        evidence_coverage: EvidenceCoverageDto::default(),
        intent: query.intent,
        host: query.host,
        novelty_status: parts.novelty_eval.novelty_status,
        paired_species_count: parts.pairing_eval.paired_species_count,
        operon_pair_count: parts.pairing_eval.operon_pair_count,
        compartment_conflict: parts.pairing_eval.compartment_conflict,
        compartment_summary: parts.pairing_eval.compartment_summary,
        complex_buffer_audit: parts.complex_buffer_audit,
        covalent_complex_components: parts.covalent_complex_components,
        cofactors: parts.cofactors,
        shared_pdb_assemblies: multimer::select_subset_diverse_wire_assemblies(
            parts.novelty_eval.shared_pdb_assemblies,
            multimer::MAX_WIRE_SHARED_PDB_ASSEMBLIES,
        ),
        conflicts,
        observations,
        skipped,
        chains,
        batch_leaderboard_meta: batch_dms.batch_leaderboard_meta,
        batch_leaderboard: batch_dms.batch_leaderboard,
        dms_window: batch_dms.dms_window,
        dna: dna_report,
        mass_spec: parts.mass_spec_report,
        ..Default::default()
    };
    audit_ledger::finalize_epistemic_ledger(
        &mut report,
        parts.template_caveats,
        audit_ledger::EpistemicLedgerContext {
            scope,
            valid_1d_chain_count,
            any_experimental_cofactor_authority: parts.any_experimental_cofactor_authority,
            apo_predicted_cofactor_authority: parts.apo_predicted_cofactor_authority,
        },
    );
    finalize_normalized_report(&mut report, query.detail, query.include_curves);
    report
}
