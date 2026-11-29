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
mod structural_model;
mod surface_and_rescue;
mod terminal_arch;
mod variants;

#[cfg(test)]
mod proptest_metamorphic;
#[cfg(test)]
mod tests;

pub use chain_eval::outcomes::{
    CropDecision, CropReason, DisulfideClass, DisulfideRedoxContext, TagCassetteOutcome,
    classify_disulfide_pair, classify_disulfide_pair_with_context,
};
pub use coherence::{
    CoherenceViolation, CoherenceViolationKind, check_report_coherence,
    check_report_coherence_for_pin,
};
pub use diagnostics::AuditDiagnosticCode;
pub use dna::{ChainDnaReportDto, ConstructDnaReportDto};
pub use domak_3d::{Domak3dInput, segment_domains_domak_3d};
pub use dto::{
    AuditChecksSummaryDto, AuditDetailLevel, AuditIssueDto, AuditIssueSeverity, AuditPolicyContext,
    AuditTargetKind, ChainPassedChecksDto, ChainSurfaceAuditDto, ChainViabilityDto,
    CofactorAnnotationDto, CofactorProvenance, ComplexViabilityReportDto, ConstructAuditDefaults,
    ConstructAuditQuery, ConstructAuditReportDto, ConstructColumnViolationDto, ConstructDefectKind,
    ConstructDomainSource, ConstructDomainSpanDto, ConstructNoveltyStatus,
    ConstructTemplateMutationDto, DEFAULT_MAX_ACTIVE_COLS, DiagnosticActionKind, DnaEmitMode,
    DomainAttributionDto, EpistasisResolutionInput, OrthologBackupDto, PdbSubunitMappingDto,
    PostCropDeltaDto, ProjectedDomainTemplateDto, SharedPdbAssemblyDto, SkippedCheckDto,
    SynthesizedConstructVariantDto, VariantMutationDto, VaultLabel, opt_structure_source_wire,
};
pub use fasta_input::{
    ChainDnaTranslationRecord, MAX_AUDIT_CHAINS, MAX_AUDIT_RESIDUES, MAX_DNA_INPUT_BP_PER_CHAIN,
    MAX_DNA_INPUT_TOTAL_BP, TolerantParsedChains, parse_audit_chains_tolerant,
    parse_audit_chains_tolerant_with_dna,
};
pub use multimer::is_o2_labile_fes_hint;
pub use pvault_core::types::CofactorClass;
pub use rescue::{ClusterRescueEvalSpec, ProssRescueAbstention};
pub use search_seed::ClusterPin;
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
    group_members_by_exact_cargo,
};

use chain_eval::frames::{
    CassetteStripKind, EXTREME_CTAG_EPEA, PreparedChain, TemplateCatalogBuildInput,
    is_flush_conserved_cterm_epea, is_low_complexity_sequence, peel_builtin_n_fusion_hit,
};
use chain_eval::{
    AssemblyInterfaceMaskInput, BatchDmsResidues, ChainAuditExecutionMode,
    ComplexStoichiometryKind, SingleChainAuditInput, build_short_circuit_chain_dto,
};
use diagnostics::{
    append_novelty_diagnostics, collapse_uniform_opt_out_skipped_diagnostics,
    dedup_post_crop_against_raw,
};
use dto::{ConstructDiagnosticItemDto, ResolvedParentChain, ResolvedParentSource};
use fasta_input::{
    AuditInputSyntax, MIN_PROTEIN_AUDIT_PEPTIDE_LEN, RawInputRejectionKind,
    classify_invalid_sequence_input, finalize_normalized_report,
    invalid_sequence_input_reason_and_remediation, partition_raw_diagnostics,
};
use multimer::MultimerPairingContext;
use pvault_core::biophysics::{
    BuiltInFusionTagHit, ConstructDiagnosticCategory, ConstructDiagnosticSeverity,
    ConstructPreFlightStatus, ExtremeCTagPolicy, MIN_MATURE_CORE_LEN, SignalPeptideOverride,
    detect_builtin_fusion_tag, scan_terminal_engineering_cassettes_with_policy,
};
use pvault_core::epistasis::{
    BatchDeletionPolicy, BatchRankingMode, ConstructBatchRankEntry, HMM_PRIOR_II, HMM_PRIOR_IM,
    HMM_PRIOR_MI, HMM_TRANS_DIRICHLET_BETA, MIN_BATCH_PARENT_CLADE_BRIDGE_PCT,
    MIN_BATCH_PARENT_IDENTITY_PCT, NON_GAP_BITMASK_SLOT, SAMPLED_ROW_BITMASK_WORDS,
    SampledRowBitmask, compute_pairwise_indel_consistent_identity,
    parse_labeled_construct_sequence_tolerant, score_batch_deletion_run_with_policy,
    strip_non_homologous_terminal_cassette_detailed, trim_bom_and_whitespace,
    unescape_literal_whitespace,
};
use pvault_core::search::HomologSearchPassMode;
#[cfg(test)]
use pvault_core::types::ConstructSpan1;
use pvault_core::types::{ClusterId, ConstructPos1, Residue, SeqId, TaxId};
use pvault_query::StructureVaultSearchExt;
use pvault_query::colabfold::{
    ColabFoldEnvMode, ColabFoldSearchMode, ColabFoldTemplateMode, MultimerChainTaxInput,
    MultimerPairingSummary, MultimerPairingWithTaxa, ParalogPairingStrategy, ParsedFastaChain,
    SynthesizedMsaBundle, SynthesizedPairedMsa, collect_paired_species_summary_and_taxa_from_hits,
};
use pvault_query::reader::{
    CladeConservationProfile, HoistedClusterEpistasisTable, MAX_CONSTRUCT_BATCH_SIZE,
    MAX_DMS_WINDOW_COLS, MsaSubsamplingMode, VaultLookupExt, VaultSearchExt,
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

/// Cohesive input request for [`AuditSvc::build_construct_audit_report_core`] (`INV-SEAM-5`),
/// replacing legacy parallel-slice `AuditCoreInput` / `NormalizedChainSet` views.
#[derive(Copy, Clone)]
pub(crate) struct AuditCoreRequest<'a> {
    pub(crate) prepared: &'a [PreparedChain],
    pub(crate) primary_clusters: &'a ChainClusterHitCsr,
    pub(crate) exact_member_anchors: &'a [Option<ExactMemberAnchor>],
    pub(crate) resolved_parents: &'a [Option<ResolvedParentChain>],
    pub(crate) primary_bundles: &'a [SynthesizedMsaBundle],
    pub(crate) per_chain_hits: &'a ChainStructuralHitCsr,
    pub(crate) paired_msa: Option<&'a SynthesizedPairedMsa>,
    pub(crate) precomputed_paired: Option<&'a MultimerPairingWithTaxa>,
    pub(crate) query: &'a ConstructAuditQuery<'a>,
    pub(crate) cluster_pin: ClusterPin,
    pub(crate) seeded_unique_member_sid: Option<SeqId>,
    pub(crate) seeded_from_parent: bool,
    pub(crate) extra_input_issues: &'a [AuditIssueDto],
}

fn validate_parent_chain_length(label: &str, len: usize) -> anyhow::Result<()> {
    if len < MIN_PROTEIN_AUDIT_PEPTIDE_LEN {
        anyhow::bail!(
            "Resolved parent '{label}' length ({len} aa) is below the minimum allowed ({MIN_PROTEIN_AUDIT_PEPTIDE_LEN} aa)"
        );
    }
    if len > MAX_AUDIT_RESIDUES {
        anyhow::bail!(
            "Resolved parent '{label}' length ({len} aa) exceeds maximum allowed ({MAX_AUDIT_RESIDUES} aa)"
        );
    }
    Ok(())
}

fn parse_strict_parent_aa_bytes(raw: &str, label: &str) -> anyhow::Result<Vec<Residue>> {
    let mut residues = Vec::with_capacity(raw.len());
    for b in raw.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        let Some(aa) = Residue::from_ascii(b) else {
            anyhow::bail!(
                "Parent sequence '{label}' contains invalid non-amino-acid character '{}'",
                char::from(b)
            );
        };
        residues.push(aa);
    }
    validate_parent_chain_length(label, residues.len())?;
    Ok(residues)
}

fn parse_fasta_parent_chains(raw_fasta: &str) -> anyhow::Result<Vec<ResolvedParentChain>> {
    let mut out: Vec<ResolvedParentChain> = Vec::new();
    let mut cur_label: Option<String> = None;
    let mut cur_seq = String::new();
    let flush = |label_opt: &mut Option<String>,
                 seq_buf: &mut String,
                 out: &mut Vec<ResolvedParentChain>|
     -> anyhow::Result<()> {
        if let Some(raw_lbl) = label_opt.take() {
            if out.len() >= MAX_AUDIT_CHAINS {
                anyhow::bail!(
                    "Multi-chain parent exceeds maximum chain ceiling ({MAX_AUDIT_CHAINS} chains)"
                );
            }
            let label = if raw_lbl.is_empty() {
                format!("parent_chain_{}", out.len() + 1)
            } else {
                raw_lbl
            };
            let residues = parse_strict_parent_aa_bytes(seq_buf, &label)?;
            out.push(ResolvedParentChain {
                source: ResolvedParentSource::RawSequence {
                    label: label.clone(),
                },
                label,
                residues,
            });
            seq_buf.clear();
        }
        Ok(())
    };
    for line in raw_fasta.lines() {
        let trimmed = trim_bom_and_whitespace(line);
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if let Some(header_rest) = trimmed.strip_prefix('>') {
            flush(&mut cur_label, &mut cur_seq, &mut out)?;
            let tok = trim_bom_and_whitespace(header_rest)
                .split_whitespace()
                .next()
                .unwrap_or("")
                .trim()
                .to_owned();
            cur_label = Some(tok);
        } else {
            cur_seq.push_str(trimmed);
        }
    }
    flush(&mut cur_label, &mut cur_seq, &mut out)?;
    if out.is_empty() {
        anyhow::bail!("FASTA parent input contains 0 valid sequences");
    }
    Ok(out)
}

fn try_parse_raw_aa_parent_chains(raw: &str) -> Option<anyhow::Result<Vec<ResolvedParentChain>>> {
    let segments: Vec<&str> = raw.split(':').map(trim_bom_and_whitespace).collect();
    if segments.len() > MAX_AUDIT_CHAINS {
        return Some(Err(anyhow::anyhow!(
            "Multi-chain parent exceeds maximum chain ceiling ({MAX_AUDIT_CHAINS} chains)"
        )));
    }
    let all_ascii_aa = segments.iter().all(|seg| {
        let mut count = 0usize;
        for b in seg.bytes() {
            if b.is_ascii_whitespace() {
                continue;
            }
            if !b.is_ascii_alphabetic() || Residue::from_ascii(b).is_none() {
                return false;
            }
            count += 1;
        }
        count > 0
    });
    if !all_ascii_aa {
        return None;
    }
    let multi = segments.len() > 1;
    let mut out = Vec::with_capacity(segments.len());
    for (idx, seg) in segments.iter().enumerate() {
        let label = if multi {
            format!("parent_chain_{}", idx + 1)
        } else {
            "explicit_parent".to_owned()
        };
        let residues = match parse_strict_parent_aa_bytes(seg, &label) {
            Ok(r) => r,
            Err(e) => return Some(Err(e)),
        };
        out.push(ResolvedParentChain {
            source: ResolvedParentSource::RawSequence {
                label: label.clone(),
            },
            label,
            residues,
        });
    }
    Some(Ok(out))
}

fn bind_resolved_parents_to_prepared_chains(
    prepared: &[PreparedChain],
    raw_parents: Vec<ResolvedParentChain>,
) -> anyhow::Result<Vec<Option<ResolvedParentChain>>> {
    let n = prepared.len();
    let m = raw_parents.len();
    if m == 0 {
        return Ok(vec![None; n]);
    }
    let partitions = SubunitEquivalencePartition::from_prepared_chains(prepared);
    if m == n {
        for class in partitions.expressed_identity_classes.classes() {
            let rep = class.rep_idx;
            for &member in &class.member_indices {
                if raw_parents[member].residues != raw_parents[rep].residues {
                    anyhow::bail!(
                        "Multi-chain parent assigns distinct reference sequences ('{}' vs '{}') to sequence-identical expressed chains #{} and #{}; provide matching parent sequences for identical subunits.",
                        raw_parents[rep].label,
                        raw_parents[member].label,
                        rep + 1,
                        member + 1
                    );
                }
            }
        }
        return Ok(raw_parents.into_iter().map(Some).collect());
    }
    if m == 1 && n > 1 {
        let unique_cargo = partitions.cargo_core_classes.unique_count();
        if unique_cargo == 1 {
            return Ok(vec![Some(raw_parents[0].clone()); n]);
        }
        anyhow::bail!(
            "Single-chain parent '{}' cannot anchor a {n}-chain heteromer ({unique_cargo} distinct subunit sequences); provide a multi-chain FASTA or ':'-separated parent matching all {n} chains.",
            raw_parents[0].label
        );
    }
    anyhow::bail!(
        "Multi-chain parent chain count ({m}) does not match construct query chain count ({n}); provide {n} parent chains or a single parent for a homomer."
    )
}

/// Returns `true` when a raw batch construct entry (`"label:SEQ"`, `">hdr\nSEQ"`, or raw string)
/// fails Stage-0 invalid-input classification (pasted accession, 3-letter amino-acid notation, or
/// non-sequence prose) (`SYN-3`, `INV-W1B-3`).
///
/// Exported as the single source of truth shared between `pvault-audit` batch validation and
/// `pvault-mcp` cold multi-vault batch seeding (`extract_clean_first_batch_seq`).
#[must_use]
pub fn is_stage0_invalid_batch_entry(raw: &str) -> bool {
    classify_batch_entry_stage0(raw, 0).is_some()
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
fn is_valid_batch_label_prefix(prefix: &str) -> bool {
    let p = trim_bom_and_whitespace(prefix);
    if p.is_empty() {
        return true;
    }
    if p.eq_ignore_ascii_case("http") || p.eq_ignore_ascii_case("https") {
        return false;
    }
    !p.bytes()
        .any(|b| b.is_ascii_whitespace() || matches!(b, b'{' | b'}' | b'"' | b'\'' | b'[' | b']'))
}

fn split_batch_entry_label_and_body(
    raw: &str,
    default_idx: usize,
) -> (String, String, Option<AuditInputSyntax>) {
    let normalized = unescape_literal_whitespace(raw);
    let trimmed = trim_bom_and_whitespace(&normalized);
    if trimmed.is_empty() {
        return (format!("construct_{default_idx}"), String::new(), None);
    }
    if let Some(rest) = trimmed.strip_prefix('>') {
        let (hdr, body) = rest.split_once('\n').unwrap_or((rest, ""));
        let lbl = trim_bom_and_whitespace(hdr)
            .split_whitespace()
            .next()
            .unwrap_or("")
            .trim();
        let label = if lbl.is_empty() {
            format!("construct_{default_idx}")
        } else {
            lbl.to_owned()
        };
        return (label, body.to_owned(), Some(AuditInputSyntax::Fasta));
    }
    if let Some((prefix, body)) = trimmed.split_once(':')
        && is_valid_batch_label_prefix(prefix)
    {
        let lbl = trim_bom_and_whitespace(prefix);
        let label = if lbl.is_empty() {
            format!("construct_{default_idx}")
        } else {
            lbl.to_owned()
        };
        return (label, body.to_owned(), Some(AuditInputSyntax::Fasta));
    }
    (format!("construct_{default_idx}"), trimmed.to_owned(), None)
}

fn classify_batch_entry_stage0(
    raw: &str,
    default_idx: usize,
) -> Option<(String, RawInputRejectionKind)> {
    let (label, body, syntax) = split_batch_entry_label_and_body(raw, default_idx);
    classify_invalid_sequence_input(&body, syntax).map(|rejection| (label, rejection))
}

struct BatchValidationResult {
    sampled_candidates: Vec<ParsedBatchCandidate>,
    entry_issues: Vec<AuditIssueDto>,
    invalid_entry_indices: Vec<usize>,
    sanitized_batch_seqs: Option<Vec<String>>,
}

fn validate_batch_and_dms_request(
    query: &ConstructAuditQuery<'_>,
) -> anyhow::Result<BatchValidationResult> {
    let mut sampled_candidates: Vec<ParsedBatchCandidate> = Vec::new();
    let mut entry_issues: Vec<AuditIssueDto> = Vec::new();
    let mut invalid_entry_indices: Vec<usize> = Vec::new();
    let mut sanitized_batch_seqs: Option<Vec<String>> = None;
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
        let mut non_empty_parsed: Vec<ParsedBatchCandidate> = Vec::new();
        for (idx, raw) in seqs.iter().enumerate() {
            if let Some((label, rejection)) = classify_batch_entry_stage0(raw.as_ref(), idx) {
                let (reason, remediation) =
                    invalid_sequence_input_reason_and_remediation(rejection);
                entry_issues.push(
                    AuditIssueDto::for_complex(
                        AuditIssueSeverity::Warning,
                        ConstructDiagnosticCategory::InputValidation,
                        AuditDiagnosticCode::InvalidSequenceInput,
                        format!(
                            "Batch entry '{label}' (index {idx}) {reason} and was ranked as an INVALID_SEQUENCE_INPUT outlier.",
                        ),
                    )
                    .with_remediation(remediation),
                );
                invalid_entry_indices.push(idx);
                let sanitized = sanitized_batch_seqs.get_or_insert_with(|| {
                    let mut buf = Vec::with_capacity(seqs.len());
                    buf.extend(seqs[..idx].iter().cloned());
                    buf
                });
                sanitized.push(format!("{}:", label.replace(':', "_")));
                continue;
            }
            if let Some(ref mut sanitized) = sanitized_batch_seqs {
                sanitized.push(raw.clone());
            }
            let (label, res) = parse_labeled_construct_sequence_tolerant(raw.as_ref(), idx)?;
            if res.is_empty() {
                entry_issues.push(
                    AuditIssueDto::for_complex(
                        AuditIssueSeverity::Warning,
                        ConstructDiagnosticCategory::InputValidation,
                        AuditDiagnosticCode::EmptySequence,
                        format!(
                            "Batch entry '{label}' (index {idx}) contains 0 valid amino-acid residues and was ranked as an EMPTY_SEQUENCE outlier.",
                        ),
                    )
                    .with_remediation(
                        "Remove empty FASTA records or supply a valid amino-acid sequence for this batch entry.",
                    ),
                );
            } else {
                non_empty_parsed.push(ParsedBatchCandidate {
                    orig_idx: idx,
                    label,
                    residues: res,
                });
            }
        }
        let n = non_empty_parsed.len();
        let sample_count = n.min(MAX_MODAL_BATCH_SEED_SAMPLES);
        sampled_candidates.reserve(sample_count);
        for slot in 0..sample_count {
            let pick = if n <= MAX_MODAL_BATCH_SEED_SAMPLES {
                slot
            } else {
                (slot * (n - 1)) / (sample_count - 1)
            };
            sampled_candidates.push(non_empty_parsed[pick].clone());
        }
    }
    if let Some(span) = query.dms_span {
        let width = span.len_u16();
        if width > MAX_DMS_WINDOW_COLS {
            anyhow::bail!(
                "scan_mutagenesis_span width {width} exceeds maximum allowed ({MAX_DMS_WINDOW_COLS} columns)"
            );
        }
    }
    Ok(BatchValidationResult {
        sampled_candidates,
        entry_issues,
        invalid_entry_indices,
        sanitized_batch_seqs,
    })
}

#[inline]
fn assert_stage5_report_coherence(
    report: &ConstructAuditReportDto,
    cluster_pin: ClusterPin,
    boundary: &str,
) {
    debug_assert!(
        coherence::check_report_coherence_for_pin(report, cluster_pin).is_empty(),
        "INV-SEAM-COHERENCE-HOOK-1: Stage-5 coherence violation at {boundary} (pin={cluster_pin:?}): {:?}",
        coherence::check_report_coherence_for_pin(report, cluster_pin)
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
        sanitized_batch_seqs: Option<&'q [String]>,
    ) -> ConstructAuditQuery<'q> {
        let mut effective = query.clone();
        effective.vault_name = sanitized_vault;
        effective.candidate_seqs = candidate_seqs;
        if let Some(sanitized) = sanitized_batch_seqs {
            effective.batch_construct_seqs = Some(sanitized);
        }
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
            let has_short_circuit = parsed.issues.iter().any(|diag| {
                matches!(
                    diag.code,
                    AuditDiagnosticCode::NucleotideLikeSequence
                        | AuditDiagnosticCode::AmbiguousResidueSequence
                        | AuditDiagnosticCode::TooShortPeptide
                )
            });
            anyhow::ensure!(
                !has_short_circuit && !parsed.chains[0].residues.is_empty(),
                "mutations requires a valid single-chain protein template (got short-circuited or empty sequence; pass translate_dna=true / dna_input_mode='longest_orf' for coding DNA)"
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
        let sanitized_vault = query.vault_name.and_then(VaultLabel::sanitize);
        let raw_parents = self.resolve_explicit_parent_chains(query)?;
        let raw_is_empty = trim_bom_and_whitespace(query.fasta_or_seq).is_empty();
        let mut parsed = Self::validate_dna_and_parse_chains(query)?;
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
            entry_issues: batch_entry_issues,
            invalid_entry_indices,
            sanitized_batch_seqs,
        } = validate_batch_and_dms_request(&pre_query)?;
        let mut seeded_unique_member_sid: Option<SeqId> = None;
        let mut seeded_from_parent = false;

        if let Some(mut empty_report) = self.seed_or_bail_on_empty_chains(
            EmptyChainSeedSpec {
                query: &pre_query,
                raw_is_empty,
                sampled_batch_candidates: &sampled_batch_candidates,
                raw_parents: &raw_parents,
            },
            &mut cluster_pin,
            &mut seeded_unique_member_sid,
            &mut seeded_from_parent,
            &mut parsed,
        )? {
            empty_report.vault = sanitized_vault.map(VaultLabel::into_string);
            assert_stage5_report_coherence(&empty_report, ClusterPin::None, "empty_report");
            return Ok(empty_report);
        }
        // INV-W1B-3: Attach batch ingress diagnostics strictly *after* `seed_or_bail_on_empty_chains`
        // so cold batch-only seeding's `parsed.issues.clear()` never wipes `EMPTY_SEQUENCE` or
        // `INVALID_SEQUENCE_INPUT` batch warnings.
        parsed.issues.extend(batch_entry_issues);
        ensure_single_chain_for_batch_or_dms(&pre_query, parsed.chains.len())?;

        let effective_query = Self::build_effective_audit_query(
            &pre_query,
            sanitized_vault.as_deref(),
            cluster_pin,
            seeded_unique_member_sid.map_or(pre_query.candidate_seqs, |_| self.0.universe_mask()),
            sanitized_batch_seqs.as_deref(),
        );
        let chain_modes = self.classify_audit_chain_modes(
            &parsed,
            cluster_pin,
            seeded_unique_member_sid,
            effective_query.candidate_seqs,
        );
        let prepared = self.prepare_chains_for_audit(
            &parsed.chains,
            &chain_modes,
            cluster_pin,
            effective_query.candidate_seqs,
        )?;
        let resolved_parents = bind_resolved_parents_to_prepared_chains(&prepared, raw_parents)?;
        let cargo_chains: Vec<ParsedFastaChain> =
            prepared.iter().map(|p| p.cargo_chain.clone()).collect();

        let search_outcome = self.search_audit_chain_clusters_prepared(
            &prepared,
            &cargo_chains,
            cluster_pin,
            seeded_unique_member_sid,
            effective_query.pass_mode,
            effective_query.candidate_seqs,
        )?;
        let per_chain_hits =
            self.collect_audit_p3d_novelty_hits(&prepared, &cargo_chains, &search_outcome.clusters);
        let paired_with_taxa = self.compute_audit_multimer_pairing(
            &cargo_chains,
            &chain_modes,
            &search_outcome.clusters,
            effective_query.pairing_strategy,
        );

        let mut report = self.build_construct_audit_report_core(AuditCoreRequest {
            prepared: &prepared,
            primary_clusters: &search_outcome.clusters,
            exact_member_anchors: &search_outcome.exact_member_anchors,
            resolved_parents: &resolved_parents,
            primary_bundles: &[],
            per_chain_hits: &per_chain_hits,
            paired_msa: None,
            precomputed_paired: paired_with_taxa.as_ref(),
            query: &effective_query,
            cluster_pin,
            seeded_unique_member_sid,
            seeded_from_parent,
            extra_input_issues: &parsed.issues,
        })?;
        finalize_audit_report_post_core(
            &mut report,
            &effective_query,
            &prepared,
            &parsed.dna_translations,
            &invalid_entry_indices,
            cluster_pin,
        )?;
        Ok(report)
    }

    fn classify_audit_chain_modes(
        self,
        parsed: &TolerantParsedChains,
        cluster_pin: ClusterPin,
        seeded_unique_member_sid: Option<SeqId>,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> Vec<ChainAuditExecutionMode> {
        let mut modes = vec![ChainAuditExecutionMode::FullProtein; parsed.chains.len()];
        for diag in &parsed.issues {
            let short_circuit_mode = match diag.code {
                AuditDiagnosticCode::AmbiguousResidueSequence => {
                    Some(ChainAuditExecutionMode::AmbiguousSequenceShortCircuit)
                }
                AuditDiagnosticCode::NucleotideLikeSequence => {
                    Some(ChainAuditExecutionMode::NucleotideLikeShortCircuit)
                }
                AuditDiagnosticCode::TooShortPeptide => {
                    Some(ChainAuditExecutionMode::TooShortPeptideShortCircuit)
                }
                _ => None,
            };
            if let Some(sc_mode) = short_circuit_mode
                && let Some(cid_1based) = diag.chain_id
                && let Some(idx) = usize::try_from(cid_1based.saturating_sub(1)).ok()
                && let Some(slot) = modes.get_mut(idx)
                && sc_mode.precedence_rank() > slot.precedence_rank()
            {
                *slot = sc_mode;
            }
        }
        let view = self.reader().index_view();
        let bounded_scan = pvault_query::reader::search::is_bounded_cluster_scan_scope(
            &view,
            candidate_seqs,
            pvault_storage::syncmer_index::SYNCMER_SHORTLIST_GATE,
        );
        if !bounded_scan {
            let anchored_chain0 = cluster_pin.is_pinned() || seeded_unique_member_sid.is_some();
            for (idx, chain) in parsed.chains.iter().enumerate() {
                if modes[idx] == ChainAuditExecutionMode::FullProtein
                    && chain.residues.len() < pvault_core::search::SYNCMER_BYPASS_QUERY_LEN
                    && !(idx == 0 && anchored_chain0)
                {
                    modes[idx] = ChainAuditExecutionMode::ShortPeptide1dOnly;
                }
            }
        }
        modes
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

    fn prepare_single_chain_for_audit(
        self,
        chain: &ParsedFastaChain,
        mode: ChainAuditExecutionMode,
        forced_cid: Option<ClusterId>,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> anyhow::Result<PreparedChain> {
        if chain.residues.is_empty() {
            anyhow::bail!("Query sequence cannot be empty");
        }
        if chain.residues.len() > MAX_AUDIT_RESIDUES {
            anyhow::bail!(
                "Query length ({}) exceeds maximum ({MAX_AUDIT_RESIDUES})",
                chain.residues.len()
            );
        }
        if !mode.is_valid_protein() {
            return Ok(PreparedChain::from_raw(chain.clone(), mode));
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
        Ok(PreparedChain {
            expressed_chain: chain.clone(),
            eval_chain,
            cargo_chain,
            cargo_offset_in_eval,
            cassette_strip_kind,
            blocked_n_p1_prime_scar,
            builtin_fusion,
            execution_mode: mode,
        })
    }

    fn prepare_chains_for_audit(
        self,
        parsed_chains: &[ParsedFastaChain],
        chain_modes: &[ChainAuditExecutionMode],
        cluster_pin: ClusterPin,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> anyhow::Result<Vec<PreparedChain>> {
        let mut items = Vec::with_capacity(parsed_chains.len());
        let is_monomer = parsed_chains.len() == 1;
        for (idx, chain) in parsed_chains.iter().enumerate() {
            let mode = chain_modes
                .get(idx)
                .copied()
                .unwrap_or(ChainAuditExecutionMode::FullProtein);
            let forced_cid = cluster_pin.for_chain(idx, is_monomer).cluster_id();
            items.push(self.prepare_single_chain_for_audit(
                chain,
                mode,
                forced_cid,
                candidate_seqs,
            )?);
        }
        Ok(items)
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
        let prepared: Vec<PreparedChain> = audit_ctx
            .parsed_chains
            .iter()
            .cloned()
            .map(|c| PreparedChain::from_raw(c, ChainAuditExecutionMode::FullProtein))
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
            seeded_unique_member_sid: None,
            seeded_from_parent: false,
            extra_input_issues: &[],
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
        prepared: &[PreparedChain],
        cargo_chains: &[ParsedFastaChain],
        primary_clusters: &ChainClusterHitCsr,
    ) -> ChainStructuralHitCsr {
        let Some(p3d) = self.structure_vault() else {
            return ChainStructuralHitCsr::default();
        };
        let n = prepared.len();
        let chain_modes: Vec<ChainAuditExecutionMode> =
            prepared.iter().map(|p| p.execution_mode).collect();
        let valid_protein_count = chain_modes.iter().filter(|m| m.is_valid_protein()).count();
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
                    prepared[idx].execution_mode == ChainAuditExecutionMode::FullProtein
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
                let exact_subgroups = group_members_by_exact_cargo(&active_members, cargo_chains);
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
                cargo_chains,
                &chain_modes,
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
        chain_modes: &[ChainAuditExecutionMode],
        primary_clusters: &ChainClusterHitCsr,
        pairing_strategy: pvault_query::colabfold::ParalogPairingStrategy,
    ) -> Option<MultimerPairingWithTaxa> {
        let valid_indices: Vec<usize> = (0..chains.len())
            .filter(|&idx| {
                chain_modes
                    .get(idx)
                    .copied()
                    .unwrap_or(ChainAuditExecutionMode::FullProtein)
                    .is_valid_protein()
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
        chain_modes: &[ChainAuditExecutionMode],
        valid_indices: &[usize],
        valid_partition: &SequenceEquivalencePartition,
        shared_pdb_assemblies: &[SharedPdbAssemblyDto],
    ) -> Option<MultimerPairingWithTaxa> {
        let rep_orig_indices: Vec<usize> = valid_partition
            .unique_rep_indices
            .iter()
            .map(|&sub_idx| valid_indices[sub_idx])
            .collect();
        let rep_chains: Vec<ParsedFastaChain> = rep_orig_indices
            .iter()
            .map(|&orig_idx| eval_chains[orig_idx].clone())
            .collect();
        let rep_modes: Vec<ChainAuditExecutionMode> = rep_orig_indices
            .iter()
            .map(|&orig_idx| {
                chain_modes
                    .get(orig_idx)
                    .copied()
                    .unwrap_or(ChainAuditExecutionMode::FullProtein)
            })
            .collect();
        let rep_outcome = self
            .search_audit_chain_clusters(
                &rep_chains,
                &rep_modes,
                ClusterPin::None,
                None,
                input.query.pass_mode,
                input.query.candidate_seqs,
            )
            .ok()?;
        let tax_inputs: Vec<MultimerChainTaxInput<'_>> = rep_chains
            .iter()
            .enumerate()
            .map(|(rep_slot, c)| MultimerChainTaxInput {
                header: if c.raw_header.is_empty() {
                    &c.header
                } else {
                    &c.raw_header
                },
                query_len: u16::try_from(c.residues.len()).unwrap_or(u16::MAX),
                hits: rep_outcome.clusters.hits_for_chain(rep_slot),
            })
            .collect();
        let mut guarded = collect_paired_species_summary_and_taxa_from_hits(
            self.reader(),
            &tax_inputs,
            input.query.pairing_strategy,
        );
        let per_unique_hits: Vec<_> = (0..rep_chains.len())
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
        let rep_chains: Vec<ParsedFastaChain> = rep_orig_indices
            .iter()
            .map(|&orig_idx| ctx.eval_chains[orig_idx].clone())
            .collect();
        let rep_modes: Vec<ChainAuditExecutionMode> = rep_orig_indices
            .iter()
            .map(|&orig_idx| {
                ctx.chain_modes
                    .get(orig_idx)
                    .copied()
                    .unwrap_or(ChainAuditExecutionMode::FullProtein)
            })
            .collect();
        if let Ok(rep_outcome) = self.search_audit_chain_clusters(
            &rep_chains,
            &rep_modes,
            ClusterPin::None,
            None,
            input.query.pass_mode,
            input.query.candidate_seqs,
        ) {
            let per_unique_hits: Vec<_> = (0..rep_chains.len())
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
        chain_modes: &[ChainAuditExecutionMode],
        valid_indices: &[usize],
        valid_partition: &SequenceEquivalencePartition,
        shared_pdb_assemblies: &[SharedPdbAssemblyDto],
    ) -> (Option<MultimerPairingSummary>, Vec<TaxId>) {
        if valid_indices.len() < 2 || valid_partition.unique_count() < 2 {
            return (None, Vec::new());
        }
        let guard_ctx = P19GuardCtx {
            eval_chains,
            chain_modes,
            valid_indices,
            valid_partition,
            shared_pdb_assemblies,
        };

        if let Some(pre) = input.precomputed_paired {
            let mut guarded = pre.clone();
            self.apply_p1_9_guard_resolving_hits(input, &guard_ctx, &mut guarded);
            return (Some(guarded.summary), guarded.paired_tax_ids);
        }

        if valid_partition.is_mixed_stoichiometry() {
            let mixed = if input.primary_clusters.num_chains() >= eval_chains.len() {
                self.compute_audit_multimer_pairing(
                    eval_chains,
                    chain_modes,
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
                    chain_modes,
                    valid_indices,
                    valid_partition,
                    shared_pdb_assemblies,
                )
            };
            if let Some(guarded) = mixed {
                return (Some(guarded.summary), guarded.paired_tax_ids);
            }
        }

        if let Some(p_msa) = input.paired_msa {
            let mut guarded =
                self.materialize_paired_msa_with_taxa(p_msa, valid_partition.unique_count());
            self.apply_p1_9_guard_resolving_hits(input, &guard_ctx, &mut guarded);
            return (Some(guarded.summary), guarded.paired_tax_ids);
        }
        (None, Vec::new())
    }
}

struct ValidProteinSubsetSummary {
    valid_indices: Vec<usize>,
    all_chains_valid: bool,
    valid_partition_owned: Option<SequenceEquivalencePartition>,
    stoichiometry: ComplexStoichiometryKind,
}

impl ValidProteinSubsetSummary {
    fn from_prepared_and_modes(
        prepared: &[PreparedChain],
        chain_modes: &[ChainAuditExecutionMode],
        full_cargo_partition: &SequenceEquivalencePartition,
    ) -> Self {
        let valid_indices: Vec<usize> = (0..prepared.len())
            .filter(|&idx| {
                chain_modes
                    .get(idx)
                    .copied()
                    .unwrap_or(ChainAuditExecutionMode::FullProtein)
                    .is_valid_protein()
            })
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
/// serialized wire `&[ChainViabilityDto]` (`RW-9`, `INV-W0-2`, `INV-W4-3`).
#[derive(Clone, Debug)]
pub(crate) struct ChainEvaluatedSummary {
    pub(crate) chain_id: u32,
    pub(crate) header: String,
    pub(crate) identical_to_chain_id: Option<u32>,
    pub(crate) biology: chain_eval::ChainBiologyClass,
    pub(crate) cleavage_mechanism: pvault_core::biophysics::CleavageMechanism,
    pub(crate) primary_template_source: Option<pvault_core::types::StructureSource>,
    pub(crate) primary_template_accession: Option<String>,
    pub(crate) buffer_audit: Option<pvault_core::biophysics::IsoelectricBufferAuditDto>,
    pub(crate) cropped_buffer_audit: Option<pvault_core::biophysics::IsoelectricBufferAuditDto>,
    pub(crate) covalent_heteromer: diagnostics::complex_buffer::CovalentHeteromerEvidence,
    pub(crate) compartment_hints: Vec<String>,
    pub(crate) oxidizing_3d_disulfides: Option<u16>,
    pub(crate) cofactors: Vec<dto::CofactorAnnotationDto>,
}

impl ChainEvaluatedSummary {
    pub(crate) fn for_copy(&self, chain_id: u32, header: String, rep_chain_id: u32) -> Self {
        Self {
            chain_id,
            header,
            identical_to_chain_id: Some(rep_chain_id),
            biology: self.biology,
            cleavage_mechanism: self.cleavage_mechanism,
            primary_template_source: self.primary_template_source,
            primary_template_accession: self.primary_template_accession.clone(),
            buffer_audit: self.buffer_audit,
            cropped_buffer_audit: self.cropped_buffer_audit,
            covalent_heteromer: self.covalent_heteromer,
            compartment_hints: self.compartment_hints.clone(),
            oxidizing_3d_disulfides: self.oxidizing_3d_disulfides,
            cofactors: self.cofactors.clone(),
        }
    }

    pub(crate) fn short_circuit(
        chain_id: u32,
        header: String,
        identical_to_chain_id: Option<u32>,
    ) -> Self {
        Self {
            chain_id,
            header,
            identical_to_chain_id,
            biology: chain_eval::ChainBiologyClass::default(),
            cleavage_mechanism: pvault_core::biophysics::CleavageMechanism::None,
            primary_template_source: None,
            primary_template_accession: None,
            buffer_audit: None,
            cropped_buffer_audit: None,
            covalent_heteromer: diagnostics::complex_buffer::CovalentHeteromerEvidence::NONE,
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
}

struct ReportDiagnosticOutputs<'a> {
    diagnostics: &'a mut Vec<ConstructDiagnosticItemDto>,
    pre_dedup_post_crop_diagnostics: &'a mut Vec<ConstructDiagnosticItemDto>,
    cropped_chain_ids: &'a mut Vec<u32>,
}

struct ComplexEvalOutcome {
    pairing_eval: multimer::ComplexPairingEvaluation,
    cofactors: Vec<dto::CofactorAnnotationDto>,
    post_crop_diagnostics: Vec<ConstructDiagnosticItemDto>,
    post_crop_resolved_codes: Vec<dto::ChainPassedChecksDto>,
}

/// P0-3b: Downgrades monomer `AlreadySolved` -> `HomologComplexKnown` whenever DOMAK 3D detected a
/// truncated globular fold (`TRUNCATED_GLOBULAR_DOMAIN`), rewriting `novelty_note` and clearing
/// monomer assembly diagnostics so PDB novelty never claims a chopped fragment is already solved.
fn downgrade_truncated_monomer_novelty(
    stoichiometry: ComplexStoichiometryKind,
    valid_summaries: &[ChainEvaluatedSummary],
    novelty_eval: &mut multimer::PdbNoveltyEvaluation,
    diagnostics: &[ConstructDiagnosticItemDto],
) {
    if stoichiometry != ComplexStoichiometryKind::Monomer
        || novelty_eval.novelty_status != ConstructNoveltyStatus::AlreadySolved
        || !diagnostics
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::TruncatedGlobularDomain)
    {
        return;
    }
    novelty_eval.novelty_status = ConstructNoveltyStatus::HomologComplexKnown;
    novelty_eval.monomer_assembly_diagnostics.clear();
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
        diagnostics::complex_buffer::evaluate_complex_colysis_ph_diagnostics_with_policy(
            valid_summaries,
            ctx.valid_subset.stoichiometry,
            policy,
            out.diagnostics,
            out.pre_dedup_post_crop_diagnostics,
        );
        // INV-PR3-RW9-INLINE-COLYSIS-PH-6 & INV-PR3-RW19-POST-CROP-DELTA-10:
        // Deduplicate per-chain pre-dedup post_crop diagnostics strictly AFTER complex-level
        // `evaluate_complex_colysis_ph_diagnostics` has reconciled both raw and cropped slices,
        // and strictly BEFORE non-buffer complex/novelty-phase diagnostics (such as
        // `PDB_NATIVE_HOMOOLIGOMER_INFO` or `MULTIMER_PAIRING_SKIPPED` carrying `chain_id: Some(1)`)
        // are appended to `out.diagnostics`, so complex-only rows never falsely populate
        // `post_crop.resolved_codes`.
        let (post_crop_diagnostics, post_crop_resolved_codes) =
            dedup_all_reconciled_post_crop_diagnostics(
                out.diagnostics,
                std::mem::take(out.pre_dedup_post_crop_diagnostics),
            );
        let pairing_ctx = MultimerPairingContext {
            vault_name: ctx.audit.query.vault_name,
            is_uniref_vault: self.is_uniref_or_metagenomic_vault(ctx.audit.query.vault_name),
            has_paralog_competition: !novelty_eval.paralog_competition_diagnostics.is_empty(),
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
            out.diagnostics,
        );
        let cofactors = Self::collect_complex_cofactors_with_host(
            valid_summaries,
            policy.effective_host,
            out.diagnostics,
        );
        downgrade_truncated_monomer_novelty(
            ctx.valid_subset.stoichiometry,
            valid_summaries,
            novelty_eval,
            out.diagnostics,
        );
        out.diagnostics
            .append(&mut novelty_eval.paralog_competition_diagnostics);
        out.diagnostics
            .append(&mut novelty_eval.monomer_assembly_diagnostics);
        append_novelty_diagnostics(
            novelty_eval.novelty_status,
            &novelty_eval.novelty_note,
            &novelty_eval.shared_pdb_assemblies,
            out.diagnostics,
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
            .then(|| input.prepared.first())
            .flatten();
        let primary_parent_ref = input
            .resolved_parents
            .first()
            .and_then(Option::as_ref)
            .map(|p| p.residues.as_slice());
        let explicit_primary_cargo = primary_parent_ref
            .or_else(|| primary_prepared.map(|p| p.cargo_chain.residues.as_slice()));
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
        let is_uniref_or_metagenomic = self.is_uniref_or_metagenomic_vault(input.query.vault_name);
        let mut outcome = Self::evaluate_optional_batch_and_dms_with_cofactor_locks(
            BatchDmsResidues {
                batch_ref: explicit_primary_cargo,
                dms_frame,
                parent_folded_core_cargo_span,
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
        )?;
        if let Some(ref mut entries) = outcome.batch_leaderboard {
            if let (Some(h_table), Some(seqs)) = (
                primary_hoisted.filter(|h| h.sampled_rows >= 2),
                input.query.batch_construct_seqs,
            ) {
                let parent_folded_core_cols = explicit_primary_cargo
                    .zip(parent_folded_core_cargo_span)
                    .and_then(|(parent, span)| {
                        chain_eval::project_cargo_span_to_centroid_cols(
                            parent,
                            &h_table.centroid_residues,
                            span,
                        )
                    });
                reanchor_parent_anchored_top_defects(
                    h_table,
                    explicit_primary_cargo,
                    parent_folded_core_cols,
                    seqs,
                    entries,
                );
            }
            normalize_unanchored_self_anchored_divergent_top_defect(has_explicit_primary, entries);
            // INV-BATCH-OUTLIER-WARN-3: emit `BATCH_HETEROGENEOUS_FAMILIES_WARN` whenever >= 1
            // non-empty unaligned protein or nucleotide-like outlier is present (`EMPTY_SEQUENCE`
            // and `INVALID_SEQUENCE_INPUT` already emit their dedicated `InputValidation` warnings).
            let outlier_count = entries
                .iter()
                .filter(|e| {
                    e.is_unaligned_outlier
                        && e.top_defect != "EMPTY_SEQUENCE"
                        && e.top_defect != "INVALID_SEQUENCE_INPUT"
                })
                .count();
            if outlier_count >= 1 {
                outcome.skipped_diagnostics.push(
                    ConstructDiagnosticItemDto::for_complex(
                        ConstructDiagnosticSeverity::Warning,
                        ConstructDiagnosticCategory::EvolutionaryEpistasis,
                        AuditDiagnosticCode::BatchHeterogeneousFamiliesWarn,
                        format!(
                            "Batch ranking (`construct_seqs`) flagged {outlier_count}/{} entries as unaligned outliers; `construct_seqs` ranks single-family variant panels against the seeded cluster rather than heterogeneous multi-family protein panels.",
                            entries.len()
                        ),
                    )
                    .with_remediation(
                        "Evaluate unrelated protein families via separate `audit_construct` calls or restrict `construct_seqs` to variants of a single homologous family.",
                    ),
                );
            }
        }
        Ok(outcome)
    }

    fn resolve_catalog_novelty_and_spines(
        self,
        input: &AuditCoreRequest<'_>,
        cargo_chains: &[ParsedFastaChain],
        cargo_partition: &SequenceEquivalencePartition,
        chain_modes: &[ChainAuditExecutionMode],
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
        let effective_hits: std::borrow::Cow<'_, ChainStructuralHitCsr> = if has_catalog_exp
            && let Some(p3d) = self.structure_vault()
            && let Some(merged) = Self::union_resolved_template_catalog_into_novelty_hits(
                p3d,
                cargo_chains,
                chain_modes,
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
            chain_modes,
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
        let mut diagnostics = Vec::new();
        let mut pre_dedup_post_crop_diagnostics = Vec::new();
        let mut cropped_chain_ids = Vec::new();
        let mut chains = Vec::with_capacity(input.prepared.len());
        let mut chain_summaries = Vec::with_capacity(input.prepared.len());
        let mut primary_hoisted: Option<HoistedClusterEpistasisTable> = None;
        let mut primary_mpnn_handoff: Option<chain_eval::mpnn::PrimaryChainMpnnHandoff> = None;

        let partitions = PreparedAuditPartitions::from_prepared(input.prepared);
        let cargo_classes = &partitions.partition.cargo_core_classes;
        let expressed_classes = &partitions.partition.expressed_identity_classes;
        let valid_subset = ValidProteinSubsetSummary::from_prepared_and_modes(
            input.prepared,
            &partitions.chain_modes,
            cargo_classes,
        );

        let (mut novelty_eval, chain_spines) = self.resolve_catalog_novelty_and_spines(
            &input,
            &partitions.cargo_chains,
            cargo_classes,
            &partitions.chain_modes,
        );
        let (effective_paired_counts, paired_tax_ids) = self.resolve_effective_pairing_and_taxa(
            &input,
            &partitions.cargo_chains,
            &partitions.chain_modes,
            &valid_subset.valid_indices,
            valid_subset.partition(cargo_classes),
            &novelty_eval.shared_pdb_assemblies,
        );
        let mut diag_out = ReportDiagnosticOutputs {
            diagnostics: &mut diagnostics,
            pre_dedup_post_crop_diagnostics: &mut pre_dedup_post_crop_diagnostics,
            cropped_chain_ids: &mut cropped_chain_ids,
        };
        let primary_cofactor_pocket_mask = self.evaluate_all_audit_chains(
            &input,
            &AuditChainsEvalContext {
                partition: expressed_classes,
                cargo_partition: cargo_classes,
                chain_spines: &chain_spines,
                paired_tax_ids: &paired_tax_ids,
                stoichiometry: valid_subset.stoichiometry,
            },
            &mut AuditChainsEvalOutputs {
                chains: &mut chains,
                chain_summaries: &mut chain_summaries,
                diag_out: &mut diag_out,
                primary_hoisted: &mut primary_hoisted,
                primary_mpnn_handoff: &mut primary_mpnn_handoff,
            },
        );

        let complex_eval = self.finalize_complex_level_evaluation(
            &ComplexEvalInputs {
                audit: &input,
                valid_subset: &valid_subset,
                full_partition: cargo_classes,
                effective_paired_counts,
                chain_summaries: &chain_summaries,
            },
            &mut novelty_eval,
            &mut diag_out,
        );

        let mut batch_dms = self.finalize_optional_primary_batch_and_dms(
            &input,
            primary_hoisted.as_ref(),
            primary_cofactor_pocket_mask.as_deref(),
            chains.first(),
            primary_mpnn_handoff.as_mut(),
        )?;
        Ok(finalize_diagnostics_and_assemble_report(
            &input,
            &mut batch_dms,
            NormalizedReportAssembly {
                novelty_eval,
                pairing_eval: complex_eval.pairing_eval,
                cofactors: complex_eval.cofactors,
                chains,
                batch_dms: chain_eval::BatchAndDmsEvalOutcome::default(),
                diagnostics,
                post_crop_diagnostics: complex_eval.post_crop_diagnostics,
                post_crop_resolved_codes: complex_eval.post_crop_resolved_codes,
                cropped_chain_ids,
            },
        ))
    }

    fn populate_short_circuit_class_slots(
        prepared: &[PreparedChain],
        class: &sibling_assembly::SubunitEquivalenceClass,
        chain_slots: &mut [Option<ChainViabilityDto>],
        summary_slots: &mut [Option<ChainEvaluatedSummary>],
    ) {
        let rep_idx = class.rep_idx;
        let rep_prep = &prepared[rep_idx];
        let rep_dto = build_short_circuit_chain_dto(
            rep_idx,
            &rep_prep.expressed_chain,
            rep_prep.execution_mode,
        );
        let rep_chain_id = rep_dto.chain_id;
        for &m in &class.member_indices {
            if m == rep_idx {
                continue;
            }
            let mut copy = build_short_circuit_chain_dto(
                m,
                &prepared[m].expressed_chain,
                prepared[m].execution_mode,
            );
            copy.identical_to_chain_id = Some(rep_chain_id);
            summary_slots[m] = Some(ChainEvaluatedSummary::short_circuit(
                copy.chain_id,
                copy.header.clone(),
                Some(rep_chain_id),
            ));
            chain_slots[m] = Some(copy);
        }
        summary_slots[rep_idx] = Some(ChainEvaluatedSummary::short_circuit(
            rep_chain_id,
            rep_dto.header.clone(),
            None,
        ));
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
    prepared: &[PreparedChain],
    chain_slots: Vec<Option<ChainViabilityDto>>,
    summary_slots: Vec<Option<ChainEvaluatedSummary>>,
    chains: &mut Vec<ChainViabilityDto>,
    chain_summaries: &mut Vec<ChainEvaluatedSummary>,
) {
    chains.reserve(prepared.len());
    chain_summaries.reserve(prepared.len());
    for (idx, (slot, sum_slot)) in chain_slots.into_iter().zip(summary_slots).enumerate() {
        let dto = slot.unwrap_or_else(|| {
            build_short_circuit_chain_dto(
                idx,
                &prepared[idx].expressed_chain,
                prepared[idx].execution_mode,
            )
        });
        let summary = sum_slot.unwrap_or_else(|| {
            ChainEvaluatedSummary::short_circuit(
                dto.chain_id,
                dto.header.clone(),
                dto.identical_to_chain_id,
            )
        });
        chains.push(dto);
        chain_summaries.push(summary);
    }
}

impl<S: VaultStorage> AuditSvc<'_, S> {
    /// Evaluates every expressed-sequence equivalence class in `eval_ctx.partition` ONCE on its
    /// canonical representative and projects the resulting [`ChainViabilityDto`] and
    /// [`ChainEvaluatedSummary`] bit-identically onto every duplicate copy (`INV-SEAM-5`),
    /// eliminating post-hoc `spines_share_3d_eval_state` heuristics and per-copy 3D/cofactor/rescue
    /// divergence by construction.
    fn evaluate_all_audit_chains(
        self,
        input: &AuditCoreRequest<'_>,
        eval_ctx: &AuditChainsEvalContext<'_>,
        out: &mut AuditChainsEvalOutputs<'_, '_>,
    ) -> Option<Vec<bool>> {
        let n = input.prepared.len();
        let is_monomer = n == 1;
        let mut chain_slots: Vec<Option<ChainViabilityDto>> = vec![None; n];
        let mut summary_slots: Vec<Option<ChainEvaluatedSummary>> = vec![None; n];
        let mut primary_cofactor_pocket_mask: Option<Vec<bool>> = None;

        for class in eval_ctx.partition.classes() {
            let rep_idx = class.rep_idx;
            let rep_prep = &input.prepared[rep_idx];
            if rep_prep.execution_mode.is_short_circuit() {
                Self::populate_short_circuit_class_slots(
                    input.prepared,
                    class,
                    &mut chain_slots,
                    &mut summary_slots,
                );
                continue;
            }

            let chain_eval::SingleChainAuditOutput {
                dto: rep_dto,
                summary: rep_summary,
                diagnostics: mut rep_diags,
                hoisted: hoisted_opt,
                expressed_cofactor_pocket_mask,
                mpnn_cache,
                primary_3d,
            } = self.evaluate_single_chain_audit(&SingleChainAuditInput {
                idx: rep_idx,
                execution_mode: rep_prep.execution_mode,
                stoichiometry: eval_ctx.stoichiometry,
                paired_tax_ids: eval_ctx.paired_tax_ids,
                expressed_chain: &rep_prep.expressed_chain,
                chain: &rep_prep.eval_chain,
                builtin_fusion: rep_prep.builtin_fusion,
                cluster_hits: input.primary_clusters.hits_for_chain(rep_idx),
                exact_member_anchor: input.exact_member_anchors.get(rep_idx).copied().flatten(),
                explicit_parent: input.resolved_parents.get(rep_idx).and_then(Option::as_ref),
                bundle_opt: input.primary_bundles.get(rep_idx),
                query: input.query,
                cluster_pin: input.cluster_pin.for_chain(rep_idx, is_monomer),
                seeded_unique_member_sid: (rep_idx == 0 && is_monomer)
                    .then_some(input.seeded_unique_member_sid)
                    .flatten(),
                spine: &eval_ctx.chain_spines[rep_idx],
                is_multi_copy_expressed_class: class.is_multi_copy()
                    || eval_ctx
                        .cargo_partition
                        .class_for_chain(rep_idx)
                        .is_some_and(SubunitEquivalenceClass::is_multi_copy),
            });
            if rep_idx == 0 {
                if let Some((_, _, h_table)) = hoisted_opt {
                    *out.primary_hoisted = Some(h_table);
                }
                *out.primary_mpnn_handoff = Some(chain_eval::mpnn::PrimaryChainMpnnHandoff {
                    mpnn_cache,
                    primary_3d,
                    cargo_residues: rep_prep.cargo_chain.residues.clone(),
                });
                primary_cofactor_pocket_mask = expressed_cofactor_pocket_mask;
            }
            if let Some(parent) = input.resolved_parents.get(rep_idx).and_then(Option::as_ref) {
                escalate_explicit_parent_mismatch_on_rep_diags(
                    &rep_dto,
                    rep_prep,
                    parent,
                    &mut rep_diags.raw,
                    &mut rep_diags.full_post_crop,
                );
            }
            let rep_was_cropped = !rep_diags.full_post_crop.is_empty();
            out.diag_out.diagnostics.extend(rep_diags.raw);
            out.diag_out
                .pre_dedup_post_crop_diagnostics
                .extend(rep_diags.full_post_crop);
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
    chain_modes: &'a [ChainAuditExecutionMode],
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
    chain_modes: Vec<ChainAuditExecutionMode>,
    partition: SubunitEquivalencePartition,
}

impl PreparedAuditPartitions {
    fn from_prepared(prepared: &[PreparedChain]) -> Self {
        let cargo_chains: Vec<ParsedFastaChain> =
            prepared.iter().map(|p| p.cargo_chain.clone()).collect();
        let chain_modes: Vec<ChainAuditExecutionMode> =
            prepared.iter().map(|p| p.execution_mode).collect();
        let partition = SubunitEquivalencePartition::from_prepared_chains(prepared);
        Self {
            cargo_chains,
            chain_modes,
            partition,
        }
    }
}

pub(crate) struct AuditChainsEvalContext<'a> {
    pub(crate) partition: &'a SequenceEquivalencePartition,
    pub(crate) cargo_partition: &'a SequenceEquivalencePartition,
    pub(crate) chain_spines: &'a [chain_eval::PrecomputedChainSpine],
    pub(crate) paired_tax_ids: &'a [TaxId],
    pub(crate) stoichiometry: ComplexStoichiometryKind,
}

fn restamp_variant_fasta_snippet(snippet: &str, rep_header: &str, copy_header: &str) -> String {
    if rep_header == copy_header {
        return snippet.to_owned();
    }
    let Some(rest) = snippet.strip_prefix('>') else {
        return snippet.to_owned();
    };
    if let Some(after_rep) = rest.strip_prefix(rep_header)
        && (after_rep.is_empty()
            || after_rep.starts_with('_')
            || after_rep.starts_with(' ')
            || after_rep.starts_with('\n')
            || after_rep.starts_with('|'))
    {
        return format!(">{copy_header}{after_rep}");
    }
    snippet.to_owned()
}

fn project_copy_chain_dto(
    rep_dto: &ChainViabilityDto,
    rep_header: &str,
    copy_idx: usize,
    copy_header: &str,
) -> ChainViabilityDto {
    let mut copy = rep_dto.clone();
    copy.chain_id = u32::try_from(copy_idx + 1).unwrap_or(1);
    copy_header.clone_into(&mut copy.header);
    copy.identical_to_chain_id = Some(rep_dto.chain_id);
    copy.backup_orthologs.clear();
    for v in &mut copy.recommended_variants {
        if let Some(ref mut snippet) = v.fasta_snippet {
            *snippet = restamp_variant_fasta_snippet(snippet, rep_header, copy_header);
        }
    }
    copy
}

#[derive(Clone)]
struct BatchSeqProjection {
    at_col: Vec<Option<Residue>>,
    pos_at_col: Vec<Option<ConstructPos1>>,
    insertions: Vec<(usize, usize, u16, Option<ConstructPos1>)>,
    insertions_by_span: std::collections::BTreeMap<(usize, usize), u16>,
    aligned_positions: u16,
    exact_matches: u16,
    cassette_offset: usize,
    stripped_n_cassette: bool,
}

impl BatchSeqProjection {
    #[inline]
    fn aligned_pct_id(&self) -> f32 {
        if self.aligned_positions == 0 {
            0.0
        } else {
            f32::from(self.exact_matches) * 100.0 / f32::from(self.aligned_positions)
        }
    }

    #[inline]
    fn aligned_envelope(&self) -> Option<(usize, usize)> {
        let first = self.at_col.iter().position(Option::is_some)?;
        let last = self.at_col.iter().rposition(Option::is_some)?;
        Some((first, last))
    }

    /// Normalizes a single missing initiator `Met1` column after canonical N-terminal synthetic
    /// tag/protease cassette peeling (`RW-3`), matching `evaluator.rs` in lockstep.
    fn normalize_stripped_initiator_met(
        &mut self,
        initiator_col: usize,
        ref_initiator_aa: Option<Residue>,
    ) {
        if self.stripped_n_cassette
            && ref_initiator_aa == Some(Residue::M)
            && self.at_col.get(initiator_col).is_some_and(Option::is_none)
            && self
                .at_col
                .get(initiator_col.saturating_add(1))
                .is_some_and(Option::is_some)
        {
            self.at_col[initiator_col] = Some(Residue::M);
            self.pos_at_col[initiator_col] =
                batch_construct_pos1_from_offset(self.cassette_offset, 0);
        }
    }
}

#[inline]
fn batch_construct_pos1_from_offset(offset0: usize, q_idx: usize) -> Option<ConstructPos1> {
    offset0
        .checked_add(q_idx)
        .and_then(|p0| p0.checked_add(1))
        .and_then(|p1| u16::try_from(p1).ok())
        .and_then(ConstructPos1::new)
}

fn build_batch_seq_projection_from_pairs(
    centroid: &[Residue],
    scored_slice: &[Residue],
    cassette_offset: usize,
    stripped_n_cassette: bool,
    pairs: &[(u16, u16)],
) -> BatchSeqProjection {
    let c_len = centroid.len();
    let mut at_col = vec![None; c_len];
    let mut pos_at_col = vec![None; c_len];
    let mut insertions = Vec::new();
    let mut insertions_by_span = std::collections::BTreeMap::new();
    let mut aligned_positions = 0u16;
    let mut exact_matches = 0u16;
    let mut prev_aligned: Option<(usize, usize)> = None;

    for &(q_u16, c_u16) in pairs {
        let q_idx = usize::from(q_u16);
        let c_idx = usize::from(c_u16);
        if c_idx >= c_len {
            continue;
        }
        let Some(&aa) = scored_slice.get(q_idx) else {
            continue;
        };
        at_col[c_idx] = Some(aa);
        pos_at_col[c_idx] = batch_construct_pos1_from_offset(cassette_offset, q_idx);
        aligned_positions = aligned_positions.saturating_add(1);
        if aa == centroid[c_idx] {
            exact_matches = exact_matches.saturating_add(1);
        }
        if let Some((prev_q, prev_c)) = prev_aligned {
            let gap_q = q_idx.saturating_sub(prev_q + 1);
            if gap_q > 0 {
                let ins_len = u16::try_from(gap_q).unwrap_or(u16::MAX);
                let after_pos = batch_construct_pos1_from_offset(cassette_offset, prev_q);
                insertions.push((prev_c, c_idx, ins_len, after_pos));
                insertions_by_span.insert((prev_c, c_idx), ins_len);
            }
        }
        prev_aligned = Some((q_idx, c_idx));
    }
    BatchSeqProjection {
        at_col,
        pos_at_col,
        insertions,
        insertions_by_span,
        aligned_positions,
        exact_matches,
        cassette_offset,
        stripped_n_cassette,
    }
}

fn project_batch_seq_onto_centroid(
    h_table: &HoistedClusterEpistasisTable,
    raw_residues: &[Residue],
) -> BatchSeqProjection {
    let centroid = &h_table.centroid_residues;
    let stripped = strip_non_homologous_terminal_cassette_detailed(raw_residues, centroid);
    let Some(parent_proj) =
        pvault_core::epistasis::ParentCentroidProjection::build(stripped.slice, centroid)
    else {
        return BatchSeqProjection {
            at_col: vec![None; centroid.len()],
            pos_at_col: vec![None; centroid.len()],
            insertions: Vec::new(),
            insertions_by_span: std::collections::BTreeMap::new(),
            aligned_positions: 0,
            exact_matches: 0,
            cassette_offset: stripped.offset0,
            stripped_n_cassette: stripped.stripped_n_cassette,
        };
    };
    build_batch_seq_projection_from_pairs(
        centroid,
        stripped.slice,
        stripped.offset0,
        stripped.stripped_n_cassette,
        parent_proj.parent_pairs(),
    )
}

fn project_batch_cand_via_parent_onto_centroid(
    h_table: &HoistedClusterEpistasisTable,
    raw_residues: &[Residue],
    parent_map: &pvault_core::epistasis::ParentCentroidProjection,
    min_aligned_cols: u16,
    scratch: &mut ParentReanchorScratch,
) -> BatchSeqProjection {
    let centroid = &h_table.centroid_residues;
    let stripped = strip_non_homologous_terminal_cassette_detailed(raw_residues, centroid);
    match pvault_core::epistasis::project_candidate_via_parent_to_centroid_pairs_into(
        pvault_core::epistasis::ParentMediatedProjectionRequest {
            cand_slice: stripped.slice,
            parent: parent_map,
            mode: pvault_core::epistasis::ParentMediatedProjectionMode::StrictParentAnchored,
            min_aligned_cols,
        },
        &mut scratch.aligner,
        &mut scratch.cand_parent_pairs,
        &mut scratch.out_pairs,
    ) {
        pvault_core::epistasis::ParentMediatedProjectionOutcome::ProjectedOneToOneToCentroid => {
            build_batch_seq_projection_from_pairs(
                centroid,
                stripped.slice,
                stripped.offset0,
                stripped.stripped_n_cassette,
                parent_map.parent_pairs(),
            )
        }
        pvault_core::epistasis::ParentMediatedProjectionOutcome::ProjectedIntoPairs => {
            build_batch_seq_projection_from_pairs(
                centroid,
                stripped.slice,
                stripped.offset0,
                stripped.stripped_n_cassette,
                &scratch.out_pairs,
            )
        }
        pvault_core::epistasis::ParentMediatedProjectionOutcome::FallbackToDirectCentroid => {
            project_batch_seq_onto_centroid(h_table, raw_residues)
        }
    }
}

struct ParentReanchorScratch {
    aligner: pvault_core::search::AlignerScratch,
    cand_parent_pairs: Vec<(u16, u16)>,
    out_pairs: Vec<(u16, u16)>,
}

impl ParentReanchorScratch {
    fn new() -> Self {
        Self {
            aligner: pvault_core::search::AlignerScratch::new(),
            cand_parent_pairs: Vec::new(),
            out_pairs: Vec::new(),
        }
    }
}

#[inline]
fn batch_valid_rows_mask(sampled_rows: u16) -> SampledRowBitmask {
    let mut words = [0u64; SAMPLED_ROW_BITMASK_WORDS];
    let n = usize::from(sampled_rows).min(SAMPLED_ROW_BITMASK_WORDS * 64);
    let full_words = n >> 6;
    let rem_bits = n & 63;
    for slot in words.iter_mut().take(full_words) {
        *slot = u64::MAX;
    }
    if full_words < SAMPLED_ROW_BITMASK_WORDS && rem_bits > 0 {
        words[full_words] = (1u64 << rem_bits) - 1;
    }
    SampledRowBitmask(words)
}

#[inline]
fn batch_mask_and(a: SampledRowBitmask, b: SampledRowBitmask) -> SampledRowBitmask {
    let mut out = [0u64; SAMPLED_ROW_BITMASK_WORDS];
    for ((dst, &lhs), &rhs) in out.iter_mut().zip(a.0.iter()).zip(b.0.iter()) {
        *dst = lhs & rhs;
    }
    SampledRowBitmask(out)
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Masked row counts <= 1024 fit losslessly in f32 mantissa"
)]
fn score_parent_relative_insertion_full(
    h_table: &HoistedClusterEpistasisTable,
    left_col: usize,
    right_col: usize,
    inserted_len: u16,
) -> f32 {
    let profiles = h_table.column_indel_profiles();
    if inserted_len == 0 || left_col >= right_col || right_col >= profiles.len() {
        return 0.0;
    }
    let sampled_rows = h_table.sampled_rows;
    let f_cont = if right_col == left_col + 1 {
        profiles[right_col].junction_co_occ
    } else if sampled_rows > 0 {
        let valid_mask = batch_valid_rows_mask(sampled_rows);
        let masks = h_table.column_residue_masks();
        let left_m = masks
            .get(left_col)
            .map_or_else(SampledRowBitmask::default, |m| {
                batch_mask_and(m[NON_GAP_BITMASK_SLOT], valid_mask)
            });
        let right_m = masks
            .get(right_col)
            .map_or_else(SampledRowBitmask::default, |m| {
                batch_mask_and(m[NON_GAP_BITMASK_SLOT], valid_mask)
            });
        (left_m.and_popcnt(right_m) as f32) / f32::from(sampled_rows)
    } else {
        1.0
    };
    let f_gap = (1.0 - f_cont).clamp(0.0, 1.0);
    let n_eff = if sampled_rows == 0
        || !h_table.effective_neff.is_finite()
        || h_table.effective_neff <= 0.0
    {
        0.0
    } else {
        h_table.effective_neff.min(f32::from(sampled_rows))
    };
    let denom = n_eff + HMM_TRANS_DIRICHLET_BETA;
    let a_mi = (n_eff * f_gap + HMM_TRANS_DIRICHLET_BETA * HMM_PRIOR_MI) / denom;
    let a_mm_ins = (1.0 - a_mi).max(1e-12);
    let open_bits = (a_mi.max(1e-12) / a_mm_ins).log2().min(0.0);
    let close_bits = HMM_PRIOR_IM.log2();
    let extend_bits = f32::from(inserted_len - 1) * HMM_PRIOR_II.log2();
    let left_p = profiles[left_col];
    let right_p = profiles[right_col];
    let mean_occ = f32::midpoint(left_p.match_occupancy, right_p.match_occupancy);
    let mean_info = f32::midpoint(left_p.match_info_bits, right_p.match_info_bits);
    (open_bits + close_bits + extend_bits - mean_occ * mean_info).min(close_bits)
}

fn format_parent_relative_deletion(
    start_col: usize,
    end_col: usize,
    cand_pos_at_col: &[Option<ConstructPos1>],
    penalty_bits: f32,
) -> (u16, String) {
    let start_col_1based = u16::try_from(start_col.saturating_add(1)).unwrap_or(u16::MAX);
    let end_col_1based = u16::try_from(end_col.saturating_add(1)).unwrap_or(u16::MAX);
    let del_len = end_col_1based
        .saturating_sub(start_col_1based)
        .saturating_add(1);
    let construct_after_pos = cand_pos_at_col[..start_col]
        .iter()
        .rev()
        .flatten()
        .copied()
        .next();
    let construct_before_pos = cand_pos_at_col
        .get(end_col + 1..)
        .into_iter()
        .flat_map(|slice| slice.iter().flatten().copied())
        .next();
    let anchor_pos = construct_after_pos
        .or(construct_before_pos)
        .map_or(start_col_1based, ConstructPos1::get);
    let formatted = match (construct_after_pos, construct_before_pos) {
        (Some(after), Some(before)) => {
            format!(
                "DEL {}^{} (-{del_len}aa, {penalty_bits:+.2})",
                after.get(),
                before.get()
            )
        }
        (None, Some(before)) => {
            format!(
                "DEL N-term<{} (-{del_len}aa, {penalty_bits:+.2})",
                before.get()
            )
        }
        (Some(after), None) => {
            format!(
                "DEL C-term>{} (-{del_len}aa, {penalty_bits:+.2})",
                after.get()
            )
        }
        (None, None) => {
            if start_col_1based == end_col_1based {
                format!("DEL {start_col_1based} ({penalty_bits:+.2})")
            } else {
                format!("DEL {start_col_1based}..{end_col_1based} ({penalty_bits:+.2})")
            }
        }
    };
    (anchor_pos, formatted)
}

fn find_worst_parent_relative_indel(
    h_table: &HoistedClusterEpistasisTable,
    parent: &BatchSeqProjection,
    cand: &BatchSeqProjection,
    parent_env: (usize, usize),
    deletion_policy: BatchDeletionPolicy,
) -> Option<(f32, usize, u16, String)> {
    let profiles = h_table.column_indel_profiles();
    let c_len = parent
        .at_col
        .len()
        .min(cand.at_col.len())
        .min(profiles.len());
    let mut best: Option<(f32, usize, u16, String)> = None;
    let mut consider = |penalty: f32, col: usize, pos: u16, label: String| {
        let better = best.as_ref().is_none_or(|b| {
            penalty
                .total_cmp(&b.0)
                .then_with(|| (col, pos).cmp(&(b.1, b.2)))
                .is_lt()
        });
        if better {
            best = Some((penalty, col, pos, label));
        }
    };

    let mut col = 0usize;
    while col < c_len {
        if parent.at_col[col].is_some() && cand.at_col[col].is_none() {
            let run_start = col;
            while col + 1 < c_len
                && parent.at_col[col + 1].is_some()
                && cand.at_col[col + 1].is_none()
            {
                col += 1;
            }
            let penalty = score_batch_deletion_run_with_policy(
                profiles,
                run_start,
                col,
                parent_env,
                deletion_policy,
            );
            let (anchor_pos, label) =
                format_parent_relative_deletion(run_start, col, &cand.pos_at_col, penalty);
            consider(penalty, run_start, anchor_pos, label);
        }
        col += 1;
    }

    for &(left_col, right_col, cand_ins_len, after_pos) in &cand.insertions {
        let parent_ins_len = parent
            .insertions_by_span
            .get(&(left_col, right_col))
            .copied()
            .unwrap_or(0);
        if cand_ins_len <= parent_ins_len {
            continue;
        }
        let extra_len = cand_ins_len - parent_ins_len;
        let penalty = if parent_ins_len == 0 {
            score_parent_relative_insertion_full(h_table, left_col, right_col, cand_ins_len)
        } else {
            f32::from(extra_len) * HMM_PRIOR_II.log2()
        };
        let fallback_col1 = u16::try_from(left_col.saturating_add(1)).unwrap_or(u16::MAX);
        let anchor = after_pos.map_or(fallback_col1, ConstructPos1::get);
        let label = format!("INS {anchor}+{extra_len} ({penalty:+.2})");
        consider(penalty, left_col, anchor, label);
    }
    best
}

fn compute_parent_relative_top_defect(
    h_table: &HoistedClusterEpistasisTable,
    parent: &BatchSeqProjection,
    cand: &BatchSeqProjection,
    parent_env: (usize, usize),
    deletion_policy: BatchDeletionPolicy,
) -> String {
    let c_len = parent
        .at_col
        .len()
        .min(cand.at_col.len())
        .min(h_table.dms_delta_e.len());
    let mut worst_sub: Option<(f32, usize, u16, Residue, Residue)> = None;
    for col_idx in 0..c_len {
        let (Some(p_aa), Some(c_aa)) = (parent.at_col[col_idx], cand.at_col[col_idx]) else {
            continue;
        };
        if p_aa == c_aa {
            continue;
        }
        let p_score = h_table.dms_delta_e[col_idx]
            .get(p_aa.as_usize())
            .copied()
            .unwrap_or(0.0);
        let c_score = h_table.dms_delta_e[col_idx]
            .get(c_aa.as_usize())
            .copied()
            .unwrap_or(0.0);
        let rel_delta = c_score - p_score;
        let display_pos1 = cand.pos_at_col[col_idx].map_or_else(
            || u16::try_from(col_idx.saturating_add(1)).unwrap_or(u16::MAX),
            ConstructPos1::get,
        );
        if worst_sub.is_none_or(|w| {
            rel_delta
                .total_cmp(&w.0)
                .then_with(|| (col_idx, display_pos1).cmp(&(w.1, w.2)))
                .is_lt()
        }) {
            worst_sub = Some((rel_delta, col_idx, display_pos1, p_aa, c_aa));
        }
    }

    let worst_indel =
        find_worst_parent_relative_indel(h_table, parent, cand, parent_env, deletion_policy);
    if let Some((indel_penalty, _, _, indel_label)) = worst_indel
        && worst_sub.is_none_or(|(sub_delta, _, _, _, _)| indel_penalty < sub_delta)
    {
        return indel_label;
    }
    if let Some((rel_delta, _, pos1, p_aa, c_aa)) = worst_sub {
        return format!(
            "{}{pos1}{} ({rel_delta:+.2})",
            p_aa.to_char(),
            c_aa.to_char()
        );
    }
    "WT".to_string()
}

fn resolve_authoritative_batch_parent(
    h_table: &HoistedClusterEpistasisTable,
    explicit_primary_cargo: Option<&[Residue]>,
    batch_seqs: &[String],
) -> Option<(
    BatchSeqProjection,
    pvault_core::epistasis::ParentCentroidProjection,
    u16,
)> {
    let centroid = &h_table.centroid_residues;
    let c_len = centroid.len();
    if c_len == 0 {
        return None;
    }
    let min_aligned_cols = u16::try_from((c_len / 4).clamp(1, 20)).unwrap_or(20);
    let centroid_aa0 = centroid.first().copied();
    if let Some(explicit_res) = explicit_primary_cargo {
        let stripped = strip_non_homologous_terminal_cassette_detailed(explicit_res, centroid);
        if let Some(parent_map) =
            pvault_core::epistasis::ParentCentroidProjection::build(stripped.slice, centroid)
        {
            let mut proj = build_batch_seq_projection_from_pairs(
                centroid,
                stripped.slice,
                stripped.offset0,
                stripped.stripped_n_cassette,
                parent_map.parent_pairs(),
            );
            proj.normalize_stripped_initiator_met(0, centroid_aa0);
            if proj.aligned_positions >= min_aligned_cols
                && proj.aligned_pct_id() >= MIN_BATCH_PARENT_CLADE_BRIDGE_PCT
            {
                return Some((proj, parent_map, min_aligned_cols));
            }
        }
    }
    let (raw_auto, parent_map) =
        h_table.resolve_auto_batch_parent_with_raw(batch_seqs, min_aligned_cols)?;
    let stripped = strip_non_homologous_terminal_cassette_detailed(&raw_auto, centroid);
    let mut proj = build_batch_seq_projection_from_pairs(
        centroid,
        stripped.slice,
        stripped.offset0,
        stripped.stripped_n_cassette,
        parent_map.parent_pairs(),
    );
    proj.normalize_stripped_initiator_met(0, centroid_aa0);
    (proj.aligned_positions > 0).then_some((proj, parent_map, min_aligned_cols))
}

/// Constructs a tag-masked [`chain_eval::DmsConstructFrame`] in expressed 1-based coordinates by
/// intersecting `prepared`'s stripped cargo span with `primary_chain.cleavage_profile.mature_span`
/// whenever N- or C-terminal proteolytic/signal-peptide cleavage occurred (`INV-DMS-FRAME-PARITY-1`,
/// `INV-DMS-COFACTOR-LOCK-1`, `coherence.rs` Rule 8).
fn build_dms_construct_frame<'a>(
    prepared: &'a PreparedChain,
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

/// Re-anchors `top_defect` on every non-outlier [`BatchRankingMode::ParentAnchored`] batch entry
/// strictly relative to the single authoritative parent construct (`INV-W4C-BATCH-PARENT-DEFECT-2`),
/// preventing constant centroid overhangs shared with WT from drowning out true point mutations.
fn reanchor_parent_anchored_top_defects(
    h_table: &HoistedClusterEpistasisTable,
    explicit_primary_cargo: Option<&[Residue]>,
    parent_folded_core_cols: Option<(usize, usize)>,
    batch_seqs: &[String],
    entries: &mut [ConstructBatchRankEntry],
) {
    if !entries
        .iter()
        .any(|e| !e.is_unaligned_outlier && e.ranking_mode == BatchRankingMode::ParentAnchored)
    {
        return;
    }
    let Some((parent, parent_map, min_aligned_cols)) =
        resolve_authoritative_batch_parent(h_table, explicit_primary_cargo, batch_seqs)
    else {
        return;
    };
    let Some(parent_env) = parent.aligned_envelope() else {
        return;
    };
    let initiator_col = parent_env.0;
    let ref_initiator_aa = parent.at_col.get(initiator_col).copied().flatten();
    let deletion_policy = BatchDeletionPolicy {
        parent_folded_core_cols,
    };
    let mut scratch = ParentReanchorScratch::new();
    for entry in entries {
        if entry.is_unaligned_outlier
            || entry.ranking_mode != BatchRankingMode::ParentAnchored
            || entry.fitness_source == Some(pvault_core::epistasis::FitnessSource::Mpnn3dOnly)
        {
            continue;
        }
        let idx = usize::from(entry.construct_idx);
        let Some(raw_seq) = batch_seqs.get(idx) else {
            continue;
        };
        let Ok((_, cand_res)) = parse_labeled_construct_sequence_tolerant(raw_seq, idx) else {
            continue;
        };
        if cand_res.is_empty() {
            continue;
        }
        let mut cand = project_batch_cand_via_parent_onto_centroid(
            h_table,
            &cand_res,
            &parent_map,
            min_aligned_cols,
            &mut scratch,
        );
        cand.normalize_stripped_initiator_met(initiator_col, ref_initiator_aa);
        entry.top_defect = compute_parent_relative_top_defect(
            h_table,
            &parent,
            &cand,
            parent_env,
            deletion_policy,
        );
    }
}

/// Partitions reconciled pre-dedup post-crop diagnostics by `chain_id` and executes
/// [`dedup_post_crop_against_raw`] per chain strictly AFTER complex-level co-lysis pH directives
/// have reconciled both raw and cropped slices (`INV-PR3-RW9-INLINE-COLYSIS-PH-6`,
/// `INV-PR3-RW19-POST-CROP-DELTA-10`).
fn dedup_all_reconciled_post_crop_diagnostics(
    reconciled_raw: &[ConstructDiagnosticItemDto],
    pre_dedup_post_crop: Vec<ConstructDiagnosticItemDto>,
) -> (
    Vec<ConstructDiagnosticItemDto>,
    Vec<dto::ChainPassedChecksDto>,
) {
    if pre_dedup_post_crop.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let mut complex_rows = Vec::new();
    let mut per_chain: std::collections::BTreeMap<u32, Vec<ConstructDiagnosticItemDto>> =
        std::collections::BTreeMap::new();
    for diag in pre_dedup_post_crop {
        if let Some(cid) = diag.chain_id {
            per_chain.entry(cid).or_default().push(diag);
        } else {
            complex_rows.push(diag);
        }
    }
    let mut out_diags = Vec::new();
    let mut resolved_codes = Vec::new();
    for (cid, full_pc) in per_chain {
        let raw_for_chain: Vec<ConstructDiagnosticItemDto> = reconciled_raw
            .iter()
            .filter(|d| d.chain_id == Some(cid))
            .cloned()
            .collect();
        let res = dedup_post_crop_against_raw(&raw_for_chain, full_pc);
        out_diags.extend(res.diagnostics);
        if !res.resolved_codes.is_empty() {
            resolved_codes.push(dto::ChainPassedChecksDto {
                chain_id: cid,
                codes: res.resolved_codes,
            });
        }
    }
    out_diags.extend(complex_rows);
    (out_diags, resolved_codes)
}

struct NormalizedReportAssembly {
    novelty_eval: multimer::PdbNoveltyEvaluation,
    pairing_eval: multimer::ComplexPairingEvaluation,
    cofactors: Vec<CofactorAnnotationDto>,
    chains: Vec<ChainViabilityDto>,
    batch_dms: chain_eval::BatchAndDmsEvalOutcome,
    diagnostics: Vec<ConstructDiagnosticItemDto>,
    post_crop_diagnostics: Vec<ConstructDiagnosticItemDto>,
    post_crop_resolved_codes: Vec<dto::ChainPassedChecksDto>,
    cropped_chain_ids: Vec<u32>,
}

const EXPLICIT_PARENT_MISMATCH_REMEDIATION: &str = "Verify that --parent matches the submitted construct's protein family (aligned indel-consistent identity must be >= 90.0% for engineered variant ΔE scoring), or omit --parent for unanchored auditing.";

const EXPLICIT_DMS_UNALIGNED_REMEDIATION: &str = "Shift scan_mutagenesis_span onto the aligned mature domain core (see cleavage_profile.mature_span or domains[]).";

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

fn finalize_audit_report_post_core(
    report: &mut ConstructAuditReportDto,
    query: &ConstructAuditQuery<'_>,
    prepared: &[PreparedChain],
    dna_translations: &[ChainDnaTranslationRecord],
    invalid_entry_indices: &[usize],
    cluster_pin: ClusterPin,
) -> anyhow::Result<()> {
    relabel_invalid_batch_leaderboard_entries(
        report.batch_leaderboard.as_deref_mut(),
        invalid_entry_indices,
    );
    dna::attach_construct_dna_report_and_hazards(report, query, prepared, dna_translations)?;
    assert_stage5_report_coherence(report, cluster_pin, "audit_construct_final");
    Ok(())
}

struct EvaluatedClassSlotTargets<'a> {
    prepared: &'a [PreparedChain],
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
            &targets.prepared[m].expressed_chain.header,
        );
        if rep_was_cropped {
            targets.cropped_chain_ids.push(copy.chain_id);
        }
        targets.summary_slots[m] =
            Some(rep_summary.for_copy(copy.chain_id, copy.header.clone(), rep_chain_id));
        targets.chain_slots[m] = Some(copy);
    }
    targets.summary_slots[rep_idx] = Some(rep_summary);
    targets.chain_slots[rep_idx] = Some(rep_dto);
}

fn relabel_invalid_batch_leaderboard_entries(
    leaderboard: Option<&mut [ConstructBatchRankEntry]>,
    invalid_entry_indices: &[usize],
) {
    if invalid_entry_indices.is_empty() {
        return;
    }
    let Some(entries) = leaderboard else {
        return;
    };
    for entry in entries {
        if invalid_entry_indices
            .binary_search(&usize::from(entry.construct_idx))
            .is_ok()
        {
            "INVALID_SEQUENCE_INPUT".clone_into(&mut entry.top_defect);
        }
    }
}

fn normalize_unanchored_self_anchored_divergent_top_defect(
    has_explicit_primary: bool,
    entries: &mut [ConstructBatchRankEntry],
) {
    if has_explicit_primary {
        return;
    }
    for entry in entries {
        if entry.rank == 1
            && !entry.is_unaligned_outlier
            && entry.ranking_mode == BatchRankingMode::DivergentOrtholog
            && entry.composite_score.abs() <= 1e-6
            && entry.delta_log_odds.abs() <= 1e-6
            && entry.epistatic_penalty.abs() <= 1e-6
            && entry.top_defect != "WT"
        {
            "ANCHOR".clone_into(&mut entry.top_defect);
        }
    }
}

fn escalate_low_identity_parent_skip_slice(diags: &mut [ConstructDiagnosticItemDto]) -> bool {
    let mut escalated = false;
    for diag in diags {
        if diag.code == AuditDiagnosticCode::EpistasisFitnessSkipped
            && diag.severity == ConstructDiagnosticSeverity::Skipped
            && diag.message.contains("aligned identity to ")
        {
            diag.severity = ConstructDiagnosticSeverity::Warning;
            if diag.remediation.is_none() {
                diag.remediation = Some(EXPLICIT_PARENT_MISMATCH_REMEDIATION.to_owned());
            }
            escalated = true;
        }
    }
    escalated
}

fn upsert_fallback_explicit_parent_mismatch_warning(
    rep_dto: &ChainViabilityDto,
    diags: &mut Vec<ConstructDiagnosticItemDto>,
    msg: &str,
) {
    if let Some(existing) = diags.iter_mut().find(|d| {
        d.code == AuditDiagnosticCode::EpistasisFitnessSkipped
            && d.chain_id == Some(rep_dto.chain_id)
            && d.severity == ConstructDiagnosticSeverity::Skipped
    }) {
        existing.severity = ConstructDiagnosticSeverity::Warning;
        msg.clone_into(&mut existing.message);
        existing.remediation = Some(EXPLICIT_PARENT_MISMATCH_REMEDIATION.to_owned());
    } else {
        diags.push(
            ConstructDiagnosticItemDto::for_chain(
                rep_dto,
                ConstructDiagnosticSeverity::Warning,
                ConstructDiagnosticCategory::EvolutionaryEpistasis,
                None,
                AuditDiagnosticCode::EpistasisFitnessSkipped,
                msg.to_owned(),
            )
            .with_remediation(EXPLICIT_PARENT_MISMATCH_REMEDIATION),
        );
    }
}

/// Escalates explicit `--parent` low-identity/unaligned abstentions to `Warning` strictly on
/// canonical non-copy chain representatives (`rep_idx`) across both `raw` and `full_post_crop`
/// diagnostics prior to Stage-4 `post_crop` deduplication (`SYN-6`, `INV-W1B-5`,
/// `INV-AUDIT-HOMOMER-STUB-3`).
fn escalate_explicit_parent_mismatch_on_rep_diags(
    rep_dto: &ChainViabilityDto,
    rep_prep: &PreparedChain,
    parent: &ResolvedParentChain,
    raw_diags: &mut Vec<ConstructDiagnosticItemDto>,
    post_crop_diags: &mut Vec<ConstructDiagnosticItemDto>,
) {
    if rep_dto.construct_fitness.is_some() {
        return;
    }
    let has_non_identity_abstention = raw_diags.iter().any(|d| {
        d.code == AuditDiagnosticCode::ParentMutationsOutsideScoredDomain
            || (d.code == AuditDiagnosticCode::EpistasisFitnessSkipped
                && d.message.contains("aligned mature-cargo coverage to "))
    });
    if has_non_identity_abstention {
        return;
    }
    let escalated_raw = escalate_low_identity_parent_skip_slice(raw_diags);
    let _ = escalate_low_identity_parent_skip_slice(post_crop_diags);
    if escalated_raw || !rep_prep.execution_mode.is_valid_protein() {
        return;
    }

    let cargo = rep_prep.cargo_chain.residues.as_slice();
    let pair_id = compute_pairwise_indel_consistent_identity(cargo, &parent.residues);
    let min_len = cargo.len().min(parent.residues.len());
    let min_aligned_cols = 25usize.min(min_len);
    let aligned = usize::from(pair_id.aligned_positions);
    let has_adequate_cov = aligned >= min_aligned_cols && aligned.saturating_mul(2) >= min_len;
    let pct_id = pair_id.pct_id();
    if has_adequate_cov && pct_id >= MIN_BATCH_PARENT_IDENTITY_PCT {
        return;
    }

    let parent_label = parent.label.trim();
    let ref_desc = if parent_label.is_empty() {
        "explicit parent".to_owned()
    } else {
        format!("parent '{parent_label}'")
    };
    let msg = if has_adequate_cov {
        format!(
            "Mutational ΔE fitness scoring abstained: aligned identity to {ref_desc} is {pct_id:.1}% (< 90.0% parent-reference threshold; explicit --parent does not share sufficient homology with the submitted construct)."
        )
    } else {
        let cov_pct = if min_len == 0 {
            0.0
        } else {
            f32::from(u16::try_from(aligned).unwrap_or(u16::MAX)) * 100.0
                / f32::from(u16::try_from(min_len).unwrap_or(u16::MAX))
        };
        format!(
            "Mutational ΔE fitness scoring abstained: homologous alignment overlap to {ref_desc} covers only {aligned}/{min_len} aa ({cov_pct:.1}%, below the 50.0% / {min_aligned_cols}-aa parent-homology overlap floor; aligned identity {pct_id:.1}%)."
        )
    };
    upsert_fallback_explicit_parent_mismatch_warning(rep_dto, raw_diags, &msg);
    if !post_crop_diags.is_empty() {
        upsert_fallback_explicit_parent_mismatch_warning(rep_dto, post_crop_diags, &msg);
    }
}

/// Escalates explicit `--dms-window` 0-aligned-column (`DmsWindowUnaligned`, e.g. 100% inside a
/// stripped terminal tag) abstentions from `Skipped` to `Warning` while keeping all-locked
/// (`DmsSkipped`, `fitness_batch_canary`) and orphan (`dms_window == None`) skips as `Skipped`
/// (`SYN-6`, `INV-W1B-5`).
fn escalate_explicit_dms_window_abstentions(
    query: &ConstructAuditQuery<'_>,
    dms_window: Option<&pvault_core::epistasis::WindowedDmsReport>,
    skipped_diagnostics: &mut [ConstructDiagnosticItemDto],
) {
    if query.dms_span.is_none() {
        return;
    }
    let Some(dms) = dms_window else {
        return;
    };
    if dms.window_cols == 0 {
        for diag in skipped_diagnostics {
            if diag.code == AuditDiagnosticCode::DmsWindowUnaligned
                && diag.severity == ConstructDiagnosticSeverity::Skipped
            {
                diag.severity = ConstructDiagnosticSeverity::Warning;
                if diag.remediation.is_none() {
                    diag.remediation = Some(EXPLICIT_DMS_UNALIGNED_REMEDIATION.to_owned());
                }
            }
        }
    }
}

fn finalize_diagnostics_and_assemble_report(
    input: &AuditCoreRequest<'_>,
    batch_dms: &mut chain_eval::BatchAndDmsEvalOutcome,
    mut parts: NormalizedReportAssembly,
) -> ConstructAuditReportDto {
    escalate_explicit_dms_window_abstentions(
        input.query,
        batch_dms.dms_window.as_ref(),
        &mut batch_dms.skipped_diagnostics,
    );
    parts
        .diagnostics
        .extend(std::mem::take(&mut batch_dms.skipped_diagnostics));
    parts.diagnostics.extend(
        input
            .extra_input_issues
            .iter()
            .cloned()
            .map(AuditIssueDto::into_raw_diagnostic),
    );
    collapse_uniform_opt_out_skipped_diagnostics(
        &parts.chains,
        input.query.policy(),
        &mut parts.diagnostics,
    );
    parts.batch_dms = std::mem::take(batch_dms);
    assemble_and_finalize_audit_report(input.query, input.cluster_pin, parts)
}

fn assemble_and_finalize_audit_report(
    query: &ConstructAuditQuery<'_>,
    cluster_pin: ClusterPin,
    mut parts: NormalizedReportAssembly,
) -> ConstructAuditReportDto {
    let (issues, checks) = partition_raw_diagnostics(parts.diagnostics);
    parts.cropped_chain_ids.sort_unstable();
    parts.cropped_chain_ids.dedup();
    let post_crop = if parts.cropped_chain_ids.is_empty()
        && parts.post_crop_diagnostics.is_empty()
        && parts.post_crop_resolved_codes.is_empty()
    {
        None
    } else {
        let (pc_issues, pc_checks) = partition_raw_diagnostics(parts.post_crop_diagnostics);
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
        status: ConstructPreFlightStatus::Pass,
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
        shared_pdb_assemblies: parts.novelty_eval.shared_pdb_assemblies,
        issues,
        checks,
        post_crop,
        chains: parts.chains,
        batch_leaderboard: parts.batch_dms.batch_leaderboard,
        dms_window: parts.batch_dms.dms_window,
        dna: None,
    };
    finalize_normalized_report(&mut report, query.detail, query.include_curves);
    assert_stage5_report_coherence(&report, cluster_pin, "assemble_and_finalize_audit_report");
    report
}
