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
mod composite_3d;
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
pub use coherence::{CoherenceViolation, CoherenceViolationKind, check_report_coherence};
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
pub use surface_and_rescue::{Cluster3dConstructEvalRequest, PreparedCluster3dConstructAudit};
pub use variants::{
    VariantSynthesisContext, synthesize_variant_panel_from_components,
    synthesize_variant_panel_with_context,
};

use chain_eval::frames::{
    CassetteStripKind, EXTREME_CTAG_EPEA, PreparedChain, TemplateCatalogBuildInput,
    is_flush_conserved_cterm_epea, is_low_complexity_sequence,
    normalize_sequence_for_batch_seeding, peel_builtin_n_fusion_hit,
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
    MIN_PROTEIN_AUDIT_PEPTIDE_LEN, finalize_empty_audit_report, finalize_normalized_report,
    partition_raw_diagnostics,
};
use multimer::MultimerPairingContext;
use pvault_core::biophysics::{
    BuiltInFusionTagHit, ConstructDiagnosticCategory, ConstructDiagnosticSeverity,
    ConstructPreFlightStatus, ExtremeCTagPolicy, MIN_MATURE_CORE_LEN, SignalPeptideOverride,
    detect_builtin_fusion_tag, scan_terminal_engineering_cassettes_with_policy,
    signal_peptide_cleavage_pos,
};
use pvault_core::epistasis::{
    BatchDeletionPolicy, BatchRankingMode, ConstructBatchRankEntry, HMM_PRIOR_II, HMM_PRIOR_IM,
    HMM_PRIOR_MI, HMM_TRANS_DIRICHLET_BETA, MIN_BATCH_PARENT_CLADE_BRIDGE_PCT,
    NON_GAP_BITMASK_SLOT, SAMPLED_ROW_BITMASK_WORDS, SampledRowBitmask,
    parse_labeled_construct_sequence_tolerant, score_batch_deletion_run_with_policy,
    strip_non_homologous_terminal_cassette_detailed,
};
use pvault_core::search::HomologSearchPassMode;
use pvault_core::types::{
    CentroidCol, ClusterId, Construct, ConstructPos1, ConstructSpan1, FrameProjection, Residue,
    SeqId, TaxId,
};
use pvault_query::StructureVaultSearchExt;
use pvault_query::colabfold::{
    ColabFoldEnvMode, ColabFoldSearchMode, ColabFoldTemplateMode, MultimerChainTaxInput,
    MultimerPairingSummary, MultimerPairingWithTaxa, ParalogPairingStrategy, ParsedFastaChain,
    SynthesizedMsaBundle, SynthesizedPairedMsa, collect_paired_species_summary_and_taxa_from_hits,
    lookup_header_accession_seq_id,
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
        AuditSvc(self).audit_construct(query)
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

/// Coordinate-frame relationship between a submitted construct sequence and an exact-member
/// vault sequence anchor (`INV-D1-EXACT-ANCHOR-4`, `INV-D3-LARGE-FUSION-TAG-AND-CTAG-GUARD-5`,
/// `size_of::<Option<...>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum ExactMemberMatchFrame {
    /// Submitted sequence matches a vault member verbatim across `1..=L` (allowing `U -> X`
    /// storage equivalence). Suppresses extreme C-terminal `C-tag` (`EPEA`) false positives.
    FullLengthVerbatim = 1,
    /// Construct N-terminus is flush (`n_synthetic_end == 0`), but a synthetic C-terminal cassette
    /// (`c_synthetic_start < L`, e.g., `GFP-EPEA`) was stripped before matching.
    CTermCassetteStripped = 2,
    /// Construct carries an N-terminal synthetic tag/protease cassette (`n_synthetic_end > 0`)
    /// stripped prior to matching the native vault member.
    NTermCassetteShifted = 3,
}

const _: () = assert!(core::mem::size_of::<ExactMemberMatchFrame>() == 1);
const _: () = assert!(core::mem::size_of::<Option<ExactMemberMatchFrame>>() == 1);

/// Resolved exact vault member identity and coordinate-frame provenance (`INV-D1-EXACT-ANCHOR-4`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ExactMemberAnchor {
    pub(crate) seq_id: SeqId,
    pub(crate) match_frame: ExactMemberMatchFrame,
}

/// Cohesive Pass-1 domain-cover indices, effective segment topologies, and complementary uncovered
/// 0-based `[s0, e0)` segments produced when Pass-2 multi-domain enrichment is warranted
/// (`INV-W2A-COVER-INTERVALS-1`).
pub(crate) struct Pass1CoverUncoveredPlan {
    pub(crate) cover_indices: Vec<usize>,
    pub(crate) cover_topologies: Vec<structural_model::DomainTopologySpan>,
    pub(crate) uncovered_segments: Vec<(usize, usize)>,
}

/// Maximum surviving Pass-2 cluster hits retained per uncovered domain segment
/// (`INV-W2A-PASS2-BOUNDED-2`).
const PASS2_MAX_HITS_PER_SEGMENT: usize = 8;
/// Minimum alignment length and query-span width (`30 aa`, matching `MIN_COMPOSITE_DOMAIN_LEN`)
/// required to admit a Pass-2 domain hit.
const PASS2_MIN_DOMAIN_ALN_LEN: u32 = 30;
/// Minimum aligned sequence identity (`25%`) required to admit a Pass-2 domain hit.
const PASS2_MIN_DOMAIN_PCT_ID: u8 = 25;
/// Minimum calibrated Karlin-Altschul bit-score (`30.0 bits`) required to admit a Pass-2 domain hit.
const PASS2_MIN_DOMAIN_BIT_SCORE: f32 = 30.0;
/// Maximum full-construct Karlin-Altschul E-value (`1e-3`, matching `MULTIDOMAIN_UNIT_MAX_E_VALUE`)
/// required to admit a Pass-2 domain hit.
const PASS2_MAX_DOMAIN_E_VALUE: f64 = 1.0e-3;
/// Minimum target centroid coverage (`50%`) for a globular domain hit unless the aligned span
/// itself covers at least `PASS2_MIN_DOMAIN_CROP_ALIGNED_COLS` (`45 aa`).
const PASS2_MIN_DOMAIN_TARGET_COV: u8 = 50;
const PASS2_MIN_DOMAIN_CROP_ALIGNED_COLS: usize = 45;
const GIANT_QUERY_PASS2_GUARD_LEN: usize = 2_048;
const ULTRA_GIANT_QUERY_PASS2_GUARD_LEN: usize = 8_192;

/// Closed length-tier policy governing bounded Pass-2 uncovered-segment enrichment on giant
/// (`> 2,048 aa`) constructs (`INV-GIANT-PASS2-ZERO-HIT-GUARD-5`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum AuditPass2FlankPolicy {
    StandardLe2048 = 0,
    Giant2049To8192 = 1,
    UltraGiantGt8192 = 2,
}

impl AuditPass2FlankPolicy {
    #[inline]
    #[must_use]
    pub(crate) const fn from_query_len(query_len: usize) -> Self {
        if query_len <= GIANT_QUERY_PASS2_GUARD_LEN {
            Self::StandardLe2048
        } else if query_len <= ULTRA_GIANT_QUERY_PASS2_GUARD_LEN {
            Self::Giant2049To8192
        } else {
            Self::UltraGiantGt8192
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn requires_significant_pass1_hit(self) -> bool {
        !matches!(self, Self::StandardLe2048)
    }

    #[inline]
    #[must_use]
    pub(crate) const fn max_secondary_flanks(self) -> usize {
        match self {
            Self::StandardLe2048 => 3,
            Self::Giant2049To8192 => 2,
            Self::UltraGiantGt8192 => 1,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn effective_segment_pass_mode(
        self,
        seg_len: usize,
        caller_mode: HomologSearchPassMode,
    ) -> HomologSearchPassMode {
        if matches!(self, Self::StandardLe2048) || seg_len <= GIANT_QUERY_PASS2_GUARD_LEN {
            caller_mode
        } else if matches!(caller_mode, HomologSearchPassMode::TwoPassAdaptive) {
            HomologSearchPassMode::SinglePassFast
        } else {
            caller_mode
        }
    }
}

/// Returns `true` iff `matched` contains at least one statistically significant Pass-1 homolog
/// hit (`bit_score >= 30.0`, `e_value <= 1e-3`, both finite) qualifying a giant (`> 2,048 aa`)
/// construct for bounded Pass-2 uncovered-flank enrichment (`INV-GIANT-PASS2-ZERO-HIT-GUARD-5`).
#[inline]
#[must_use]
pub(crate) fn has_significant_pass1_hit(
    matched: &[pvault_query::reader::TransitiveClusterHit],
) -> bool {
    matched.iter().any(|h| {
        h.bit_score.is_finite()
            && h.bit_score >= PASS2_MIN_DOMAIN_BIT_SCORE
            && h.e_value.is_finite()
            && h.e_value <= PASS2_MAX_DOMAIN_E_VALUE
    })
}

/// Query-length-only Karlin-Altschul $E$-value rescaling from an already-calibrated `bit_score`
/// $S'$ (`Karlin & Altschul 1990`; `Altschul et al. 1997`), preserving `1D-12`
/// $\lambda_{\text{PSSM}}/\lambda_{\text{B62}}$ calibration for Pass-2/Pass-3 PSSM hits while
/// adjusting the edge-corrected search space $m_{\text{eff}}(m_{\text{full}}, n)\cdot
/// N_{\text{db,eff}}(m_{\text{full}}, n)$ to full construct length.
#[must_use]
pub(crate) fn rescale_pass2_e_value_for_full_query_len(
    bit_score: f32,
    full_query_len: u16,
    target_len: u16,
    db_total_residues: u64,
    db_num_seqs: u64,
) -> f64 {
    if !bit_score.is_finite() || bit_score < 0.0 {
        return f64::INFINITY;
    }
    let params = pvault_core::search::KarlinAltschulParams::BLOSUM62_GAPPED;
    let m = f64::from(full_query_len.max(1));
    let n = f64::from(target_len.max(1));
    #[expect(
        clippy::cast_precision_loss,
        reason = "db_total_residues and db_num_seqs are continuous Karlin-Altschul search space sizes matching pvault_core::search::stats"
    )]
    let (n_db, n_seqs_raw) = (
        (db_total_residues as f64).max(n),
        if db_num_seqs == 0 {
            (db_total_residues as f64).max(n) / n.max(1.0)
        } else {
            db_num_seqs as f64
        },
    );
    let max_edge = (m - 1.0).min(n - 1.0).max(0.0);
    let edge_l = ((params.k * m * n).ln() / params.h).clamp(0.0, max_edge);
    let m_eff = (m - edge_l).max(1.0);
    let n_seqs = n_seqs_raw.min(n_db / n.max(1.0)).max(1.0);
    let n_db_eff = (n_db - n_seqs * edge_l).max(1.0);
    (m_eff * n_db_eff * (-f64::from(bit_score)).exp2()).clamp(0.0, 1.0e300)
}

/// Rebases a Pass-2 sub-segment hit into full cargo-frame coordinates, rescales strictly
/// query-length-dependent Karlin-Altschul `e_value` + `cov_query` / `pct_id_to_query`, and
/// enforces the non-trivial globular domain admission gate (`INV-W2A-PASS2-BOUNDED-2`).
pub(crate) fn rebase_and_gate_pass2_hit(
    mut sh: pvault_query::reader::TransitiveClusterHit,
    seg_s0: usize,
    full_len: usize,
    db_space: (u64, u64),
) -> Option<pvault_query::reader::TransitiveClusterHit> {
    if full_len == 0
        || sh.aln_len < PASS2_MIN_DOMAIN_ALN_LEN
        || sh.query_span.len() < PASS2_MIN_DOMAIN_ALN_LEN as usize
        || sh.pct_id_aligned < PASS2_MIN_DOMAIN_PCT_ID
        || !sh.bit_score.is_finite()
        || sh.bit_score < PASS2_MIN_DOMAIN_BIT_SCORE
    {
        return None;
    }
    let aligned_cols = usize::from(sh.matches_1d).saturating_add(usize::from(sh.mismatches_1d));
    if sh.cov_target < PASS2_MIN_DOMAIN_TARGET_COV
        && aligned_cols < PASS2_MIN_DOMAIN_CROP_ALIGNED_COLS
    {
        return None;
    }
    let off_u16 = u16::try_from(seg_s0).ok()?;
    let new_s1 = sh.query_span.start_1based().checked_add(off_u16)?;
    let new_e1 = sh.query_span.end_1based().checked_add(off_u16)?;
    if usize::from(new_e1) > full_len {
        return None;
    }
    let rebased_span = ConstructSpan1::from_raw_1based(new_s1, new_e1)?;
    let new_delta_start = sh.query_to_centroid.start_pos.checked_add(off_u16)?;
    let full_len_u16 = u16::try_from(full_len).unwrap_or(u16::MAX);
    let e_value_full = rescale_pass2_e_value_for_full_query_len(
        sh.bit_score,
        full_len_u16,
        sh.centroid_len,
        db_space.0,
        db_space.1,
    );
    if !e_value_full.is_finite() || e_value_full > PASS2_MAX_DOMAIN_E_VALUE {
        return None;
    }
    sh.query_span = rebased_span;
    sh.query_to_centroid.start_pos = new_delta_start;
    sh.e_value = e_value_full;
    sh.cov_query = u8::try_from(((aligned_cols * 100) / full_len).min(100)).unwrap_or(100);
    sh.pct_id_to_query =
        u8::try_from(((usize::from(sh.pct_id_aligned) * usize::from(sh.cov_query)) / 100).min(100))
            .unwrap_or(sh.pct_id_aligned);
    Some(sh)
}

fn overlaps_pass1_cover_or_accepted(
    cand: &pvault_query::reader::TransitiveClusterHit,
    cand_topology: &structural_model::DomainTopologySpan,
    pass1_cover_topologies: &[(ClusterId, structural_model::DomainTopologySpan)],
    accepted_pass2: &[pvault_query::reader::TransitiveClusterHit],
    seq_len: usize,
) -> bool {
    if pass1_cover_topologies
        .iter()
        .any(|(_, cov_topo)| cov_topo.overlaps(cand_topology, 10))
    {
        return true;
    }
    accepted_pass2.iter().any(|eh| {
        if eh.cluster_id != cand.cluster_id {
            return false;
        }
        let eh_topo = chain_eval::extract_effective_domain_topology(eh, seq_len);
        eh_topo.overlaps(cand_topology, 10)
    })
}

/// Merges accepted Pass-2 hits immediately behind Pass-1 cover leaders (preserving `matched[0]`
/// unconditionally at index `0`) and evicts any rejected non-cover Pass-1 entry superseded by an
/// accepted Pass-2 `(cluster_id, overlapping query_span)` hit (`INV-W2A-PASS2-BOUNDED-2`).
pub(crate) fn merge_pass2_domain_hits(
    matched: &mut Vec<pvault_query::reader::TransitiveClusterHit>,
    cover_indices: &[usize],
    accepted_pass2: Vec<pvault_query::reader::TransitiveClusterHit>,
) {
    if accepted_pass2.is_empty() || matched.is_empty() {
        return;
    }
    let old = std::mem::take(matched);
    let mut is_cover = vec![false; old.len()];
    for &idx in cover_indices {
        if let Some(slot) = is_cover.get_mut(idx) {
            *slot = true;
        }
    }
    let pass2_keys: Vec<(ClusterId, ConstructSpan1)> = accepted_pass2
        .iter()
        .map(|h| (h.cluster_id, h.query_span))
        .collect();
    let mut cover_leaders = Vec::with_capacity(cover_indices.len());
    let mut remaining_pass1 = Vec::with_capacity(old.len().saturating_sub(cover_indices.len()));
    for (idx, hit) in old.into_iter().enumerate() {
        if is_cover[idx] {
            cover_leaders.push(hit);
        } else {
            let superseded = pass2_keys.iter().any(|&(cid, sp)| {
                cid == hit.cluster_id
                    && pvault_query::reader::search::spans1_overlap(sp, hit.query_span, 10)
            });
            if !superseded {
                remaining_pass1.push(hit);
            }
        }
    }
    matched.reserve(cover_leaders.len() + accepted_pass2.len() + remaining_pass1.len());
    matched.extend(cover_leaders);
    matched.extend(accepted_pass2);
    matched.extend(remaining_pass1);
}

struct ChainAuditSearchOutcome {
    clusters: ChainClusterHitCsr,
    exact_member_anchors: Vec<Option<ExactMemberAnchor>>,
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
    pub(crate) explicit_cid: Option<ClusterId>,
    pub(crate) seeded_unique_member_sid: Option<SeqId>,
    pub(crate) seeded_from_parent: bool,
    pub(crate) extra_input_issues: &'a [AuditIssueDto],
}

/// Maximum batch candidates sampled for modal-cluster cold batch seeding (`INV-W1A-MODAL-BATCH-SEED-5`).
const MAX_MODAL_BATCH_SEED_SAMPLES: usize = 16;

/// Parsed labeled batch construct candidate retained for modal-cluster cold batch seeding.
#[derive(Clone)]
struct ParsedBatchCandidate {
    orig_idx: usize,
    label: String,
    residues: Vec<Residue>,
}

/// Deterministic per-cluster vote tally during modal-cluster cold batch seeding.
#[derive(Copy, Clone, Debug)]
struct ModalClusterVote {
    vote_count: usize,
    best_cluster_score: i32,
    best_cluster_pct_id: u8,
    best_rep_pct_id: u8,
    best_rep_score: i32,
    best_cand_idx: usize,
    /// Sampled index of `construct_seqs[0]` (`orig_idx == 0`) if it belongs to this cluster
    /// (`INV-BATCH-ANCHOR-2`), preventing cold-batch seeding from swapping `chains[0]` away from
    /// the user's submitted parent anchor.
    first_entry_cand_idx: Option<usize>,
}

fn seed_empty_chains_from_parent(
    raw_parents: &[ResolvedParentChain],
    has_suite_req: bool,
    has_candidate_seqs: bool,
    explicit_cid: &mut Option<ClusterId>,
    seeded_from_parent: &mut bool,
    parsed: &mut TolerantParsedChains,
) -> anyhow::Result<bool> {
    if has_suite_req {
        if raw_parents.len() != 1 {
            anyhow::bail!(
                "Batch construct ranking and windowed DMS scanning with parent require a single-chain parent (got {} chains)",
                raw_parents.len()
            );
        }
        let p0 = &raw_parents[0];
        if explicit_cid.is_none() {
            *explicit_cid = p0.cluster_id();
        }
        parsed.issues.clear();
        parsed.chains.push(ParsedFastaChain {
            chain_id: 0,
            header: p0.label.clone(),
            raw_header: p0.label.clone(),
            residues: p0.residues.clone(),
            termini: pvault_core::types::SequenceTermini::BOTH_INTACT,
        });
        *seeded_from_parent = true;
        return Ok(true);
    }
    if explicit_cid.is_none() && !has_candidate_seqs {
        anyhow::bail!(
            "parent requires a construct sequence/FASTA, construct_seqs batch, scan_mutagenesis_span, or cluster_id/family target"
        );
    }
    Ok(false)
}

#[derive(Copy, Clone)]
struct EmptyChainSeedSpec<'a> {
    query: &'a ConstructAuditQuery<'a>,
    raw_is_empty: bool,
    sampled_batch_candidates: &'a [ParsedBatchCandidate],
    raw_parents: &'a [ResolvedParentChain],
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
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if let Some(header_rest) = trimmed.strip_prefix('>') {
            flush(&mut cur_label, &mut cur_seq, &mut out)?;
            let tok = header_rest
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
    let segments: Vec<&str> = raw.split(':').collect();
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

struct BatchValidationResult {
    sampled_candidates: Vec<ParsedBatchCandidate>,
    empty_entry_issues: Vec<AuditIssueDto>,
}

fn validate_batch_and_dms_request(
    query: &ConstructAuditQuery<'_>,
) -> anyhow::Result<BatchValidationResult> {
    let mut sampled_candidates: Vec<ParsedBatchCandidate> = Vec::new();
    let mut empty_entry_issues: Vec<AuditIssueDto> = Vec::new();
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
            let (label, res) = parse_labeled_construct_sequence_tolerant(raw.as_ref(), idx)?;
            if res.is_empty() {
                empty_entry_issues.push(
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
        empty_entry_issues,
    })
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
        let Some(raw) = query.parent.map(str::trim).filter(|s| !s.is_empty()) else {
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
        empty_entry_issues: Vec<AuditIssueDto>,
    ) -> anyhow::Result<TolerantParsedChains> {
        if query.emit_dna.is_enabled() || query.avoid_enzymes.is_some() {
            pvault_core::dna::resolve_avoid_enzymes(query.avoid_enzymes)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
        }
        let transl_table =
            pvault_core::dna::DnaTranslTable::from_effective_host(query.policy().effective_host);
        let mut parsed = parse_audit_chains_tolerant_with_dna(
            query.fasta_or_seq,
            query.dna_input_mode,
            transl_table,
        );
        parsed.issues.extend(empty_entry_issues);
        Ok(parsed)
    }

    /// Executes the unified fast pre-flight Construct Audit (`INV-AUDIT-NO-A3M-1`) without
    /// synthesizing `.a3m` member strings, environmental MSA expansions, `.cif` coordinates, or `.tar.gz` archives.
    pub(crate) fn audit_construct(
        self,
        query: &ConstructAuditQuery<'_>,
    ) -> anyhow::Result<ConstructAuditReportDto> {
        let sanitized_vault = query.vault_name.and_then(VaultLabel::sanitize);
        let BatchValidationResult {
            sampled_candidates: sampled_batch_candidates,
            empty_entry_issues,
        } = validate_batch_and_dms_request(query)?;
        let raw_parents = self.resolve_explicit_parent_chains(query)?;
        let raw_is_empty = query.fasta_or_seq.trim().is_empty();
        let mut parsed = Self::validate_dna_and_parse_chains(query, empty_entry_issues)?;
        let mut explicit_cid = match query.cluster_selector {
            Some(sel) => Some(self.reader().resolve_cluster(sel)?),
            None => None,
        };
        let mut seeded_unique_member_sid: Option<SeqId> = None;
        let mut seeded_from_parent = false;

        if let Some(mut empty_report) = self.seed_or_bail_on_empty_chains(
            EmptyChainSeedSpec {
                query,
                raw_is_empty,
                sampled_batch_candidates: &sampled_batch_candidates,
                raw_parents: &raw_parents,
            },
            &mut explicit_cid,
            &mut seeded_unique_member_sid,
            &mut seeded_from_parent,
            &mut parsed,
        )? {
            empty_report.vault = sanitized_vault.map(VaultLabel::into_string);
            return Ok(empty_report);
        }
        if parsed.chains.len() >= 2
            && (query.batch_construct_seqs.is_some() || query.dms_span.is_some())
        {
            anyhow::bail!(
                "Batch construct ranking and windowed DMS scanning require a single-chain target (got {} chains)",
                parsed.chains.len()
            );
        }

        let mut effective_query = query.clone();
        effective_query.vault_name = sanitized_vault.as_deref();
        if seeded_unique_member_sid.is_some() {
            effective_query.candidate_seqs = self.universe_mask();
        }
        let chain_modes = self.classify_audit_chain_modes(
            &parsed,
            explicit_cid,
            seeded_unique_member_sid,
            effective_query.candidate_seqs,
        );
        let prepared = self.prepare_chains_for_audit(
            &parsed.chains,
            &chain_modes,
            explicit_cid,
            effective_query.candidate_seqs,
        )?;
        let resolved_parents = bind_resolved_parents_to_prepared_chains(&prepared, raw_parents)?;
        let cargo_chains: Vec<ParsedFastaChain> =
            prepared.iter().map(|p| p.cargo_chain.clone()).collect();

        let search_outcome = self.search_audit_chain_clusters_prepared(
            &prepared,
            &cargo_chains,
            explicit_cid,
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
            explicit_cid,
            seeded_unique_member_sid,
            seeded_from_parent,
            extra_input_issues: &parsed.issues,
        })?;
        report.dna = dna::build_construct_dna_report(
            &effective_query,
            &prepared,
            &report.chains,
            &parsed.dna_translations,
        )?;
        Ok(report)
    }

    fn classify_audit_chain_modes(
        self,
        parsed: &TolerantParsedChains,
        explicit_cid: Option<ClusterId>,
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
            let anchored_chain0 = explicit_cid.is_some() || seeded_unique_member_sid.is_some();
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
        let outer_sp = eval_chain
            .termini
            .has_intact_n_term()
            .then(|| signal_peptide_cleavage_pos(eval_chain.as_polypeptide_slice()))
            .flatten();
        let has_terminal_epea = eval_chain.residues.ends_with(&EXTREME_CTAG_EPEA);
        let scan_with_epea = scan_terminal_engineering_cassettes_with_policy(
            &eval_chain.residues,
            outer_sp,
            ExtremeCTagPolicy::Detect,
        );
        // P0-1: Strip BOTH cleavable and sterically blocked (`P1' == Pro`) terminal affinity/protease
        // cassettes on `search_cargo` while leaving `expressed_chain`, `mature_span`, and
        // `BLOCKED_PROTEASE_CLEAVAGE_SITE` untouched.
        let search_bounds = scan_with_epea.search_cargo_bounds(&eval_chain.residues);
        let n_s0 = search_bounds.start.min(eval_len);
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
        let can_strip =
            (n_s0 > 0 || c_e0 < eval_len) && c_e0.saturating_sub(n_s0) >= MIN_MATURE_CORE_LEN;
        let (cargo_residues, cargo_offset_in_eval, cassette_strip_kind, blocked_n_p1_prime_scar) =
            if can_strip {
                (
                    eval_chain.residues[n_s0..c_e0].to_vec(),
                    u16::try_from(n_s0).unwrap_or(u16::MAX),
                    CassetteStripKind::from_flags(n_s0 > 0, c_e0 < eval_len),
                    search_bounds.blocked_n_p1_prime_scar,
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
        explicit_cid: Option<ClusterId>,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> anyhow::Result<Vec<PreparedChain>> {
        let mut items = Vec::with_capacity(parsed_chains.len());
        let is_monomer = parsed_chains.len() == 1;
        for (idx, chain) in parsed_chains.iter().enumerate() {
            let mode = chain_modes
                .get(idx)
                .copied()
                .unwrap_or(ChainAuditExecutionMode::FullProtein);
            let forced_cid = (idx == 0 && is_monomer).then_some(explicit_cid).flatten();
            items.push(self.prepare_single_chain_for_audit(
                chain,
                mode,
                forced_cid,
                candidate_seqs,
            )?);
        }
        Ok(items)
    }

    fn select_modal_batch_cluster_and_seed(
        self,
        sampled: &[ParsedBatchCandidate],
        query: &ConstructAuditQuery<'_>,
    ) -> Option<(ClusterId, usize)> {
        let tally_with_mode = |pass_mode: HomologSearchPassMode| {
            let mut votes: std::collections::BTreeMap<ClusterId, ModalClusterVote> =
                std::collections::BTreeMap::new();
            for (cand_idx, cand) in sampled.iter().enumerate() {
                let norm_res = normalize_sequence_for_batch_seeding(&cand.residues);
                let hits = self.reader().search_audit_homologous_clusters(
                    norm_res,
                    None,
                    pass_mode,
                    query.candidate_seqs,
                );
                let Some(top) = hits.first() else {
                    continue;
                };
                let first_entry_cand_idx = (cand.orig_idx == 0).then_some(cand_idx);
                votes
                    .entry(top.cluster_id)
                    .and_modify(|v| {
                        v.vote_count += 1;
                        if first_entry_cand_idx.is_some() {
                            v.first_entry_cand_idx = first_entry_cand_idx;
                        }
                        if (top.alignment_score, top.pct_id_aligned)
                            > (v.best_cluster_score, v.best_cluster_pct_id)
                        {
                            v.best_cluster_score = top.alignment_score;
                            v.best_cluster_pct_id = top.pct_id_aligned;
                        }
                        if (top.pct_id_aligned, top.alignment_score)
                            > (v.best_rep_pct_id, v.best_rep_score)
                        {
                            v.best_rep_pct_id = top.pct_id_aligned;
                            v.best_rep_score = top.alignment_score;
                            v.best_cand_idx = cand_idx;
                        }
                    })
                    .or_insert(ModalClusterVote {
                        vote_count: 1,
                        best_cluster_score: top.alignment_score,
                        best_cluster_pct_id: top.pct_id_aligned,
                        best_rep_pct_id: top.pct_id_aligned,
                        best_rep_score: top.alignment_score,
                        best_cand_idx: cand_idx,
                        first_entry_cand_idx,
                    });
            }
            votes
                .into_iter()
                .max_by_key(|&(cid, v)| {
                    (
                        v.vote_count,
                        v.best_cluster_score,
                        v.best_cluster_pct_id,
                        core::cmp::Reverse(cid),
                    )
                })
                .map(|(cid, v)| (cid, v.first_entry_cand_idx.unwrap_or(v.best_cand_idx)))
        };

        tally_with_mode(HomologSearchPassMode::SinglePassFast).or_else(|| {
            (query.pass_mode != HomologSearchPassMode::SinglePassFast)
                .then(|| tally_with_mode(query.pass_mode))
                .flatten()
        })
    }

    fn seed_or_bail_on_empty_chains(
        self,
        spec: EmptyChainSeedSpec<'_>,
        explicit_cid: &mut Option<ClusterId>,
        seeded_unique_member_sid: &mut Option<SeqId>,
        seeded_from_parent: &mut bool,
        parsed: &mut TolerantParsedChains,
    ) -> anyhow::Result<Option<ConstructAuditReportDto>> {
        let query = spec.query;
        if !parsed.chains.is_empty() {
            return Ok(None);
        }
        let has_suite_req = query.batch_construct_seqs.is_some() || query.dms_span.is_some();
        if !spec.raw_is_empty {
            if has_suite_req {
                anyhow::bail!(
                    "construct_seq/fasta_query must contain at least one canonical amino acid"
                );
            }
            return Ok(Some(finalize_empty_audit_report(
                query.policy(),
                std::mem::take(&mut parsed.issues),
            )));
        }

        if !spec.raw_parents.is_empty()
            && seed_empty_chains_from_parent(
                spec.raw_parents,
                has_suite_req,
                query.candidate_seqs.is_some(),
                explicit_cid,
                seeded_from_parent,
                parsed,
            )?
        {
            return Ok(None);
        }

        if explicit_cid.is_none() && !spec.sampled_batch_candidates.is_empty() {
            let Some((modal_cid, rep_idx)) =
                self.select_modal_batch_cluster_and_seed(spec.sampled_batch_candidates, query)
            else {
                anyhow::bail!(
                    "No homologous cluster found for any sampled construct_seqs candidate in the active vault/filter"
                );
            };
            let rep = &spec.sampled_batch_candidates[rep_idx];
            *explicit_cid = Some(modal_cid);
            parsed.issues.clear();
            parsed.chains.push(ParsedFastaChain {
                chain_id: 0,
                header: rep.label.clone(),
                raw_header: rep.label.clone(),
                residues: rep.residues.clone(),
                termini: pvault_core::types::SequenceTermini::BOTH_INTACT,
            });
            return Ok(None);
        }

        if spec.sampled_batch_candidates.is_empty()
            && let Some(cand_bm) = query.candidate_seqs
            && let Some(done) = self.try_seed_from_candidate_bitmap(
                cand_bm,
                explicit_cid,
                seeded_unique_member_sid,
                parsed,
            )?
            && done
        {
            return Ok(None);
        }

        if let Some(cid) = *explicit_cid {
            let profile = self.reader().unpack_centroid_profile(cid)?;
            if !profile.residues.is_empty() {
                parsed.issues.clear();
                let centroid_hdr = format!("cluster_{}_centroid", cid.get());
                let termini = self.reader().cluster_centroid_termini(cid);
                parsed.chains.push(ParsedFastaChain {
                    chain_id: 0,
                    header: centroid_hdr.clone(),
                    raw_header: centroid_hdr,
                    residues: profile.residues,
                    termini,
                });
                return Ok(None);
            }
        }

        if has_suite_req {
            anyhow::bail!(
                "scan_mutagenesis_span / construct_seqs requires a resolved cluster_id/family or homologous construct sequence"
            );
        }
        Ok(Some(finalize_empty_audit_report(
            query.policy(),
            std::mem::take(&mut parsed.issues),
        )))
    }

    fn try_seed_from_candidate_bitmap(
        self,
        cand_bm: &RoaringBitmap,
        explicit_cid: &mut Option<ClusterId>,
        seeded_unique_member_sid: &mut Option<SeqId>,
        parsed: &mut TolerantParsedChains,
    ) -> anyhow::Result<Option<bool>> {
        if cand_bm.is_empty() {
            anyhow::bail!("candidate_seqs / WHERE filter matched 0 sequences");
        }
        if cand_bm.len() == 1 {
            let raw_sid = cand_bm
                .min()
                .ok_or_else(|| anyhow::anyhow!("Empty singleton candidate bitmap"))?;
            let sid =
                SeqId::new(raw_sid).ok_or_else(|| anyhow::anyhow!("Invalid SeqId {raw_sid}"))?;
            if self.reader().seq_entry(sid).is_none()
                || self.universe_mask().is_some_and(|u| !u.contains(raw_sid))
            {
                anyhow::bail!("Unique candidate sequence (seq_id={raw_sid}) is out of bounds");
            }
            let member_cid = self.reader().index_view().cluster_id_for_seq(sid);
            if let Some(exp_cid) = *explicit_cid
                && member_cid != Some(exp_cid)
            {
                anyhow::bail!(
                    "Unique candidate sequence (seq_id={raw_sid}) belongs to cluster {:?}, which does not match requested cluster_id {}",
                    member_cid.map(ClusterId::get),
                    exp_cid.get()
                );
            }
            let residues = self.reader().decode_sequence(sid)?;
            if residues.is_empty() {
                anyhow::bail!("Unique candidate sequence (seq_id={raw_sid}) has empty sequence");
            }
            let (acc, desc) = self
                .reader()
                .metadata()
                .get_header(sid)
                .unwrap_or_else(|_| (format!("seq_{raw_sid}"), String::new()));
            let raw_header = if desc.is_empty() {
                acc.clone()
            } else {
                format!("{acc} {desc}")
            };
            let termini = self.reader().seq_termini_at(sid);
            parsed.issues.clear();
            parsed.chains.push(ParsedFastaChain {
                chain_id: 0,
                header: acc,
                raw_header,
                residues,
                termini,
            });
            *seeded_unique_member_sid = Some(sid);
            return Ok(Some(true));
        }

        if let Some(exp_cid) = *explicit_cid {
            let meta = self
                .reader()
                .cluster_meta(exp_cid)
                .ok_or_else(|| anyhow::anyhow!("ClusterId {} out of bounds", exp_cid.get()))?;
            if cand_bm.range_cardinality(meta.seq_id_range()) == 0 {
                anyhow::bail!(
                    "candidate_seqs / WHERE filter matched 0 sequences inside cluster_id {}",
                    exp_cid.get()
                );
            }
            return Ok(Some(false));
        }

        let mut inferred_cid: Option<ClusterId> = None;
        let view = self.reader().index_view();
        for raw_sid in cand_bm {
            let sid =
                SeqId::new(raw_sid).ok_or_else(|| anyhow::anyhow!("Invalid SeqId {raw_sid}"))?;
            let cid = view
                .cluster_id_for_seq(sid)
                .ok_or_else(|| anyhow::anyhow!("SeqId {raw_sid} out of bounds"))?;
            match inferred_cid {
                None => inferred_cid = Some(cid),
                Some(prev) if prev == cid => {}
                Some(prev) => {
                    anyhow::bail!(
                        "Multi-sequence WHERE filter spans multiple clusters ({} and {}); narrow to a single cluster or single sequence, or provide construct_seq",
                        prev.get(),
                        cid.get()
                    );
                }
            }
        }
        *explicit_cid = inferred_cid;
        Ok(Some(false))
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
            explicit_cid: None,
            seeded_unique_member_sid: None,
            seeded_from_parent: false,
            extra_input_issues: &[],
        })
        .unwrap_or_default()
    }
}

fn group_members_by_exact_cargo(
    active_members: &[usize],
    cargo_chains: &[ParsedFastaChain],
) -> Vec<(usize, Vec<usize>)> {
    let mut exact_subgroups: Vec<(usize, Vec<usize>)> = Vec::new();
    for &m in active_members {
        let seq = cargo_chains[m].residues.as_slice();
        if let Some((_, members)) = exact_subgroups
            .iter_mut()
            .find(|(rep, _)| cargo_chains[*rep].residues.as_slice() == seq)
        {
            members.push(m);
        } else {
            exact_subgroups.push((m, vec![m]));
        }
    }
    exact_subgroups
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
                None,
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
            None,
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

    fn build_exact_probe_variants(
        residues: &[Residue],
        blocked_n_p1_prime_scar: bool,
    ) -> Vec<(ExactMemberMatchFrame, Vec<Residue>)> {
        let mut variants: Vec<(ExactMemberMatchFrame, Vec<Residue>)> = Vec::with_capacity(6);
        variants.push((ExactMemberMatchFrame::FullLengthVerbatim, residues.to_vec()));
        if residues.contains(&Residue::U) {
            let ux: Vec<Residue> = residues
                .iter()
                .map(|&r| if r == Residue::U { Residue::X } else { r })
                .collect();
            variants.push((ExactMemberMatchFrame::FullLengthVerbatim, ux));
        }
        // P0-1: When `search_cargo_bounds()` stripped a blocked N-terminal protease motif (e.g.,
        // `MGSSHHHHHHENLYFQ`) leaving a single `P1' == Pro` scar immediately before initiator `M`,
        // probe skipping that leading `P` scar so exact-member lookup resolves WT cargo (e.g.,
        // `P0A910` OmpA) directly onto its canonical cluster without misclassifying native `PM...`.
        if blocked_n_p1_prime_scar
            && residues.len() > MIN_MATURE_CORE_LEN
            && residues[0] == Residue::P
            && residues[1] == Residue::M
        {
            let scar_stripped = &residues[1..];
            variants.push((
                ExactMemberMatchFrame::NTermCassetteShifted,
                scar_stripped.to_vec(),
            ));
            if scar_stripped.contains(&Residue::U) {
                let ux: Vec<Residue> = scar_stripped
                    .iter()
                    .map(|&r| if r == Residue::U { Residue::X } else { r })
                    .collect();
                variants.push((ExactMemberMatchFrame::NTermCassetteShifted, ux));
            }
        }
        let cassette = pvault_core::biophysics::scan_terminal_engineering_cassettes(residues, None);
        let bounds = cassette.search_cargo_bounds(residues);
        let core_s0 = bounds.start.min(residues.len());
        let core_e0 = bounds.end.min(residues.len()).max(core_s0);
        if (core_s0 > 0 || core_e0 < residues.len())
            && (core_e0 - core_s0) >= pvault_core::biophysics::MIN_MATURE_CORE_LEN
        {
            let frame = if core_s0 > 0 {
                ExactMemberMatchFrame::NTermCassetteShifted
            } else {
                ExactMemberMatchFrame::CTermCassetteStripped
            };
            let core_slice = &residues[core_s0..core_e0];
            variants.push((frame, core_slice.to_vec()));
            if core_slice.contains(&Residue::U) {
                let core_ux: Vec<Residue> = core_slice
                    .iter()
                    .map(|&r| if r == Residue::U { Residue::X } else { r })
                    .collect();
                variants.push((frame, core_ux));
            }
            if bounds.blocked_n_p1_prime_scar
                && core_slice.len() > MIN_MATURE_CORE_LEN
                && core_slice[0] == Residue::P
                && core_slice[1] == Residue::M
            {
                variants.push((
                    ExactMemberMatchFrame::NTermCassetteShifted,
                    core_slice[1..].to_vec(),
                ));
            }
        }
        variants
    }

    fn probe_exact_member_stage1(
        self,
        variants: &[(ExactMemberMatchFrame, Vec<Residue>)],
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> Option<(ClusterId, ExactMemberAnchor)> {
        // Stage 1a: Pass-1 CentroidArena exact probe (zero DP, zero DeltaArena)
        for (frame, seq) in variants {
            if let Some((cid, sid)) = self
                .reader()
                .find_exact_centroid_seq_id(seq, candidate_seqs)
            {
                return Some((
                    cid,
                    ExactMemberAnchor {
                        seq_id: sid,
                        match_frame: *frame,
                    },
                ));
            }
        }
        // Stage 1b: Bounded compact-vault zone-pruned member probe (O(1) skip on > 512k vaults)
        for (frame, seq) in variants {
            if let Some((cid, sid)) = self
                .reader()
                .find_exact_member_in_compact_vault(seq, candidate_seqs)
            {
                return Some((
                    cid,
                    ExactMemberAnchor {
                        seq_id: sid,
                        match_frame: *frame,
                    },
                ));
            }
        }
        None
    }

    fn probe_exact_member_stage2(
        self,
        matched: &[pvault_query::reader::search::TransitiveClusterHit],
        variants: &[(ExactMemberMatchFrame, Vec<Residue>)],
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> Option<(ClusterId, ExactMemberAnchor)> {
        if matched.is_empty() {
            return None;
        }
        let cand_cids: Vec<ClusterId> = matched.iter().take(16).map(|h| h.cluster_id).collect();
        for (frame, seq) in variants {
            if let Some((cid, sid)) =
                self.reader()
                    .find_exact_member_in_clusters(&cand_cids, seq, candidate_seqs)
            {
                return Some((
                    cid,
                    ExactMemberAnchor {
                        seq_id: sid,
                        match_frame: *frame,
                    },
                ));
            }
        }
        None
    }

    fn search_single_audit_chain_clusters(
        self,
        residues: &[Residue],
        blocked_n_p1_prime_scar: bool,
        search_forced_cid: Option<ClusterId>,
        mut promote_primary_cid: Option<ClusterId>,
        pass_mode: HomologSearchPassMode,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> (
        Vec<pvault_query::reader::TransitiveClusterHit>,
        Option<ExactMemberAnchor>,
    ) {
        let probe_variants = Self::build_exact_probe_variants(residues, blocked_n_p1_prime_scar);
        let mut exact_anchor: Option<ExactMemberAnchor> = None;
        if let Some((exact_cid, anchor)) =
            self.probe_exact_member_stage1(&probe_variants, candidate_seqs)
        {
            exact_anchor = Some(anchor);
            if search_forced_cid.is_none() && promote_primary_cid.is_none() {
                promote_primary_cid = Some(exact_cid);
            }
        }

        let mut matched = self.reader().search_audit_homologous_clusters(
            residues,
            search_forced_cid,
            pass_mode,
            candidate_seqs,
        );
        if exact_anchor.is_none()
            && let Some((exact_cid, anchor)) =
                self.probe_exact_member_stage2(&matched, &probe_variants, candidate_seqs)
        {
            exact_anchor = Some(anchor);
            if search_forced_cid.is_none() && promote_primary_cid.is_none() {
                promote_primary_cid = Some(exact_cid);
            }
        }
        if let Some(p_cid) = promote_primary_cid {
            if let Some(pos) = matched.iter().position(|h| h.cluster_id == p_cid) {
                if pos > 0 {
                    let exact_hit = matched.remove(pos);
                    matched.insert(0, exact_hit);
                }
            } else if let Some(exact_hit) = self
                .reader()
                .search_audit_homologous_clusters(residues, Some(p_cid), pass_mode, candidate_seqs)
                .into_iter()
                .next()
            {
                matched.insert(0, exact_hit);
            }
        } else if exact_anchor.is_none() && search_forced_cid.is_none() {
            self.stabilize_shallow_cluster_with_near_exact_member(
                residues,
                candidate_seqs,
                &mut matched,
            );
        }
        if search_forced_cid.is_none() {
            self.enrich_uncovered_domain_segments_pass2(
                residues,
                pass_mode,
                candidate_seqs,
                &mut matched,
            );
        }
        matched.truncate(512);
        (matched, exact_anchor)
    }
}

#[derive(Copy, Clone)]
struct DeeperNearExactCandidate {
    hit_idx: usize,
    cluster_id: ClusterId,
    member_count: u32,
    exact_matches: usize,
    best_tier: pvault_core::types::ReferenceAccessionTier,
}

/// Transitive, permutation-invariant two-phase winner selection among qualifying deeper clusters
/// (`INV-PR4-TIEBAND-STAB-2`): Phase A finds the unique canonical leader maximizing exact matches,
/// and Phase B picks the best `(Reverse(best_tier), member_count, exact_matches, Reverse(cid))`
/// within `<= 0.5%` identity of that canonical leader.
fn select_deeper_near_exact_winner(qualifying: &[DeeperNearExactCandidate]) -> Option<usize> {
    let leader_exact = qualifying
        .iter()
        .max_by_key(|c| {
            (
                c.exact_matches,
                core::cmp::Reverse(c.best_tier),
                c.member_count,
                core::cmp::Reverse(c.cluster_id.get()),
            )
        })?
        .exact_matches;
    let min_exact_x200 = leader_exact.saturating_mul(199);
    qualifying
        .iter()
        .filter(|c| c.exact_matches.saturating_mul(200) >= min_exact_x200)
        .max_by_key(|c| {
            (
                core::cmp::Reverse(c.best_tier),
                c.member_count,
                c.exact_matches,
                core::cmp::Reverse(c.cluster_id.get()),
            )
        })
        .map(|c| c.hit_idx)
}

impl<S: VaultStorage> AuditSvc<'_, S> {
    /// Bounded, tenant-isolated shallow-cluster near-exact member stabilization
    /// (`INV-PR4-TIEBAND-STAB-2`, `INV-PSSM-TENANT-FILTER-ISOLATION-6`, `RW-14`):
    /// when `exact_anchor` is absent and `matched[0]` is a shallow cluster (`member_count < 16`),
    /// checks up to `24` overlapping deeper clusters (`member_count >= 16` and `>= 4x` leader depth)
    /// for a qualifying exact-length near-exact member (`mismatches <= (L / 50).max(1)` for `L >= 25`)
    /// honoring `candidate_seqs` on every candidate including `first_seq_id`.
    fn stabilize_shallow_cluster_with_near_exact_member(
        self,
        residues: &[Residue],
        candidate_seqs: Option<&RoaringBitmap>,
        matched: &mut [pvault_query::reader::TransitiveClusterHit],
    ) {
        const MIN_NEAR_EXACT_QUERY_LEN: usize = 25;
        const SHALLOW_LEADER_MAX_MEMBERS: u32 = 16;
        const MAX_DEEPER_CLUSTERS_SCANNED: usize = 24;
        const MAX_NEAR_EXACT_PREDECODE_CANDIDATES: usize = 256;
        const MAX_NEAR_EXACT_DECODE_CAP: usize = 32;

        let q_len = residues.len();
        if q_len < MIN_NEAR_EXACT_QUERY_LEN
            || matched.len() < 2
            || matched[0].member_count >= SHALLOW_LEADER_MAX_MEMBERS
            || candidate_seqs.is_some_and(RoaringBitmap::is_empty)
        {
            return;
        }
        let max_mismatches = (q_len / 50).max(1);
        let top_span = matched[0].query_span;
        let min_deeper_members =
            SHALLOW_LEADER_MAX_MEMBERS.max(matched[0].member_count.saturating_mul(4));
        let mut scratch: Vec<Residue> = Vec::with_capacity(q_len);
        let caps = (
            MAX_NEAR_EXACT_PREDECODE_CANDIDATES,
            MAX_NEAR_EXACT_DECODE_CAP,
        );

        let base_best = self.best_near_exact_member_in_cluster(
            matched[0].cluster_id,
            residues,
            max_mismatches,
            candidate_seqs,
            caps,
            &mut scratch,
        );
        let mut qualifying: Vec<DeeperNearExactCandidate> = Vec::new();
        for (idx, hit) in matched
            .iter()
            .enumerate()
            .take(MAX_DEEPER_CLUSTERS_SCANNED)
            .skip(1)
        {
            if hit.member_count < min_deeper_members
                || !pvault_query::reader::search::spans1_overlap(hit.query_span, top_span, 10)
            {
                continue;
            }
            let Some((exact_matches, best_tier)) = self.best_near_exact_member_in_cluster(
                hit.cluster_id,
                residues,
                max_mismatches,
                candidate_seqs,
                caps,
                &mut scratch,
            ) else {
                continue;
            };
            let beats_base = match base_best {
                None => true,
                Some((base_ex, base_tier)) => {
                    exact_matches > base_ex
                        || (exact_matches.saturating_mul(200) >= base_ex.saturating_mul(199)
                            && (best_tier < base_tier
                                || hit.member_count > matched[0].member_count))
                }
            };
            if beats_base {
                qualifying.push(DeeperNearExactCandidate {
                    hit_idx: idx,
                    cluster_id: hit.cluster_id,
                    member_count: hit.member_count,
                    exact_matches,
                    best_tier,
                });
            }
        }
        if let Some(winner_idx) = select_deeper_near_exact_winner(&qualifying)
            && winner_idx > 0
        {
            matched[0..=winner_idx].rotate_right(1);
        }
    }

    fn best_near_exact_member_in_cluster(
        self,
        cid: ClusterId,
        residues: &[Residue],
        max_mismatches: usize,
        candidate_seqs: Option<&RoaringBitmap>,
        caps: (usize, usize),
        scratch: &mut Vec<Residue>,
    ) -> Option<(usize, pvault_core::types::ReferenceAccessionTier)> {
        let (predecode_cap, decode_cap) = caps;
        let reader = self.reader();
        let view = reader.index_view();
        let meta = view.cluster_meta(cid)?;
        let meta_arena = reader.metadata();
        let q_len = residues.len();
        let min_exact = q_len.saturating_sub(max_mismatches);

        let mut candidates: Vec<(pvault_core::types::ReferenceAccessionTier, SeqId)> =
            Vec::with_capacity(predecode_cap.min(64));
        // Includes `first_seq_id` (centroid) alongside non-centroid members while enforcing `candidate_seqs`.
        for raw_id in meta.seq_id_range() {
            if let Some(bm) = candidate_seqs
                && !bm.contains(raw_id)
            {
                continue;
            }
            let Some(sid) = SeqId::new(raw_id) else {
                continue;
            };
            if view
                .seq_entry(sid)
                .is_none_or(|e| usize::from(e.seq_len) != q_len)
            {
                continue;
            }
            let tier = pvault_core::types::ReferenceAccessionTier::classify(
                meta_arena.get_accession(sid).ok().as_deref(),
            );
            candidates.push((tier, sid));
            if candidates.len() >= predecode_cap {
                break;
            }
        }
        if candidates.is_empty() {
            return None;
        }
        candidates.sort_unstable();

        let mut cluster_cache = None;
        let mut best: Option<(usize, pvault_core::types::ReferenceAccessionTier)> = None;
        for (tier, sid) in candidates.into_iter().take(decode_cap) {
            if reader
                .decode_sequence_with_cluster_cache(sid, &mut cluster_cache, scratch)
                .is_err()
                || scratch.len() != q_len
            {
                continue;
            }
            let mut mismatches = 0usize;
            for (&a, &b) in residues.iter().zip(scratch.iter()) {
                if a != b {
                    mismatches += 1;
                    if mismatches > max_mismatches {
                        break;
                    }
                }
            }
            if mismatches > max_mismatches {
                continue;
            }
            let exact = q_len - mismatches;
            if exact >= min_exact
                && best.is_none_or(|(prev_ex, prev_tier)| {
                    exact > prev_ex || (exact == prev_ex && tier < prev_tier)
                })
            {
                best = Some((exact, tier));
                if exact == q_len && tier.is_reviewed_swissprot() {
                    break;
                }
            }
        }
        best
    }

    /// Bounded iterative Pass-2 sub-segment cluster search over uncovered `>= 45 aa` globular
    /// flanks left by Pass-1 non-overlapping cover (`INV-W2A-COVER-INTERVALS-1`,
    /// `INV-W2A-PASS2-BOUNDED-2`, `INV-GIANT-PASS2-ZERO-HIT-GUARD-5`, `P0-4`): hard-capped at
    /// `<= 3` secondary flanks (`<= 2` for `2,049..=8,192 aa`, `<= 1` for `> 8,192 aa`), skipping
    /// all secondary searches on giant (`> 2,048 aa`) queries when Pass 1 returned zero
    /// significant hits, and skipping 1D low-complexity/IDR or SP/TM overhangs.
    fn enrich_uncovered_domain_segments_pass2(
        self,
        residues: &[Residue],
        pass_mode: HomologSearchPassMode,
        candidate_seqs: Option<&RoaringBitmap>,
        matched: &mut Vec<pvault_query::reader::TransitiveClusterHit>,
    ) {
        let flank_policy = AuditPass2FlankPolicy::from_query_len(residues.len());
        if flank_policy.requires_significant_pass1_hit() && !has_significant_pass1_hit(matched) {
            return;
        }
        let max_secondary_flanks = flank_policy.max_secondary_flanks();
        let Some(Pass1CoverUncoveredPlan {
            cover_indices,
            cover_topologies,
            uncovered_segments: initial_uncovered,
        }) = Self::pass1_cover_indices_and_uncovered_segments(matched, residues.len())
        else {
            return;
        };
        let topo_spans = pvault_core::biophysics::compute_soluble_core_crop(
            pvault_core::types::PolypeptideSlice::full_length(residues),
        )
        .topology_spans;
        if initial_uncovered.iter().all(|&(s0, e0)| {
            chain_eval::is_flank_idr_or_sp_tm_overhang(residues, s0, e0, &topo_spans)
        }) {
            return;
        }
        let view = self.reader().index_view();
        let db_num_seqs = (view.num_clusters() as u64).max(1);
        let actual_residues = (view.centroid_arena().len() as u64).saturating_mul(8) / 5;
        let db_space = (actual_residues.max(db_num_seqs), db_num_seqs);

        let pass1_cover_topologies: Vec<(ClusterId, structural_model::DomainTopologySpan)> =
            cover_indices
                .iter()
                .zip(cover_topologies)
                .map(|(&idx, topo)| (matched[idx].cluster_id, topo))
                .collect();
        let mut accepted_pass2: Vec<pvault_query::reader::TransitiveClusterHit> = Vec::new();
        let mut visited_flanks: Vec<(usize, usize)> = Vec::with_capacity(max_secondary_flanks);
        let mut flanks_searched = 0usize;

        while flanks_searched < max_secondary_flanks {
            let current_uncovered = if flanks_searched == 0 {
                initial_uncovered.clone()
            } else {
                let mut cover_refs: Vec<&pvault_query::reader::TransitiveClusterHit> =
                    cover_indices.iter().map(|&idx| &matched[idx]).collect();
                cover_refs.extend(accepted_pass2.iter());
                Self::find_uncovered_domain_segments_from_cover(
                    &cover_refs,
                    residues.len(),
                    45,
                    max_secondary_flanks,
                )
            };
            let Some((seg_s0, seg_e0)) = current_uncovered.into_iter().find(|&(s0, e0)| {
                !visited_flanks.contains(&(s0, e0))
                    && !chain_eval::is_flank_idr_or_sp_tm_overhang(residues, s0, e0, &topo_spans)
            }) else {
                break;
            };
            visited_flanks.push((seg_s0, seg_e0));
            flanks_searched += 1;
            let Some(seg) = residues.get(seg_s0..seg_e0) else {
                continue;
            };
            let seg_pass_mode = flank_policy.effective_segment_pass_mode(seg.len(), pass_mode);
            let seg_hits = self.reader().search_audit_homologous_clusters(
                seg,
                None,
                seg_pass_mode,
                candidate_seqs,
            );
            let mut seg_kept = 0usize;
            for sh in seg_hits {
                if seg_kept >= PASS2_MAX_HITS_PER_SEGMENT {
                    break;
                }
                let Some(rebased) = rebase_and_gate_pass2_hit(sh, seg_s0, residues.len(), db_space)
                else {
                    continue;
                };
                let cand_topo =
                    chain_eval::extract_effective_domain_topology(&rebased, residues.len());
                if overlaps_pass1_cover_or_accepted(
                    &rebased,
                    &cand_topo,
                    &pass1_cover_topologies,
                    &accepted_pass2,
                    residues.len(),
                ) {
                    continue;
                }
                accepted_pass2.push(rebased);
                seg_kept += 1;
            }
        }
        if !accepted_pass2.is_empty() {
            merge_pass2_domain_hits(matched, &cover_indices, accepted_pass2);
        }
    }

    fn search_audit_chain_clusters_prepared(
        self,
        prepared: &[PreparedChain],
        cargo_chains: &[ParsedFastaChain],
        explicit_cid: Option<ClusterId>,
        seeded_unique_member_sid: Option<SeqId>,
        pass_mode: HomologSearchPassMode,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> anyhow::Result<ChainAuditSearchOutcome> {
        let n = prepared.len();
        let is_monomer = n == 1;
        for cargo_chain in cargo_chains {
            if cargo_chain.residues.is_empty() {
                anyhow::bail!("Query sequence cannot be empty");
            }
            if cargo_chain.residues.len() > MAX_AUDIT_RESIDUES {
                anyhow::bail!(
                    "Query length ({}) exceeds maximum ({MAX_AUDIT_RESIDUES})",
                    cargo_chain.residues.len()
                );
            }
        }

        let cargo_partition =
            SubunitEquivalencePartition::from_prepared_chains(prepared).cargo_core_classes;
        let mut hit_slots: Vec<Vec<pvault_query::reader::TransitiveClusterHit>> =
            vec![Vec::new(); n];
        let mut exact_member_anchors: Vec<Option<ExactMemberAnchor>> = vec![None; n];

        for class in cargo_partition.classes() {
            let active_members: Vec<usize> = class
                .member_indices
                .iter()
                .copied()
                .filter(|&idx| prepared[idx].execution_mode == ChainAuditExecutionMode::FullProtein)
                .collect();
            if active_members.is_empty() {
                continue;
            }
            let is_multi_copy = class.is_multi_copy();
            // INV-SEAM-5: preserve multi-copy permutation invariance by only enabling blocked
            // P1'==Pro scar probing when ALL active copies in the equivalence class carry that scar.
            let all_blocked_scar = active_members
                .iter()
                .all(|&m| prepared[m].blocked_n_p1_prime_scar);
            // RW-13: search once per exact distinct `cargo_chain.residues` sub-group so 1-aa
            // `Met1`-delta members never drop hits during `rebase_cargo_hits_to_eval_frame`.
            let exact_subgroups = group_members_by_exact_cargo(&active_members, cargo_chains);
            for (sub_rep_idx, sub_members) in exact_subgroups {
                let (search_forced_cid, promote_primary_cid) = if is_multi_copy {
                    (None, None)
                } else {
                    self.resolve_chain_search_key(
                        sub_rep_idx,
                        is_monomer,
                        &cargo_chains[sub_rep_idx],
                        explicit_cid,
                        seeded_unique_member_sid,
                    )
                };
                let (raw_hits, raw_anchor) = self.search_single_audit_chain_clusters(
                    &cargo_chains[sub_rep_idx].residues,
                    all_blocked_scar,
                    search_forced_cid,
                    promote_primary_cid,
                    pass_mode,
                    candidate_seqs,
                );
                for &m in &sub_members {
                    let prep = &prepared[m];
                    hit_slots[m] = rebase_cargo_hits_to_eval_frame(
                        &raw_hits,
                        prep.cargo_offset_in_eval,
                        prep.eval_chain.residues.len(),
                    );
                    exact_member_anchors[m] = raw_anchor.map(|a| ExactMemberAnchor {
                        seq_id: a.seq_id,
                        match_frame: prep
                            .cassette_strip_kind
                            .compose_exact_match_frame(a.match_frame),
                    });
                }
            }
        }

        let mut clusters = ChainClusterHitCsr::with_chain_capacity(n);
        for hits in hit_slots {
            clusters.push_chain_hits(hits);
        }
        Ok(ChainAuditSearchOutcome {
            clusters,
            exact_member_anchors,
        })
    }

    fn resolve_chain_search_key(
        self,
        idx: usize,
        is_monomer: bool,
        chain: &ParsedFastaChain,
        explicit_cid: Option<ClusterId>,
        seeded_unique_member_sid: Option<SeqId>,
    ) -> (Option<ClusterId>, Option<ClusterId>) {
        let is_unanchored_unique_seed =
            idx == 0 && is_monomer && explicit_cid.is_none() && seeded_unique_member_sid.is_some();
        let explicit_forced_cid = (idx == 0 && is_monomer).then_some(explicit_cid).flatten();
        let mut header_cid = explicit_forced_cid;
        if header_cid.is_none()
            && !is_unanchored_unique_seed
            && let Some(sid) =
                lookup_header_accession_seq_id(self.reader().metadata(), &chain.header)
            && self.is_header_sid_homologous_to_construct(sid, &chain.residues, None)
        {
            header_cid = self.reader().index_view().cluster_id_for_seq(sid);
        }
        // P0-4: Only suppress Pass-2 uncovered-flank search on an explicit user `cluster_selector`,
        // never when a single-domain FASTA header happened to match one domain of a chimera
        // (`GFP-(GGGGS)3-T4L`). Promote `header_cid` via `promote_primary_cid` instead.
        let search_forced_cid = explicit_forced_cid;
        let promote_primary_cid = if is_unanchored_unique_seed {
            seeded_unique_member_sid
                .and_then(|sid| self.reader().index_view().cluster_id_for_seq(sid))
        } else if explicit_forced_cid.is_none() {
            header_cid
        } else {
            None
        };
        (search_forced_cid, promote_primary_cid)
    }

    fn search_audit_chain_clusters(
        self,
        parsed_chains: &[ParsedFastaChain],
        chain_modes: &[ChainAuditExecutionMode],
        explicit_cid: Option<ClusterId>,
        seeded_unique_member_sid: Option<SeqId>,
        pass_mode: HomologSearchPassMode,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> anyhow::Result<ChainAuditSearchOutcome> {
        let mut clusters = ChainClusterHitCsr::with_chain_capacity(parsed_chains.len());
        let mut exact_member_anchors: Vec<Option<ExactMemberAnchor>> =
            Vec::with_capacity(parsed_chains.len());
        let partition = SequenceEquivalencePartition::from_parsed_chains(parsed_chains);
        let mut chain_search_keys: Vec<(Option<ClusterId>, Option<ClusterId>)> =
            Vec::with_capacity(parsed_chains.len());
        let is_monomer = parsed_chains.len() == 1;
        for (idx, chain) in parsed_chains.iter().enumerate() {
            if chain.residues.is_empty() {
                anyhow::bail!("Query sequence cannot be empty");
            }
            if chain.residues.len() > MAX_AUDIT_RESIDUES {
                anyhow::bail!(
                    "Query length ({}) exceeds maximum ({MAX_AUDIT_RESIDUES})",
                    chain.residues.len()
                );
            }
            let mode = chain_modes
                .get(idx)
                .copied()
                .unwrap_or(ChainAuditExecutionMode::FullProtein);
            if mode != ChainAuditExecutionMode::FullProtein {
                chain_search_keys.push((None, None));
                clusters.push_chain_hits(Vec::new());
                exact_member_anchors.push(None);
                continue;
            }
            let search_key = self.resolve_chain_search_key(
                idx,
                is_monomer,
                chain,
                explicit_cid,
                seeded_unique_member_sid,
            );
            chain_search_keys.push(search_key);

            let rep_idx = partition.chain_to_rep_idx[idx];
            if rep_idx < idx && chain_search_keys[rep_idx] == search_key {
                clusters.push_chain_hits(clusters.hits_for_chain(rep_idx).to_vec());
                exact_member_anchors.push(exact_member_anchors[rep_idx]);
                continue;
            }

            let (matched, exact_anchor) = self.search_single_audit_chain_clusters(
                &chain.residues,
                false,
                search_key.0,
                search_key.1,
                pass_mode,
                candidate_seqs,
            );
            clusters.push_chain_hits(matched);
            exact_member_anchors.push(exact_anchor);
        }
        Ok(ChainAuditSearchOutcome {
            clusters,
            exact_member_anchors,
        })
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

/// Compact internal Stage 3→4 per-chain evaluation summary handed alongside
/// [`ChainViabilityDto`] into [`AuditSvc::finalize_complex_level_evaluation`] (`RW-9`, `INV-W0-2`).
#[derive(Clone, Debug)]
pub(crate) struct ChainEvaluatedSummary {
    pub(crate) chain_id: u32,
    pub(crate) biology: chain_eval::ChainBiologyClass,
    pub(crate) cleavage_mechanism: pvault_core::biophysics::CleavageMechanism,
    pub(crate) primary_template_source: Option<pvault_core::types::StructureSource>,
    pub(crate) primary_template_accession: Option<String>,
}

impl ChainEvaluatedSummary {
    fn from_evaluated(dto: &ChainViabilityDto, biology: chain_eval::ChainBiologyClass) -> Self {
        let cleavage_mechanism = dto
            .cleavage_profile
            .as_ref()
            .map_or(pvault_core::biophysics::CleavageMechanism::None, |cp| {
                cp.n_cleavage_mechanism
            });
        let (primary_template_source, primary_template_accession) =
            dto.surface_audit.as_ref().map_or_else(
                || (None, dto.primary_template.clone()),
                |surf| (surf.template_source, surf.template_accession.clone()),
            );
        Self {
            chain_id: dto.chain_id,
            biology,
            cleavage_mechanism,
            primary_template_source,
            primary_template_accession,
        }
    }

    fn for_copy(&self, chain_id: u32) -> Self {
        Self {
            chain_id,
            biology: self.biology,
            cleavage_mechanism: self.cleavage_mechanism,
            primary_template_source: self.primary_template_source,
            primary_template_accession: self.primary_template_accession.clone(),
        }
    }

    fn short_circuit(chain_id: u32) -> Self {
        Self {
            chain_id,
            biology: chain_eval::ChainBiologyClass::default(),
            cleavage_mechanism: pvault_core::biophysics::CleavageMechanism::None,
            primary_template_source: None,
            primary_template_accession: None,
        }
    }
}

struct ComplexEvalInputs<'a> {
    audit: &'a AuditCoreRequest<'a>,
    valid_subset: &'a ValidProteinSubsetSummary,
    full_partition: &'a SequenceEquivalencePartition,
    effective_paired_counts: Option<MultimerPairingSummary>,
    chains: &'a [ChainViabilityDto],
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
        let valid_dtos_owned = (!ctx.valid_subset.all_chains_valid).then(|| {
            ctx.valid_subset
                .valid_indices
                .iter()
                .map(|&idx| ctx.chains[idx].clone())
                .collect::<Vec<_>>()
        });
        let valid_dtos: &[ChainViabilityDto] = valid_dtos_owned.as_deref().unwrap_or(ctx.chains);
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
        debug_assert_eq!(valid_dtos.len(), valid_summaries.len());
        let policy = ctx.audit.query.policy();
        diagnostics::complex_buffer::evaluate_complex_colysis_ph_diagnostics_with_policy(
            valid_dtos,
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
            chain_summaries: valid_summaries,
        };
        let pairing_eval = self.evaluate_complex_pairing_and_compartments(
            valid_dtos,
            ctx.audit.paired_msa,
            ctx.effective_paired_counts,
            pairing_ctx,
            out.diagnostics,
        );
        let cofactors = Self::collect_complex_cofactors_with_host(
            valid_dtos,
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
        let has_explicit_primary = !input.query.fasta_or_seq.trim().is_empty()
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
            // INV-BATCH-OUTLIER-WARN-3: emit `BATCH_HETEROGENEOUS_FAMILIES_WARN` whenever >= 1
            // non-empty unaligned protein or nucleotide-like outlier is present (`EMPTY_SEQUENCE`
            // already emits its dedicated `InputValidation` warning).
            let outlier_count = entries
                .iter()
                .filter(|e| e.is_unaligned_outlier && e.top_defect != "EMPTY_SEQUENCE")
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
            explicit_cid: input.explicit_cid,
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
            input.explicit_cid,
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
                chains: &chains,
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
            summary_slots[m] = Some(ChainEvaluatedSummary::short_circuit(copy.chain_id));
            chain_slots[m] = Some(copy);
        }
        summary_slots[rep_idx] = Some(ChainEvaluatedSummary::short_circuit(rep_chain_id));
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
        let summary =
            sum_slot.unwrap_or_else(|| ChainEvaluatedSummary::short_circuit(dto.chain_id));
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
                biology: rep_biology,
                diagnostics: rep_diags,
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
                forced_cid: (rep_idx == 0 && is_monomer)
                    .then_some(input.explicit_cid)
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
            let rep_was_cropped = !rep_diags.full_post_crop.is_empty();
            out.diag_out.diagnostics.extend(rep_diags.raw);
            out.diag_out
                .pre_dedup_post_crop_diagnostics
                .extend(rep_diags.full_post_crop);
            if rep_was_cropped {
                out.diag_out.cropped_chain_ids.push(rep_dto.chain_id);
            }

            let rep_summary = ChainEvaluatedSummary::from_evaluated(&rep_dto, rep_biology);
            for &m in &class.member_indices {
                if m == rep_idx {
                    continue;
                }
                let copy = project_copy_chain_dto(
                    &rep_dto,
                    &rep_dto.header,
                    m,
                    &input.prepared[m].expressed_chain.header,
                );
                if rep_was_cropped {
                    out.diag_out.cropped_chain_ids.push(copy.chain_id);
                }
                summary_slots[m] = Some(rep_summary.for_copy(copy.chain_id));
                chain_slots[m] = Some(copy);
            }
            summary_slots[rep_idx] = Some(rep_summary);
            chain_slots[rep_idx] = Some(rep_dto);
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

/// Shifts every `cargo_chain`-frame [`pvault_query::reader::TransitiveClusterHit`]'s `query_span`
/// and `query_to_centroid.start_pos` by `+cargo_offset_in_eval` into `eval_chain` coordinates
/// (`INV-W4C-CARGO-NORM-1`).
fn rebase_cargo_hits_to_eval_frame(
    raw_hits: &[pvault_query::reader::TransitiveClusterHit],
    cargo_offset_in_eval: u16,
    eval_len: usize,
) -> Vec<pvault_query::reader::TransitiveClusterHit> {
    if cargo_offset_in_eval == 0 {
        return raw_hits.to_vec();
    }
    let mut out = Vec::with_capacity(raw_hits.len());
    for hit in raw_hits {
        let mut shifted = hit.clone();
        if let (Some(new_s1), Some(new_e1), Some(new_start)) = (
            hit.query_span
                .start_1based()
                .checked_add(cargo_offset_in_eval),
            hit.query_span
                .end_1based()
                .checked_add(cargo_offset_in_eval),
            hit.query_to_centroid
                .start_pos
                .checked_add(cargo_offset_in_eval),
        ) && usize::from(new_e1) <= eval_len
            && let Some(new_span) = ConstructSpan1::from_raw_1based(new_s1, new_e1)
        {
            shifted.query_span = new_span;
            shifted.query_to_centroid.start_pos = new_start;
            out.push(shifted);
        }
    }
    out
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

fn project_batch_seq_onto_centroid(
    h_table: &HoistedClusterEpistasisTable,
    raw_residues: &[Residue],
) -> BatchSeqProjection {
    let centroid = &h_table.centroid_residues;
    let c_len = centroid.len();
    let stripped = strip_non_homologous_terminal_cassette_detailed(raw_residues, centroid);
    let scored_slice = stripped.slice;
    let cassette_offset = stripped.offset0;
    let proj = FrameProjection::<Construct, CentroidCol>::build(scored_slice, centroid);
    let mut at_col = vec![None; c_len];
    let mut pos_at_col = vec![None; c_len];
    let mut insertions = Vec::new();
    let mut insertions_by_span = std::collections::BTreeMap::new();
    let mut aligned_positions = 0u16;
    let mut exact_matches = 0u16;

    if proj.is_one_to_one() {
        let n = c_len.min(scored_slice.len());
        for c_idx in 0..n {
            let aa = scored_slice[c_idx];
            at_col[c_idx] = Some(aa);
            pos_at_col[c_idx] = batch_construct_pos1_from_offset(cassette_offset, c_idx);
            aligned_positions = aligned_positions.saturating_add(1);
            if aa == centroid[c_idx] {
                exact_matches = exact_matches.saturating_add(1);
            }
        }
    } else {
        let mut prev_aligned: Option<(usize, usize)> = None;
        for c_idx in 0..c_len {
            if let Some(q_pos) = proj.project_back_raw_0based(c_idx) {
                let q_idx = q_pos.as_usize();
                if let Some(&aa) = scored_slice.get(q_idx) {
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
                            let after_pos =
                                batch_construct_pos1_from_offset(cassette_offset, prev_q);
                            insertions.push((prev_c, c_idx, ins_len, after_pos));
                            insertions_by_span.insert((prev_c, c_idx), ins_len);
                        }
                    }
                    prev_aligned = Some((q_idx, c_idx));
                }
            }
        }
    }
    BatchSeqProjection {
        at_col,
        pos_at_col,
        insertions,
        insertions_by_span,
        aligned_positions,
        exact_matches,
        cassette_offset,
        stripped_n_cassette: stripped.stripped_n_cassette,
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
) -> Option<BatchSeqProjection> {
    let c_len = h_table.centroid_residues.len();
    if c_len == 0 {
        return None;
    }
    let min_aligned_cols = u16::try_from((c_len / 4).clamp(1, 20)).unwrap_or(20);
    let centroid_aa0 = h_table.centroid_residues.first().copied();
    if let Some(explicit_res) = explicit_primary_cargo {
        let mut proj = project_batch_seq_onto_centroid(h_table, explicit_res);
        proj.normalize_stripped_initiator_met(0, centroid_aa0);
        if proj.aligned_positions >= min_aligned_cols
            && proj.aligned_pct_id() >= MIN_BATCH_PARENT_CLADE_BRIDGE_PCT
        {
            return Some(proj);
        }
    }
    for (idx, raw) in batch_seqs.iter().enumerate() {
        let Ok((_, first_res)) = parse_labeled_construct_sequence_tolerant(raw, idx) else {
            continue;
        };
        if first_res.is_empty() {
            continue;
        }
        let mut proj = project_batch_seq_onto_centroid(h_table, &first_res);
        proj.normalize_stripped_initiator_met(0, centroid_aa0);
        return (proj.aligned_positions > 0).then_some(proj);
    }
    None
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
    let Some(parent) =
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
        let mut cand = project_batch_seq_onto_centroid(h_table, &cand_res);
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

fn finalize_diagnostics_and_assemble_report(
    input: &AuditCoreRequest<'_>,
    batch_dms: &mut chain_eval::BatchAndDmsEvalOutcome,
    mut parts: NormalizedReportAssembly,
) -> ConstructAuditReportDto {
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
    debug_assert!(
        coherence::check_raw_linker_pass_on_hydrophobic_collapse(&parts.chains, &parts.diagnostics)
            .is_empty(),
        "INV-AUDIT-CHECKS-ISSUES-2: raw INTER_DOMAIN_LINKER_PASS emitted on HydrophobicCollapseRisk span"
    );
    parts.batch_dms = std::mem::take(batch_dms);
    assemble_and_finalize_audit_report(input.query, parts)
}

fn assemble_and_finalize_audit_report(
    query: &ConstructAuditQuery<'_>,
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
    report
}
