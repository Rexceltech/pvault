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
mod composite_3d;
mod crop_3d;
mod diagnostics;
mod domak_3d;
mod dto;
mod fasta_input;
mod linkers_orthologs;
mod multimer_novelty;
mod projection;
mod sibling_assembly;
mod surface_and_rescue;
mod variants;

#[cfg(test)]
mod proptest_metamorphic;
#[cfg(test)]
mod tests;

pub use domak_3d::{Domak3dInput, segment_domains_domak_3d};
pub use dto::{
    ChainSurfaceAuditDto, ChainViabilityDto, CofactorAnnotationDto, CofactorProvenance,
    ComplexViabilityReportDto, ConstructAuditQuery, ConstructAuditReportDto,
    ConstructColumnViolationDto, ConstructDefectKind, ConstructDiagnosticItemDto,
    ConstructDomainSource, ConstructDomainSpanDto, ConstructNoveltyStatus,
    ConstructTemplateMutationDto, DEFAULT_MAX_ACTIVE_COLS, DiagnosticActionKind, OrthologBackupDto,
    PdbSubunitMappingDto, ProjectedDomainTemplateDto, SharedPdbAssemblyDto,
    SynthesizedConstructVariantDto,
};
pub use fasta_input::{
    MAX_AUDIT_CHAINS, MAX_AUDIT_RESIDUES, TolerantParsedChains, parse_audit_chains_tolerant,
};
pub use pvault_core::types::CofactorClass;
pub use surface_and_rescue::{
    Cluster3dConstructEvalRequest, ClusterRescueEvalSpec, PreparedCluster3dConstructAudit,
};
pub use variants::{
    VariantSynthesisContext, synthesize_variant_panel_from_components,
    synthesize_variant_panel_with_context,
};

use chain_eval::{
    AssemblyInterfaceMaskInput, BatchDmsResidues, ChainAuditExecutionMode,
    ComplexStoichiometryKind, SingleChainAuditInput, build_short_circuit_chain_dto,
};
use diagnostics::{
    ChainTwoSliceDiagnostics, append_novelty_diagnostics,
    collapse_uniform_opt_out_skipped_diagnostics, dedup_post_crop_against_raw,
    select_canonical_post_crop_anchor,
};
use fasta_input::{finalize_empty_audit_report, recompute_report_counts_and_sort};
use multimer_novelty::MultimerPairingContext;
use pvault_core::biophysics::{
    BuiltInFusionTagHit, ConstructDiagnosticCategory, ConstructDiagnosticSeverity,
    ConstructPreFlightStatus, FusionTagTerminus, ProteaseCutHit, SignalPeptideOverride,
    detect_builtin_fusion_tag, peel_chained_n_terminal_protease,
};
use pvault_core::search::HomologSearchPassMode;
use pvault_core::types::{ClusterId, ConstructSpan1, Residue, SeqId, TaxId};
use pvault_query::colabfold::{
    ColabFoldEnvMode, ColabFoldSearchMode, ColabFoldTemplateMode, MultimerChainTaxInput,
    MultimerPairingSummary, MultimerPairingWithTaxa, ParalogPairingStrategy, ParsedFastaChain,
    SynthesizedMsaBundle, SynthesizedPairedMsa, collect_paired_species_summary_and_taxa_from_hits,
    lookup_header_accession_seq_id,
};
use pvault_query::reader::{
    CladeConservationProfile, HoistedClusterEpistasisTable, MAX_CONSTRUCT_BATCH_SIZE,
    MAX_DMS_WINDOW_COLS, MsaSubsamplingMode, VaultLookupExt, VaultSearchExt,
    parse_labeled_construct_sequence,
};
use pvault_query::service::colabfold::{
    ChainClusterHitCsr, ChainStructuralHitCsr, ColabFoldArchiveBundle, ColabFoldAuditContext,
    ColabFoldSynthesisOptions, boost_shared_quaternary_template_hits,
};
use pvault_query::service::{ConstructRescueReportDto, VaultGroup, VaultService};
use pvault_storage::backend::VaultStorage;
use roaring::RoaringBitmap;
use sibling_assembly::SubunitEquivalencePartition;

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

/// Cohesive Pass-1 domain-cover indices and complementary uncovered 0-based `[s0, e0)` segments
/// produced when Pass-2 multi-domain enrichment is warranted (`INV-W2A-COVER-INTERVALS-1`).
pub(crate) struct Pass1CoverUncoveredPlan {
    pub(crate) cover_indices: Vec<usize>,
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
    pass1_cover_spans: &[(ClusterId, ConstructSpan1)],
    accepted_pass2: &[pvault_query::reader::TransitiveClusterHit],
) -> bool {
    let cand_span = cand.query_span;
    if pass1_cover_spans
        .iter()
        .any(|&(_, cov_span)| pvault_query::reader::search::spans1_overlap(cov_span, cand_span, 10))
    {
        return true;
    }
    accepted_pass2.iter().any(|eh| {
        eh.cluster_id == cand.cluster_id
            && pvault_query::reader::search::spans1_overlap(eh.query_span, cand_span, 10)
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

/// Pre-search expressed-vs-cargo bifurcation plan produced by running Wave 1A's vault-independent
/// [`detect_builtin_fusion_tag`] on every valid protein chain ahead of homolog search
/// (`INV-W2A-PRESEARCH-FUSION-1`).
struct PreSearchBifurcationSet {
    eval_chains: Vec<ParsedFastaChain>,
    builtin_fusions: Vec<Option<BuiltInFusionTagHit>>,
}

impl PreSearchBifurcationSet {
    fn from_chains(
        parsed_chains: &[ParsedFastaChain],
        chain_modes: &[ChainAuditExecutionMode],
    ) -> anyhow::Result<Self> {
        let mut eval_chains = Vec::with_capacity(parsed_chains.len());
        let mut builtin_fusions = Vec::with_capacity(parsed_chains.len());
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
            let detected = if mode.is_valid_protein() {
                detect_builtin_fusion_tag(
                    chain.as_polypeptide_slice(),
                    SignalPeptideOverride::Predicted,
                )
                .map(|hit| peel_builtin_n_fusion_hit(&chain.residues, hit))
            } else {
                None
            };
            if let Some(hit) = detected {
                let s0 = usize::from(hit.cargo_span_1based.start_1based().saturating_sub(1));
                let e0 = usize::from(hit.cargo_span_1based.end_1based()).min(chain.residues.len());
                if e0 > s0
                    && let Some(cargo_poly) = chain.as_polypeptide_slice().subslice(s0..e0)
                {
                    eval_chains.push(ParsedFastaChain {
                        chain_id: chain.chain_id,
                        header: chain.header.clone(),
                        raw_header: chain.raw_header.clone(),
                        residues: cargo_poly.residues().to_vec(),
                        termini: cargo_poly.termini(),
                    });
                    builtin_fusions.push(Some(hit));
                    continue;
                }
            }
            eval_chains.push(chain.clone());
            builtin_fusions.push(None);
        }
        Ok(Self {
            eval_chains,
            builtin_fusions,
        })
    }
}

/// Iteratively peels any immediately downstream canonical N-terminal protease (e.g., `TEV`
/// following `SUMO` `Ulp1` in `His6-SUMO-TEV-GFP`) ahead of cargo slicing so both homolog search
/// and cleavage/N-degron diagnostics observe the innermost cleaved N-terminus
/// (`INV-W1A-ITERATIVE-N-PEEL-3`).
fn peel_builtin_n_fusion_hit(
    residues: &[Residue],
    mut hit: BuiltInFusionTagHit,
) -> BuiltInFusionTagHit {
    if hit.terminus != FusionTagTerminus::NTerm {
        return hit;
    }
    let cargo_e0 = usize::from(hit.cargo_span_1based.end_1based()).min(residues.len());
    let peeled = peel_chained_n_terminal_protease(
        residues,
        ProteaseCutHit {
            label: hit.protease_label,
            motif_start: hit.scissile_cut_0based,
            scissile_cut: hit.scissile_cut_0based,
            motif_recognition_end: hit.motif_recognition_end_0based,
        },
        cargo_e0,
    );
    if peeled.motif_recognition_end > hit.motif_recognition_end_0based
        && let Ok(new_s1) = u16::try_from(peeled.motif_recognition_end.saturating_add(1))
        && let Ok(new_e1) = u16::try_from(cargo_e0)
        && let Some(new_span) = ConstructSpan1::from_raw_1based(new_s1, new_e1)
    {
        hit.protease_label = peeled.label;
        hit.scissile_cut_0based = peeled.scissile_cut;
        hit.motif_recognition_end_0based = peeled.motif_recognition_end;
        hit.cargo_span_1based = new_span;
    }
    hit
}

#[derive(Copy, Clone)]
pub(crate) struct AuditCoreInput<'a> {
    pub(crate) parsed_chains: &'a [ParsedFastaChain],
    pub(crate) eval_chains: &'a [ParsedFastaChain],
    pub(crate) builtin_fusions: &'a [Option<BuiltInFusionTagHit>],
    pub(crate) chain_modes: &'a [ChainAuditExecutionMode],
    pub(crate) primary_clusters: &'a ChainClusterHitCsr,
    pub(crate) exact_member_anchors: &'a [Option<ExactMemberAnchor>],
    pub(crate) primary_bundles: &'a [SynthesizedMsaBundle],
    pub(crate) per_chain_hits: &'a ChainStructuralHitCsr,
    pub(crate) paired_msa: Option<&'a SynthesizedPairedMsa>,
    pub(crate) precomputed_paired: Option<&'a MultimerPairingWithTaxa>,
    pub(crate) query: &'a ConstructAuditQuery<'a>,
    pub(crate) explicit_cid: Option<ClusterId>,
    pub(crate) seeded_unique_member_sid: Option<SeqId>,
}

/// Maximum batch candidates sampled for modal-cluster cold batch seeding (`INV-W1A-MODAL-BATCH-SEED-5`).
const MAX_MODAL_BATCH_SEED_SAMPLES: usize = 16;

/// Parsed labeled batch construct candidate retained for modal-cluster cold batch seeding.
struct ParsedBatchCandidate {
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
}

#[derive(Copy, Clone)]
struct EmptyChainSeedSpec<'a> {
    query: &'a ConstructAuditQuery<'a>,
    raw_is_empty: bool,
    sampled_batch_candidates: &'a [ParsedBatchCandidate],
}

fn validate_batch_and_dms_request(
    query: &ConstructAuditQuery<'_>,
) -> anyhow::Result<Vec<ParsedBatchCandidate>> {
    let mut sampled_candidates: Vec<ParsedBatchCandidate> = Vec::new();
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
        let n = seqs.len();
        let sample_count = n.min(MAX_MODAL_BATCH_SEED_SAMPLES);
        let mut next_sample_slot = 0usize;
        let mut next_sample_idx = 0usize;
        sampled_candidates.reserve(sample_count);
        for (idx, raw) in seqs.iter().enumerate() {
            let (label, res) = parse_labeled_construct_sequence(raw.as_ref(), idx)?;
            if next_sample_slot < sample_count && idx == next_sample_idx {
                sampled_candidates.push(ParsedBatchCandidate {
                    label,
                    residues: res,
                });
                next_sample_slot += 1;
                if next_sample_slot < sample_count {
                    next_sample_idx = if n <= MAX_MODAL_BATCH_SEED_SAMPLES {
                        next_sample_slot
                    } else {
                        (next_sample_slot * (n - 1)) / (sample_count - 1)
                    };
                }
            }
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
    Ok(sampled_candidates)
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    /// Executes the unified fast pre-flight Construct Audit (`INV-AUDIT-NO-A3M-1`) without
    /// synthesizing `.a3m` member strings, environmental MSA expansions, `.cif` coordinates, or `.tar.gz` archives.
    pub(crate) fn audit_construct(
        self,
        query: &ConstructAuditQuery<'_>,
    ) -> anyhow::Result<ConstructAuditReportDto> {
        let sampled_batch_candidates = validate_batch_and_dms_request(query)?;
        let raw_is_empty = query.fasta_or_seq.trim().is_empty();
        let mut parsed = parse_audit_chains_tolerant(query.fasta_or_seq);
        let mut explicit_cid = match query.cluster_selector {
            Some(sel) => Some(self.reader().resolve_cluster(sel)?),
            None => None,
        };
        let mut seeded_unique_member_sid: Option<SeqId> = None;

        if let Some(mut empty_report) = self.seed_or_bail_on_empty_chains(
            EmptyChainSeedSpec {
                query,
                raw_is_empty,
                sampled_batch_candidates: &sampled_batch_candidates,
            },
            &mut explicit_cid,
            &mut seeded_unique_member_sid,
            &mut parsed,
        )? {
            empty_report.vault = query.vault_name.map(str::to_owned);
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
        if seeded_unique_member_sid.is_some() {
            effective_query.candidate_seqs = self.universe_mask();
        }
        let chain_modes = self.classify_audit_chain_modes(
            &parsed,
            explicit_cid,
            seeded_unique_member_sid,
            effective_query.candidate_seqs,
        );
        let bifurcation = PreSearchBifurcationSet::from_chains(&parsed.chains, &chain_modes)?;

        let search_outcome = self.search_audit_chain_clusters(
            &bifurcation.eval_chains,
            &chain_modes,
            explicit_cid,
            seeded_unique_member_sid,
            effective_query.pass_mode,
            effective_query.candidate_seqs,
        )?;
        let primary_clusters = search_outcome.clusters;
        let exact_member_anchors = search_outcome.exact_member_anchors;
        let per_chain_hits = self.collect_audit_p3d_novelty_hits(
            &bifurcation.eval_chains,
            &chain_modes,
            &primary_clusters,
        );
        let paired_with_taxa = self.compute_audit_multimer_pairing(
            &bifurcation.eval_chains,
            &chain_modes,
            &primary_clusters,
            effective_query.pairing_strategy,
        );

        let mut report = self.build_construct_audit_report_core(AuditCoreInput {
            parsed_chains: &parsed.chains,
            eval_chains: &bifurcation.eval_chains,
            builtin_fusions: &bifurcation.builtin_fusions,
            chain_modes: &chain_modes,
            primary_clusters: &primary_clusters,
            exact_member_anchors: &exact_member_anchors,
            primary_bundles: &[],
            per_chain_hits: &per_chain_hits,
            paired_msa: None,
            precomputed_paired: paired_with_taxa.as_ref(),
            query: &effective_query,
            explicit_cid,
            seeded_unique_member_sid,
        })?;
        if !parsed.diagnostics.is_empty() {
            report.diagnostics.extend(parsed.diagnostics);
            recompute_report_counts_and_sort(&mut report);
        }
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
        for diag in &parsed.diagnostics {
            let short_circuit_mode = match diag.code.as_str() {
                "NUCLEOTIDE_LIKE_SEQUENCE" => {
                    Some(ChainAuditExecutionMode::NucleotideLikeShortCircuit)
                }
                "AMBIGUOUS_RESIDUE_SEQUENCE" => {
                    Some(ChainAuditExecutionMode::AmbiguousSequenceShortCircuit)
                }
                _ => None,
            };
            if let Some(sc_mode) = short_circuit_mode
                && let Some(cid_1based) = diag.chain_id
                && let Some(idx) = usize::try_from(cid_1based.saturating_sub(1)).ok()
                && let Some(slot) = modes.get_mut(idx)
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

    fn select_modal_batch_cluster_and_seed(
        self,
        sampled: &[ParsedBatchCandidate],
        query: &ConstructAuditQuery<'_>,
    ) -> Option<(ClusterId, usize)> {
        let tally_with_mode = |pass_mode: HomologSearchPassMode| {
            let mut votes: std::collections::BTreeMap<ClusterId, ModalClusterVote> =
                std::collections::BTreeMap::new();
            for (cand_idx, cand) in sampled.iter().enumerate() {
                let hits = self.reader().search_audit_homologous_clusters(
                    &cand.residues,
                    None,
                    pass_mode,
                    query.candidate_seqs,
                );
                let Some(top) = hits.first() else {
                    continue;
                };
                votes
                    .entry(top.cluster_id)
                    .and_modify(|v| {
                        v.vote_count += 1;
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
                .map(|(cid, v)| (cid, v.best_cand_idx))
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
                query.intent,
                std::mem::take(&mut parsed.diagnostics),
            )));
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
            parsed.diagnostics.clear();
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
                parsed.diagnostics.clear();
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
            query.intent,
            std::mem::take(&mut parsed.diagnostics),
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
            parsed.diagnostics.clear();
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
        self.build_construct_audit_report_core(AuditCoreInput {
            parsed_chains: &audit_ctx.parsed_chains,
            eval_chains: &audit_ctx.parsed_chains,
            builtin_fusions: &[],
            chain_modes: &[],
            primary_clusters: &audit_ctx.primary_clusters,
            exact_member_anchors: &[],
            primary_bundles: &audit_ctx.primary_bundles,
            per_chain_hits: &audit_ctx.per_chain_hits,
            paired_msa: audit_ctx.paired_msa.as_ref(),
            precomputed_paired: None,
            query: &default_q,
            explicit_cid: None,
            seeded_unique_member_sid: None,
        })
        .unwrap_or_default()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CrossHeaderReuseState {
    Pinned,
    FreshUnpinned,
    ReuseUnpinned(usize),
}

pub(crate) struct CrossHeaderReuseCache {
    header_resolves: Vec<Option<bool>>,
    unpinned_donor: Vec<Option<usize>>,
}

impl CrossHeaderReuseCache {
    pub(crate) fn new(chain_count: usize) -> Self {
        Self {
            header_resolves: vec![None; chain_count],
            unpinned_donor: vec![None; chain_count],
        }
    }

    pub(crate) fn check_unpinned_reuse<S: VaultStorage>(
        &mut self,
        svc: AuditSvc<'_, S>,
        chains: &[ParsedFastaChain],
        rep_idx: usize,
        idx: usize,
    ) -> CrossHeaderReuseState {
        let cur_resolves = *self.header_resolves[idx].get_or_insert_with(|| {
            svc.header_resolves_any_vault_or_p3d_accession(&chains[idx].header)
        });
        if cur_resolves {
            return CrossHeaderReuseState::Pinned;
        }
        if self.unpinned_donor[rep_idx].is_none() {
            let rep_resolves = *self.header_resolves[rep_idx].get_or_insert_with(|| {
                svc.header_resolves_any_vault_or_p3d_accession(&chains[rep_idx].header)
            });
            if !rep_resolves {
                self.unpinned_donor[rep_idx] = Some(rep_idx);
            }
        }
        match self.unpinned_donor[rep_idx] {
            Some(donor) => CrossHeaderReuseState::ReuseUnpinned(donor),
            None => CrossHeaderReuseState::FreshUnpinned,
        }
    }

    pub(crate) fn record_unpinned_donor(&mut self, rep_idx: usize, idx: usize) {
        if self.unpinned_donor[rep_idx].is_none() {
            self.unpinned_donor[rep_idx] = Some(idx);
        }
    }
}

impl<S: VaultStorage> AuditSvc<'_, S> {
    /// Metadata-only $O(\log B)$ check for whether `header`'s first token matches any `.pvault`
    /// or `.p3d` accession, ensuring cross-header reuse never drops explicit header-pinned templates (`INV-5`).
    pub(crate) fn header_resolves_any_vault_or_p3d_accession(self, header: &str) -> bool {
        let Some(tok) = header.split_whitespace().next() else {
            return false;
        };
        if tok.is_empty() {
            return false;
        }
        let meta = self.reader().metadata();
        if lookup_header_accession_seq_id(meta, header).is_some()
            || !meta
                .lookup_accession_stem_fast(tok, std::num::NonZeroU32::MIN)
                .is_empty()
        {
            return true;
        }
        self.structure_vault().is_some_and(|p3d| {
            p3d.resolve_primary_chain_id_for_selector(tok).is_some()
                || p3d.contains_join(pvault_storage::p3d::CrossTableJoinKey::ByAccession(tok))
        })
    }

    fn collect_audit_p3d_novelty_hits(
        self,
        chains: &[ParsedFastaChain],
        chain_modes: &[ChainAuditExecutionMode],
        primary_clusters: &ChainClusterHitCsr,
    ) -> ChainStructuralHitCsr {
        let Some(p3d) = self.structure_vault() else {
            return ChainStructuralHitCsr::default();
        };
        let valid_protein_count = (0..chains.len())
            .filter(|&idx| {
                chain_modes
                    .get(idx)
                    .copied()
                    .unwrap_or(ChainAuditExecutionMode::FullProtein)
                    .is_valid_protein()
            })
            .count();
        let is_multimer = valid_protein_count >= 2;
        let partition = SubunitEquivalencePartition::from_parsed_chains(chains);
        let mut per_chain_hits = ChainStructuralHitCsr::with_chain_capacity(chains.len());
        let mut reuse_cache = CrossHeaderReuseCache::new(chains.len());
        for (idx, chain) in chains.iter().enumerate() {
            let mode = chain_modes
                .get(idx)
                .copied()
                .unwrap_or(ChainAuditExecutionMode::FullProtein);
            if mode != ChainAuditExecutionMode::FullProtein {
                per_chain_hits.push_chain_hits(Vec::new());
                continue;
            }
            let rep_idx = partition.chain_to_rep_idx[idx];
            let top_cid_idx = primary_clusters
                .hits_for_chain(idx)
                .first()
                .map(|h| h.cluster_id);
            let mut reuse_donor: Option<usize> = None;
            let mut record_unpinned = false;
            if rep_idx < idx {
                let top_cid_rep = primary_clusters
                    .hits_for_chain(rep_idx)
                    .first()
                    .map(|h| h.cluster_id);
                if chains[rep_idx].header == chain.header && top_cid_rep == top_cid_idx {
                    reuse_donor = Some(rep_idx);
                } else {
                    match reuse_cache.check_unpinned_reuse(self, chains, rep_idx, idx) {
                        CrossHeaderReuseState::ReuseUnpinned(donor) => {
                            let top_cid_donor = primary_clusters
                                .hits_for_chain(donor)
                                .first()
                                .map(|h| h.cluster_id);
                            if top_cid_donor == top_cid_idx {
                                reuse_donor = Some(donor);
                            }
                        }
                        CrossHeaderReuseState::FreshUnpinned => {
                            record_unpinned = true;
                        }
                        CrossHeaderReuseState::Pinned => {}
                    }
                }
            }
            if let Some(donor) = reuse_donor {
                per_chain_hits.push_chain_hits(per_chain_hits.hits_for_chain(donor).to_vec());
                continue;
            }
            let q_id = chain
                .header
                .split_ascii_whitespace()
                .next()
                .unwrap_or("query");
            per_chain_hits.push_chain_hits(self.resolve_audit_p3d_novelty_hits(
                p3d,
                q_id,
                &chain.residues,
                primary_clusters.hits_for_chain(idx),
                is_multimer,
            ));
            if record_unpinned {
                reuse_cache.record_unpinned_donor(rep_idx, idx);
            }
        }
        if is_multimer {
            self.augment_multimer_hits_with_cluster_pdb_intersection(
                p3d,
                chains,
                chain_modes,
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
            let partition = SubunitEquivalencePartition::from_parsed_chains(chains);
            if partition.is_pure_homomer() {
                return None;
            }
            partition.unique_rep_indices
        } else {
            let valid_chains: Vec<ParsedFastaChain> = valid_indices
                .iter()
                .map(|&idx| chains[idx].clone())
                .collect();
            let partition = SubunitEquivalencePartition::from_parsed_chains(&valid_chains);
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

    fn resolve_effective_pairing_and_taxa(
        self,
        input: &AuditCoreInput<'_>,
        valid_indices: &[usize],
        valid_partition: &SubunitEquivalencePartition,
    ) -> (Option<MultimerPairingSummary>, Vec<TaxId>) {
        if valid_indices.len() < 2 {
            return (None, Vec::new());
        }
        if let Some(pre) = input.precomputed_paired {
            return (Some(pre.summary), pre.paired_tax_ids.clone());
        }
        if valid_partition.is_mixed_stoichiometry() {
            let mixed = if input.primary_clusters.num_chains() >= input.eval_chains.len() {
                self.compute_audit_multimer_pairing(
                    input.eval_chains,
                    input.chain_modes,
                    input.primary_clusters,
                    input.query.pairing_strategy,
                )
            } else {
                let rep_orig_indices: Vec<usize> = valid_partition
                    .unique_rep_indices
                    .iter()
                    .map(|&sub_idx| valid_indices[sub_idx])
                    .collect();
                let rep_chains: Vec<ParsedFastaChain> = rep_orig_indices
                    .iter()
                    .map(|&orig_idx| input.eval_chains[orig_idx].clone())
                    .collect();
                let rep_modes: Vec<ChainAuditExecutionMode> = rep_orig_indices
                    .iter()
                    .map(|&orig_idx| {
                        input
                            .chain_modes
                            .get(orig_idx)
                            .copied()
                            .unwrap_or(ChainAuditExecutionMode::FullProtein)
                    })
                    .collect();
                self.search_audit_chain_clusters(
                    &rep_chains,
                    &rep_modes,
                    None,
                    None,
                    input.query.pass_mode,
                    input.query.candidate_seqs,
                )
                .ok()
                .map(|rep_outcome| {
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
                    collect_paired_species_summary_and_taxa_from_hits(
                        self.reader(),
                        &tax_inputs,
                        input.query.pairing_strategy,
                    )
                })
            };
            if let Some(p) = mixed {
                return (Some(p.summary), p.paired_tax_ids);
            }
        }
        let mut paired_tax_ids = Vec::new();
        if valid_partition.unique_count() > 1
            && let Some(p_msa) = input.paired_msa
        {
            paired_tax_ids.reserve(p_msa.slab.rows.len());
            for row in &p_msa.slab.rows {
                paired_tax_ids.push(row.tax_id);
            }
            paired_tax_ids.sort_unstable();
            paired_tax_ids.dedup();
        }
        (None, paired_tax_ids)
    }

    fn build_exact_probe_variants(
        residues: &[Residue],
    ) -> Vec<(ExactMemberMatchFrame, Vec<Residue>)> {
        let mut variants: Vec<(ExactMemberMatchFrame, Vec<Residue>)> = Vec::with_capacity(4);
        variants.push((ExactMemberMatchFrame::FullLengthVerbatim, residues.to_vec()));
        if residues.contains(&Residue::U) {
            let ux: Vec<Residue> = residues
                .iter()
                .map(|&r| if r == Residue::U { Residue::X } else { r })
                .collect();
            variants.push((ExactMemberMatchFrame::FullLengthVerbatim, ux));
        }
        let cassette = pvault_core::biophysics::scan_terminal_engineering_cassettes(residues, None);
        let core_s0 = cassette.n_synthetic_end.min(residues.len());
        let core_e0 = cassette.c_synthetic_start.min(residues.len()).max(core_s0);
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
        search_forced_cid: Option<ClusterId>,
        mut promote_primary_cid: Option<ClusterId>,
        pass_mode: HomologSearchPassMode,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> (
        Vec<pvault_query::reader::TransitiveClusterHit>,
        Option<ExactMemberAnchor>,
    ) {
        let probe_variants = Self::build_exact_probe_variants(residues);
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

    /// Bounded Pass-2 sub-segment cluster search over uncovered `>= 45 aa` domain gaps left by
    /// Pass-1 non-overlapping cover (`INV-W2A-COVER-INTERVALS-1`, `INV-W2A-PASS2-BOUNDED-2`).
    fn enrich_uncovered_domain_segments_pass2(
        self,
        residues: &[Residue],
        pass_mode: HomologSearchPassMode,
        candidate_seqs: Option<&RoaringBitmap>,
        matched: &mut Vec<pvault_query::reader::TransitiveClusterHit>,
    ) {
        let Some(Pass1CoverUncoveredPlan {
            cover_indices,
            uncovered_segments: uncovered,
        }) = Self::pass1_cover_indices_and_uncovered_segments(matched, residues.len())
        else {
            return;
        };
        let view = self.reader().index_view();
        let db_num_seqs = (view.num_clusters() as u64).max(1);
        let actual_residues = (view.centroid_arena().len() as u64).saturating_mul(8) / 5;
        let db_space = (actual_residues.max(db_num_seqs), db_num_seqs);

        let pass1_cover_spans: Vec<(ClusterId, ConstructSpan1)> = cover_indices
            .iter()
            .map(|&idx| (matched[idx].cluster_id, matched[idx].query_span))
            .collect();
        let mut accepted_pass2: Vec<pvault_query::reader::TransitiveClusterHit> = Vec::new();
        for (seg_s0, seg_e0) in uncovered {
            let Some(seg) = residues.get(seg_s0..seg_e0) else {
                continue;
            };
            let seg_hits = self.reader().search_audit_homologous_clusters(
                seg,
                None,
                pass_mode,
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
                if overlaps_pass1_cover_or_accepted(&rebased, &pass1_cover_spans, &accepted_pass2) {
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
        let partition = SubunitEquivalencePartition::from_parsed_chains(parsed_chains);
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
            let is_unanchored_unique_seed = idx == 0
                && is_monomer
                && explicit_cid.is_none()
                && seeded_unique_member_sid.is_some();
            let mut header_cid = (idx == 0 && is_monomer).then_some(explicit_cid).flatten();
            if header_cid.is_none()
                && !is_unanchored_unique_seed
                && let Some(sid) =
                    lookup_header_accession_seq_id(self.reader().metadata(), &chain.header)
                && self.is_header_sid_homologous_to_construct(sid, &chain.residues, None)
            {
                header_cid = self.reader().index_view().cluster_id_for_seq(sid);
            }
            let search_forced_cid = if is_monomer { header_cid } else { None };
            let promote_primary_cid = if is_unanchored_unique_seed {
                seeded_unique_member_sid
                    .and_then(|sid| self.reader().index_view().cluster_id_for_seq(sid))
            } else if !is_monomer {
                header_cid
            } else {
                None
            };
            let search_key = (search_forced_cid, promote_primary_cid);
            chain_search_keys.push(search_key);

            let rep_idx = partition.chain_to_rep_idx[idx];
            if rep_idx < idx && chain_search_keys[rep_idx] == search_key {
                clusters.push_chain_hits(clusters.hits_for_chain(rep_idx).to_vec());
                exact_member_anchors.push(exact_member_anchors[rep_idx]);
                continue;
            }

            let (matched, exact_anchor) = self.search_single_audit_chain_clusters(
                &chain.residues,
                search_forced_cid,
                promote_primary_cid,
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
    valid_partition_owned: Option<SubunitEquivalencePartition>,
    stoichiometry: ComplexStoichiometryKind,
}

impl ValidProteinSubsetSummary {
    fn from_chains_and_modes(
        parsed_chains: &[ParsedFastaChain],
        chain_modes: &[ChainAuditExecutionMode],
        full_partition: &SubunitEquivalencePartition,
    ) -> Self {
        let valid_indices: Vec<usize> = (0..parsed_chains.len())
            .filter(|&idx| {
                chain_modes
                    .get(idx)
                    .copied()
                    .unwrap_or(ChainAuditExecutionMode::FullProtein)
                    .is_valid_protein()
            })
            .collect();
        let all_chains_valid = valid_indices.len() == parsed_chains.len();
        let valid_partition_owned = (!all_chains_valid && !valid_indices.is_empty()).then(|| {
            let valid_chains: Vec<ParsedFastaChain> = valid_indices
                .iter()
                .map(|&idx| parsed_chains[idx].clone())
                .collect();
            SubunitEquivalencePartition::from_parsed_chains(&valid_chains)
        });
        let valid_protein_count = valid_indices.len();
        let valid_unique_count = if valid_protein_count == 0 {
            0
        } else {
            valid_partition_owned
                .as_ref()
                .unwrap_or(full_partition)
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
        full_partition: &'a SubunitEquivalencePartition,
    ) -> &'a SubunitEquivalencePartition {
        self.valid_partition_owned
            .as_ref()
            .unwrap_or(full_partition)
    }

    fn unique_count(&self, full_partition: &SubunitEquivalencePartition) -> usize {
        if self.valid_indices.is_empty() {
            0
        } else {
            self.partition(full_partition).unique_count()
        }
    }
}

struct ComplexEvalInputs<'a> {
    audit: &'a AuditCoreInput<'a>,
    valid_subset: &'a ValidProteinSubsetSummary,
    full_partition: &'a SubunitEquivalencePartition,
    effective_paired_counts: Option<MultimerPairingSummary>,
    chains: &'a [ChainViabilityDto],
}

struct ReportDiagnosticOutputs<'a> {
    diagnostics: &'a mut Vec<ConstructDiagnosticItemDto>,
    post_crop_diagnostics: &'a mut Vec<ConstructDiagnosticItemDto>,
}

impl<S: VaultStorage> AuditSvc<'_, S> {
    fn finalize_complex_level_evaluation(
        self,
        ctx: &ComplexEvalInputs<'_>,
        novelty_eval: &mut multimer_novelty::PdbNoveltyEvaluation,
        out: &mut ReportDiagnosticOutputs<'_>,
    ) -> (
        multimer_novelty::ComplexPairingEvaluation,
        Vec<dto::CofactorAnnotationDto>,
    ) {
        if ctx.valid_subset.valid_indices.is_empty() {
            return (
                multimer_novelty::ComplexPairingEvaluation {
                    compartment_conflict: false,
                    compartment_summary: String::new(),
                    paired_species_count: 0,
                    operon_pair_count: 0,
                },
                Vec::new(),
            );
        }
        let valid_dtos_owned = (!ctx.valid_subset.all_chains_valid).then(|| {
            ctx.valid_subset
                .valid_indices
                .iter()
                .map(|&idx| ctx.chains[idx].clone())
                .collect::<Vec<_>>()
        });
        let valid_dtos: &[ChainViabilityDto] = valid_dtos_owned.as_deref().unwrap_or(ctx.chains);
        diagnostics::complex_buffer::evaluate_complex_colysis_ph_diagnostics(
            valid_dtos,
            ctx.valid_subset.stoichiometry,
            out.diagnostics,
            out.post_crop_diagnostics,
        );
        let pairing_ctx = MultimerPairingContext {
            vault_name: ctx.audit.query.vault_name,
            is_uniref_vault: self.is_uniref_or_metagenomic_vault(ctx.audit.query.vault_name),
            has_paralog_competition: !novelty_eval.paralog_competition_diagnostics.is_empty(),
            unique_subunit_count: ctx.valid_subset.unique_count(ctx.full_partition),
            total_chain_count: ctx.valid_subset.valid_indices.len(),
        };
        let pairing_eval = self.evaluate_complex_pairing_and_compartments(
            valid_dtos,
            ctx.audit.paired_msa,
            ctx.effective_paired_counts,
            pairing_ctx,
            out.diagnostics,
        );
        let cofactors = Self::collect_complex_cofactors(valid_dtos, out.diagnostics);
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
        (pairing_eval, cofactors)
    }

    fn finalize_optional_primary_batch_and_dms(
        self,
        input: &AuditCoreInput<'_>,
        primary_hoisted: Option<&HoistedClusterEpistasisTable>,
        primary_chain: Option<&ChainViabilityDto>,
    ) -> anyhow::Result<chain_eval::BatchAndDmsEvalOutcome> {
        let has_explicit_primary =
            !input.query.fasta_or_seq.trim().is_empty() || input.seeded_unique_member_sid.is_some();
        let is_uniref_or_metagenomic = self.is_uniref_or_metagenomic_vault(input.query.vault_name);
        Self::evaluate_optional_batch_and_dms(
            BatchDmsResidues {
                batch_ref: has_explicit_primary
                    .then(|| input.eval_chains.first().map(|c| c.residues.as_slice()))
                    .flatten(),
                dms_base: has_explicit_primary
                    .then(|| input.parsed_chains.first().map(|c| c.residues.as_slice()))
                    .flatten(),
            },
            primary_hoisted,
            primary_chain,
            input.query,
            is_uniref_or_metagenomic,
        )
    }

    pub(crate) fn build_construct_audit_report_core(
        self,
        input: AuditCoreInput<'_>,
    ) -> anyhow::Result<ConstructAuditReportDto> {
        let mut diagnostics = Vec::new();
        let mut post_crop_diagnostics = Vec::new();
        let mut chains = Vec::with_capacity(input.parsed_chains.len());
        let mut primary_hoisted: Option<HoistedClusterEpistasisTable> = None;

        // INV-W2A-PARTITION-SEPARATION-4: `eval_partition` (cargo-frame) governs 3D spine reuse,
        // Stage-5 PDB novelty, stoichiometry, and multimer pairing, while `expressed_partition`
        // governs per-chain `ChainViabilityDto` memoization so fused and untagged copies never
        // cross-contaminate `seq_len`, `cleavage_profile`, or shifted coordinates.
        let eval_partition = SubunitEquivalencePartition::from_parsed_chains(input.eval_chains);
        let expressed_partition =
            SubunitEquivalencePartition::from_parsed_chains(input.parsed_chains);
        let valid_subset = ValidProteinSubsetSummary::from_chains_and_modes(
            input.eval_chains,
            input.chain_modes,
            &eval_partition,
        );

        // INV-3 & INV-AUDIT-SHORT-CIRCUIT-5: Stage-5 PDB novelty runs BEFORE spine masking over
        // strictly valid protein chains while preserving original 1-based `chain_id` indices.
        let mut novelty_eval = Self::evaluate_stage5_pdb_novelty_for_valid_chains(
            input.eval_chains,
            input.per_chain_hits,
            self.structure_vault().map(std::sync::Arc::as_ref),
            input.chain_modes,
        );
        let chain_spines = self.precompute_chain_spines(
            &AssemblyInterfaceMaskInput {
                parsed_chains: input.eval_chains,
                shared_pdb_assemblies: &novelty_eval.shared_pdb_assemblies,
                resolved_assembly_chains: &novelty_eval.resolved_assembly_chains,
                partition: &eval_partition,
                per_chain_hits: input.per_chain_hits,
            },
            input.primary_clusters,
            input.exact_member_anchors,
            input.explicit_cid,
            input.chain_modes,
        );
        let (effective_paired_counts, paired_tax_ids) = self.resolve_effective_pairing_and_taxa(
            &input,
            &valid_subset.valid_indices,
            valid_subset.partition(&eval_partition),
        );
        let mut diag_out = ReportDiagnosticOutputs {
            diagnostics: &mut diagnostics,
            post_crop_diagnostics: &mut post_crop_diagnostics,
        };
        self.evaluate_all_audit_chains(
            &input,
            &AuditChainsEvalContext {
                partition: &expressed_partition,
                chain_spines: &chain_spines,
                paired_tax_ids: &paired_tax_ids,
                stoichiometry: valid_subset.stoichiometry,
            },
            &mut chains,
            &mut diag_out,
            &mut primary_hoisted,
        );

        let (pairing_eval, cofactors) = self.finalize_complex_level_evaluation(
            &ComplexEvalInputs {
                audit: &input,
                valid_subset: &valid_subset,
                full_partition: &eval_partition,
                effective_paired_counts,
                chains: &chains,
            },
            &mut novelty_eval,
            &mut diag_out,
        );

        let batch_dms = self.finalize_optional_primary_batch_and_dms(
            &input,
            primary_hoisted.as_ref(),
            chains.first(),
        )?;
        diagnostics.extend(batch_dms.skipped_diagnostics);

        collapse_uniform_opt_out_skipped_diagnostics(
            &chains,
            input.query.intent,
            input.query.include_rescue,
            &mut diagnostics,
        );

        let mut report = ConstructAuditReportDto {
            vault: input.query.vault_name.map(str::to_owned),
            status: ConstructPreFlightStatus::Pass,
            error_count: 0,
            warning_count: 0,
            info_count: 0,
            skipped_count: 0,
            pass_count: 0,
            intent: input.query.intent,
            novelty_status: novelty_eval.novelty_status,
            paired_species_count: pairing_eval.paired_species_count,
            operon_pair_count: pairing_eval.operon_pair_count,
            compartment_conflict: pairing_eval.compartment_conflict,
            compartment_summary: pairing_eval.compartment_summary,
            cofactors,
            shared_pdb_assemblies: novelty_eval.shared_pdb_assemblies,
            diagnostics,
            post_crop_diagnostics,
            chains,
            batch_leaderboard: batch_dms.batch_leaderboard,
            dms_window: batch_dms.dms_window,
        };
        recompute_report_counts_and_sort(&mut report);
        Ok(report)
    }

    fn evaluate_all_audit_chains(
        self,
        input: &AuditCoreInput<'_>,
        eval_ctx: &AuditChainsEvalContext<'_>,
        chains: &mut Vec<ChainViabilityDto>,
        diag_out: &mut ReportDiagnosticOutputs<'_>,
        primary_hoisted: &mut Option<HoistedClusterEpistasisTable>,
    ) {
        let n = input.parsed_chains.len();
        let mut state = ChainEvalLoopState::with_capacity(n);

        for ((idx, chain), spine) in input
            .parsed_chains
            .iter()
            .enumerate()
            .zip(eval_ctx.chain_spines.iter())
        {
            let ctx = build_chain_equiv_context(input, eval_ctx.partition, idx);
            if ctx.execution_mode.is_short_circuit() {
                state.push_short_circuit_chain(idx, chain, ctx, chains);
                continue;
            }
            if state.try_reuse_memoized_chain(
                idx,
                chain,
                ctx,
                eval_ctx.chain_spines,
                chains,
                diag_out,
            ) {
                continue;
            }
            let eval_chain = input.eval_chains.get(idx).unwrap_or(chain);
            let builtin_fusion = input.builtin_fusions.get(idx).copied().flatten();
            let (chain_dto, chain_diags, hoisted_opt) =
                self.evaluate_single_chain_audit(&SingleChainAuditInput {
                    idx,
                    execution_mode: ctx.execution_mode,
                    stoichiometry: eval_ctx.stoichiometry,
                    paired_tax_ids: eval_ctx.paired_tax_ids,
                    expressed_chain: chain,
                    chain: eval_chain,
                    builtin_fusion,
                    cluster_hits: input.primary_clusters.hits_for_chain(idx),
                    exact_member_anchor: ctx.exact_anchor,
                    bundle_opt: input.primary_bundles.get(idx),
                    query: input.query,
                    forced_cid: ctx.forced_cid,
                    seeded_unique_member_sid: ctx.seeded_sid,
                    spine,
                });
            if idx == 0
                && let Some((_, _, h_table)) = hoisted_opt
            {
                *primary_hoisted = Some(h_table);
            }
            state.record_evaluated_chain(idx, ctx, chain_dto, chain_diags, chains, diag_out);
        }
    }
}

struct ChainEvalLoopState {
    evaluated_raw_diags: Vec<Vec<ConstructDiagnosticItemDto>>,
    evaluated_full_post_crop_diags: Vec<Vec<ConstructDiagnosticItemDto>>,
    emitted_rep_post_crop: Vec<bool>,
    emitted_asym_raw_diags: Vec<Vec<ConstructDiagnosticItemDto>>,
    emitted_asym_post_crop_diags: Vec<Vec<ConstructDiagnosticItemDto>>,
    equiv_contexts: Vec<ChainEquivContext>,
}

impl ChainEvalLoopState {
    fn with_capacity(n: usize) -> Self {
        Self {
            evaluated_raw_diags: Vec::with_capacity(n),
            evaluated_full_post_crop_diags: Vec::with_capacity(n),
            emitted_rep_post_crop: Vec::with_capacity(n),
            emitted_asym_raw_diags: Vec::with_capacity(n),
            emitted_asym_post_crop_diags: Vec::with_capacity(n),
            equiv_contexts: Vec::with_capacity(n),
        }
    }

    fn canonical_rep_idx(&self, idx: usize, ctx: ChainEquivContext) -> Option<usize> {
        (ctx.rep_idx < idx && self.equiv_contexts[ctx.rep_idx].same_eval_identity(ctx))
            .then_some(ctx.rep_idx)
    }

    fn push_short_circuit_chain(
        &mut self,
        idx: usize,
        chain: &ParsedFastaChain,
        ctx: ChainEquivContext,
        chains: &mut Vec<ChainViabilityDto>,
    ) {
        let mut dto = build_short_circuit_chain_dto(idx, chain, ctx.execution_mode);
        if let Some(rep_idx) = self.canonical_rep_idx(idx, ctx) {
            dto.identical_to_chain_id = Some(chains[rep_idx].chain_id);
        }
        chains.push(dto);
        self.evaluated_raw_diags.push(Vec::new());
        self.evaluated_full_post_crop_diags.push(Vec::new());
        self.emitted_rep_post_crop.push(false);
        self.emitted_asym_raw_diags.push(Vec::new());
        self.emitted_asym_post_crop_diags.push(Vec::new());
        self.equiv_contexts.push(ctx);
    }

    fn maybe_emit_rep_resolution_anchor(
        &mut self,
        rep_idx: usize,
        asym_raw: &[ConstructDiagnosticItemDto],
        asym_post_crop: &[ConstructDiagnosticItemDto],
        out: &mut ReportDiagnosticOutputs<'_>,
    ) {
        if !asym_post_crop.is_empty() || self.emitted_rep_post_crop[rep_idx] {
            return;
        }
        let has_raw_defect = asym_raw.iter().any(|d| {
            matches!(
                d.severity,
                ConstructDiagnosticSeverity::Error | ConstructDiagnosticSeverity::Warning
            )
        });
        if has_raw_defect
            && let Some(anchor) =
                select_canonical_post_crop_anchor(&self.evaluated_full_post_crop_diags[rep_idx])
        {
            out.post_crop_diagnostics.push(anchor);
            self.emitted_rep_post_crop[rep_idx] = true;
        }
    }

    fn try_reuse_memoized_chain(
        &mut self,
        idx: usize,
        chain: &ParsedFastaChain,
        ctx: ChainEquivContext,
        chain_spines: &[chain_eval::PrecomputedChainSpine],
        chains: &mut Vec<ChainViabilityDto>,
        diag_out: &mut ReportDiagnosticOutputs<'_>,
    ) -> bool {
        let Some(rep_idx) = self.canonical_rep_idx(idx, ctx) else {
            return false;
        };
        let spine = &chain_spines[idx];
        let Some(prev_idx) = (rep_idx..idx).find(|&prev_idx| {
            (prev_idx == rep_idx || self.equiv_contexts[prev_idx].rep_idx == rep_idx)
                && self.equiv_contexts[prev_idx].same_eval_identity(ctx)
                && spines_share_3d_eval_state(&chain_spines[prev_idx], spine)
        }) else {
            return false;
        };
        let (cloned, restamped_raw, restamped_post) = clone_memoized_duplicate_chain(
            &chains[prev_idx],
            chains[rep_idx].chain_id,
            idx,
            &chain.header,
            (prev_idx != rep_idx).then_some((
                self.emitted_asym_raw_diags[prev_idx].as_slice(),
                self.emitted_asym_post_crop_diags[prev_idx].as_slice(),
            )),
        );
        self.maybe_emit_rep_resolution_anchor(rep_idx, &restamped_raw, &restamped_post, diag_out);
        diag_out.diagnostics.extend(restamped_raw.iter().cloned());
        diag_out
            .post_crop_diagnostics
            .extend(restamped_post.iter().cloned());
        chains.push(cloned);
        self.evaluated_raw_diags.push(Vec::new());
        self.evaluated_full_post_crop_diags.push(Vec::new());
        self.emitted_rep_post_crop.push(false);
        self.emitted_asym_raw_diags.push(restamped_raw);
        self.emitted_asym_post_crop_diags.push(restamped_post);
        self.equiv_contexts.push(ctx);
        true
    }

    fn record_evaluated_chain(
        &mut self,
        idx: usize,
        ctx: ChainEquivContext,
        mut chain_dto: ChainViabilityDto,
        chain_diags: ChainTwoSliceDiagnostics,
        chains: &mut Vec<ChainViabilityDto>,
        diag_out: &mut ReportDiagnosticOutputs<'_>,
    ) {
        if let Some(rep_idx) = self.canonical_rep_idx(idx, ctx) {
            chain_dto.identical_to_chain_id = Some(chains[rep_idx].chain_id);
            chain_dto.backup_orthologs.clear();
            let asym_raw = filter_category_complete_asymmetric_diagnostics(
                &self.evaluated_raw_diags[rep_idx],
                chain_diags.raw,
            );
            let asym_post = filter_category_complete_asymmetric_diagnostics(
                &self.evaluated_full_post_crop_diags[rep_idx],
                chain_diags.full_post_crop,
            );
            self.maybe_emit_rep_resolution_anchor(rep_idx, &asym_raw, &asym_post, diag_out);
            diag_out.diagnostics.extend(asym_raw.iter().cloned());
            diag_out
                .post_crop_diagnostics
                .extend(asym_post.iter().cloned());
            self.evaluated_raw_diags.push(Vec::new());
            self.evaluated_full_post_crop_diags.push(Vec::new());
            self.emitted_rep_post_crop.push(false);
            self.emitted_asym_raw_diags.push(asym_raw);
            self.emitted_asym_post_crop_diags.push(asym_post);
        } else {
            let dedup_post =
                dedup_post_crop_against_raw(&chain_diags.raw, chain_diags.full_post_crop.clone());
            let emitted_any_post = !dedup_post.is_empty();
            diag_out.diagnostics.extend(chain_diags.raw.iter().cloned());
            diag_out.post_crop_diagnostics.extend(dedup_post);
            self.evaluated_raw_diags.push(chain_diags.raw);
            self.evaluated_full_post_crop_diags
                .push(chain_diags.full_post_crop);
            self.emitted_rep_post_crop.push(emitted_any_post);
            self.emitted_asym_raw_diags.push(Vec::new());
            self.emitted_asym_post_crop_diags.push(Vec::new());
        }
        chains.push(chain_dto);
        self.equiv_contexts.push(ctx);
    }
}

fn build_chain_equiv_context(
    input: &AuditCoreInput<'_>,
    partition: &SubunitEquivalencePartition,
    idx: usize,
) -> ChainEquivContext {
    let execution_mode = input
        .chain_modes
        .get(idx)
        .copied()
        .unwrap_or(ChainAuditExecutionMode::FullProtein);
    ChainEquivContext {
        rep_idx: partition.chain_to_rep_idx[idx],
        execution_mode,
        forced_cid: (idx == 0).then_some(input.explicit_cid).flatten(),
        seeded_sid: (idx == 0)
            .then_some(input.seeded_unique_member_sid)
            .flatten(),
        exact_anchor: input.exact_member_anchors.get(idx).copied().flatten(),
        top_cid: input
            .primary_clusters
            .hits_for_chain(idx)
            .first()
            .map(|h| h.cluster_id),
    }
}

pub(crate) struct AuditChainsEvalContext<'a> {
    pub(crate) partition: &'a SubunitEquivalencePartition,
    pub(crate) chain_spines: &'a [chain_eval::PrecomputedChainSpine],
    pub(crate) paired_tax_ids: &'a [TaxId],
    pub(crate) stoichiometry: ComplexStoichiometryKind,
}

#[derive(Copy, Clone, PartialEq, Eq)]
struct ChainEquivContext {
    rep_idx: usize,
    execution_mode: ChainAuditExecutionMode,
    forced_cid: Option<ClusterId>,
    seeded_sid: Option<SeqId>,
    exact_anchor: Option<ExactMemberAnchor>,
    top_cid: Option<ClusterId>,
}

impl ChainEquivContext {
    #[inline]
    fn same_eval_identity(self, other: Self) -> bool {
        self.execution_mode == other.execution_mode
            && self.forced_cid == other.forced_cid
            && self.seeded_sid == other.seeded_sid
            && self.exact_anchor == other.exact_anchor
            && self.top_cid == other.top_cid
    }
}

fn spines_share_3d_eval_state(
    a: &chain_eval::PrecomputedChainSpine,
    b: &chain_eval::PrecomputedChainSpine,
) -> bool {
    if a.quaternary_interface_mask != b.quaternary_interface_mask
        || a.interchain_3d_mask != b.interchain_3d_mask
        || a.interchain_disulfide_mask != b.interchain_disulfide_mask
    {
        return false;
    }
    match (a.pre_resolved_3d.as_ref(), b.pre_resolved_3d.as_ref()) {
        (None, None) => true,
        (Some(pa), Some(pb)) => {
            std::sync::Arc::ptr_eq(pa, pb)
                || (pa.resolved_3d.primary_accession == pb.resolved_3d.primary_accession
                    && pa.resolved_3d.span == pb.resolved_3d.span
                    && pa.atoms0.len() == pb.atoms0.len())
        }
        _ => false,
    }
}

type MemoizedAsymSlices<'a> = (
    &'a [ConstructDiagnosticItemDto],
    &'a [ConstructDiagnosticItemDto],
);

fn clone_memoized_duplicate_chain(
    prev_chain: &ChainViabilityDto,
    rep_chain_id: u32,
    idx: usize,
    header: &str,
    asym_src: Option<MemoizedAsymSlices<'_>>,
) -> (
    ChainViabilityDto,
    Vec<ConstructDiagnosticItemDto>,
    Vec<ConstructDiagnosticItemDto>,
) {
    let cur_chain_id = u32::try_from(idx + 1).unwrap_or(1);
    let mut cloned = prev_chain.clone();
    cloned.chain_id = cur_chain_id;
    header.clone_into(&mut cloned.header);
    cloned.identical_to_chain_id = Some(rep_chain_id);
    cloned.backup_orthologs.clear();
    let (restamped_raw, restamped_post) = asym_src.map_or_else(
        || (Vec::new(), Vec::new()),
        |(raw, post)| {
            (
                restamp_chain_diagnostics(raw, cur_chain_id, header),
                restamp_chain_diagnostics(post, cur_chain_id, header),
            )
        },
    );
    (cloned, restamped_raw, restamped_post)
}

fn restamp_chain_diagnostics(
    diags: &[ConstructDiagnosticItemDto],
    chain_id: u32,
    header: &str,
) -> Vec<ConstructDiagnosticItemDto> {
    diags
        .iter()
        .map(|d| {
            let mut copy = d.clone();
            copy.chain_id = Some(chain_id);
            copy.chain_header = Some(header.to_owned());
            copy
        })
        .collect()
}

#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct NormalizedDiagnosticKey<'a> {
    code: &'a str,
    severity: ConstructDiagnosticSeverity,
    span: Option<ConstructSpan1>,
    message: &'a str,
    remediation: Option<&'a str>,
}

fn normalized_by_category(
    diags: &[ConstructDiagnosticItemDto],
) -> std::collections::BTreeMap<u8, Vec<NormalizedDiagnosticKey<'_>>> {
    let mut grouped: std::collections::BTreeMap<u8, Vec<NormalizedDiagnosticKey<'_>>> =
        std::collections::BTreeMap::new();
    for d in diags {
        if d.category == ConstructDiagnosticCategory::InputValidation {
            continue;
        }
        grouped
            .entry(d.category as u8)
            .or_default()
            .push(NormalizedDiagnosticKey {
                code: &d.code,
                severity: d.severity,
                span: d.span,
                message: &d.message,
                remediation: d.remediation.as_deref(),
            });
    }
    for rows in grouped.values_mut() {
        rows.sort_unstable();
    }
    grouped
}

/// Emits complete diagnostic rows strictly for categories whose normalized multiset differs
/// from `rep_diags` (`INV-5`), suppressing invariant 1D/pI/motif/epistasis duplication while
/// preserving every genuine asymmetric 3D/interface/crop/buffer/chemical divergence.
fn filter_category_complete_asymmetric_diagnostics(
    rep_diags: &[ConstructDiagnosticItemDto],
    cand_diags: Vec<ConstructDiagnosticItemDto>,
) -> Vec<ConstructDiagnosticItemDto> {
    let rep_map = normalized_by_category(rep_diags);
    let cand_map = normalized_by_category(&cand_diags);
    let mut differing_cats = 0u16;
    for (&cat, cand_rows) in &cand_map {
        if rep_map
            .get(&cat)
            .is_none_or(|rep_rows| rep_rows != cand_rows)
        {
            differing_cats |= 1u16 << cat;
        }
    }
    cand_diags
        .into_iter()
        .filter(|d| {
            d.category != ConstructDiagnosticCategory::InputValidation
                && (differing_cats & (1u16 << (d.category as u8))) != 0
        })
        .collect()
}
