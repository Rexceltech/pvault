//! Construct Audit Diagnostic Prose Formatting (`pvault_query::service::audit::diagnostics`).
//!
//! Translates 1D biophysical, cleavage/termini, 3D surface/redox, evolutionary conservation,
//! and PDB novelty audit metrics into structured [`ConstructDiagnosticItemDto`] records with
//! remediation prose and one-click [`super::dto::DiagnosticActionKind`] payloads.

mod codes;
pub(crate) mod complex_buffer;
mod one_d_and_topology;
pub(crate) mod surface_and_evolution;

pub use codes::AuditDiagnosticCode;
#[cfg(test)]
pub(crate) use one_d_and_topology::{
    append_chain_boundary_cap_diagnostic, append_secondary_small_molecule_ligand_note,
    append_secreted_nglyc_diagnostics,
};
pub(crate) use one_d_and_topology::{
    append_chain_pyrrolysine_diagnostic, is_cytosolic_n_degron_skipped, resolve_active_idr_window,
};
pub(crate) use surface_and_evolution::OrthologComplexContext;
pub(super) use surface_and_evolution::{
    append_novelty_diagnostics, collapse_uniform_opt_out_skipped_diagnostics,
};

use super::chain_eval::{
    ChainAuditExecutionMode, ChainBiologyClass, CladeEvalOutcome, ClassifiedNglycSite,
    ComplexStoichiometryKind, CropDecision, DomainCompleteness, FitnessEvalOutcome,
    LinkerEvalOutcome, OrganelleTargetingOutcome, RescueTrackOutcome, StructuredLiabilityMotif,
    SurfaceCysEval,
};
use super::dto::{
    AuditPolicyContext, ChainViabilityDto, ConstructDiagnosticItemDto, DiagnosticActionKind,
};
use super::rescue::{ProssRescueAbstention, SerpRescueAbstention};
use super::terminal_arch::TerminalArchitecture;
use complex_buffer::ComplexBufferDirective;
use one_d_and_topology::{
    append_chain_buffer_and_chemical_diagnostics, append_chain_cleavage_tag_diagnostics,
    append_chain_disorder_and_gravy_diagnostics, append_chain_linker_diagnostics,
    append_chain_nterm_and_cap_diagnostics, append_chain_organelle_targeting_diagnostic,
    append_chain_selenocysteine_diagnostic, append_chain_signal_and_tm_diagnostics,
};
use pvault_core::biophysics::{
    ConstructDiagnosticCategory, ConstructDiagnosticSeverity, MembraneNTermTopology,
};
use pvault_core::types::{Construct, ConstructPos1, ConstructSpan1, FrameMaskRef};
use surface_and_evolution::{
    append_chain_evolutionary_diagnostics, append_chain_surface_and_cys_diagnostics,
};

/// Closed slice identity replacing raw `(is_cropped_slice: bool, raw_has_native_leading_sp: bool)`
/// pairs across `diagnostics_view`, `diagnostics`, and `TerminalArchitecture` (`INV-W4-1`,
/// `INV-SEAM-4`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) enum SliceKind {
    /// Full-length expressed/mature construct slice (`MatureRaw`).
    #[default]
    FullConstruct,
    /// Post-crop soluble/membrane core slice (`CroppedCore`) in full-length 1-based coordinates.
    CroppedCore {
        crop_span: ConstructSpan1,
        raw_has_native_leading_sp: bool,
    },
}

impl SliceKind {
    #[inline]
    #[must_use]
    pub(crate) const fn is_cropped(self) -> bool {
        matches!(self, Self::CroppedCore { .. })
    }

    #[inline]
    #[must_use]
    pub(crate) const fn crop_span(self) -> Option<ConstructSpan1> {
        match self {
            Self::FullConstruct => None,
            Self::CroppedCore { crop_span, .. } => Some(crop_span),
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn suppresses_missing_sp(self) -> bool {
        matches!(
            self,
            Self::CroppedCore {
                raw_has_native_leading_sp: true,
                ..
            }
        )
    }
}

/// Closed low-complexity Wootton–Federhen (1993) Shannon-entropy applicability evidence
/// (`H < 0.50 bits`, `INV-S3A-SYN-GUARDS-8`), separating exact computed entropy from provable
/// mathematical upper bounds so diagnostic prose never fabricates a numeric `H` value.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(super) enum LowComplexityEntropyEvidence {
    Exact { shannon_entropy_bits: f32 },
    ProvenCysHomopolymerBound,
}

impl LowComplexityEntropyEvidence {
    /// Resolves whether the chain lies strictly below the Wootton–Federhen `0.50 bits` 20-AA
    /// Shannon-entropy applicability floor using exact computed entropy when available, or a
    /// mathematically proven 20-AA grouping bound for Cys-dominated homopolymers under
    /// non-Cytosolic intents (`H_max(0.95) = 0.4988 < 0.50 bits` or `<= 1` non-Cys residue in
    /// `L >= 10` yielding `H <= H_2(0.1) = 0.4690 < 0.50 bits`).
    #[inline]
    #[must_use]
    pub(super) fn resolve(
        chain: &ChainViabilityDto,
        one_d_ctx: OneDDiagnosticsContext,
    ) -> Option<Self> {
        if let Some(pvault_core::biophysics::ProteinSolEvalOutcome::SkippedLowComplexity {
            shannon_entropy_bits,
        }) = one_d_ctx.protein_sol_outcome
        {
            return Some(Self::Exact {
                shannon_entropy_bits,
            });
        }
        if let Some(shannon_entropy_bits) = one_d_ctx
            .shannon_entropy_bits
            .filter(|&h| h.is_finite() && h < 0.50)
        {
            return Some(Self::Exact {
                shannon_entropy_bits,
            });
        }
        let len = chain.seq_len;
        let cys = usize::from(chain.cys_count);
        if len >= 10
            && (cys.saturating_mul(20) >= len.saturating_mul(19) || len.saturating_sub(cys) <= 1)
        {
            Some(Self::ProvenCysHomopolymerBound)
        } else {
            None
        }
    }
}

/// Cohesive stack-`Copy` 1D biophysical & complex-buffer context passed from `chain_eval` into
/// `diagnostics::one_d_and_topology` (`INV-W4B-CROP-INTENT-1`, `INV-W4B-HOMOMER-BUFFER-4`,
/// `INV-W4B-SEG-GATE-5`).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub(crate) struct OneDDiagnosticsContext {
    /// Post-SP mature sequence GRAVY evaluated strictly for `Secreted` intent so cleaved
    /// hydrophobic signal peptides never trigger false `POSITIVE_GRAVY_HYDROPHOBIC`.
    pub(crate) mature_post_sp_gravy: Option<f32>,
    /// Closed applicability-domain outcome from Hebditch et al. (2017) `Protein-Sol` +
    /// Wootton–Federhen (1993) SEG entropy gate (`INV-W4B-SEG-GATE-5`), preserving exact
    /// `canonical_len` (`SkippedTooShort`) and `shannon_entropy_bits` (`SkippedLowComplexity`).
    pub(crate) protein_sol_outcome: Option<pvault_core::biophysics::ProteinSolEvalOutcome>,
    /// Full-length expressed 1-based span of the longest contiguous poly-glutamine tract
    /// (`>= 36 aa`, Perutz et al. 1994) inside mature cargo.
    pub(crate) poly_gln_amyloid_span: Option<ConstructSpan1>,
    /// Optional pre-resolved [`ComplexBufferDirective`] for inline `ISOELECTRIC_CRASH_PH74`
    /// co-lysis pH remediation (`INV-PR3-RW9-INLINE-COLYSIS-PH-6`).
    pub(crate) complex_buffer_directive: Option<ComplexBufferDirective>,
    /// Exact Wootton–Federhen (1993) 26-symbol Shannon sequence entropy (bits) of the active
    /// mature slice across all expression intents (`INV-S3A-SYN-GUARDS-8`).
    pub(crate) shannon_entropy_bits: Option<f32>,
    /// Full-length expressed 1-based span of an extreme contiguous aromatic homopolymer / `[FWY]`
    /// insolubility tract (`>= 12` identical `W`/`F`/`Y` or `>= 15` contiguous `[FWY]`-only) inside
    /// mature cargo (catches poly-Trp `W*60` / embedded aromatic runs despite negative Kyte-Doolittle GRAVY).
    pub(crate) aromatic_homopolymer_span: Option<ConstructSpan1>,
}

/// Suite-level optional request flags forwarded into per-chain diagnostic hint gating (`P2`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct AuditSuiteRequestFlags {
    pub(crate) has_batch_construct_seqs: bool,
    pub(crate) has_dms_span: bool,
    pub(crate) has_explicit_parent: bool,
}

/// Single cohesive read-only consumer view borrowing slice-scoped metrics and frozen Stage 1/2/3
/// outcomes directly for [`emit_slice_diagnostics`] (`INV-W4-1`).
pub(crate) struct AuditedSlice<'a> {
    pub(crate) chain: &'a ChainViabilityDto,
    pub(crate) slice_kind: SliceKind,
    pub(crate) vault_name: Option<&'a str>,
    pub(crate) execution_mode: ChainAuditExecutionMode,
    pub(crate) policy: AuditPolicyContext,
    pub(crate) stoichiometry: ComplexStoichiometryKind,
    pub(crate) ortholog_ctx: OrthologComplexContext,
    pub(crate) suite_flags: AuditSuiteRequestFlags,
    pub(crate) biology: ChainBiologyClass,
    pub(crate) one_d_ctx: OneDDiagnosticsContext,
    pub(crate) post_sp_cys_count: u16,
    pub(crate) raw_membrane_n_term_topology: MembraneNTermTopology,
    pub(crate) liability_motifs: &'a [StructuredLiabilityMotif],
    pub(crate) nglyc_sites: &'a [ClassifiedNglycSite],
    pub(crate) selenocysteine_positions: &'a [ConstructPos1],
    pub(crate) pyrrolysine_positions: &'a [ConstructPos1],
    pub(crate) quaternary_interface_mask: FrameMaskRef<'a, Construct>,
    pub(crate) bayesian_evidence: crate::chain_eval::ChainBayesianEvidence,
    pub(crate) organelle_outcome: OrganelleTargetingOutcome,
    pub(crate) clade_outcome: &'a CladeEvalOutcome,
    pub(crate) fitness_outcome: &'a FitnessEvalOutcome,
    pub(crate) pross_outcome:
        &'a RescueTrackOutcome<pvault_3d::ProssRescueMutationDto, ProssRescueAbstention>,
    pub(crate) serp_outcome: &'a RescueTrackOutcome<pvault_3d::SerpPatchDto, SerpRescueAbstention>,
    pub(crate) surface_cys_eval: &'a SurfaceCysEval,
    pub(crate) domain_completeness: DomainCompleteness,
    pub(crate) linker_eval: &'a LinkerEvalOutcome,
    pub(crate) crop_decision: &'a CropDecision,
}

/// Single pure diagnostic emitter consuming an [`AuditedSlice`] for either [`SliceKind::FullConstruct`]
/// or [`SliceKind::CroppedCore`] (`INV-W4-1`, `INV-W4-2`).
pub(crate) fn emit_slice_diagnostics(slice: &AuditedSlice<'_>) -> Vec<ConstructDiagnosticItemDto> {
    let term_arch = TerminalArchitecture::from_chain(
        slice.chain,
        slice.policy,
        slice.execution_mode,
        slice.biology.topology,
        slice.biology.signal_peptide,
        slice.slice_kind,
    );
    let mut out = Vec::new();
    append_chain_selenocysteine_diagnostic(slice.chain, slice.selenocysteine_positions, &mut out);
    append_chain_pyrrolysine_diagnostic(slice.chain, slice.pyrrolysine_positions, &mut out);
    append_chain_cleavage_tag_diagnostics(
        slice.chain,
        &term_arch,
        slice.liability_motifs,
        &mut out,
    );
    append_chain_nterm_and_cap_diagnostics(slice, &term_arch, &mut out);
    append_chain_linker_diagnostics(slice.chain, slice.linker_eval, &mut out);
    append_chain_signal_and_tm_diagnostics(slice, &term_arch, &mut out);
    append_chain_organelle_targeting_diagnostic(
        slice.chain,
        slice.policy,
        slice.organelle_outcome,
        &mut out,
    );
    append_chain_disorder_and_gravy_diagnostics(slice, &mut out);
    append_chain_buffer_and_chemical_diagnostics(slice, &mut out);
    append_chain_surface_and_cys_diagnostics(slice, &mut out);
    append_chain_evolutionary_diagnostics(slice, &mut out);
    out
}

/// Typed two-slice diagnostic result for a single construct chain (`INV-W1C-2`).
///
/// Carries `raw` (`MatureRaw`) alongside the **pre-deduplicated** `full_post_crop` (`CroppedCore`)
/// slice so homomer asymmetric comparison runs prior to wire deduplication.
#[derive(Clone, Debug, Default)]
pub(crate) struct ChainTwoSliceDiagnostics {
    pub(crate) raw: Vec<ConstructDiagnosticItemDto>,
    pub(crate) full_post_crop: Vec<ConstructDiagnosticItemDto>,
}

#[cfg(test)]
pub(super) fn test_stub_chain(chain_id: u32, header: &str, seq_len: usize) -> ChainViabilityDto {
    ChainViabilityDto {
        chain_id,
        identical_to_chain_id: None,
        header: header.to_owned(),
        seq_len,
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
        status: pvault_core::biophysics::ConstructPreFlightStatus::Pass,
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

/// Cohesive output of [`dedup_post_crop_against_raw`] separating delta-only post-crop diagnostic
/// rows from the sorted, deduplicated list of raw `Error`/`Warning`/`Info` codes completely
/// resolved on the cropped slice (`INV-PR3-RW19-POST-CROP-DELTA-10`).
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct PostCropDedupResult {
    pub(crate) diagnostics: Vec<ConstructDiagnosticItemDto>,
    pub(crate) resolved_codes: Vec<AuditDiagnosticCode>,
}

#[inline]
const fn is_issue_severity(sev: ConstructDiagnosticSeverity) -> bool {
    matches!(
        sev,
        ConstructDiagnosticSeverity::Error
            | ConstructDiagnosticSeverity::Warning
            | ConstructDiagnosticSeverity::Info
    )
}

#[inline]
pub(crate) fn canonical_f32_bits(v: f32) -> u32 {
    if v.is_nan() {
        u32::MAX
    } else if v == 0.0 {
        0.0_f32.to_bits()
    } else {
        v.to_bits()
    }
}

type EvidenceTermKey<'a> = Option<(&'a str, u32, &'a str)>;

type IssueSemanticKey<'a> = (
    ConstructDiagnosticSeverity,
    u8,
    Option<ConstructSpan1>,
    &'a str,
    Option<&'a str>,
    Option<&'static str>,
    Option<&'a str>,
    Option<u32>,
    [EvidenceTermKey<'a>; pvault_core::biophysics::MAX_DIAGNOSTIC_EVIDENCE_TERMS],
);

#[inline]
fn issue_semantic_key(d: &ConstructDiagnosticItemDto) -> IssueSemanticKey<'_> {
    let mut terms_key: [EvidenceTermKey<'_>;
        pvault_core::biophysics::MAX_DIAGNOSTIC_EVIDENCE_TERMS] = [None; 4];
    for (slot, term) in terms_key.iter_mut().zip(d.evidence_terms.iter()) {
        *slot = Some((
            term.source.as_str(),
            canonical_f32_bits(term.delta_log_odds),
            term.detail.as_str(),
        ));
    }
    (
        d.severity,
        d.category as u8,
        d.span,
        d.message.as_str(),
        d.remediation.as_deref(),
        d.action_kind.map(DiagnosticActionKind::as_str),
        d.action_payload.as_deref(),
        d.posterior_probability.map(canonical_f32_bits),
        terms_key,
    )
}

fn issue_multisets_equal(
    raw_rows: &[&ConstructDiagnosticItemDto],
    post_rows: &[&ConstructDiagnosticItemDto],
) -> bool {
    if raw_rows.len() != post_rows.len() {
        return false;
    }
    if raw_rows.len() == 1 {
        return issue_semantic_key(raw_rows[0]) == issue_semantic_key(post_rows[0]);
    }
    let mut raw_keys: Vec<IssueSemanticKey<'_>> =
        raw_rows.iter().map(|d| issue_semantic_key(d)).collect();
    let mut post_keys: Vec<IssueSemanticKey<'_>> =
        post_rows.iter().map(|d| issue_semantic_key(d)).collect();
    raw_keys.sort_unstable();
    post_keys.sort_unstable();
    raw_keys == post_keys
}

/// Selects one canonical resolution anchor from `full_post_crop` (preferring `Pass` -> `Skipped`,
/// and if falling back to an `Error`/`Warning`/`Info` row of code `C`, returning ALL active rows
/// for `C` to uphold whole-code completeness under `INV-PR3-RW19-POST-CROP-DELTA-10`).
fn select_canonical_post_crop_anchor_rows(
    full_post_crop: &[ConstructDiagnosticItemDto],
) -> Vec<ConstructDiagnosticItemDto> {
    if let Some(pass_row) = full_post_crop
        .iter()
        .find(|d| d.severity == ConstructDiagnosticSeverity::Pass)
    {
        return vec![pass_row.clone()];
    }
    if let Some(skip_row) = full_post_crop
        .iter()
        .find(|d| d.severity == ConstructDiagnosticSeverity::Skipped)
    {
        return vec![skip_row.clone()];
    }
    let Some(first) = full_post_crop.first() else {
        return Vec::new();
    };
    let fallback_code = first.code;
    full_post_crop
        .iter()
        .filter(|d| is_issue_severity(d.severity) && d.code == fallback_code)
        .cloned()
        .collect()
}

/// Deduplicates `full_post_crop` against `raw` into a lossless delta (`INV-W1C-2`,
/// `INV-PR3-RW19-POST-CROP-DELTA-10`):
/// - For `Error`/`Warning`/`Info` grouped by `code`:
///   - Identical multiset `(severity, category, span, message, remediation, action_kind, action_payload)` -> omitted from `diagnostics` (unchanged active issue).
///   - Present in `raw`, absent in `full_post_crop` -> omitted from `diagnostics`, added to `resolved_codes`.
///   - Otherwise (new, count changed, or any semantic field changed) -> all `full_post_crop` rows for `code` emitted in `diagnostics`.
/// - Retains presence-only `Pass` rows (`CLEAVABLE_TAG_DETECTED`, `RETAINED_AFFINITY_TAG_DETECTED`,
///   `SIGNAL_PEPTIDE_DETECTED`) whenever present on the cropped slice.
/// - Omits other `Skipped` and `Pass` rows whose `(severity, category, code)` already exists in `raw`.
/// - Enforces the Mandatory Non-Empty Resolution Anchor when `raw` has any `Error`/`Warning` and
///   deduplication would otherwise yield `0` diagnostic rows from a non-empty `full_post_crop`.
pub(crate) fn dedup_post_crop_against_raw(
    raw: &[ConstructDiagnosticItemDto],
    full_post_crop: Vec<ConstructDiagnosticItemDto>,
) -> PostCropDedupResult {
    if full_post_crop.is_empty() {
        return PostCropDedupResult::default();
    }
    let raw_has_error_or_warning = raw.iter().any(|d| {
        matches!(
            d.severity,
            ConstructDiagnosticSeverity::Error | ConstructDiagnosticSeverity::Warning
        )
    });
    let anchor_rows = if raw_has_error_or_warning {
        select_canonical_post_crop_anchor_rows(&full_post_crop)
    } else {
        Vec::new()
    };

    let mut all_issue_codes: Vec<AuditDiagnosticCode> = raw
        .iter()
        .chain(full_post_crop.iter())
        .filter(|d| is_issue_severity(d.severity))
        .map(|d| d.code)
        .collect();
    all_issue_codes.sort_unstable();
    all_issue_codes.dedup();

    let mut unchanged_issue_codes: Vec<AuditDiagnosticCode> = Vec::new();
    let mut resolved_codes: Vec<AuditDiagnosticCode> = Vec::new();
    for code in all_issue_codes {
        let raw_rows: Vec<&ConstructDiagnosticItemDto> = raw
            .iter()
            .filter(|d| is_issue_severity(d.severity) && d.code == code)
            .collect();
        let post_rows: Vec<&ConstructDiagnosticItemDto> = full_post_crop
            .iter()
            .filter(|d| is_issue_severity(d.severity) && d.code == code)
            .collect();
        if !raw_rows.is_empty() && post_rows.is_empty() {
            resolved_codes.push(code);
        } else if !raw_rows.is_empty() && issue_multisets_equal(&raw_rows, &post_rows) {
            unchanged_issue_codes.push(code);
        }
    }

    let mut deduped: Vec<ConstructDiagnosticItemDto> = full_post_crop
        .into_iter()
        .filter(|c| {
            if is_issue_severity(c.severity) {
                return unchanged_issue_codes.binary_search(&c.code).is_err();
            }
            if c.code.is_presence_only_pass() {
                return true;
            }
            !raw.iter()
                .any(|r| r.severity == c.severity && r.category == c.category && r.code == c.code)
        })
        .collect();
    if deduped.is_empty() && !anchor_rows.is_empty() {
        deduped.extend(anchor_rows);
    }
    PostCropDedupResult {
        diagnostics: deduped,
        resolved_codes,
    }
}

pub(super) fn make_chain_pass_diagnostic(
    chain: &ChainViabilityDto,
    category: ConstructDiagnosticCategory,
    span: Option<ConstructSpan1>,
    code: AuditDiagnosticCode,
    message: String,
) -> ConstructDiagnosticItemDto {
    let resolved_span = span.or_else(|| {
        chain
            .cleavage_profile
            .as_ref()
            .and_then(|cp| cp.mature_span)
    });
    ConstructDiagnosticItemDto::for_chain(
        chain,
        ConstructDiagnosticSeverity::Pass,
        category,
        resolved_span,
        code,
        message,
    )
}
