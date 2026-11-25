//! Construct Audit Diagnostic Prose Formatting (`pvault_query::service::audit::diagnostics`).
//!
//! Translates 1D biophysical, cleavage/termini, 3D surface/redox, evolutionary conservation,
//! and PDB novelty audit metrics into structured [`ConstructDiagnosticItemDto`] records with
//! remediation prose and one-click [`super::dto::DiagnosticActionKind`] payloads.

mod codes;
pub(crate) mod complex_buffer;
mod one_d_and_topology;
mod surface_and_evolution;

pub use codes::AuditDiagnosticCode;
pub(crate) use one_d_and_topology::resolve_active_idr_window;
pub(crate) use surface_and_evolution::OrthologComplexContext;
pub(super) use surface_and_evolution::{
    append_novelty_diagnostics, collapse_uniform_opt_out_skipped_diagnostics,
};

use super::chain_eval::{
    ChainAuditExecutionMode, ChainBiologyClass, CladeEvalOutcome, ClassifiedNglycSite,
    ComplexStoichiometryKind, CropDecision, DomainCompleteness, FitnessEvalOutcome,
    LinkerEvalOutcome, RescueTrackOutcome, StructuredLiabilityMotif, SurfaceCysEval,
};
use super::dto::{ChainViabilityDto, ConstructDiagnosticItemDto};
use super::surface_and_rescue::{ProssRescueAbstention, SerpRescueAbstention};
use super::terminal_arch::TerminalArchitecture;
use complex_buffer::ComplexBufferOutcome;
use one_d_and_topology::{
    append_chain_buffer_and_chemical_diagnostics, append_chain_cleavage_tag_diagnostics,
    append_chain_disorder_and_gravy_diagnostics, append_chain_linker_diagnostics,
    append_chain_nterm_and_cap_diagnostics, append_chain_selenocysteine_diagnostic,
    append_chain_signal_and_tm_diagnostics,
};
use pvault_core::biophysics::{
    ConstructCompartmentIntent, ConstructDiagnosticCategory, ConstructDiagnosticSeverity,
    MembraneNTermTopology,
};
use pvault_core::types::{Construct, ConstructPos1, ConstructSpan1, FrameMaskRef};
use surface_and_evolution::{
    EvolutionaryDiagnosticsCtx, append_chain_evolutionary_diagnostics,
    append_chain_surface_and_cys_diagnostics,
};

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
    /// Optional pre-resolved [`ComplexBufferOutcome`] for typed `ISOELECTRIC_CRASH_PH74`
    /// cross-referencing.
    pub(crate) complex_buffer_outcome: Option<ComplexBufferOutcome>,
}

/// Suite-level optional request flags forwarded into per-chain diagnostic hint gating (`P2`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct AuditSuiteRequestFlags {
    pub(super) has_batch_construct_seqs: bool,
    pub(super) has_dms_span: bool,
}

pub(super) struct ChainDiagnosticsInput<'a> {
    pub(super) chain: &'a ChainViabilityDto,
    pub(super) vault_name: Option<&'a str>,
    pub(super) execution_mode: ChainAuditExecutionMode,
    pub(super) intent: ConstructCompartmentIntent,
    pub(super) stoichiometry: ComplexStoichiometryKind,
    pub(super) ortholog_ctx: OrthologComplexContext,
    pub(super) biology: ChainBiologyClass,
    pub(super) liability_motifs: &'a [StructuredLiabilityMotif],
    pub(super) nglyc_sites: &'a [ClassifiedNglycSite],
    pub(super) selenocysteine_positions: &'a [ConstructPos1],
    pub(super) raw_membrane_n_term_topology: MembraneNTermTopology,
    pub(super) quaternary_interface_mask: FrameMaskRef<'a, Construct>,
    pub(super) post_sp_cys_count: u16,
    pub(super) clade_outcome: &'a CladeEvalOutcome,
    pub(super) mpnn_3d_fitness_outcome: Option<&'a FitnessEvalOutcome>,
    pub(super) pross_outcome:
        &'a RescueTrackOutcome<pvault_3d::ProssRescueMutationDto, ProssRescueAbstention>,
    pub(super) serp_outcome: &'a RescueTrackOutcome<pvault_3d::SerpPatchDto, SerpRescueAbstention>,
    pub(super) surface_cys_eval: &'a SurfaceCysEval,
    pub(super) domain_completeness: DomainCompleteness,
    pub(super) linker_eval: &'a LinkerEvalOutcome,
    pub(super) crop_decision: &'a CropDecision,
    pub(super) one_d_ctx: OneDDiagnosticsContext,
    pub(super) is_cropped_slice: bool,
    pub(super) raw_has_native_leading_sp: bool,
    pub(super) suite_flags: AuditSuiteRequestFlags,
}

pub(super) fn build_single_chain_diagnostics(
    input: &ChainDiagnosticsInput<'_>,
) -> Vec<ConstructDiagnosticItemDto> {
    let term_arch = TerminalArchitecture::from_chain(
        input.chain,
        input.intent,
        input.execution_mode,
        input.biology.signal_peptide,
        input.is_cropped_slice,
        input.raw_has_native_leading_sp,
    );
    let mut out = Vec::new();
    append_chain_selenocysteine_diagnostic(input.chain, input.selenocysteine_positions, &mut out);
    append_chain_cleavage_tag_diagnostics(
        input.chain,
        &term_arch,
        input.liability_motifs,
        &mut out,
    );
    append_chain_nterm_and_cap_diagnostics(
        input.chain,
        &term_arch,
        input.biology,
        input.raw_membrane_n_term_topology,
        &mut out,
    );
    append_chain_linker_diagnostics(input.chain, input.linker_eval, &mut out);
    append_chain_signal_and_tm_diagnostics(
        input.chain,
        input.intent,
        input.biology,
        &term_arch,
        input.crop_decision,
        input.quaternary_interface_mask,
        &mut out,
    );
    append_chain_disorder_and_gravy_diagnostics(
        input.chain,
        input.intent,
        input.crop_decision,
        input.one_d_ctx,
        input.is_cropped_slice,
        &mut out,
    );
    append_chain_buffer_and_chemical_diagnostics(input, &mut out);
    append_chain_surface_and_cys_diagnostics(
        input.chain,
        input.surface_cys_eval,
        input.domain_completeness,
        input.intent,
        input.post_sp_cys_count,
        &mut out,
    );
    append_chain_evolutionary_diagnostics(
        input.chain,
        &EvolutionaryDiagnosticsCtx {
            vault_name: input.vault_name,
            execution_mode: input.execution_mode,
            ortholog_ctx: input.ortholog_ctx,
            biology: input.biology,
            clade_outcome: input.clade_outcome,
            mpnn_3d_fitness_outcome: input.mpnn_3d_fitness_outcome,
            domain_completeness: input.domain_completeness,
            pross_outcome: input.pross_outcome,
            serp_outcome: input.serp_outcome,
            has_batch_construct_seqs: input.suite_flags.has_batch_construct_seqs,
            has_dms_span: input.suite_flags.has_dms_span,
        },
        &mut out,
    );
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

/// Selects one canonical anchor row (preferring the first `Pass` row, else the first row)
/// from `full_post_crop` so cropped chains resolving raw defects never serialize `0` post-crop rows
/// (`INV-W1C-2`).
pub(crate) fn select_canonical_post_crop_anchor(
    full_post_crop: &[ConstructDiagnosticItemDto],
) -> Option<ConstructDiagnosticItemDto> {
    full_post_crop
        .iter()
        .find(|d| d.severity == ConstructDiagnosticSeverity::Pass)
        .or_else(|| full_post_crop.first())
        .cloned()
}

/// Deduplicates `full_post_crop` against `raw` (`INV-W1C-2`):
/// - Retains all `Error`, `Warning`, and `Info` rows active on the cropped slice.
/// - Retains presence-only `Pass` rows (`CLEAVABLE_TAG_DETECTED`, `RETAINED_AFFINITY_TAG_DETECTED`,
///   `SIGNAL_PEPTIDE_DETECTED`) whenever present on the cropped slice.
/// - Omits other `Skipped` and `Pass` rows whose `(severity, category, code)` already exists in
///   `raw` (eliminating duplicate `INTER_DOMAIN_LINKER_SKIPPED` and redundant unchanged `PASS`/
///   `SKIPPED` rows).
/// - Enforces the Mandatory Non-Empty Resolution Anchor when `raw` has any `Error`/`Warning` and
///   deduplication would otherwise yield `0` rows from a non-empty `full_post_crop`.
pub(crate) fn dedup_post_crop_against_raw(
    raw: &[ConstructDiagnosticItemDto],
    full_post_crop: Vec<ConstructDiagnosticItemDto>,
) -> Vec<ConstructDiagnosticItemDto> {
    if full_post_crop.is_empty() {
        return Vec::new();
    }
    let raw_has_error_or_warning = raw.iter().any(|d| {
        matches!(
            d.severity,
            ConstructDiagnosticSeverity::Error | ConstructDiagnosticSeverity::Warning
        )
    });
    let anchor = raw_has_error_or_warning
        .then(|| select_canonical_post_crop_anchor(&full_post_crop))
        .flatten();
    let mut deduped: Vec<ConstructDiagnosticItemDto> = full_post_crop
        .into_iter()
        .filter(|c| {
            let is_pass_or_skipped = matches!(
                c.severity,
                ConstructDiagnosticSeverity::Pass | ConstructDiagnosticSeverity::Skipped
            );
            let is_presence_only = c.code.is_presence_only_pass();
            if !is_pass_or_skipped || is_presence_only {
                return true;
            }
            !raw.iter()
                .any(|r| r.severity == c.severity && r.category == c.category && r.code == c.code)
        })
        .collect();
    if deduped.is_empty()
        && let Some(anchor_row) = anchor
    {
        deduped.push(anchor_row);
    }
    deduped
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
