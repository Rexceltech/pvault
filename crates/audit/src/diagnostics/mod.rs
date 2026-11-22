//! Construct Audit Diagnostic Prose Formatting (`pvault_query::service::audit::diagnostics`).
//!
//! Translates 1D biophysical, cleavage/termini, 3D surface/redox, evolutionary conservation,
//! and PDB novelty audit metrics into structured [`ConstructDiagnosticItemDto`] records with
//! remediation prose and one-click [`super::dto::DiagnosticActionKind`] payloads.

mod one_d_and_topology;
mod surface_and_evolution;

pub(crate) use surface_and_evolution::OrthologComplexContext;
pub(super) use surface_and_evolution::append_novelty_diagnostics;

use super::chain_eval::{
    ChainAuditExecutionMode, CladeConservationStatus, StructuredLiabilityMotif,
};
use super::dto::{ChainViabilityDto, ConstructDiagnosticItemDto};
use super::surface_and_rescue::{ProssRescueAbstention, SerpRescueAbstention};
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
use pvault_core::types::{ConstructPos1, ConstructSpan1};
use surface_and_evolution::{
    EvolutionaryDiagnosticsCtx, append_chain_evolutionary_diagnostics,
    append_chain_surface_and_cys_diagnostics,
};

/// Closed 1-byte niche verification state for the GPX1 predicted-SP cytosolic guard (`INV-1B-5`).
///
/// Defaults to [`Self::UnverifiedOrExogenous`] (fail-closed) so `SIGNAL_PEPTIDE_IN_CYTOSOLIC` is
/// never suppressed unless native N-terminal (`1..=30`) alignment to a matched cytoplasmic homolog
/// is explicitly verified.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) enum CytoplasmicNTermAlignment {
    #[default]
    UnverifiedOrExogenous = 0,
    NativeHomologAligned = 1,
}

const _: () = assert!(core::mem::size_of::<CytoplasmicNTermAlignment>() == 1);
const _: () = assert!(core::mem::size_of::<Option<CytoplasmicNTermAlignment>>() == 1);

pub(super) struct ChainDiagnosticsInput<'a> {
    pub(super) chain: &'a ChainViabilityDto,
    pub(super) vault_name: Option<&'a str>,
    pub(super) execution_mode: ChainAuditExecutionMode,
    pub(super) intent: ConstructCompartmentIntent,
    pub(super) is_multimer: bool,
    pub(super) include_rescue: bool,
    pub(super) ortholog_ctx: OrthologComplexContext,
    pub(super) liability_motifs: &'a [StructuredLiabilityMotif],
    pub(super) nglyc_spans: &'a [ConstructSpan1],
    pub(super) selenocysteine_positions: &'a [ConstructPos1],
    pub(super) raw_membrane_n_term_topology: MembraneNTermTopology,
    pub(super) cytoplasmic_nterm_alignment: CytoplasmicNTermAlignment,
    pub(super) quaternary_interface_mask: &'a [bool],
    pub(super) post_sp_cys_count: u16,
    pub(super) clade_conservation_status: CladeConservationStatus,
    pub(super) pross_abstention: Option<ProssRescueAbstention>,
    pub(super) serp_abstention: Option<SerpRescueAbstention>,
    pub(super) fitness_abstained_pct_id: Option<f32>,
    pub(super) fitness_abstained_centroid: Option<&'a str>,
    pub(super) fitness_abstained_shallow_neff: Option<f32>,
    pub(super) crop_abstention_reason: Option<&'a str>,
    pub(super) is_cropped_slice: bool,
}

pub(super) fn build_single_chain_diagnostics(
    input: &ChainDiagnosticsInput<'_>,
) -> Vec<ConstructDiagnosticItemDto> {
    let mut out = Vec::new();
    append_chain_selenocysteine_diagnostic(input.chain, input.selenocysteine_positions, &mut out);
    append_chain_cleavage_tag_diagnostics(input.chain, input.liability_motifs, &mut out);
    append_chain_nterm_and_cap_diagnostics(
        input.chain,
        input.intent,
        input.raw_membrane_n_term_topology,
        input.is_cropped_slice,
        &mut out,
    );
    append_chain_linker_diagnostics(input.chain, &mut out);
    append_chain_signal_and_tm_diagnostics(
        input.chain,
        input.intent,
        input.cytoplasmic_nterm_alignment,
        input.quaternary_interface_mask,
        &mut out,
    );
    append_chain_disorder_and_gravy_diagnostics(
        input.chain,
        input.intent,
        input.crop_abstention_reason,
        input.is_cropped_slice,
        &mut out,
    );
    append_chain_buffer_and_chemical_diagnostics(
        input.chain,
        input.intent,
        input.raw_membrane_n_term_topology,
        input.is_multimer,
        input.nglyc_spans,
        &mut out,
    );
    append_chain_surface_and_cys_diagnostics(
        input.chain,
        input.intent,
        input.post_sp_cys_count,
        &mut out,
    );
    append_chain_evolutionary_diagnostics(
        input.chain,
        &EvolutionaryDiagnosticsCtx {
            vault_name: input.vault_name,
            execution_mode: input.execution_mode,
            include_rescue: input.include_rescue,
            ortholog_ctx: input.ortholog_ctx,
            clade_conservation_status: input.clade_conservation_status,
            pross_abstention: input.pross_abstention,
            serp_abstention: input.serp_abstention,
            fitness_abstained_pct_id: input.fitness_abstained_pct_id,
            fitness_abstained_centroid: input.fitness_abstained_centroid,
            fitness_abstained_shallow_neff: input.fitness_abstained_shallow_neff,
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

/// Returns `true` for presence-only `Pass` codes that emit no replacement row when cropping
/// excises the terminal tag cassette or N-terminal signal peptide (`INV-W1C-2`).
#[inline]
fn is_presence_only_pass_code(code: &str) -> bool {
    matches!(
        code,
        "CLEAVABLE_TAG_DETECTED" | "RETAINED_AFFINITY_TAG_DETECTED" | "SIGNAL_PEPTIDE_DETECTED"
    )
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
            if !is_pass_or_skipped || is_presence_only_pass_code(&c.code) {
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
    code: &str,
    message: String,
) -> ConstructDiagnosticItemDto {
    let resolved_span = span.or(chain.cleavage_profile.mature_span);
    ConstructDiagnosticItemDto::for_chain(
        chain,
        ConstructDiagnosticSeverity::Pass,
        category,
        resolved_span,
        code,
        message,
    )
}
