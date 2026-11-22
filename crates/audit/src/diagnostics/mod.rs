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
use super::dto::{ChainViabilityDto, ConstructDiagnosticItemDto, ConstructDiagnosticState};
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

pub(super) fn reconcile_two_slice_chain_diagnostics(
    mut raw_diags: Vec<ConstructDiagnosticItemDto>,
    cropped_diags_opt: Option<Vec<ConstructDiagnosticItemDto>>,
) -> Vec<ConstructDiagnosticItemDto> {
    let Some(cropped_diags) = cropped_diags_opt else {
        for d in &mut raw_diags {
            d.construct_state
                .get_or_insert(ConstructDiagnosticState::Both);
        }
        return raw_diags;
    };

    let mut used_cropped = vec![false; cropped_diags.len()];
    let mut out = Vec::with_capacity(raw_diags.len() + cropped_diags.len());

    for mut r in raw_diags {
        if r.construct_state.is_some() {
            out.push(r);
            continue;
        }
        let exact_match = cropped_diags.iter().enumerate().position(|(idx, c)| {
            !used_cropped[idx]
                && c.construct_state.is_none()
                && c.code == r.code
                && c.severity == r.severity
                && c.span == r.span
                && c.message == r.message
                && c.remediation == r.remediation
        });
        let matched_idx = exact_match.or_else(|| {
            matches!(
                r.severity,
                ConstructDiagnosticSeverity::Pass | ConstructDiagnosticSeverity::Skipped
            )
            .then(|| {
                cropped_diags.iter().enumerate().position(|(idx, c)| {
                    !used_cropped[idx]
                        && c.construct_state.is_none()
                        && c.code == r.code
                        && c.severity == r.severity
                        && c.message == r.message
                        && c.remediation == r.remediation
                })
            })
            .flatten()
        });
        if let Some(idx) = matched_idx {
            used_cropped[idx] = true;
            r.construct_state = Some(ConstructDiagnosticState::Both);
        } else {
            r.construct_state = Some(ConstructDiagnosticState::RawOnly);
        }
        out.push(r);
    }

    for (idx, mut c) in cropped_diags.into_iter().enumerate() {
        if !used_cropped[idx] {
            c.construct_state
                .get_or_insert(ConstructDiagnosticState::CroppedOnly);
            out.push(c);
        }
    }

    out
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
