//! Construct Audit Diagnostic Prose Formatting (`pvault_query::service::audit::diagnostics`).
//!
//! Translates 1D biophysical, cleavage/termini, 3D surface/redox, evolutionary conservation,
//! and PDB novelty audit metrics into structured [`ConstructDiagnosticItemDto`] records with
//! remediation prose and one-click [`super::dto::DiagnosticActionKind`] payloads.

mod one_d_and_topology;
mod surface_and_evolution;

pub(super) use surface_and_evolution::append_novelty_diagnostics;

use super::dto::{ChainViabilityDto, ConstructDiagnosticItemDto};
use one_d_and_topology::{
    append_chain_buffer_and_chemical_diagnostics, append_chain_cleavage_tag_diagnostics,
    append_chain_disorder_and_gravy_diagnostics, append_chain_linker_diagnostics,
    append_chain_nterm_and_cap_diagnostics, append_chain_signal_and_tm_diagnostics,
};
use pvault_core::biophysics::{
    ConstructCompartmentIntent, ConstructDiagnosticCategory, ConstructDiagnosticSeverity,
};
use surface_and_evolution::{
    append_chain_evolutionary_diagnostics, append_chain_surface_and_cys_diagnostics,
};

pub(super) struct ChainDiagnosticsInput<'a> {
    pub(super) chain: &'a ChainViabilityDto,
    pub(super) intent: ConstructCompartmentIntent,
    pub(super) include_rescue: bool,
    pub(super) nglyc_spans: &'a [[u16; 2]],
    pub(super) quaternary_interface_mask: &'a [bool],
    pub(super) post_sp_cys_count: u16,
    pub(super) fitness_abstained_pct_id: Option<f32>,
}

pub(super) fn build_single_chain_diagnostics(
    input: &ChainDiagnosticsInput<'_>,
) -> Vec<ConstructDiagnosticItemDto> {
    let mut out = Vec::new();
    append_chain_cleavage_tag_diagnostics(input.chain, &mut out);
    append_chain_nterm_and_cap_diagnostics(input.chain, input.intent, &mut out);
    append_chain_linker_diagnostics(input.chain, &mut out);
    append_chain_signal_and_tm_diagnostics(
        input.chain,
        input.intent,
        input.quaternary_interface_mask,
        &mut out,
    );
    append_chain_disorder_and_gravy_diagnostics(input.chain, input.intent, &mut out);
    append_chain_buffer_and_chemical_diagnostics(
        input.chain,
        input.intent,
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
        input.include_rescue,
        input.fitness_abstained_pct_id,
        &mut out,
    );
    out
}

pub(super) fn make_chain_pass_diagnostic(
    chain: &ChainViabilityDto,
    category: ConstructDiagnosticCategory,
    span_1based: Option<[u16; 2]>,
    code: &str,
    message: String,
) -> ConstructDiagnosticItemDto {
    let resolved_span = span_1based.or_else(|| {
        let cp = &chain.cleavage_profile;
        (cp.mature_end_1based >= cp.mature_start_1based && cp.mature_end_1based >= 1)
            .then_some([cp.mature_start_1based, cp.mature_end_1based])
    });
    ConstructDiagnosticItemDto {
        severity: ConstructDiagnosticSeverity::Pass,
        category,
        chain_index: Some(chain.chain_index),
        chain_header: Some(chain.header.clone()),
        span_1based: resolved_span,
        code: code.to_owned(),
        message,
        remediation: None,
        action_kind: None,
        action_payload: None,
    }
}
