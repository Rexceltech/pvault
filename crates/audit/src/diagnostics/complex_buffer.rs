//! Complex Cytosolic Co-Lysis Band-Exclusion Buffer Diagnostics
//! (`pvault_audit::diagnostics::complex_buffer`).
//!
//! Routes cytosolic heteromer buffer compatibility strictly through the canonical `pvault-core`
//! exact centi-pH Bjellqvist band-exclusion SSOT (`evaluate_complex_colysis_bands`,
//! `INV-W3B-BUFFER-SSOT-1`, `INV-W3B-COMPLEX-BUFFER-BANDS-2`):
//! - Retires the `6.50 / 8.50` opposing-pI shortcut and all unnormalized `|Z| < 1.50` heuristics.
//! - Emits `COMPLEX_BUFFER_PH_PASS` iff zero distinct non-empty subunits crash at `pH 7.40`.
//! - Emits `Info: COMPLEX_BUFFER_PH_CONFLICT` with a non-chelating Good's alkanesulfonate shift
//!   directive when `>= 1` subunit crashes at `pH 7.40` and a usable (`>= 0.20 pH`) shared window
//!   exists in `6.00..=8.50`.
//! - Emits `Warning: COMPLEX_BUFFER_PH_CONFLICT` when `>= 1` subunit crashes at `pH 7.40` (or
//!   carries a non-finite `active_pi`) and no `>= 0.20 pH` shared window exists across `6.00..=8.50`.
//! - Emits nothing for `Secreted`, `Membrane`, monomers, or `Homomer`s.

use super::sink::{CheckEmission, CheckEmissionInner, DiagnosticSink};
use super::{AuditIssueCode, AuditPassCode};
use crate::ChainEvaluatedSummary;
use crate::chain_eval::ComplexStoichiometryKind;
use crate::dto::{AuditIssueDto, AuditIssueSeverity};
use pvault_core::biophysics::{
    ComplexColysisBandEvaluation, ComplexSubunitPiInput, ConstructCompartmentIntent,
    ConstructDiagnosticCategory, IsoelectricBufferAuditDto, evaluate_complex_colysis_bands,
};

const MAX_INLINE_OFFENDING_CHAIN_IDS: usize = 8;

/// Formats offending 1-based chain IDs in deterministic ascending order (deduplicated and capped
/// at `8` inline IDs with a `(+N more)` suffix) so complex-level diagnostics self-attribute even
/// when MCP compacts `chains[]` (`INV-W5A-SELF-ATTRIB-1`).
#[must_use]
pub(crate) fn format_offending_chain_ids(raw_ids: &[u32]) -> String {
    use std::fmt::Write as _;

    let mut ids: Vec<u32> = raw_ids.iter().copied().filter(|&id| id > 0).collect();
    if ids.is_empty() {
        return String::new();
    }
    ids.sort_unstable();
    ids.dedup();
    let shown = ids.len().min(MAX_INLINE_OFFENDING_CHAIN_IDS);
    let mut out = String::with_capacity(8 + shown * 5 + 12);
    out.push_str(if ids.len() == 1 { "chain " } else { "chains " });
    for (idx, id) in ids.iter().take(shown).enumerate() {
        if idx > 0 {
            out.push_str(", ");
        }
        let _ = write!(out, "#{id}");
    }
    if ids.len() > shown {
        let _ = write!(out, " (+{} more)", ids.len() - shown);
    }
    out
}

fn format_centi_ph(x100: i32) -> String {
    format!("{:.2}", f64::from(x100) / 100.0)
}

fn build_cytosolic_heteromer_buffer_emission(
    intent: ConstructCompartmentIntent,
    stoichiometry: ComplexStoichiometryKind,
    distinct_subunits: &[ComplexSubunitPiInput],
) -> Option<CheckEmission> {
    if intent != ConstructCompartmentIntent::Cytosolic
        || stoichiometry != ComplexStoichiometryKind::Heteromer
    {
        return None;
    }
    let eval = evaluate_complex_colysis_bands(distinct_subunits);
    let neutral_remediation = "Screen lysis/purification buffer pH and ionic strength (e.g., 300-500 mM NaCl + 5-10% glycerol or stabilizing additives) to minimize electrostatic precipitation during co-purification.";
    match eval {
        ComplexColysisBandEvaluation::NotApplicable => None,
        ComplexColysisBandEvaluation::AllSafeAtPh74 { .. } => Some(CheckEmission::pass_complex(
            AuditPassCode::ComplexBufferPhPass,
        )),
        ComplexColysisBandEvaluation::ShiftRequiredJointSafeWindow {
            window,
            min_pi_x100,
            max_pi_x100,
            crashed_ph74_chain_ids,
            ..
        } => {
            let id_label = format_offending_chain_ids(&crashed_ph74_chain_ids);
            let id_clause = if id_label.is_empty() {
                String::new()
            } else {
                format!(" ({id_label})")
            };
            let min_pi = format_centi_ph(min_pi_x100);
            let max_pi = format_centi_ph(max_pi_x100);
            let win_lo = format_centi_ph(window.ph_min_x100);
            let win_hi = format_centi_ph(window.ph_max_x100);
            let opt_ph = format_centi_ph(window.optimal_ph_x100);
            let margin = format_centi_ph(window.min_margin_x100);
            Some(CheckEmission::issue(
                AuditIssueDto::for_complex(
                    AuditIssueSeverity::Info,
                    ConstructDiagnosticCategory::BufferAndIsoelectric,
                    AuditIssueCode::ComplexBufferPhConflict,
                    format!(
                        "Standard pH 7.40 intersects the Bjellqvist isoelectric proximity zone (|pH - pI| <= 0.50) for cytosolic heteromer subunit(s){id_clause} (pI {min_pi}..{max_pi}); shared safe co-lysis window available at pH {win_lo}..={win_hi} (optimal {} pH {opt_ph}, min |pH - pI| = {margin}).",
                        window.recommended_buffer
                    ),
                )
                .with_chain_ids(crashed_ph74_chain_ids)
                .with_remediation(format!(
                    "Shift co-lysis/IMAC buffer away from pH 7.40 to non-chelating {} pH {opt_ph} (shared safe window pH {win_lo}..={win_hi}) with 300-500 mM NaCl + 5-10% glycerol.",
                    window.recommended_buffer
                )),
            ))
        }
        ComplexColysisBandEvaluation::NoJointSafeWindow {
            widest_gap_x100,
            min_pi_x100,
            max_pi_x100,
            crashed_ph74_chain_ids,
            has_non_finite_pi,
            ..
        } => {
            let offending_ids = if has_non_finite_pi {
                crashed_ph74_chain_ids
            } else {
                let mut all_ids: Vec<u32> = distinct_subunits
                    .iter()
                    .filter(|s| !s.buffer_audit.is_empty_slice())
                    .map(|s| s.chain_id)
                    .filter(|&id| id >= 1)
                    .collect();
                all_ids.sort_unstable();
                all_ids.dedup();
                all_ids
            };
            let id_label = format_offending_chain_ids(&offending_ids);
            let id_clause = if id_label.is_empty() {
                String::new()
            } else {
                format!(" ({id_label})")
            };
            let message = if has_non_finite_pi {
                format!(
                    "Cytosolic heteromer contains non-finite subunit isoelectric point data{id_clause}; unable to verify a shared safe co-lysis window across pH 6.00..=8.50 (|pH - pI| <= 0.50)."
                )
            } else {
                let min_pi = min_pi_x100.map_or_else(|| "N/A".to_owned(), format_centi_ph);
                let max_pi = max_pi_x100.map_or_else(|| "N/A".to_owned(), format_centi_ph);
                let gap = format_centi_ph(widest_gap_x100);
                format!(
                    "Cytosolic heteromer subunit isoelectric exclusion bands (|pH - pI| <= 0.50; pI {min_pi}..{max_pi}{id_clause}) leave no usable >= 0.20 pH shared safe window across pH 6.00..=8.50 (widest gap {gap} pH)."
                )
            };
            Some(CheckEmission::issue(
                AuditIssueDto::for_complex(
                    AuditIssueSeverity::Warning,
                    ConstructDiagnosticCategory::BufferAndIsoelectric,
                    AuditIssueCode::ComplexBufferPhConflict,
                    message,
                )
                .with_chain_ids(offending_ids)
                .with_remediation(neutral_remediation),
            ))
        }
    }
}

fn colysis_emissions_unchanged(
    raw: Option<&CheckEmission>,
    cropped: Option<&CheckEmission>,
) -> bool {
    match (raw.map(|e| &e.0), cropped.map(|e| &e.0)) {
        (None, None) => true,
        (Some(CheckEmissionInner::Pass(a)), Some(CheckEmissionInner::Pass(b))) => a == b,
        (Some(CheckEmissionInner::Skipped(a)), Some(CheckEmissionInner::Skipped(b))) => {
            a.code == b.code
        }
        (Some(CheckEmissionInner::Issue(a)), Some(CheckEmissionInner::Issue(b))) => {
            a.code == b.code
                && a.severity == b.severity
                && a.message == b.message
                && a.remediation == b.remediation
        }
        _ => false,
    }
}

fn collect_distinct_subunit_buffers(
    summaries: &[ChainEvaluatedSummary],
    use_cropped: bool,
) -> Vec<ComplexSubunitPiInput> {
    summaries
        .iter()
        .filter(|s| s.identical_to_chain_id.is_none())
        .filter_map(|s| {
            let audit: IsoelectricBufferAuditDto = if use_cropped {
                s.cropped_buffer_audit.or(s.buffer_audit)?
            } else {
                s.buffer_audit?
            };
            Some(ComplexSubunitPiInput::from_buffer_audit(s.chain_id, audit))
        })
        .collect()
}

/// Emits raw and post-crop complex buffer compatibility diagnostics strictly for
/// `ConstructCompartmentIntent::Cytosolic` heteromers into write-only [`DiagnosticSink`]s
/// (`INV-W3B-COMPLEX-BUFFER-BANDS-2`, `INV-AUDIT-WRITEONLY-SINK-1`).
pub(crate) fn emit_multimer_buffer_and_colysis_diagnostics(
    summaries: &[ChainEvaluatedSummary],
    stoichiometry: ComplexStoichiometryKind,
    policy: crate::dto::AuditPolicyContext,
    raw_sink: &mut DiagnosticSink,
    post_crop_sink: &mut DiagnosticSink,
) {
    if policy.intent != ConstructCompartmentIntent::Cytosolic
        || stoichiometry != ComplexStoichiometryKind::Heteromer
    {
        return;
    }
    let raw_subunits = collect_distinct_subunit_buffers(summaries, false);
    if raw_subunits.len() < 2 {
        return;
    }
    let raw_diag =
        build_cytosolic_heteromer_buffer_emission(policy.intent, stoichiometry, &raw_subunits);

    let any_cropped = summaries
        .iter()
        .any(|s| s.identical_to_chain_id.is_none() && s.cropped_buffer_audit.is_some());
    if !any_cropped {
        if let Some(diag) = raw_diag {
            raw_sink.emit(diag);
        }
        return;
    }

    let cropped_subunits = collect_distinct_subunit_buffers(summaries, true);
    let cropped_diag =
        build_cytosolic_heteromer_buffer_emission(policy.intent, stoichiometry, &cropped_subunits);
    let unchanged = colysis_emissions_unchanged(raw_diag.as_ref(), cropped_diag.as_ref());
    if let Some(diag) = raw_diag {
        raw_sink.emit(diag);
    }
    if !unchanged && let Some(diag) = cropped_diag {
        post_crop_sink.emit(diag);
    }
}
