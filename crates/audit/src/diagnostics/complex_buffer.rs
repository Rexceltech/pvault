//! Complex Co-Lysis pH Buffer Diagnostics (`pvault_audit::diagnostics::complex_buffer`).
//!
//! Extracted from `multimer_novelty.rs` to establish a clean, file-disjoint seam for complex
//! stoichiometry-aware buffer remediation and cross-referenced `AuditDiagnosticCode` emission.

use super::AuditDiagnosticCode;
pub(crate) use super::one_d_and_topology::reconcile_chain_isoelectric_cross_refs;
use crate::chain_eval::ComplexStoichiometryKind;
use crate::dto::{ChainViabilityDto, ConstructDiagnosticItemDto};
use pvault_core::biophysics::{
    ComplexPhWindowEvaluation, ComplexSubunitTitrationInput, ConstructDiagnosticCategory,
    ConstructDiagnosticSeverity, evaluate_complex_colysis_ph_window,
    evaluate_complex_narrow_colysis_ph_window,
};

/// Closed 1-byte classification of a multi-subunit complex's co-lysis pH buffer window
/// (`INV-AUDIT-GOODS-SULFONATE-PH-SOLVER-1`, `INV-W3-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum ComplexBufferOutcome {
    AllSafeAtPh74 = 0,
    JointSafeWindow = 1,
    NarrowWindow = 2,
    NoJointSafeWindow = 3,
}

const _: () = assert!(core::mem::size_of::<ComplexBufferOutcome>() == 1);
const _: () = assert!(core::mem::size_of::<Option<ComplexBufferOutcome>>() == 1);

impl ComplexBufferOutcome {
    /// Canonical [`AuditDiagnosticCode`] emitted for this complex buffer outcome.
    #[inline]
    #[must_use]
    pub(crate) const fn code(self) -> AuditDiagnosticCode {
        match self {
            Self::AllSafeAtPh74 => AuditDiagnosticCode::ComplexBufferPhPass,
            Self::JointSafeWindow | Self::NoJointSafeWindow => {
                AuditDiagnosticCode::ComplexBufferPhConflict
            }
            Self::NarrowWindow => AuditDiagnosticCode::ComplexBufferPhNarrowWindow,
        }
    }
}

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

fn collect_crashed_subunit_ids(crashed_ph74_chains: &[usize]) -> Vec<u32> {
    let mut ids: Vec<u32> = crashed_ph74_chains
        .iter()
        .filter_map(|&id| u32::try_from(id).ok().filter(|&v| v > 0))
        .collect();
    ids.sort_unstable();
    ids.dedup();
    ids
}

fn build_no_joint_safe_window_diagnostic(
    chains_len: usize,
    subunits: &[ComplexSubunitTitrationInput],
    stoichiometry: ComplexStoichiometryKind,
    crashed_ph74_chains: &[usize],
    min_crashed_subunits: usize,
) -> (ComplexBufferOutcome, ConstructDiagnosticItemDto) {
    let crashed_ids_u32 = collect_crashed_subunit_ids(crashed_ph74_chains);
    let crashed_ids = format_offending_chain_ids(&crashed_ids_u32);
    if min_crashed_subunits == 0
        && let Some(narrow) = evaluate_complex_narrow_colysis_ph_window(subunits)
    {
        let outcome = ComplexBufferOutcome::NarrowWindow;
        let id_clause = if crashed_ids.is_empty() {
            String::new()
        } else {
            format!(" ({crashed_ids})")
        };
        let diag = ConstructDiagnosticItemDto::for_complex(
            ConstructDiagnosticSeverity::Info,
            ConstructDiagnosticCategory::BufferAndIsoelectric,
            outcome.code(),
            format!(
                "{}/{chains_len} complex subunit(s){id_clause} fall inside the pH 7.40 isoelectric precipitation zone, but a working narrow crash-free co-lysis window exists at pH {:.2}..{:.2} (optimal pH {:.2}, {}, min subunit |Z| = {:.2}; 0 simultaneous crashes).",
                crashed_ph74_chains.len(),
                narrow.ph_min,
                narrow.ph_max,
                narrow.optimal_ph,
                narrow.recommended_buffer,
                narrow.min_abs_charge,
            ),
        )
        .with_chain_ids(crashed_ids_u32)
        .with_remediation(format!(
            "Co-lyse and purify complex at pH {:.2} using {} (narrow safe window pH {:.2}..{:.2}; maintain tight ±0.10 pH control) with >= 150-300 mM NaCl.",
            narrow.optimal_ph, narrow.recommended_buffer, narrow.ph_min, narrow.ph_max,
        ));
        return (outcome, diag);
    }
    let outcome = ComplexBufferOutcome::NoJointSafeWindow;
    let crashed_suffix = if crashed_ids.is_empty() {
        String::new()
    } else {
        format!(": {crashed_ids}")
    };
    let (message, remediation) = match stoichiometry {
        ComplexStoichiometryKind::Homomer | ComplexStoichiometryKind::Monomer => (
            format!(
                "No contiguous >= 0.40 pH co-lysis window in pH 6.00..=8.50 ({}/{chains_len} identical homo-oligomer subunit(s) crash at pH 7.40{crashed_suffix}; min simultaneous crashes = {min_crashed_subunits}).",
                crashed_ph74_chains.len(),
            ),
            "All homo-oligomer copies share identical titration curves with no >= 0.40 pH safe window in pH 6.00..=8.50; purify as a single species using high ionic strength (300-500 mM NaCl + 5-10% glycerol or 50-200 mM L-Arg/L-Glu osmolytes), shift buffer pH outside 6.0-8.5 if stability permits (e.g., acetate pH 5.0-5.5 or CHES/CAPS pH 9.0), or fuse a charged solubility tag (His6-SUMO / His6-MBP) to shift the monomer pI."
                .to_owned(),
        ),
        ComplexStoichiometryKind::Heteromer => (
            format!(
                "No contiguous >= 0.40 pH co-lysis window in pH 6.00..=8.50 ({}/{chains_len} subunit(s) crash at pH 7.40{crashed_suffix}; min simultaneous crashes = {min_crashed_subunits}).",
                crashed_ph74_chains.len(),
            ),
            "Lyse and IMAC-purify acidic and basic sub-complexes separately in non-chelating Good's alkanesulfonate buffers (MES/MOPS vs. HEPES/EPPS), then reconstitute at high ionic strength (300-500 mM NaCl + 5-10% glycerol)."
                .to_owned(),
        ),
    };
    let diag = ConstructDiagnosticItemDto::for_complex(
        ConstructDiagnosticSeverity::Warning,
        ConstructDiagnosticCategory::BufferAndIsoelectric,
        outcome.code(),
        message,
    )
    .with_chain_ids(crashed_ids_u32)
    .with_remediation(remediation);
    (outcome, diag)
}

/// Evaluates the joint co-lysis pH window for a multi-subunit complex and returns the structured
/// diagnostic row alongside its closed [`ComplexBufferOutcome`].
#[must_use]
pub(crate) fn build_complex_colysis_ph_diagnostic_with_outcome(
    chains_len: usize,
    subunits: &[ComplexSubunitTitrationInput],
    stoichiometry: ComplexStoichiometryKind,
) -> (ComplexBufferOutcome, ConstructDiagnosticItemDto) {
    match evaluate_complex_colysis_ph_window(subunits) {
        ComplexPhWindowEvaluation::AllSafeAtPh74 => {
            let outcome = ComplexBufferOutcome::AllSafeAtPh74;
            let diag = ConstructDiagnosticItemDto::for_complex(
                ConstructDiagnosticSeverity::Pass,
                ConstructDiagnosticCategory::BufferAndIsoelectric,
                outcome.code(),
                format!(
                    "All {chains_len} complex subunits remain outside the pH 7.40 isoelectric precipitation zone (|7.40 - pI| > 0.50 and |Z| >= 1.50; compatible with HEPES pH 7.4 co-lysis)."
                ),
            );
            (outcome, diag)
        }
        ComplexPhWindowEvaluation::JointSafeWindow {
            ph_min,
            ph_max,
            optimal_ph,
            recommended_buffer,
            min_margin_ph: _,
            min_abs_charge,
            crashed_ph74_chains,
        } => {
            let outcome = ComplexBufferOutcome::JointSafeWindow;
            let crashed_ids_u32 = collect_crashed_subunit_ids(&crashed_ph74_chains);
            let crashed_ids = format_offending_chain_ids(&crashed_ids_u32);
            let id_clause = if crashed_ids.is_empty() {
                String::new()
            } else {
                format!(" ({crashed_ids})")
            };
            let diag = ConstructDiagnosticItemDto::for_complex(
                ConstructDiagnosticSeverity::Warning,
                ConstructDiagnosticCategory::BufferAndIsoelectric,
                outcome.code(),
                format!(
                    "{}/{chains_len} complex subunit(s){id_clause} fall inside the pH 7.40 isoelectric precipitation zone (|pH - pI| <= 0.50 or |Z| < 1.50); joint complex-safe co-lysis window identified at pH {ph_min:.2}..{ph_max:.2} (optimal pH {optimal_ph:.2}, {recommended_buffer}, min subunit |Z| = {min_abs_charge:.2}).",
                    crashed_ph74_chains.len(),
                ),
            )
            .with_chain_ids(crashed_ids_u32)
            .with_remediation(format!(
                "Co-lyse and purify complex at pH {optimal_ph:.2} using {recommended_buffer} (safe window pH {ph_min:.2}..{ph_max:.2}) with >= 150-300 mM NaCl."
            ));
            (outcome, diag)
        }
        ComplexPhWindowEvaluation::NoJointSafeWindow {
            crashed_ph74_chains,
            min_crashed_subunits,
        } => build_no_joint_safe_window_diagnostic(
            chains_len,
            subunits,
            stoichiometry,
            &crashed_ph74_chains,
            min_crashed_subunits,
        ),
    }
}

/// Convenience wrapper returning only the formatted [`ConstructDiagnosticItemDto`].
#[must_use]
#[cfg(test)]
pub(crate) fn build_complex_colysis_ph_diagnostic(
    chains_len: usize,
    subunits: &[ComplexSubunitTitrationInput],
    stoichiometry: ComplexStoichiometryKind,
) -> ConstructDiagnosticItemDto {
    build_complex_colysis_ph_diagnostic_with_outcome(chains_len, subunits, stoichiometry).1
}

/// Evaluates raw and post-crop complex co-lysis pH diagnostics across valid complex subunits.
pub(crate) fn evaluate_complex_colysis_ph_diagnostics(
    chains: &[ChainViabilityDto],
    stoichiometry: ComplexStoichiometryKind,
    diagnostics: &mut Vec<ConstructDiagnosticItemDto>,
    post_crop_diagnostics: &mut Vec<ConstructDiagnosticItemDto>,
) {
    if chains.len() < 2 {
        return;
    }
    let valid_chains: Vec<&ChainViabilityDto> = chains
        .iter()
        .filter(|dto| dto.buffer_audit.is_some())
        .collect();
    if valid_chains.len() < 2 {
        return;
    }
    let raw_subunits: Vec<ComplexSubunitTitrationInput> = valid_chains
        .iter()
        .filter_map(|dto| {
            let buf = dto.buffer_audit?;
            Some(ComplexSubunitTitrationInput::from_buffer_audit(
                usize::try_from(dto.chain_id).unwrap_or(0),
                buf,
            ))
        })
        .collect();
    let (raw_outcome, raw_diag) = build_complex_colysis_ph_diagnostic_with_outcome(
        valid_chains.len(),
        &raw_subunits,
        stoichiometry,
    );
    reconcile_chain_isoelectric_cross_refs(diagnostics, raw_outcome);

    let any_cropped = valid_chains
        .iter()
        .any(|c| c.cropped_buffer_audit.is_some());
    if !any_cropped {
        diagnostics.push(raw_diag);
        return;
    }

    let cropped_subunits: Vec<ComplexSubunitTitrationInput> = valid_chains
        .iter()
        .filter_map(|dto| {
            let buf = dto.cropped_buffer_audit.or(dto.buffer_audit)?;
            Some(ComplexSubunitTitrationInput::from_buffer_audit(
                usize::try_from(dto.chain_id).unwrap_or(0),
                buf,
            ))
        })
        .collect();
    let (cropped_outcome, cropped_diag) = build_complex_colysis_ph_diagnostic_with_outcome(
        valid_chains.len(),
        &cropped_subunits,
        stoichiometry,
    );
    reconcile_chain_isoelectric_cross_refs(post_crop_diagnostics, cropped_outcome);

    let same_pass_or_skipped = matches!(
        cropped_diag.severity,
        ConstructDiagnosticSeverity::Pass | ConstructDiagnosticSeverity::Skipped
    ) && raw_diag.severity == cropped_diag.severity
        && raw_diag.category == cropped_diag.category
        && raw_diag.code == cropped_diag.code;
    let identical = raw_diag.code == cropped_diag.code
        && raw_diag.severity == cropped_diag.severity
        && raw_diag.message == cropped_diag.message
        && raw_diag.remediation == cropped_diag.remediation;
    diagnostics.push(raw_diag);
    if !identical && !same_pass_or_skipped {
        post_crop_diagnostics.push(cropped_diag);
    }
}
