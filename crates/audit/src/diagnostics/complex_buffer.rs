//! Complex Cytosolic Opposing-pI Buffer Diagnostics (`pvault_audit::diagnostics::complex_buffer`).
//!
//! Evaluates pure Bjellqvist (1993) subunit `pI` compatibility strictly for
//! `ConstructCompartmentIntent::Cytosolic` heteromers using exact integer centi-pH arithmetic
//! (`INV-3`), retiring `IgFabCovalentTier`, unnormalized `|Z| < 1.50` / `>= 0.40 pH` conflict
//! heuristics, split-lysis recipes, and all `Secreted` / `Membrane` / homomer buffer conflicts.

use super::sink::{CheckEmission, CheckEmissionInner, DiagnosticSink};
use super::{AuditIssueCode, AuditPassCode};
use crate::ChainEvaluatedSummary;
use crate::chain_eval::ComplexStoichiometryKind;
use crate::dto::{AuditIssueDto, AuditIssueSeverity};
use pvault_core::biophysics::{
    ConstructCompartmentIntent, ConstructDiagnosticCategory, IsoelectricBufferAuditDto,
};

const MAX_INLINE_OFFENDING_CHAIN_IDS: usize = 8;
/// Physiological co-lysis lower bound (`pH 6.00` in exact centi-pH units).
pub(crate) const COLYSIS_PH_MIN_X100: i32 = 600;
/// Physiological co-lysis upper bound (`pH 8.50` in exact centi-pH units).
pub(crate) const COLYSIS_PH_MAX_X100: i32 = 850;
/// Acidic opposing-pI threshold (`pI < 6.50` in exact centi-pH units).
pub(crate) const OPPOSING_PI_ACIDIC_MAX_X100: i32 = 650;
/// Basic opposing-pI threshold (`pI > 8.50` in exact centi-pH units).
pub(crate) const OPPOSING_PI_BASIC_MIN_X100: i32 = 850;
/// Bjellqvist isoelectric exclusion half-width (`±0.50 pH` in exact centi-pH units).
pub(crate) const PI_EXCLUSION_HALF_WIDTH_X100: i32 = 50;

/// Closed 1-byte classification of cytosolic heteromer subunit `pI` compatibility (`INV-3`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum CytosolicHeteromerBufferOutcome {
    /// Non-cytosolic intent (`Secreted` / `Membrane`), monomer, homomer, or `< 2` distinct finite subunits.
    NotApplicable = 0,
    /// Cytosolic heteromer clears opposing-pI and `[6.00, 8.50]` band-tiling checks.
    Compatible = 1,
    /// Cytosolic heteromer spans opposing acidic (`< 6.50`) and basic (`> 8.50`) subunit pIs.
    ConflictOpposingPi = 2,
    /// Cytosolic heteromer subunit `pI ± 0.50` bands tile all of `pH 6.00..=8.50` with zero positive-width window.
    ConflictNoSharedWindow = 3,
}

const _: () = assert!(core::mem::size_of::<CytosolicHeteromerBufferOutcome>() == 1);
const _: () = assert!(core::mem::size_of::<Option<CytosolicHeteromerBufferOutcome>>() == 1);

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

/// Quantizes a valid finite non-empty subunit `active_pi` to exact integer centi-pH (`round(pI * 100)`)
/// identically in Rust and TypeScript (`INV-3`).
#[inline]
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "clamped physiological polypeptide pI in [0.00, 14.00] scaled by 100 fits exactly in i32 [0, 1400]"
)]
pub(crate) fn quantize_pi_centi_ph(audit: &IsoelectricBufferAuditDto) -> Option<i32> {
    if audit.is_empty_slice() || !audit.active_pi.is_finite() {
        return None;
    }
    let clamped = f64::from(audit.active_pi).clamp(0.0, 14.0);
    Some((clamped * 100.0).round() as i32)
}

/// Returns `true` iff the closed integer union of `[pi_x100 - 50, pi_x100 + 50]` intervals
/// covers the entire `[600, 850]` (`pH 6.00..=8.50`) range with zero positive-width gap (`INV-3`).
#[must_use]
pub(crate) fn pi_bands_cover_physiological_window(pis_x100: &[i32]) -> bool {
    let mut bands: Vec<(i32, i32)> = pis_x100
        .iter()
        .filter_map(|&pi| {
            let lo = (pi - PI_EXCLUSION_HALF_WIDTH_X100).max(COLYSIS_PH_MIN_X100);
            let hi = (pi + PI_EXCLUSION_HALF_WIDTH_X100).min(COLYSIS_PH_MAX_X100);
            (lo <= hi).then_some((lo, hi))
        })
        .collect();
    if bands.is_empty() {
        return false;
    }
    bands.sort_unstable();
    let mut covered_hi = COLYSIS_PH_MIN_X100;
    if bands[0].0 > COLYSIS_PH_MIN_X100 {
        return false;
    }
    for (lo, hi) in bands {
        if lo > covered_hi {
            return false;
        }
        covered_hi = covered_hi.max(hi);
        if covered_hi >= COLYSIS_PH_MAX_X100 {
            return true;
        }
    }
    covered_hi >= COLYSIS_PH_MAX_X100
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct EvaluatedHeteromerBuffer {
    pub(crate) outcome: CytosolicHeteromerBufferOutcome,
    pub(crate) min_pi_x100: i32,
    pub(crate) max_pi_x100: i32,
}

/// Evaluates [`CytosolicHeteromerBufferOutcome`] over distinct non-duplicate `(chain_id, buffer_audit)`
/// pairs under exact centi-pH `INV-3` rules.
#[must_use]
pub(crate) fn evaluate_cytosolic_heteromer_buffer(
    intent: ConstructCompartmentIntent,
    stoichiometry: ComplexStoichiometryKind,
    distinct_subunits: &[(u32, IsoelectricBufferAuditDto)],
) -> (EvaluatedHeteromerBuffer, Vec<u32>) {
    let na = EvaluatedHeteromerBuffer {
        outcome: CytosolicHeteromerBufferOutcome::NotApplicable,
        min_pi_x100: 0,
        max_pi_x100: 0,
    };
    if intent != ConstructCompartmentIntent::Cytosolic
        || stoichiometry != ComplexStoichiometryKind::Heteromer
    {
        return (na, Vec::new());
    }
    let mut pis: Vec<(u32, i32)> = Vec::with_capacity(distinct_subunits.len());
    for &(cid, audit) in distinct_subunits {
        if let Some(pi_x100) = quantize_pi_centi_ph(&audit) {
            pis.push((cid, pi_x100));
        }
    }
    if pis.len() < 2 {
        return (na, Vec::new());
    }
    let mut min_pi = i32::MAX;
    let mut max_pi = i32::MIN;
    let mut pi_vals: Vec<i32> = Vec::with_capacity(pis.len());
    for &(_, pi) in &pis {
        min_pi = min_pi.min(pi);
        max_pi = max_pi.max(pi);
        pi_vals.push(pi);
    }

    if min_pi < OPPOSING_PI_ACIDIC_MAX_X100 && max_pi > OPPOSING_PI_BASIC_MIN_X100 {
        let mut offending: Vec<u32> = pis
            .iter()
            .filter(|&&(_, pi)| {
                !(OPPOSING_PI_ACIDIC_MAX_X100..=OPPOSING_PI_BASIC_MIN_X100).contains(&pi)
            })
            .map(|&(cid, _)| cid)
            .collect();
        offending.sort_unstable();
        offending.dedup();
        return (
            EvaluatedHeteromerBuffer {
                outcome: CytosolicHeteromerBufferOutcome::ConflictOpposingPi,
                min_pi_x100: min_pi,
                max_pi_x100: max_pi,
            },
            offending,
        );
    }

    if pi_bands_cover_physiological_window(&pi_vals) {
        let mut offending: Vec<u32> = pis.iter().map(|&(cid, _)| cid).collect();
        offending.sort_unstable();
        offending.dedup();
        return (
            EvaluatedHeteromerBuffer {
                outcome: CytosolicHeteromerBufferOutcome::ConflictNoSharedWindow,
                min_pi_x100: min_pi,
                max_pi_x100: max_pi,
            },
            offending,
        );
    }

    (
        EvaluatedHeteromerBuffer {
            outcome: CytosolicHeteromerBufferOutcome::Compatible,
            min_pi_x100: min_pi,
            max_pi_x100: max_pi,
        },
        Vec::new(),
    )
}

fn build_cytosolic_heteromer_buffer_emission(
    intent: ConstructCompartmentIntent,
    stoichiometry: ComplexStoichiometryKind,
    distinct_subunits: &[(u32, IsoelectricBufferAuditDto)],
) -> Option<CheckEmission> {
    let (eval, offending_ids) =
        evaluate_cytosolic_heteromer_buffer(intent, stoichiometry, distinct_subunits);
    let min_pi = f64::from(eval.min_pi_x100) / 100.0;
    let max_pi = f64::from(eval.max_pi_x100) / 100.0;
    let id_label = format_offending_chain_ids(&offending_ids);
    let id_clause = if id_label.is_empty() {
        String::new()
    } else {
        format!(" ({id_label})")
    };
    let neutral_remediation = "Screen lysis/purification buffer pH and ionic strength (e.g., 300-500 mM NaCl + 5-10% glycerol or stabilizing additives) to minimize electrostatic precipitation during co-purification.";
    match eval.outcome {
        CytosolicHeteromerBufferOutcome::NotApplicable => None,
        CytosolicHeteromerBufferOutcome::Compatible => {
            Some(CheckEmission::pass_complex(AuditPassCode::ComplexBufferPhPass))
        }
        CytosolicHeteromerBufferOutcome::ConflictOpposingPi => Some(CheckEmission::issue(
            AuditIssueDto::for_complex(
                AuditIssueSeverity::Warning,
                ConstructDiagnosticCategory::BufferAndIsoelectric,
                AuditIssueCode::ComplexBufferPhConflict,
                format!(
                    "Cytosolic heteromer spans opposing acidic and basic subunit isoelectric points (pI {min_pi:.2}..{max_pi:.2}{id_clause}; min pI < 6.50 and max pI > 8.50), carrying opposite net charges across physiological lysis pH 6.50..=8.50."
                ),
            )
            .with_chain_ids(offending_ids)
            .with_remediation(neutral_remediation),
        )),
        CytosolicHeteromerBufferOutcome::ConflictNoSharedWindow => Some(CheckEmission::issue(
            AuditIssueDto::for_complex(
                AuditIssueSeverity::Warning,
                ConstructDiagnosticCategory::BufferAndIsoelectric,
                AuditIssueCode::ComplexBufferPhConflict,
                format!(
                    "Cytosolic heteromer subunit isoelectric exclusion bands (|pH - pI| < 0.50; pI {min_pi:.2}..{max_pi:.2}{id_clause}) leave no shared safe window across pH 6.00..=8.50."
                ),
            )
            .with_chain_ids(offending_ids)
            .with_remediation(neutral_remediation),
        )),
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
) -> Vec<(u32, IsoelectricBufferAuditDto)> {
    summaries
        .iter()
        .filter(|s| s.identical_to_chain_id.is_none())
        .filter_map(|s| {
            let audit = if use_cropped {
                s.cropped_buffer_audit.or(s.buffer_audit)?
            } else {
                s.buffer_audit?
            };
            Some((s.chain_id, audit))
        })
        .collect()
}

/// Emits raw and post-crop complex buffer compatibility diagnostics strictly for
/// `ConstructCompartmentIntent::Cytosolic` heteromers into write-only [`DiagnosticSink`]s
/// (`INV-3`, `INV-AUDIT-WRITEONLY-SINK-1`).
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
