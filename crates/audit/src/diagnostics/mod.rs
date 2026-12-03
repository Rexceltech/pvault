//! Construct Audit Diagnostic Prose Formatting & Write-Only Emission Boundary
//! (`pvault_audit::diagnostics`).
//!
//! Translates Stage 0–3 typed ADTs into opaque [`CheckEmission`] records (`Issue` / `Pass` /
//! `Skipped`) inside write-only [`DiagnosticSink`]s backed by three compile-time disjoint 1-byte
//! code registries: [`AuditIssueCode`], [`AuditPassCode`], and [`AuditSkippedCode`]
//! (`INV-AUDIT-STAGE-SSOT-4`, `INV-AUDIT-WRITEONLY-SINK-1`).

mod codes;
pub(crate) mod complex_buffer;
pub(crate) mod dna;
pub(crate) mod input_and_suite;
pub(crate) mod multimer;
mod one_d_and_topology;
mod sink;
pub(crate) mod surface_and_evolution;

pub use codes::{AuditIssueCode, AuditPassCode, AuditSkippedCode};
#[cfg(test)]
pub(crate) use one_d_and_topology::{
    append_chain_boundary_cap_diagnostic, append_secreted_nglyc_diagnostics,
    append_signal_peptide_diagnostics,
};
pub(crate) use sink::{CheckEmission, DiagnosticSink, partition_check_emissions};
pub(crate) use surface_and_evolution::emit_complex_opt_out_skipped_diagnostics;

use super::chain_eval::{
    AuditSuiteRequest, ChainBiologyClass, CladeEvalOutcome, ClassifiedNglycSite,
    ComplexOptOutCollapseMask, ComplexStoichiometryKind, CropDecision, DomainCompleteness,
    EvaluatedChainKind, EvaluatedHostCompatibility, FitnessEvalOutcome, LinkerEvalOutcome,
    OneDDiagnosticsContext, OrganelleTargetingAudit, PositiveGravyOutcome, RescueTrackOutcome,
    SliceKind, SpCleavedCysAdjustment, Structural3dRegime, StructuredLiabilityMotif,
    SurfaceCysEval, VaultDepthClass,
};
use super::dto::{
    AuditIssueDto, AuditIssueSeverity, AuditPolicyContext, ChainResolvedCodesDto,
    ChainViabilityDto, DiagnosticActionKind, canonical_f32_bits,
};
use super::rescue::{ProssRescueAbstention, SerpRescueAbstention};
use super::terminal_arch::TerminalArchitecture;
use one_d_and_topology::{
    append_chain_buffer_and_chemical_diagnostics, append_chain_cleavage_tag_diagnostics,
    append_chain_disorder_and_gravy_diagnostics, append_chain_linker_diagnostics,
    append_chain_nterm_and_cap_diagnostics, append_chain_organelle_targeting_diagnostic,
    append_chain_selenocysteine_diagnostic, append_chain_signal_and_tm_diagnostics,
};
use pvault_core::biophysics::MembraneNTermTopology;
use pvault_core::types::{Construct, ConstructPos1, ConstructSpan1, FrameMaskRef};
use sink::CheckEmissionInner;
use surface_and_evolution::{
    append_chain_evolutionary_diagnostics, append_chain_surface_and_cys_diagnostics,
};

/// Closed overflow-suffix policy for [`format_capped_preview_with_policy`], eliminating
/// adjacent interchangeable `usize` parameters (`cap` vs `total_count`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum PreviewOverflow {
    /// Append `" (+M more)"` whenever `items.len() > shown`.
    FromSliceLen,
    /// Append `" (+M more)"` whenever `total_count > shown` (for truncated DTO slices where the
    /// authoritative total exceeds `items.len()`).
    FromTotal(usize),
    /// Render up to `max_shown` items with no `(+M more)` suffix (caller owns overflow prose).
    OmitSuffix,
}

/// Formats up to `max_shown` items from `items` separated by `", "` directly into a single
/// `String` without intermediate `Vec<String>` allocations, applying [`PreviewOverflow`] to
/// decide whether a `" (+M more)"` tail is appended.
#[must_use]
fn format_capped_preview_with_policy<T>(
    items: &[T],
    max_shown: usize,
    overflow: PreviewOverflow,
    mut write_item: impl FnMut(&mut String, &T),
) -> String {
    use std::fmt::Write as _;

    let shown = items.len().min(max_shown);
    let total_count = match overflow {
        PreviewOverflow::FromSliceLen => items.len(),
        PreviewOverflow::FromTotal(total) => total,
        PreviewOverflow::OmitSuffix => shown,
    };
    if shown == 0 {
        return if total_count > 0 {
            format!("+{total_count} more")
        } else {
            String::new()
        };
    }
    let mut out = String::with_capacity(shown * 10 + 16);
    for (idx, item) in items.iter().take(shown).enumerate() {
        if idx > 0 {
            out.push_str(", ");
        }
        write_item(&mut out, item);
    }
    if total_count > shown {
        let _ = write!(out, " (+{} more)", total_count - shown);
    }
    out
}

/// Convenience wrapper around [`format_capped_preview_with_policy`] using
/// [`PreviewOverflow::FromSliceLen`].
#[inline]
#[must_use]
fn format_capped_preview<T>(
    items: &[T],
    max_shown: usize,
    write_item: impl FnMut(&mut String, &T),
) -> String {
    format_capped_preview_with_policy(items, max_shown, PreviewOverflow::FromSliceLen, write_item)
}

/// Closed 1-byte indicator governing whether [`AuditSkippedCode::Mpnn3dDisabledByFlagSkipped`]
/// should be emitted on a slice (`INV-MPNN-FAIL-CLOSED-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) enum Mpnn3dAuditSkipState {
    #[default]
    ActiveOrNotApplicable = 1,
    DisabledByFlagOn3dEval = 2,
}

const _: () = assert!(core::mem::size_of::<Mpnn3dAuditSkipState>() == 1);
const _: () = assert!(core::mem::size_of::<Option<Mpnn3dAuditSkipState>>() == 1);

/// Single cohesive read-only consumer view borrowing slice-scoped metrics and frozen Stage 1/2/3
/// outcomes directly for [`emit_slice_diagnostics`] (`INV-W4-1`, `INV-AUDIT-STAGE-SSOT-4`).
pub(crate) struct AuditedSlice<'a> {
    pub(crate) chain: &'a ChainViabilityDto,
    pub(crate) slice_kind: SliceKind,
    pub(crate) vault_depth: VaultDepthClass,
    pub(crate) chain_kind: EvaluatedChainKind,
    pub(crate) policy: AuditPolicyContext,
    pub(crate) stoichiometry: ComplexStoichiometryKind,
    pub(crate) opt_out_collapse_mask: ComplexOptOutCollapseMask,
    pub(crate) sp_cys_adjustment: &'a SpCleavedCysAdjustment,
    pub(crate) suite: AuditSuiteRequest,
    pub(crate) has_explicit_parent: bool,
    pub(crate) biology: ChainBiologyClass,
    pub(crate) host_compatibility: EvaluatedHostCompatibility,
    pub(crate) positive_gravy_outcome: PositiveGravyOutcome,
    pub(crate) one_d_ctx: OneDDiagnosticsContext,
    pub(crate) post_sp_cys_count: u16,
    pub(crate) raw_membrane_n_term_topology: MembraneNTermTopology,
    pub(crate) liability_motifs: &'a [StructuredLiabilityMotif],
    pub(crate) nglyc_sites: &'a [ClassifiedNglycSite],
    pub(crate) selenocysteine_positions: &'a [ConstructPos1],
    pub(crate) pyrrolysine_positions: &'a [ConstructPos1],
    pub(crate) quaternary_interface_mask: FrameMaskRef<'a, Construct>,
    pub(crate) bayesian_evidence: crate::chain_eval::ChainBayesianEvidence,
    pub(crate) organelle_audit: &'a OrganelleTargetingAudit,
    pub(crate) clade_outcome: &'a CladeEvalOutcome,
    pub(crate) fitness_outcome: &'a FitnessEvalOutcome,
    pub(crate) pross_outcome:
        &'a RescueTrackOutcome<pvault_3d::ProssRescueMutationDto, ProssRescueAbstention>,
    pub(crate) serp_outcome: &'a RescueTrackOutcome<pvault_3d::SerpPatchDto, SerpRescueAbstention>,
    pub(crate) surface_cys_eval: &'a SurfaceCysEval,
    pub(crate) structural_regime: Structural3dRegime,
    pub(crate) domain_completeness: DomainCompleteness,
    pub(crate) linker_eval: &'a LinkerEvalOutcome,
    pub(crate) crop_decision: &'a CropDecision,
    pub(crate) mpnn_3d_skip: Mpnn3dAuditSkipState,
}

/// Single pure write-only diagnostic emitter consuming an [`AuditedSlice`] for either
/// [`SliceKind::FullConstruct`] or [`SliceKind::CroppedCore`] (`INV-W4-1`, `INV-W4-2`,
/// `INV-AUDIT-WRITEONLY-SINK-1`).
pub(crate) fn emit_slice_diagnostics(slice: &AuditedSlice<'_>) -> DiagnosticSink {
    let term_arch = TerminalArchitecture::from_chain(
        slice.chain,
        slice.policy,
        slice.biology.topology,
        slice.biology.signal_peptide,
        slice.slice_kind,
    );
    let mut sink = DiagnosticSink::new();
    append_chain_selenocysteine_diagnostic(slice.chain, slice.selenocysteine_positions, &mut sink);
    one_d_and_topology::append_chain_pyrrolysine_diagnostic(
        slice.chain,
        slice.pyrrolysine_positions,
        &mut sink,
    );
    append_chain_cleavage_tag_diagnostics(
        slice.chain,
        &term_arch,
        slice.liability_motifs,
        &mut sink,
    );
    append_chain_nterm_and_cap_diagnostics(slice, &term_arch, &mut sink);
    append_chain_linker_diagnostics(slice.chain, slice.linker_eval, &mut sink);
    append_chain_signal_and_tm_diagnostics(slice, &term_arch, &mut sink);
    append_chain_organelle_targeting_diagnostic(
        slice.chain,
        slice.organelle_audit,
        slice.opt_out_collapse_mask,
        &mut sink,
    );
    append_chain_disorder_and_gravy_diagnostics(slice, &mut sink);
    append_chain_buffer_and_chemical_diagnostics(slice, &mut sink);
    append_chain_surface_and_cys_diagnostics(slice, &mut sink);
    append_chain_evolutionary_diagnostics(slice, &mut sink);
    sink
}

/// Typed two-slice diagnostic result for a single construct chain (`INV-W1C-2`,
/// `INV-AUDIT-WRITEONLY-SINK-1`).
#[derive(Clone, Debug, Default)]
pub(crate) struct ChainTwoSliceDiagnostics {
    pub(crate) raw: DiagnosticSink,
    pub(crate) full_post_crop: DiagnosticSink,
    pub(crate) has_post_crop: bool,
}

/// Cohesive output of [`dedup_post_crop_against_raw`] separating delta-only post-crop emissions
/// from the sorted, deduplicated list of raw [`AuditIssueCode`] values completely resolved on
/// the cropped slice (`INV-PR3-RW19-POST-CROP-DELTA-10`).
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct PostCropDedupResult {
    pub(crate) emissions: Vec<CheckEmission>,
    pub(crate) resolved_codes: Vec<AuditIssueCode>,
}

/// Closed 1-byte policy governing Mandatory Non-Empty Resolution Anchor emission during post-crop
/// deduplication: per-chain slices require a non-empty anchor when raw carries Error/Warning,
/// whereas complex-scoped (`chain_id: None`) emissions omit unchanged rows without re-anchoring.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum DedupAnchorPolicy {
    RequireAnchorForPerChain = 0,
    NoAnchorForComplex = 1,
}

const _: () = assert!(core::mem::size_of::<DedupAnchorPolicy>() == 1);

type EvidenceTermKey<'a> = Option<(&'a str, u32, &'a str)>;

type IssueSemanticKey<'a> = (
    AuditIssueSeverity,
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
fn issue_semantic_key(d: &AuditIssueDto) -> IssueSemanticKey<'_> {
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

/// Canonical order-insensitive semantic multiset equality for wire [`AuditIssueDto`] slices,
/// shared by post-crop deduplication and `coherence.rs` Rule 40 (`INV-PR3-RW19-POST-CROP-DELTA-10`).
#[must_use]
pub(crate) fn issue_multisets_equal(
    raw_rows: &[&AuditIssueDto],
    post_rows: &[&AuditIssueDto],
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

fn select_canonical_post_crop_anchor_rows(full_post_crop: &[CheckEmission]) -> Vec<CheckEmission> {
    if let Some(pass_row) = full_post_crop
        .iter()
        .find(|d| matches!(d.0, CheckEmissionInner::Pass(_)))
    {
        return vec![pass_row.clone()];
    }
    if let Some(skip_row) = full_post_crop
        .iter()
        .find(|d| matches!(d.0, CheckEmissionInner::Skipped(_)))
    {
        return vec![skip_row.clone()];
    }
    let Some(first_code) = full_post_crop
        .iter()
        .find_map(|d| d.as_issue().map(|i| i.code))
    else {
        return Vec::new();
    };
    full_post_crop
        .iter()
        .filter(|d| d.as_issue().is_some_and(|i| i.code == first_code))
        .cloned()
        .collect()
}

pub(crate) fn dedup_post_crop_with_policy(
    raw: &[CheckEmission],
    full_post_crop: Vec<CheckEmission>,
    anchor_policy: DedupAnchorPolicy,
) -> PostCropDedupResult {
    let raw_has_error_or_warning = anchor_policy == DedupAnchorPolicy::RequireAnchorForPerChain
        && raw.iter().any(|d| {
            d.as_issue().is_some_and(|i| {
                matches!(
                    i.severity,
                    AuditIssueSeverity::Error | AuditIssueSeverity::Warning
                )
            })
        });
    let anchor_rows = if raw_has_error_or_warning {
        select_canonical_post_crop_anchor_rows(&full_post_crop)
    } else {
        Vec::new()
    };

    let mut all_issue_codes: Vec<AuditIssueCode> = raw
        .iter()
        .chain(full_post_crop.iter())
        .filter_map(|d| d.as_issue().map(|i| i.code))
        .collect();
    all_issue_codes.sort_unstable();
    all_issue_codes.dedup();

    let mut unchanged_issue_codes: Vec<AuditIssueCode> = Vec::new();
    let mut resolved_codes: Vec<AuditIssueCode> = Vec::new();
    for code in all_issue_codes {
        let raw_rows: Vec<&AuditIssueDto> = raw
            .iter()
            .filter_map(|d| d.as_issue().filter(|i| i.code == code))
            .collect();
        let post_rows: Vec<&AuditIssueDto> = full_post_crop
            .iter()
            .filter_map(|d| d.as_issue().filter(|i| i.code == code))
            .collect();
        if !raw_rows.is_empty()
            && post_rows.is_empty()
            && code.post_crop_scope() == codes::PostCropEvalScope::ReEvaluatedOnCrop
        {
            resolved_codes.push(code);
        } else if !raw_rows.is_empty() && issue_multisets_equal(&raw_rows, &post_rows) {
            unchanged_issue_codes.push(code);
        }
    }

    let mut deduped: Vec<CheckEmission> = full_post_crop
        .into_iter()
        .filter(|c| match &c.0 {
            CheckEmissionInner::Issue(issue) => {
                unchanged_issue_codes.binary_search(&issue.code).is_err()
            }
            CheckEmissionInner::Pass(pass) => {
                pass.code.is_presence_only_pass()
                    || !raw.iter().any(
                        |r| matches!(r.0, CheckEmissionInner::Pass(rp) if rp.code == pass.code),
                    )
            }
            CheckEmissionInner::Skipped(skip) => !raw
                .iter()
                .any(|r| matches!(&r.0, CheckEmissionInner::Skipped(rs) if rs.code == skip.code)),
        })
        .collect();
    if deduped.is_empty() && !anchor_rows.is_empty() {
        deduped.extend(anchor_rows);
    }
    PostCropDedupResult {
        emissions: deduped,
        resolved_codes,
    }
}

/// Partitions finalized pre-dedup post-crop diagnostics by `chain_id` and executes
/// [`dedup_post_crop_with_policy`] per chain (with anchor fallback) and at complex scope
/// (`chain_id: None`, without anchor re-emission of unchanged complex issues) strictly AFTER
/// deferred multimer buffer + complex co-lysis pH directives have been emitted into both sinks
/// (`INV-PR3-RW9-INLINE-COLYSIS-PH-6`, `INV-PR3-RW19-POST-CROP-DELTA-10`, `INV-AUDIT-WRITEONLY-SINK-1`).
pub(crate) fn dedup_all_reconciled_post_crop_diagnostics(
    reconciled_raw: &DiagnosticSink,
    pre_dedup_post_crop: DiagnosticSink,
) -> (Vec<CheckEmission>, Vec<ChainResolvedCodesDto>) {
    let post_emissions = pre_dedup_post_crop.into_emissions();
    if post_emissions.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let raw_slice = reconciled_raw.as_slice();
    let mut complex_rows = Vec::new();
    let mut per_chain: std::collections::BTreeMap<u32, Vec<CheckEmission>> =
        std::collections::BTreeMap::new();
    for diag in post_emissions {
        if let Some(cid) = diag.chain_id() {
            per_chain.entry(cid).or_default().push(diag);
        } else {
            complex_rows.push(diag);
        }
    }
    let mut out_diags = Vec::new();
    let mut resolved_codes = Vec::new();
    for (cid, full_pc) in per_chain {
        let raw_for_chain: Vec<CheckEmission> = raw_slice
            .iter()
            .filter(|d| d.chain_id() == Some(cid))
            .cloned()
            .collect();
        let res = dedup_post_crop_with_policy(
            &raw_for_chain,
            full_pc,
            DedupAnchorPolicy::RequireAnchorForPerChain,
        );
        out_diags.extend(res.emissions);
        if !res.resolved_codes.is_empty() {
            resolved_codes.push(ChainResolvedCodesDto {
                chain_id: Some(cid),
                codes: res.resolved_codes,
            });
        }
    }
    let raw_complex: Vec<CheckEmission> = raw_slice
        .iter()
        .filter(|d| d.chain_id().is_none())
        .cloned()
        .collect();
    if !complex_rows.is_empty() || !raw_complex.is_empty() {
        let complex_res = dedup_post_crop_with_policy(
            &raw_complex,
            complex_rows,
            DedupAnchorPolicy::NoAnchorForComplex,
        );
        out_diags.extend(complex_res.emissions);
        if !complex_res.resolved_codes.is_empty() {
            resolved_codes.push(ChainResolvedCodesDto {
                chain_id: None,
                codes: complex_res.resolved_codes,
            });
        }
    }
    (out_diags, resolved_codes)
}

#[cfg(test)]
mod tier1_post_crop_scope_tests {
    use super::codes::PostCropEvalScope;
    use super::*;
    use crate::dto::{AuditIssueDto, AuditIssueSeverity};
    use std::fmt::Write as _;

    #[test]
    fn format_capped_preview_handles_empty_exact_and_overflow() {
        let empty: [u32; 0] = [];
        assert_eq!(format_capped_preview(&empty, 4, |_, _| {}), "");
        let exact = [1u32, 2, 3, 4];
        assert_eq!(
            format_capped_preview(&exact, 4, |b, x| {
                let _ = write!(b, "#{x}");
            }),
            "#1, #2, #3, #4"
        );
        let over = [1u32, 2, 3, 4, 5, 6];
        assert_eq!(
            format_capped_preview(&over, 4, |b, x| {
                let _ = write!(b, "#{x}");
            }),
            "#1, #2, #3, #4 (+2 more)"
        );
        assert_eq!(
            format_capped_preview_with_policy(
                &[42u32],
                4,
                PreviewOverflow::FromTotal(1),
                |b, x| {
                    let _ = write!(b, "#{x}");
                },
            ),
            "#42"
        );
        assert_eq!(
            format_capped_preview_with_policy(&exact, 4, PreviewOverflow::FromTotal(10), |b, x| {
                let _ = write!(b, "#{x}");
            },),
            "#1, #2, #3, #4 (+6 more)"
        );
        assert_eq!(
            format_capped_preview_with_policy(&empty, 0, PreviewOverflow::FromTotal(3), |_, _| {},),
            "+3 more"
        );
        assert_eq!(
            format_capped_preview_with_policy(
                &[1u32, 2],
                4,
                PreviewOverflow::OmitSuffix,
                |b, x| {
                    let _ = write!(b, "#{x}");
                },
            ),
            "#1, #2"
        );
        assert_eq!(
            format_capped_preview_with_policy(&over, 4, PreviewOverflow::OmitSuffix, |b, x| {
                let _ = write!(b, "#{x}");
            }),
            "#1, #2, #3, #4"
        );
    }

    #[test]
    fn tier1_post_crop_scope_blocks_raw_only_cofactor_hint_from_resolved_codes() {
        assert_eq!(
            AuditIssueCode::CofactorSupplementationHint.post_crop_scope(),
            PostCropEvalScope::RawOnlyInvariant
        );
        assert_eq!(
            AuditIssueCode::HydrophobicSurfacePatch3d.post_crop_scope(),
            PostCropEvalScope::ReEvaluatedOnCrop
        );
        assert_eq!(
            AuditIssueCode::SignalPeptideInCytosolic.post_crop_scope(),
            PostCropEvalScope::ReEvaluatedOnCrop
        );
        let mut raw_sink = DiagnosticSink::new();
        raw_sink.emit_issue(AuditIssueDto::for_chain(
            1,
            AuditIssueSeverity::Info,
            None,
            AuditIssueCode::CofactorSupplementationHint,
            "verified 3D prosthetic cofactor".to_owned(),
        ));
        raw_sink.emit_issue(AuditIssueDto::for_chain(
            1,
            AuditIssueSeverity::Warning,
            None,
            AuditIssueCode::SignalPeptideInCytosolic,
            "native SP".to_owned(),
        ));
        let mut post_sink = DiagnosticSink::new();
        post_sink.emit_pass_chain(1, AuditPassCode::Surface3dAndCysPass);
        let delta = dedup_post_crop_with_policy(
            raw_sink.as_slice(),
            post_sink.into_emissions(),
            DedupAnchorPolicy::RequireAnchorForPerChain,
        );
        assert!(
            delta
                .resolved_codes
                .contains(&AuditIssueCode::SignalPeptideInCytosolic)
        );
        assert!(
            !delta
                .resolved_codes
                .contains(&AuditIssueCode::CofactorSupplementationHint),
            "RawOnlyInvariant code must NEVER leak into post_crop.resolved_codes: {:?}",
            delta.resolved_codes
        );
    }

    #[test]
    fn chainsaw_item17_complex_buffer_ph_conflict_records_resolved_none_chain_id() {
        let mut raw_cx = DiagnosticSink::new();
        raw_cx.emit_issue(AuditIssueDto::for_complex(
            AuditIssueSeverity::Warning,
            AuditIssueCode::ComplexBufferPhConflict,
            "Complex buffer conflict".to_owned(),
        ));
        let mut post_cx = DiagnosticSink::new();
        post_cx.emit_pass_chain(1, AuditPassCode::Surface3dAndCysPass);
        let (_pc_em, resolved_cx) = dedup_all_reconciled_post_crop_diagnostics(&raw_cx, post_cx);
        assert_eq!(resolved_cx.len(), 1);
        assert_eq!(resolved_cx[0].chain_id, None);
        assert_eq!(
            resolved_cx[0].codes,
            vec![AuditIssueCode::ComplexBufferPhConflict]
        );
    }

    #[test]
    fn complex_buffer_unchanged_warning_is_neither_duplicated_nor_falsely_resolved() {
        let warn = AuditIssueDto::for_complex(
            AuditIssueSeverity::Warning,
            AuditIssueCode::ComplexBufferPhConflict,
            "No joint safe window".to_owned(),
        );
        let mut raw_cx = DiagnosticSink::new();
        raw_cx.emit_issue(warn.clone());
        let mut post_cx = DiagnosticSink::new();
        post_cx.emit_pass_chain(1, AuditPassCode::Surface3dAndCysPass);
        post_cx.emit_issue(warn);
        let (pc_em, resolved_cx) = dedup_all_reconciled_post_crop_diagnostics(&raw_cx, post_cx);
        assert!(
            !pc_em.iter().any(|e| {
                e.as_issue()
                    .is_some_and(|i| i.code == AuditIssueCode::ComplexBufferPhConflict)
            }),
            "Unchanged complex warning must not be duplicated into post_crop.issues"
        );
        assert!(
            resolved_cx.is_empty(),
            "Unchanged complex warning must NOT be falsely marked resolved: {resolved_cx:?}"
        );
    }
}
