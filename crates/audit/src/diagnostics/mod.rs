//! Construct Audit Diagnostic Prose Formatting & Write-Only Emission Boundary
//! (`pvault_audit::diagnostics`).
//!
//! Translates Stage 0–3 typed ADTs into opaque [`CheckEmission`] records (`Conflict` /
//! `Observation` / `Skipped`) inside write-only [`DiagnosticSink`]s backed by three compile-time
//! disjoint 1-byte code registries: [`AuditConflictCode`], [`AuditObservationCode`], and
//! [`AuditSkippedCode`] (`INV-AUDIT-STAGE-SSOT-4`, `INV-AUDIT-WRITEONLY-SINK-1`,
//! `INV-W5B-EPISTEMIC-DISJOINT-1`).

mod codes;
pub(crate) mod dna;
pub(crate) mod input_and_suite;
pub(crate) mod multimer;
mod one_d_and_topology;
mod sink;
pub(crate) mod surface_and_evolution;

pub use codes::{AuditConflictCode, AuditObservationCode, AuditSkippedCode};
#[cfg(test)]
pub(crate) use one_d_and_topology::{
    UnscoredNtermLeaderKind, append_signal_peptide_diagnostics, format_pvtopo_non_sec_spi_message,
};
pub(crate) use one_d_and_topology::{
    emit_host_compatibility_skipped, emit_secreted_signal_peptide_deleted_conflicts,
};
#[cfg(test)]
pub(crate) use sink::CheckEmission;
pub(crate) use sink::{DiagnosticSink, partition_check_emissions};

use super::chain_eval::{
    AuditSuiteRequest, ChainBiologyClass, CladeEvalOutcome, ComplexStoichiometryKind,
    DomainCompleteness, EvaluatedChainKind, FitnessEvalOutcome, MembraneZeroTmPolicy,
    OneDDiagnosticsContext, StructuredLiabilityMotif, SurfaceCysEval, VaultDepthClass,
};
use super::dto::{AuditPolicyContext, ChainViabilityDto};
use super::terminal_arch::TerminalArchitecture;
use one_d_and_topology::{
    append_chain_cleavage_tag_diagnostics, append_chain_isoelectric_crash_diagnostic,
    append_chain_nterm_diagnostics, append_chain_pyrrolysine_diagnostic,
    append_chain_selenocysteine_diagnostic, append_chain_signal_and_tm_diagnostics,
    append_low_complexity_homopolymer_diagnostic,
};
use pvault_core::types::{ConstructPos1, ConstructSpan1};
use surface_and_evolution::{
    append_chain_evolutionary_diagnostics, append_chain_surface_and_cys_diagnostics,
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
    let prefix = if ids.len() == 1 { "chain " } else { "chains " };
    let preview = format_capped_preview(&ids, MAX_INLINE_OFFENDING_CHAIN_IDS, |buf, id| {
        let _ = write!(buf, "#{id}");
    });
    format!("{prefix}{preview}")
}

/// Closed overflow-suffix policy for [`format_capped_preview_with_policy`], eliminating
/// adjacent interchangeable `usize` parameters (`cap` vs `total_count`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum PreviewOverflow {
    /// Append `" (+M more)"` whenever `items.len() > shown`.
    FromSliceLen,
    /// Append `" (+M more)"` whenever `total_count > shown` (for truncated DTO slices where the
    /// authoritative total exceeds `items.len()`).
    FromTotal(usize),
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

/// Closed 1-byte indicator governing whether `VEP_DISABLED_BY_FLAG_SKIPPED` or
/// `VEP_LENGTH_LIMIT_SKIPPED` should be emitted on a chain (`INV-VEP-FAIL-CLOSED-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) enum VepAuditSkipState {
    #[default]
    ActiveOrNotApplicable = 1,
    DisabledByFlag = 2,
    ExceedsResidueLimit = 3,
}

const _: () = assert!(core::mem::size_of::<VepAuditSkipState>() == 1);
const _: () = assert!(core::mem::size_of::<Option<VepAuditSkipState>>() == 1);

/// Closed 1-byte indicator governing whether `TOPO_DISABLED_BY_FLAG_SKIPPED` should be emitted on
/// a chain (`INV-TOPO-FAIL-CLOSED-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) enum TopoAuditSkipState {
    #[default]
    ActiveOrNotApplicable = 1,
    DisabledByFlag = 2,
}

const _: () = assert!(core::mem::size_of::<TopoAuditSkipState>() == 1);
const _: () = assert!(core::mem::size_of::<Option<TopoAuditSkipState>>() == 1);

/// Closed `PVTOPO01` N-terminal non-Sec/SPI sorting-leader evidence passed into
/// `append_signal_peptide_diagnostics` (`INV-W10-11`): avoids ad-hoc length heuristics when
/// `PVTOPO01` weights are loaded (e.g., suppressing false mTP skips on `GPX1` aa 1..11) while
/// preserving legacy compartment-hint fallback when `PVTOPO01` weights are unavailable.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub(crate) enum PvTopoLeaderEvidence {
    #[default]
    Unavailable,
    EvaluatedNoNonSecSpiLeader,
    EvaluatedNonSecSpiLeader {
        signal: pvault_core::biophysics::pvtopo::PvTopoSortingSignal,
        posterior: f32,
    },
}

/// Stack-only canonical C-terminal `ExPASy` PROSITE `PS00014` (`@kdel`, `[KRHQSA]-[DENQ]-E-L>`)
/// ER-luminal retrieval motif detected in 1-based closed expressed-chain coordinates
/// (`INV-W2B-LOC10-FACTUAL-4`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct CTermKdelMotif {
    pub(crate) span: ConstructSpan1,
    pub(crate) tetrapeptide: [char; 4],
}

impl CTermKdelMotif {
    /// $O(1)$ exact `ExPASy` `PS00014` (`[KRHQSA]-[DENQ]-E-L>`) suffix check on the expressed
    /// polypeptide chain (zero regex allocation; naturally returns `None` when a C-terminal fusion
    /// tag masks the native C-terminus or length `< 4`).
    #[inline]
    #[must_use]
    pub(crate) fn detect_expressed(residues: &[pvault_core::types::Residue]) -> Option<Self> {
        use pvault_core::types::Residue as R;
        let len = residues.len();
        if len < 4 {
            return None;
        }
        let tail = &residues[len - 4..];
        let p0_ok = matches!(tail[0], R::K | R::R | R::H | R::Q | R::S | R::A);
        let p1_ok = matches!(tail[1], R::D | R::E | R::N | R::Q);
        let p2_ok = tail[2] == R::E;
        let p3_ok = tail[3] == R::L;
        if !(p0_ok && p1_ok && p2_ok && p3_ok) {
            return None;
        }
        let end1 = u16::try_from(len).ok()?;
        let start1 = end1.checked_sub(3)?;
        let span = ConstructSpan1::from_raw_1based(start1, end1)?;
        Some(Self {
            span,
            tetrapeptide: [
                tail[0].to_char(),
                tail[1].to_char(),
                tail[2].to_char(),
                tail[3].to_char(),
            ],
        })
    }
}

/// Single cohesive read-only consumer view borrowing chain metrics and frozen Stage 1/2/3
/// outcomes directly for [`emit_slice_diagnostics`] (`INV-W4-1`, `INV-AUDIT-STAGE-SSOT-4`).
pub(crate) struct AuditedSlice<'a> {
    pub(crate) chain: &'a ChainViabilityDto,
    pub(crate) vault_depth: VaultDepthClass,
    pub(crate) chain_kind: EvaluatedChainKind,
    pub(crate) policy: AuditPolicyContext,
    pub(crate) stoichiometry: ComplexStoichiometryKind,
    pub(crate) buffer_ionizable_ambiguous: pvault_core::biophysics::IonizableAmbiguousMask,
    pub(crate) mature_charge_input: Option<pvault_core::biophysics::CovalentChainChargeInput>,
    pub(crate) disulfide_redox: crate::chain_eval::outcomes::DisulfideRedoxAuthority,
    pub(crate) suite: AuditSuiteRequest,
    pub(crate) biology: ChainBiologyClass,
    pub(crate) one_d_ctx: OneDDiagnosticsContext,
    pub(crate) tm_spans: &'a [ConstructSpan1],
    pub(crate) liability_motifs: &'a [StructuredLiabilityMotif],
    pub(crate) selenocysteine_positions: &'a [ConstructPos1],
    pub(crate) pyrrolysine_positions: &'a [ConstructPos1],
    pub(crate) coord_map: &'a crate::fasta_input::RawToExpressedCoordMap,
    pub(crate) parent_domain_slice_span: Option<pvault_core::types::CanonicalSpan1>,
    pub(crate) bayesian_evidence: crate::chain_eval::ChainBayesianEvidence,
    pub(crate) clade_outcome: &'a CladeEvalOutcome,
    pub(crate) fitness_outcome: &'a FitnessEvalOutcome,
    pub(crate) surface_cys_eval: &'a SurfaceCysEval,
    pub(crate) excised_active_sites:
        &'a [crate::chain_eval::excised_active_site::ExcisedActiveSiteEntry],
    pub(crate) domain_completeness: DomainCompleteness,
    pub(crate) severed_pfam_domain_label: Option<&'a str>,
    pub(crate) membrane_zero_tm_policy: MembraneZeroTmPolicy,
    pub(crate) has_resolved_3d_template: bool,
    pub(crate) vep_skip: VepAuditSkipState,
    pub(crate) topo_skip: TopoAuditSkipState,
    pub(crate) pvtopo_leader_evidence: PvTopoLeaderEvidence,
    pub(crate) effective_vep_len: u16,
    pub(crate) vep_model_label: Option<&'a str>,
    pub(crate) nmr_afdb_idp_summary: Option<crate::structural_model::NmrBoundStateAfdbIdpSummary>,
    pub(crate) c_term_kdel_motif: Option<CTermKdelMotif>,
}

/// Single pure write-only diagnostic emitter consuming an [`AuditedSlice`]
/// (`INV-W4-1`, `INV-AUDIT-WRITEONLY-SINK-1`).
pub(crate) fn emit_slice_diagnostics(slice: &AuditedSlice<'_>) -> DiagnosticSink {
    let term_arch =
        TerminalArchitecture::from_chain(slice.chain, slice.policy, slice.biology.signal_peptide);
    let mut sink = DiagnosticSink::new();
    one_d_and_topology::append_parent_domain_slice_offset_diagnostic(
        slice.chain,
        slice.parent_domain_slice_span,
        &mut sink,
    );
    append_chain_selenocysteine_diagnostic(
        slice.chain,
        slice.selenocysteine_positions,
        slice.coord_map,
        &mut sink,
    );
    append_chain_pyrrolysine_diagnostic(
        slice.chain,
        slice.pyrrolysine_positions,
        slice.coord_map,
        &mut sink,
    );
    append_chain_cleavage_tag_diagnostics(
        slice.chain,
        &term_arch,
        slice.liability_motifs,
        &mut sink,
    );
    append_chain_nterm_diagnostics(slice, &term_arch, &mut sink);
    append_chain_signal_and_tm_diagnostics(slice, &term_arch, &mut sink);
    one_d_and_topology::append_localization_motif_discordance_diagnostic(
        slice.chain,
        slice.c_term_kdel_motif,
        &mut sink,
    );
    if slice.topo_skip == TopoAuditSkipState::DisabledByFlag {
        sink.emit_skipped_chain(
            slice.chain.chain_id,
            AuditSkippedCode::TopoDisabledByFlagSkipped,
            "PVTOPO05 neural topology & localization disabled via --allow-no-topo (PVAULT_ALLOW_NO_TOPO); topology, sorting signals, and TM spans fell back to 1D SignalP-HMM + Hessa TM + RM-177 3D.",
        );
    }
    if !slice.buffer_ionizable_ambiguous.is_empty() {
        let symbols = slice.buffer_ionizable_ambiguous.format_symbols();
        sink.emit_skipped_chain(
            slice.chain.chain_id,
            AuditSkippedCode::BufferCheckSkipped,
            format!(
                "Mature sequence contains ionizable-ambiguous residue(s) ({symbols}) with undefined Bjellqvist pKa; theoretical pI and buffer solubility checks skipped."
            ),
        );
    } else if !slice.stoichiometry.is_multimer() {
        append_chain_isoelectric_crash_diagnostic(
            slice.chain,
            slice.policy.intent,
            slice.mature_charge_input,
            slice.disulfide_redox,
            &mut sink,
        );
    }
    append_low_complexity_homopolymer_diagnostic(
        slice.chain,
        slice.biology.complexity,
        slice.one_d_ctx,
        &mut sink,
    );
    append_chain_surface_and_cys_diagnostics(slice, &mut sink);
    append_chain_evolutionary_diagnostics(slice, &mut sink);
    sink
}
