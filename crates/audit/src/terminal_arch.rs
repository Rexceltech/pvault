//! Unified Terminal Architecture ADT (`pvault_audit::terminal_arch`).
//!
//! Combines affinity/epitope tags, built-in solubility/purification fusion partners, secretory
//! signal peptide ordering, canonical `P1' == Pro` blocked protease cleavage sites, and
//! [`ConstructCompartmentIntent`] into a single authoritative diagnostic model (`INV-SEAM-4`):
//! - `P0-5`: `MISORDERED_TAG_BEFORE_SIGNAL_PEPTIDE` (`Warning`) when any N-terminal tag or
//!   built-in N-terminal fusion precedes an active secretory signal peptide (`sp_start > 1`).
//! - `P1-4`: `BLOCKED_PROTEASE_CLEAVAGE_SITE` (`Warning`) with actionable `P1'` spacer
//!   remediation when a terminal protease site is sterically blocked by `P1' == Pro`.
//! - `P1-5`: `MISSING_SIGNAL_PEPTIDE_IN_SECRETED` (`Info`) under `Secreted` intent when a valid
//!   construct lacks an active secretory leader (suppressed on `CroppedCore` slices whose raw
//!   construct carries a native leading signal peptide or whose `CropDecision` preserves it).

use crate::chain_eval::{ChainAuditExecutionMode, CropDecision, ResolvedSignalPeptide};
use crate::diagnostics::AuditDiagnosticCode;
use crate::dto::{ChainViabilityDto, ConstructDiagnosticItemDto, DiagnosticActionKind};
use pvault_core::biophysics::{
    BlockedProteaseSiteDto, ConstructCompartmentIntent, ConstructDiagnosticCategory,
    ConstructDiagnosticSeverity, DetectedTerminalTagDto, SignalPeptideProvenance, TagTerminus,
    TerminalTagKind, TopologySpanKind,
};
use pvault_core::types::{ConstructPos1, ConstructSpan1};

/// Closed classification of a chain's secretory signal peptide and its ordering relative to
/// N-terminal engineering tags / built-in fusions (`INV-SEAM-4`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum SignalPeptideOrderStatus {
    Absent,
    NativeLeading {
        span: ConstructSpan1,
        provenance: SignalPeptideProvenance,
    },
    MisorderedBehindTag {
        leading_tag_span: ConstructSpan1,
        sp_span: ConstructSpan1,
        provenance: SignalPeptideProvenance,
    },
    UnlocalizedCurated,
    SuppressedCytoplasmic {
        raw_cleavage_pos: ConstructPos1,
    },
}

/// Single-authority ordered summary of a chain's terminal engineering architecture (`INV-SEAM-4`).
#[derive(Clone, Debug)]
pub(crate) struct TerminalArchitecture<'a> {
    pub(crate) intent: ConstructCompartmentIntent,
    pub(crate) execution_mode: ChainAuditExecutionMode,
    pub(crate) detected_tags: &'a [DetectedTerminalTagDto],
    pub(crate) blocked_protease_sites: &'a [BlockedProteaseSiteDto],
    pub(crate) signal_peptide: SignalPeptideOrderStatus,
    pub(crate) is_cropped_slice: bool,
    pub(crate) raw_has_native_leading_sp: bool,
}

impl<'a> TerminalArchitecture<'a> {
    /// Builds a cohesive [`TerminalArchitecture`] view for `chain`.
    #[must_use]
    pub(crate) fn from_chain(
        chain: &'a ChainViabilityDto,
        intent: ConstructCompartmentIntent,
        execution_mode: ChainAuditExecutionMode,
        resolved_sp: ResolvedSignalPeptide,
        is_cropped_slice: bool,
        raw_has_native_leading_sp: bool,
    ) -> Self {
        let signal_peptide = resolve_signal_peptide_order_status(chain, resolved_sp);
        let (detected_tags, blocked_protease_sites) =
            chain
                .cleavage_profile
                .as_ref()
                .map_or((&[][..], &[][..]), |cp| {
                    (
                        cp.detected_tags.as_slice(),
                        cp.blocked_protease_sites.as_slice(),
                    )
                });
        Self {
            intent,
            execution_mode,
            detected_tags,
            blocked_protease_sites,
            signal_peptide,
            is_cropped_slice,
            raw_has_native_leading_sp,
        }
    }

    /// Returns `true` iff this chain has an N-terminal tag/fusion preceding a secretory SP.
    #[inline]
    #[must_use]
    pub(crate) const fn is_misordered_behind_tag(&self) -> bool {
        matches!(
            self.signal_peptide,
            SignalPeptideOrderStatus::MisorderedBehindTag { .. }
        )
    }

    /// Emits `BLOCKED_PROTEASE_CLEAVAGE_SITE` (`Warning`) for every un-superseded `P1' == Pro`
    /// blocked terminal protease site (`P1-4`).
    pub(crate) fn append_blocked_protease_diagnostics(
        &self,
        chain: &ChainViabilityDto,
        out: &mut Vec<ConstructDiagnosticItemDto>,
    ) {
        if self.execution_mode.is_short_circuit() || self.blocked_protease_sites.is_empty() {
            return;
        }
        for site in self.blocked_protease_sites {
            let term_label = match site.terminus {
                TagTerminus::NTerm => "N-terminal",
                TagTerminus::CTerm => "C-terminal",
            };
            let s1 = site.motif_span.start_1based();
            let e1 = site.motif_span.end_1based();
            let p1_pos = e1.saturating_add(1);
            let p1_ch = site.p1_prime.to_char();
            out.push(
                ConstructDiagnosticItemDto::for_chain(
                    chain,
                    ConstructDiagnosticSeverity::Warning,
                    ConstructDiagnosticCategory::CleavageAndTermini,
                    Some(site.motif_span),
                    AuditDiagnosticCode::BlockedProteaseCleavageSite,
                    format!(
                        "{term_label} {} recognition site ({s1}..={e1}) is sterically blocked by '{p1_ch}' at P1' (position {p1_pos}); tag will not cleave cleanly and remains covalently attached.",
                        site.label,
                    ),
                )
                .with_remediation(format!(
                    "Avoid Pro at P1' (position {p1_pos}) immediately downstream of {} by inserting a Gly or Ser spacer (e.g., G/S/GS) between the cleavage motif and the target insert.",
                    site.label,
                )),
            );
        }
    }

    /// Emits secretory signal peptide ordering, cytosolic mismatch, valid leader confirmation, and
    /// secreted missing-leader advisory diagnostics (`P0-5`, `P1-5`).
    pub(crate) fn append_signal_peptide_diagnostics(
        &self,
        chain: &ChainViabilityDto,
        crop_decision: &CropDecision,
        out: &mut Vec<ConstructDiagnosticItemDto>,
    ) {
        if self.execution_mode.is_short_circuit() {
            return;
        }
        match self.signal_peptide {
            SignalPeptideOrderStatus::NativeLeading { span, .. } => {
                emit_native_leading_sp_diagnostic(chain, self.intent, span, out);
            }
            SignalPeptideOrderStatus::MisorderedBehindTag {
                leading_tag_span,
                sp_span,
                ..
            } => {
                emit_misordered_sp_diagnostic(chain, self.intent, leading_tag_span, sp_span, out);
            }
            SignalPeptideOrderStatus::Absent => {
                self.maybe_emit_missing_sp_in_secreted(chain, crop_decision, out);
            }
            SignalPeptideOrderStatus::UnlocalizedCurated
            | SignalPeptideOrderStatus::SuppressedCytoplasmic { .. } => {}
        }
    }

    fn maybe_emit_missing_sp_in_secreted(
        &self,
        chain: &ChainViabilityDto,
        crop_decision: &CropDecision,
        out: &mut Vec<ConstructDiagnosticItemDto>,
    ) {
        if self.intent != ConstructCompartmentIntent::Secreted
            || !self.execution_mode.is_valid_protein()
        {
            return;
        }
        // Suppress on CroppedCore slices when the full-length construct already carried a native
        // leading SP or the recommended variant preserves the native SP (`INV-SEAM-4`).
        let preserves_native_sp = matches!(
            crop_decision,
            CropDecision::Recommended {
                preserve_native_sp_in_variant: true,
                ..
            }
        );
        if self.is_cropped_slice && (self.raw_has_native_leading_sp || preserves_native_sp) {
            return;
        }
        let has_n_tag = self
            .detected_tags
            .iter()
            .any(|t| t.terminus == TagTerminus::NTerm && t.kind != TerminalTagKind::SignalPeptide);
        let note = if has_n_tag {
            "No N-terminal secretory signal peptide detected under Secreted intent (construct starts with an affinity/fusion tag); verify that the expression vector supplies an upstream secretory leader (e.g., PelB, OmpA, IgK, or IL-2 SP) ahead of the tag."
        } else {
            "No N-terminal secretory signal peptide detected under Secreted intent; if expressing a mature secreted insert (e.g., scFv, nanobody, or ectodomain), ensure the expression vector supplies an exogenous secretory leader (e.g., PelB, OmpA, IgK, or IL-2 SP)."
        };
        out.push(
            ConstructDiagnosticItemDto::for_chain(
                chain,
                ConstructDiagnosticSeverity::Info,
                ConstructDiagnosticCategory::TopologyAndIntent,
                None,
                AuditDiagnosticCode::MissingSignalPeptideInSecreted,
                note.to_owned(),
            )
            .with_remediation(
                "Subclone behind a host-matched N-terminal secretory signal peptide (e.g., PelB/OmpA for E. coli periplasm, IgK/CD33/IL-2 for mammalian HEK293/CHO), or switch intent to Cytosolic if intracellular expression is intended.",
            ),
        );
    }
}

fn resolve_signal_peptide_order_status(
    chain: &ChainViabilityDto,
    resolved_sp: ResolvedSignalPeptide,
) -> SignalPeptideOrderStatus {
    match resolved_sp {
        ResolvedSignalPeptide::None | ResolvedSignalPeptide::Absent(_) => {
            SignalPeptideOrderStatus::Absent
        }
        ResolvedSignalPeptide::ActiveUnlocalizedCurated => {
            SignalPeptideOrderStatus::UnlocalizedCurated
        }
        ResolvedSignalPeptide::SuppressedCytoplasmic { raw_cleavage_pos } => {
            SignalPeptideOrderStatus::SuppressedCytoplasmic { raw_cleavage_pos }
        }
        ResolvedSignalPeptide::Active {
            cleavage_pos,
            provenance,
        } => {
            let sp_span = chain
                .soluble_core_crop
                .as_ref()
                .and_then(|crop| {
                    crop.topology_spans
                        .iter()
                        .find(|s| s.kind == TopologySpanKind::SignalPeptide)
                        .map(|s| s.span)
                })
                .or_else(|| {
                    chain.cleavage_profile.as_ref().and_then(|cp| {
                        cp.detected_tags
                            .iter()
                            .find(|t| t.kind == TerminalTagKind::SignalPeptide)
                            .map(|t| t.span)
                    })
                })
                .unwrap_or_else(|| ConstructSpan1::prefix_to(cleavage_pos));
            if sp_span.start_1based() > 1 {
                let tag_end = sp_span.start_1based().saturating_sub(1).max(1);
                let leading_tag_span = ConstructSpan1::from_raw_1based(1, tag_end)
                    .unwrap_or_else(|| ConstructSpan1::prefix_to(cleavage_pos));
                SignalPeptideOrderStatus::MisorderedBehindTag {
                    leading_tag_span,
                    sp_span,
                    provenance,
                }
            } else {
                SignalPeptideOrderStatus::NativeLeading {
                    span: sp_span,
                    provenance,
                }
            }
        }
    }
}

fn emit_native_leading_sp_diagnostic(
    chain: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    sp_span: ConstructSpan1,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let sp_end_u16 = sp_span.end_1based();
    let next_start = sp_end_u16.saturating_add(1);
    let end_pos = u16::try_from(chain.seq_len).unwrap_or(u16::MAX);
    match intent {
        ConstructCompartmentIntent::Cytosolic => {
            let remediation = build_cytosolic_sp_remediation(chain, next_start, end_pos);
            out.push(
                ConstructDiagnosticItemDto::for_chain(
                    chain,
                    ConstructDiagnosticSeverity::Warning,
                    ConstructDiagnosticCategory::TopologyAndIntent,
                    Some(sp_span),
                    AuditDiagnosticCode::SignalPeptideInCytosolic,
                    format!(
                        "Cleavable N-terminal signal peptide (1..{sp_end_u16}) retained under Cytosolic intent; uncleaved hydrophobic leader drives inclusion-body aggregation."
                    ),
                )
                .with_remediation(remediation)
                .with_action(
                    DiagnosticActionKind::StripSignal,
                    format!("{next_start}:{end_pos}"),
                ),
            );
        }
        ConstructCompartmentIntent::Secreted | ConstructCompartmentIntent::Membrane => {
            out.push(ConstructDiagnosticItemDto::for_chain(
                chain,
                ConstructDiagnosticSeverity::Pass,
                ConstructDiagnosticCategory::TopologyAndIntent,
                Some(sp_span),
                AuditDiagnosticCode::SignalPeptideDetected,
                format!(
                    "Cleavable N-terminal secretory signal peptide verified (1..{sp_end_u16}); mature polypeptide begins at residue {next_start}."
                ),
            ));
        }
    }
}

fn emit_misordered_sp_diagnostic(
    chain: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    leading_tag_span: ConstructSpan1,
    sp_span: ConstructSpan1,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let sp_start = sp_span.start_1based();
    let sp_end_u16 = sp_span.end_1based();
    let tag_end = leading_tag_span.end_1based();
    let next_start = sp_end_u16.saturating_add(1);
    let end_pos = u16::try_from(chain.seq_len).unwrap_or(u16::MAX);
    match intent {
        ConstructCompartmentIntent::Cytosolic => {
            let remediation = build_cytosolic_sp_remediation(chain, next_start, end_pos);
            out.push(
                ConstructDiagnosticItemDto::for_chain(
                    chain,
                    ConstructDiagnosticSeverity::Warning,
                    ConstructDiagnosticCategory::TopologyAndIntent,
                    Some(sp_span),
                    AuditDiagnosticCode::SignalPeptideInCytosolic,
                    format!(
                        "Cleavable secretory signal peptide ({sp_start}..{sp_end_u16}) retained behind N-terminal tag cassette (1..{tag_end}) under Cytosolic intent; uncleaved hydrophobic leader drives inclusion-body aggregation."
                    ),
                )
                .with_remediation(remediation)
                .with_action(
                    DiagnosticActionKind::StripSignal,
                    format!("{next_start}:{end_pos}"),
                ),
            );
        }
        ConstructCompartmentIntent::Secreted | ConstructCompartmentIntent::Membrane => {
            let leader_span = ConstructSpan1::from_raw_1based(1, sp_end_u16);
            out.push(
                ConstructDiagnosticItemDto::for_chain(
                    chain,
                    ConstructDiagnosticSeverity::Warning,
                    ConstructDiagnosticCategory::TopologyAndIntent,
                    leader_span,
                    AuditDiagnosticCode::MisorderedTagBeforeSignalPeptide,
                    format!(
                        "N-terminal tag/fusion cassette (1..{tag_end}) precedes secretory signal peptide ({sp_start}..{sp_end_u16}); hydrophilic tags upstream of an ER/periplasmic leader impair SRP/Sec61 translocation or are cleaved off by Signal Peptidase I."
                    ),
                )
                .with_remediation(format!(
                    "Place the secretory signal peptide ({sp_start}..{sp_end_u16}) flush at residue 1 ahead of the affinity tag (SP-Tag-Target) or strip 1..={sp_end_u16} ({next_start}..={end_pos}) and supply an exogenous vector leader."
                ))
                .with_action(
                    DiagnosticActionKind::StripSignal,
                    format!("{next_start}:{end_pos}"),
                ),
            );
        }
    }
}

fn build_cytosolic_sp_remediation(
    chain: &ChainViabilityDto,
    next_start: u16,
    end_pos: u16,
) -> String {
    if let Some(crop) = chain.soluble_core_crop.as_ref()
        && chain.tm_helices > 0
        && crop.crop_applied
        && !crop.contains_transmembrane_helix()
        && let Some(rec) = crop.recommended_span
    {
        format!(
            "Strip signal peptide (crop to {next_start}..={end_pos}; downstream transmembrane anchor(s) also require soluble core crop {}..={}) or switch compartment intent to Secreted.",
            rec.start_1based(),
            rec.end_1based(),
        )
    } else {
        format!(
            "Strip signal peptide (crop to {next_start}..={end_pos}) or switch compartment intent to Secreted."
        )
    }
}
