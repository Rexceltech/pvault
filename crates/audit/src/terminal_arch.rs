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

use crate::chain_eval::{
    ChainAuditExecutionMode, ChainTopologyClass, CropDecision, ResolvedSignalPeptide,
};
use crate::diagnostics::{AuditDiagnosticCode, SliceKind};
use crate::dto::{
    AuditPolicyContext, ChainViabilityDto, ConstructDiagnosticItemDto, DiagnosticActionKind,
};
use pvault_core::biophysics::{
    BlockedProteaseSiteDto, ConstructCompartmentIntent, ConstructDiagnosticCategory,
    ConstructDiagnosticSeverity, DetectedTerminalTagDto, EffectiveExpressionHost,
    SignalPeptideProvenance, TagTerminus, TerminalTagKind, TopologySpanKind,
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
    pub(crate) policy: AuditPolicyContext,
    pub(crate) execution_mode: ChainAuditExecutionMode,
    pub(crate) topology: ChainTopologyClass,
    pub(crate) detected_tags: &'a [DetectedTerminalTagDto],
    pub(crate) blocked_protease_sites: &'a [BlockedProteaseSiteDto],
    pub(crate) signal_peptide: SignalPeptideOrderStatus,
    pub(crate) slice_kind: SliceKind,
}

impl<'a> TerminalArchitecture<'a> {
    /// Builds a cohesive [`TerminalArchitecture`] view for `chain`.
    #[must_use]
    pub(crate) fn from_chain(
        chain: &'a ChainViabilityDto,
        policy: AuditPolicyContext,
        execution_mode: ChainAuditExecutionMode,
        topology: ChainTopologyClass,
        resolved_sp: ResolvedSignalPeptide,
        slice_kind: SliceKind,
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
            policy,
            execution_mode,
            topology,
            detected_tags,
            blocked_protease_sites,
            signal_peptide,
            slice_kind,
        }
    }

    /// Returns `true` iff this slice must preserve a native leading secretory signal peptide
    /// (`P0-5`, `INV-SEAM-4`), honoring both localized [`SignalPeptideOrderStatus::NativeLeading`],
    /// unlocalized curated [`SignalPeptideOrderStatus::UnlocalizedCurated`], and raw-parent native
    /// SP provenance carried on [`SliceKind::CroppedCore`].
    #[inline]
    #[must_use]
    pub(crate) const fn preserves_native_leading_sp(&self) -> bool {
        self.slice_kind.suppresses_missing_sp()
            || matches!(
                self.signal_peptide,
                SignalPeptideOrderStatus::NativeLeading { .. }
                    | SignalPeptideOrderStatus::UnlocalizedCurated
            )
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
    /// or non-canonical HRV-3C `LEVLFQ|XP` (`P1' != Gly`, `P2' == Pro`) blocked terminal protease
    /// site (`P1-4`, `INV-HRV3C-NONCANONICAL-P1P2-BLOCK-5`).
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
            let (message, remediation) = if site.p1_prime == pvault_core::types::Residue::P {
                (
                    format!(
                        "{term_label} {} recognition site ({s1}..={e1}) is sterically blocked by '{p1_ch}' at P1' (position {p1_pos}); tag will not cleave cleanly and remains covalently attached.",
                        site.label,
                    ),
                    format!(
                        "Avoid Pro at P1' (position {p1_pos}) immediately downstream of {} by inserting a Gly or Ser spacer (e.g., G/S/GS) between the cleavage motif and the target insert.",
                        site.label,
                    ),
                )
            } else {
                let p2_pos = e1.saturating_add(2);
                (
                    format!(
                        "{term_label} {} recognition site ({s1}..={e1}) carries non-canonical '{p1_ch}P' at P1'/P2' (positions {p1_pos}..={p2_pos}, missing mandatory P1' Gly before Pro; Cordingley et al., 1990); PreScission/HRV-3C cleavage is severely impaired and tag remains covalently attached.",
                        site.label,
                    ),
                    format!(
                        "Restore canonical P1' Gly (LEVLFQ|GP) at position {p1_pos} or switch to a TEV protease site (ENLYFQ|G or ENLYFQ|S) for efficient cleavage.",
                    ),
                )
            };
            out.push(
                ConstructDiagnosticItemDto::for_chain(
                    chain,
                    ConstructDiagnosticSeverity::Warning,
                    ConstructDiagnosticCategory::CleavageAndTermini,
                    Some(site.motif_span),
                    AuditDiagnosticCode::BlockedProteaseCleavageSite,
                    message,
                )
                .with_remediation(remediation),
            );
        }
    }

    /// Emits secretory signal peptide ordering, cytosolic mismatch, valid leader confirmation, and
    /// secreted missing-leader advisory diagnostics (`P0-5`, `P1-5`).
    pub(crate) fn append_signal_peptide_diagnostics(
        &self,
        chain: &ChainViabilityDto,
        crop_decision: &CropDecision,
        sp_posterior: Option<&pvault_core::biophysics::NTermSpVsTm1Posterior>,
        out: &mut Vec<ConstructDiagnosticItemDto>,
    ) {
        if self.execution_mode.is_short_circuit() {
            return;
        }
        match self.signal_peptide {
            SignalPeptideOrderStatus::NativeLeading { span, provenance } => {
                let pred_post = (provenance == SignalPeptideProvenance::Predicted)
                    .then_some(sp_posterior)
                    .flatten();
                emit_native_leading_sp_diagnostic(
                    chain,
                    self.policy.intent,
                    self.topology,
                    span,
                    pred_post,
                    out,
                );
            }
            SignalPeptideOrderStatus::MisorderedBehindTag {
                leading_tag_span,
                sp_span,
                provenance,
            } => {
                let pred_post = (provenance == SignalPeptideProvenance::Predicted)
                    .then_some(sp_posterior)
                    .flatten();
                emit_misordered_sp_diagnostic(
                    chain,
                    self.policy.intent,
                    self.topology,
                    leading_tag_span,
                    sp_span,
                    pred_post,
                    out,
                );
            }
            SignalPeptideOrderStatus::Absent => {
                self.maybe_emit_missing_sp_in_secreted(chain, crop_decision, sp_posterior, out);
            }
            SignalPeptideOrderStatus::UnlocalizedCurated
            | SignalPeptideOrderStatus::SuppressedCytoplasmic { .. } => {}
        }
    }

    fn maybe_emit_missing_sp_in_secreted(
        &self,
        chain: &ChainViabilityDto,
        crop_decision: &CropDecision,
        sp_posterior: Option<&pvault_core::biophysics::NTermSpVsTm1Posterior>,
        out: &mut Vec<ConstructDiagnosticItemDto>,
    ) {
        if self.policy.intent != ConstructCompartmentIntent::Secreted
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
        if self.slice_kind.is_cropped()
            && (self.slice_kind.suppresses_missing_sp() || preserves_native_sp)
        {
            return;
        }
        let has_n_tag = self
            .detected_tags
            .iter()
            .any(|t| t.terminus == TagTerminus::NTerm && t.kind != TerminalTagKind::SignalPeptide);
        let (leader_examples, host_remediation) = match self.policy.effective_host {
            EffectiveExpressionHost::EColi => (
                "PelB, OmpA, or DsbA periplasmic leader",
                "Subclone behind a prokaryotic periplasmic signal peptide (PelB, OmpA, or DsbA) for oxidizing E. coli periplasmic translocation, or switch intent to Cytosolic if cytoplasmic expression is intended.",
            ),
            EffectiveExpressionHost::Mammalian => (
                "IgK, CD33, or IL-2 SP",
                "Subclone behind a mammalian N-terminal secretory signal peptide (e.g., IgK, CD33, or IL-2 SP for HEK293/CHO), or switch intent to Cytosolic if intracellular expression is intended.",
            ),
            EffectiveExpressionHost::Insect => (
                "gp67 or honeybee melittin leader",
                "Subclone behind an insect baculovirus secretory signal peptide (e.g., gp67 or honeybee melittin for Sf9/High Five), or switch intent to Cytosolic if intracellular expression is intended.",
            ),
            EffectiveExpressionHost::Yeast => (
                "α-factor (MFα1) pre-pro leader",
                "Subclone behind a yeast secretory signal peptide (e.g., α-factor pre-pro leader for P. pastoris/S. cerevisiae), or switch intent to Cytosolic if intracellular expression is intended.",
            ),
            EffectiveExpressionHost::Unspecified => (
                "PelB, OmpA, IgK, or IL-2 SP",
                "Subclone behind a host-matched N-terminal secretory signal peptide (e.g., PelB/OmpA for E. coli periplasm, IgK/CD33/IL-2 for mammalian HEK293/CHO, gp67 for insect, or α-factor for yeast), or switch intent to Cytosolic if intracellular expression is intended.",
            ),
        };
        let note = if has_n_tag {
            format!(
                "No N-terminal secretory signal peptide detected under Secreted intent (construct starts with an affinity/fusion tag); verify that the expression vector supplies an upstream secretory leader (e.g., {leader_examples}) ahead of the tag."
            )
        } else {
            format!(
                "No N-terminal secretory signal peptide detected under Secreted intent; if expressing a mature secreted insert (e.g., scFv, nanobody, or ectodomain), ensure the expression vector supplies an exogenous secretory leader (e.g., {leader_examples})."
            )
        };
        let mut item = ConstructDiagnosticItemDto::for_chain(
            chain,
            ConstructDiagnosticSeverity::Info,
            ConstructDiagnosticCategory::TopologyAndIntent,
            None,
            AuditDiagnosticCode::MissingSignalPeptideInSecreted,
            note,
        )
        .with_remediation(host_remediation);
        if let Some(post) = sp_posterior {
            item = item.with_calibrated_evidence(
                pvault_core::biophysics::project_sp_vs_tm1_diagnostic_evidence(post, true),
            );
        }
        out.push(item);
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
            // INV-S3A-SP-CLAMP-1 / Rule 9: prefer clamped `detected_tags` over raw
            // `crop.topology_spans` and unconditionally clamp the resolved end to `cleavage_pos`
            // so `strip_signal` `action_payload` never overshoots `cleavage_pos + 1` into mature domains.
            let raw_sp_span = chain
                .cleavage_profile
                .as_ref()
                .and_then(|cp| {
                    cp.detected_tags
                        .iter()
                        .find(|t| t.kind == TerminalTagKind::SignalPeptide)
                        .map(|t| t.span)
                })
                .or_else(|| {
                    chain.soluble_core_crop.as_ref().and_then(|crop| {
                        crop.topology_spans
                            .iter()
                            .find(|s| s.kind == TopologySpanKind::SignalPeptide)
                            .map(|s| s.span)
                    })
                })
                .unwrap_or_else(|| ConstructSpan1::prefix_to(cleavage_pos));
            let clamped_end = raw_sp_span.end_1based().min(cleavage_pos.get());
            let sp_span = if raw_sp_span.start_1based() <= clamped_end {
                ConstructSpan1::from_raw_1based(raw_sp_span.start_1based(), clamped_end)
                    .unwrap_or_else(|| ConstructSpan1::prefix_to(cleavage_pos))
            } else {
                ConstructSpan1::prefix_to(cleavage_pos)
            };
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
    topology: ChainTopologyClass,
    sp_span: ConstructSpan1,
    sp_posterior: Option<&pvault_core::biophysics::NTermSpVsTm1Posterior>,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let sp_end_u16 = sp_span.end_1based();
    let next_start = sp_end_u16.saturating_add(1);
    let end_pos = u16::try_from(chain.seq_len).unwrap_or(u16::MAX);
    match intent {
        ConstructCompartmentIntent::Cytosolic => {
            let remediation = build_cytosolic_sp_remediation(chain, topology, next_start, end_pos);
            let mut item = ConstructDiagnosticItemDto::for_chain(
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
            );
            if let Some(post) = sp_posterior {
                item = item.with_calibrated_evidence(
                    pvault_core::biophysics::project_sp_vs_tm1_diagnostic_evidence(post, false),
                );
            }
            out.push(item);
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
    topology: ChainTopologyClass,
    leading_tag_span: ConstructSpan1,
    sp_span: ConstructSpan1,
    sp_posterior: Option<&pvault_core::biophysics::NTermSpVsTm1Posterior>,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let sp_start = sp_span.start_1based();
    let sp_end_u16 = sp_span.end_1based();
    let tag_end = leading_tag_span.end_1based();
    let next_start = sp_end_u16.saturating_add(1);
    let end_pos = u16::try_from(chain.seq_len).unwrap_or(u16::MAX);
    match intent {
        ConstructCompartmentIntent::Cytosolic => {
            let remediation = build_cytosolic_sp_remediation(chain, topology, next_start, end_pos);
            let mut item = ConstructDiagnosticItemDto::for_chain(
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
            );
            if let Some(post) = sp_posterior {
                item = item.with_calibrated_evidence(
                    pvault_core::biophysics::project_sp_vs_tm1_diagnostic_evidence(post, false),
                );
            }
            out.push(item);
        }
        ConstructCompartmentIntent::Secreted | ConstructCompartmentIntent::Membrane => {
            let leader_span = ConstructSpan1::from_raw_1based(1, sp_end_u16);
            let mut item = ConstructDiagnosticItemDto::for_chain(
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
            );
            if let Some(post) = sp_posterior {
                item = item.with_calibrated_evidence(
                    pvault_core::biophysics::project_sp_vs_tm1_diagnostic_evidence(post, false),
                );
            }
            out.push(item);
        }
    }
}

fn build_cytosolic_sp_remediation(
    chain: &ChainViabilityDto,
    topology: ChainTopologyClass,
    next_start: u16,
    end_pos: u16,
) -> String {
    // INV-PR3-RW15-CYTOSOLIC-MEMBRANE-RECONCILE-7: reconcile SP remediation with
    // `OMP_BETA_BARREL_IN_CYTOSOLIC` / uncroppable `TM_IN_CYTOSOLIC` by advising "Membrane"
    // rather than contradicting with "Secreted".
    if topology.is_outer_membrane_beta_barrel() {
        return format!(
            "Switch compartment intent to Membrane for native outer-membrane β-barrel translocation (or strip signal peptide 1..={} to {next_start}..={end_pos} for inclusion-body refolding in detergent/liposomes).",
            next_start.saturating_sub(1),
        );
    }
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
    } else if chain.tm_helices > 0 {
        format!(
            "Switch compartment intent to Membrane for native membrane translocation (or strip signal peptide to {next_start}..={end_pos} alongside transmembrane removal if a soluble ectodomain exists)."
        )
    } else {
        format!(
            "Strip signal peptide (crop to {next_start}..={end_pos}) or switch compartment intent to Secreted."
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pvault_core::biophysics::{
        CleavageMatureProfileDto, ConstructPreFlightStatus, SolubleCoreCropDto, TopologySpanDto,
    };

    fn span(s: u16, e: u16) -> ConstructSpan1 {
        ConstructSpan1::from_raw_1based(s, e).expect("valid span")
    }

    fn pos(p: u16) -> ConstructPos1 {
        ConstructPos1::new(p).expect("valid pos")
    }

    fn make_stub_chain(seq_len: usize) -> ChainViabilityDto {
        ChainViabilityDto {
            chain_id: 1,
            identical_to_chain_id: None,
            header: "HIS_LYSC".to_owned(),
            seq_len,
            matched_accession: None,
            matched_seq_id: None,
            cluster_id: None,
            family_name: None,
            neff: None,
            homolog_count: 0,
            has_signal_peptide: true,
            signal_peptide_provenance: Some(SignalPeptideProvenance::Predicted),
            signal_peptide_cleavage_pos: Some(pos(25)),
            tm_helices: 0,
            coiled_coils: 0,
            longest_idr: 0,
            max_hydro_19: None,
            gravy: None,
            cys_count: 0,
            aliphatic_index: None,
            net_charge_ph74: None,
            protein_sol_score: None,
            primary_template: None,
            status: ConstructPreFlightStatus::Pass,
            liability_motifs: Vec::new(),
            compartment_hints: Vec::new(),
            cofactors: Vec::new(),
            backup_orthologs: Vec::new(),
            cleavage_profile: None,
            buffer_audit: None,
            cropped_buffer_audit: None,
            boundary_cap_audit: None,
            soluble_core_crop: None,
            domains: Vec::new(),
            template_mutations: Vec::new(),
            putative_nglyc_positions: Vec::new(),
            inter_domain_linkers: Vec::new(),
            recommended_variants: Vec::new(),
            violations: Vec::new(),
            construct_fitness: None,
            surface_audit: None,
            construct_rescue: None,
            epistasis_gating_mode: None,
            epistasis: None,
        }
    }

    #[test]
    fn misordered_sp_clamps_unclamped_topology_span_to_cleavage_pos() {
        let mut chain = make_stub_chain(154);
        chain.soluble_core_crop = Some(SolubleCoreCropDto {
            recommended_span: Some(span(26, 154)),
            crop_applied: true,
            trimmed_n_term_residues: 25,
            trimmed_c_term_residues: 0,
            signal_peptide_cleavage_pos: Some(pos(25)),
            topology_spans: vec![TopologySpanDto {
                kind: TopologySpanKind::SignalPeptide,
                span: span(8, 29),
                peak_score: 2.1,
                provenance: None,
                oligomer_state: None,
                heptad_stutters: None,
            }],
            rationale: Vec::new(),
            removed_functional_motifs: Vec::new(),
        });
        chain.cleavage_profile = Some(CleavageMatureProfileDto {
            detected_tags: vec![DetectedTerminalTagDto {
                kind: TerminalTagKind::SignalPeptide,
                terminus: TagTerminus::NTerm,
                span: span(8, 25),
            }],
            ..CleavageMatureProfileDto::default()
        });
        let resolved_sp = ResolvedSignalPeptide::Active {
            cleavage_pos: pos(25),
            provenance: SignalPeptideProvenance::Predicted,
        };
        let secreted_policy = AuditPolicyContext::for_intent(ConstructCompartmentIntent::Secreted);
        let arch = TerminalArchitecture::from_chain(
            &chain,
            secreted_policy,
            ChainAuditExecutionMode::FullProtein,
            ChainTopologyClass::Globular,
            resolved_sp,
            SliceKind::FullConstruct,
        );
        assert_eq!(
            arch.signal_peptide,
            SignalPeptideOrderStatus::MisorderedBehindTag {
                leading_tag_span: span(1, 7),
                sp_span: span(8, 25),
                provenance: SignalPeptideProvenance::Predicted,
            }
        );
        let mut diags = Vec::new();
        arch.append_signal_peptide_diagnostics(&chain, &CropDecision::NotNeeded, None, &mut diags);
        let diag = diags
            .iter()
            .find(|d| d.code == AuditDiagnosticCode::MisorderedTagBeforeSignalPeptide)
            .expect("MISORDERED_TAG_BEFORE_SIGNAL_PEPTIDE");
        assert_eq!(diag.action_kind, Some(DiagnosticActionKind::StripSignal));
        assert_eq!(diag.action_payload.as_deref(), Some("26:154"));

        // Even when `detected_tags` is absent, unclamped `crop.topology_spans` (8..=29) is clamped to 8..=25.
        chain.cleavage_profile = None;
        let arch_no_tags = TerminalArchitecture::from_chain(
            &chain,
            secreted_policy,
            ChainAuditExecutionMode::FullProtein,
            ChainTopologyClass::Globular,
            resolved_sp,
            SliceKind::FullConstruct,
        );
        assert_eq!(
            arch_no_tags.signal_peptide,
            SignalPeptideOrderStatus::MisorderedBehindTag {
                leading_tag_span: span(1, 7),
                sp_span: span(8, 25),
                provenance: SignalPeptideProvenance::Predicted,
            }
        );

        // Degenerate start > cleavage_pos fails closed to 1..=cleavage_pos.
        chain
            .soluble_core_crop
            .as_mut()
            .expect("crop")
            .topology_spans[0]
            .span = span(28, 35);
        let arch_degen = TerminalArchitecture::from_chain(
            &chain,
            secreted_policy,
            ChainAuditExecutionMode::FullProtein,
            ChainTopologyClass::Globular,
            resolved_sp,
            SliceKind::FullConstruct,
        );
        assert_eq!(
            arch_degen.signal_peptide,
            SignalPeptideOrderStatus::NativeLeading {
                span: span(1, 25),
                provenance: SignalPeptideProvenance::Predicted,
            }
        );
    }
}
