//! 1D Biophysical, Cleavage/Termini, Linker, Topology, & Buffer/Chemical Diagnostic Builders
//! (`pvault_query::service::audit::diagnostics::one_d_and_topology`).

use super::complex_buffer::ComplexBufferDirective;
use super::{
    AuditDiagnosticCode, ChainDiagnosticsInput, OneDDiagnosticsContext, make_chain_pass_diagnostic,
};
use crate::TagCassetteOutcome;
use crate::chain_eval::{
    ChainBiologyClass, ChainTopologyClass, ClassifiedNglycSite, ComplexStoichiometryKind,
    CropDecision, LinkerEvalOutcome, NglycSiteRole, OrganelleTargetingAbstention,
    OrganelleTargetingKind, OrganelleTargetingOutcome, StructuredLiabilityMotif,
};
use crate::crop_3d::{crop_decision_variant_span, is_unpartitionable_multipass_tm_in_cytosolic};
use crate::dto::{
    AuditPolicyContext, ChainViabilityDto, ConstructDiagnosticItemDto, DiagnosticActionKind,
};
use crate::terminal_arch::{SignalPeptideOrderStatus, TerminalArchitecture};
use pvault_core::biophysics::{
    BufferZoneVerdict, ConstructCompartmentIntent, ConstructDiagnosticCategory,
    ConstructDiagnosticSeverity, DLVO_LOW_CHARGE_HYDROPHILIC_GRAVY_CEILING,
    DLVO_LOW_CHARGE_HYDROPHILIC_SOL_FLOOR, DetectedTerminalTagDto, DisorderSpanProvenance,
    EffectiveExpressionHost, LinkerClass, MembraneNTermTopology, NglycOccupancyTier,
    TopologySpanKind,
};
use pvault_core::types::{ConstructPos1, ConstructSpan1};

/// Emits an explicit `SELENOCYSTEINE_UGA_STOP_RISK` warning whenever a construct chain encodes
/// one or more selenocysteine (`U`) residues, which require UGA stop-codon recoding (`SECIS`
/// hairpin / bacterial `SelB`) in recombinant expression hosts.
pub(super) fn append_chain_selenocysteine_diagnostic(
    chain: &ChainViabilityDto,
    selenocysteine_positions: &[ConstructPos1],
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let Some(&first_pos) = selenocysteine_positions.first() else {
        return;
    };
    let preview: Vec<String> = selenocysteine_positions
        .iter()
        .take(4)
        .map(|p| format!("Sec{}", p.get()))
        .collect();
    let more_suffix = if selenocysteine_positions.len() > preview.len() {
        format!(
            " (+{} more)",
            selenocysteine_positions.len() - preview.len()
        )
    } else {
        String::new()
    };
    out.push(
        ConstructDiagnosticItemDto::for_chain(
            chain,
            ConstructDiagnosticSeverity::Warning,
            ConstructDiagnosticCategory::InputValidation,
            ConstructSpan1::try_new(first_pos, first_pos),
            AuditDiagnosticCode::SelenocysteineUgaStopRisk,
            format!(
                "{} selenocysteine (U) residue(s) detected ({}{more_suffix}): UGA stop-codon recoding is required for recombinant translation and will prematurely terminate without a compatible SECIS hairpin / SelB machinery.",
                selenocysteine_positions.len(),
                preview.join(", "),
            ),
        )
        .with_remediation(
            "Co-express bacterial SelB/SelA/SelC with an engineered in-frame SECIS element (or eukaryotic 3'-UTR SECIS), or substitute U->C if thiol catalysis is acceptable.",
        ),
    );
}

/// Emits an explicit UAG-amber-recoding (`pylT`/`pylS`) warning whenever a construct chain encodes
/// one or more pyrrolysine (`O`) residues (`INV-S3A-SYN-GUARDS-8`).
pub(super) fn append_chain_pyrrolysine_diagnostic(
    chain: &ChainViabilityDto,
    pyrrolysine_positions: &[ConstructPos1],
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let Some(&first_pos) = pyrrolysine_positions.first() else {
        return;
    };
    let preview: Vec<String> = pyrrolysine_positions
        .iter()
        .take(4)
        .map(|p| format!("Pyl{}", p.get()))
        .collect();
    let more_suffix = if pyrrolysine_positions.len() > preview.len() {
        format!(" (+{} more)", pyrrolysine_positions.len() - preview.len())
    } else {
        String::new()
    };
    out.push(
        ConstructDiagnosticItemDto::for_chain(
            chain,
            ConstructDiagnosticSeverity::Warning,
            ConstructDiagnosticCategory::InputValidation,
            ConstructSpan1::try_new(first_pos, first_pos),
            AuditDiagnosticCode::PyrrolysineUagRecodingRisk,
            format!(
                "{} pyrrolysine (O) residue(s) detected ({}{more_suffix}): UAG amber stop-codon recoding requires an orthogonal pylT/pylS (tRNA^Pyl/PylRS) translation system and will terminate translation in standard expression hosts.",
                pyrrolysine_positions.len(),
                preview.join(", "),
            ),
        )
        .with_remediation(
            "Co-express an orthogonal pylT/pylS (tRNA^Pyl/PylRS) amber-suppression cassette with pyrrolysine or Boc-Lys analog supplementation, or substitute O->K if canonical lysine functionality is acceptable.",
        ),
    );
}

#[inline]
const fn span_bounds_or_zero(span: Option<ConstructSpan1>) -> (u16, u16) {
    match span {
        Some(s) => (s.start_1based(), s.end_1based()),
        None => (0, 0),
    }
}

pub(super) fn append_chain_cleavage_tag_diagnostics(
    chain: &ChainViabilityDto,
    term_arch: &TerminalArchitecture<'_>,
    liability_motifs: &[StructuredLiabilityMotif],
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let Some(cp) = chain.cleavage_profile.as_ref() else {
        return;
    };
    let (m_start, m_end) = span_bounds_or_zero(cp.mature_span);
    let (tc_start, tc_end) = span_bounds_or_zero(cp.target_core_span);
    match TagCassetteOutcome::from_cleavage_profile(cp) {
        TagCassetteOutcome::CleavableSyntheticTag {
            synthetic_tags,
            protease_site,
        } => {
            if !term_arch.is_misordered_behind_tag() {
                let mut parts: Vec<String> = synthetic_tags
                    .into_iter()
                    .map(DetectedTerminalTagDto::display_string)
                    .collect();
                parts.push(format!("{protease_site} cleavage"));
                let core_note = if cp.target_core_span == cp.mature_span {
                    String::new()
                } else {
                    format!("; target core {tc_start}..={tc_end}")
                };
                out.push(ConstructDiagnosticItemDto::for_chain(
                    chain,
                    ConstructDiagnosticSeverity::Pass,
                    ConstructDiagnosticCategory::CleavageAndTermini,
                    cp.mature_span,
                    AuditDiagnosticCode::CleavableTagDetected,
                    format!(
                        "Detected {} (expressed {} aa, {:.1} kDa, pI {:.2} -> mature {m_start}..={m_end} [{} aa], {:.1} kDa, pI {:.2}, A280 = {} M^-1 cm^-1{core_note}).",
                        parts.join(" + "),
                        cp.expressed_len,
                        cp.expressed_mw_da / 1000.0,
                        cp.expressed_pi,
                        cp.mature_len,
                        cp.mature_mw_da / 1000.0,
                        cp.mature_pi,
                        cp.mature_a280_molar,
                    ),
                ));
            }
        }
        TagCassetteOutcome::BareTagCassette {
            synthetic_tags,
            protease_site,
        } => {
            let mut parts: Vec<String> = synthetic_tags
                .into_iter()
                .map(DetectedTerminalTagDto::display_string)
                .collect();
            parts.push(format!("{protease_site} site"));
            out.push(ConstructDiagnosticItemDto::for_chain(
                chain,
                ConstructDiagnosticSeverity::Info,
                ConstructDiagnosticCategory::CleavageAndTermini,
                cp.target_core_span,
                AuditDiagnosticCode::RetainedAffinityTagDetected,
                format!(
                    "Detected bare affinity/protease cassette ({}) with < {} aa downstream cargo; cleavage skipped until a target insert is fused downstream (1..={} [{} aa], {:.1} kDa, pI {:.2}).",
                    parts.join(" + "),
                    pvault_core::biophysics::MIN_MATURE_CORE_LEN,
                    cp.expressed_len,
                    cp.expressed_len,
                    cp.expressed_mw_da / 1000.0,
                    cp.expressed_pi,
                ),
            ));
        }
        TagCassetteOutcome::RetainedSyntheticTag { synthetic_tags } => {
            let tag_labels: Vec<String> = synthetic_tags
                .into_iter()
                .map(DetectedTerminalTagDto::display_string)
                .collect();
            out.push(ConstructDiagnosticItemDto::for_chain(
                chain,
                ConstructDiagnosticSeverity::Pass,
                ConstructDiagnosticCategory::CleavageAndTermini,
                cp.target_core_span,
                AuditDiagnosticCode::RetainedAffinityTagDetected,
                format!(
                    "Detected {} with no enzymatic cleavage site; tag remains covalently retained on mature polypeptide (1..={} [{} aa], {:.1} kDa, pI {:.2}, A280 = {} M^-1 cm^-1; tag-free target core {tc_start}..={tc_end}).",
                    tag_labels.join(" + "),
                    cp.expressed_len,
                    cp.mature_len,
                    cp.mature_mw_da / 1000.0,
                    cp.mature_pi,
                    cp.mature_a280_molar,
                ),
            ));
        }
        TagCassetteOutcome::NoSyntheticTags | TagCassetteOutcome::BlockedCleavageTag { .. } => {}
    }
    term_arch.append_blocked_protease_diagnostics(chain, out);
    append_neo_nterm_pyroglutamate_diagnostic(chain, cp, m_start, out);
    append_endogenous_protease_liability_diagnostics(chain, liability_motifs, out);
}

fn append_neo_nterm_pyroglutamate_diagnostic(
    chain: &ChainViabilityDto,
    cp: &pvault_core::biophysics::CleavageMatureProfileDto,
    m_start: u16,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    if !cp.nt_pyroglutamate_risk {
        return;
    }
    let pyro_span = cp
        .mature_span
        .and_then(|s| ConstructSpan1::try_new(s.start(), s.start()));
    let (severity, msg, rem) = match cp.n_cleavage_mechanism {
        pvault_core::biophysics::CleavageMechanism::EndogenousSignalPeptidase => {
            if cp.neo_n_terminus == 'Q' {
                (
                    ConstructDiagnosticSeverity::Warning,
                    format!(
                        "Signal peptidase I cleavage exposes native N-terminal Gln (residue {m_start}), which spontaneously cyclizes to pyroglutamate (-17 Da mass shift and N-terminal charge loss)."
                    ),
                    "Monitor N-terminal pyroglutamate occupancy by intact-mass LC-MS (often near-quantitative and accepted for secreted biologics/mAbs) or mutate P1' Gln to Glu/Asp if an unmodified N-terminus is required.",
                )
            } else {
                (
                    ConstructDiagnosticSeverity::Info,
                    format!(
                        "Signal peptidase I cleavage exposes native N-terminal Glu (residue {m_start}); slow partial cyclization to pyroglutamate (~1-5%, -18 Da) is standard on clinical antibodies and secreted proteins."
                    ),
                    "No sequence engineering required for standard secreted/mAb expression; monitor low-level pyro-Glu heterogeneity during analytical release (LC-MS / IEX) if critical.",
                )
            }
        }
        pvault_core::biophysics::CleavageMechanism::EngineeredTagProtease {
            p1_prime_blocked: false,
            ..
        } => (
            ConstructDiagnosticSeverity::Warning,
            format!(
                "Post-cleavage neo-N-terminus is '{}' (residue {m_start}); spontaneous cyclization to pyroglutamate causes -17/-18 Da mass and charge heterogeneity.",
                cp.neo_n_terminus
            ),
            "Insert a Gly-Ser spacer after the protease site or mutate the neo-N-terminal Gln/Glu.",
        ),
        pvault_core::biophysics::CleavageMechanism::None
        | pvault_core::biophysics::CleavageMechanism::EngineeredTagProtease {
            p1_prime_blocked: true,
            ..
        } => (
            ConstructDiagnosticSeverity::Warning,
            format!(
                "Uninitiated N-terminus is '{}' (residue {m_start}); exposed N-terminal Gln spontaneously cyclizes to pyroglutamate (-17 Da mass and charge heterogeneity; consistent with @n_term_pyro_gln).",
                cp.neo_n_terminus
            ),
            "Prepend initiator Met1/Met-Gly (or subclone behind a cleavable tag leaving a non-Gln P1' spacer) or mutate N-terminal Gln if charge heterogeneity is undesirable.",
        ),
    };
    out.push(
        ConstructDiagnosticItemDto::for_chain(
            chain,
            severity,
            ConstructDiagnosticCategory::CleavageAndTermini,
            pyro_span,
            AuditDiagnosticCode::NeoNtermPyroglutamate,
            msg,
        )
        .with_remediation(rem),
    );
}

fn append_endogenous_protease_liability_diagnostics(
    chain: &ChainViabilityDto,
    liability_motifs: &[StructuredLiabilityMotif],
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let actionable_hits: Vec<&StructuredLiabilityMotif> = liability_motifs
        .iter()
        .filter(|m| m.is_actionable_endogenous_protease())
        .collect();
    if !actionable_hits.is_empty() {
        let first_span = actionable_hits.iter().find_map(|m| m.span);
        let summary = actionable_hits
            .iter()
            .map(|m| m.display.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        out.push(
            ConstructDiagnosticItemDto::for_chain(
                chain,
                ConstructDiagnosticSeverity::Warning,
                ConstructDiagnosticCategory::CleavageAndTermini,
                first_span,
                AuditDiagnosticCode::EndogenousProteaseCleavageSite,
                format!(
                    "{} internal autoproteolytic processing motif(s) detected: {summary}.",
                    actionable_hits.len()
                ),
            )
            .with_remediation(
                "Verify whether internal SEA-domain Gly|Ser autoproteolysis is desired or mutate the cleavage motif for single-chain integrity.",
            ),
        );
    }
    append_internal_tag_protease_collision_diagnostics(chain, liability_motifs, out);
}

fn append_internal_tag_protease_collision_diagnostics(
    chain: &ChainViabilityDto,
    liability_motifs: &[StructuredLiabilityMotif],
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let Some(cp) = chain.cleavage_profile.as_ref() else {
        return;
    };
    let Some(active_protease_site) = cp.protease_site.as_deref() else {
        return;
    };
    let mut colliding_hits: Vec<(&StructuredLiabilityMotif, &'static str)> = Vec::new();
    let mut colliding_proteases: Vec<&'static str> = Vec::new();
    for motif in liability_motifs {
        if let Some(protease_label) =
            motif.colliding_active_tag_protease(active_protease_site, cp.mature_span)
        {
            colliding_hits.push((motif, protease_label));
            if !colliding_proteases.contains(&protease_label) {
                colliding_proteases.push(protease_label);
            }
        }
    }
    if colliding_hits.is_empty() {
        return;
    }
    let first_span = colliding_hits.iter().find_map(|(m, _)| m.span);
    let summary = colliding_hits
        .iter()
        .map(|(m, _)| m.display.as_str())
        .collect::<Vec<_>>()
        .join(", ");
    let protease_names = colliding_proteases.join(" / ");
    out.push(
        ConstructDiagnosticItemDto::for_chain(
            chain,
            ConstructDiagnosticSeverity::Warning,
            ConstructDiagnosticCategory::CleavageAndTermini,
            first_span,
            AuditDiagnosticCode::EndogenousProteaseCleavageSite,
            format!(
                "Internal cargo protease motif {summary} collides with engineered {protease_names} tag cleavage ({active_protease_site}); enzymatic tag removal will cleave inside the mature polypeptide."
            ),
        )
        .with_remediation(format!(
            "Switch the affinity-tag cleavage protease away from {protease_names} (e.g., to SUMO/Ulp1 or a non-colliding protease) or silently mutate the internal cargo recognition motif."
        )),
    );
}

pub(super) fn append_chain_linker_diagnostics(
    chain: &ChainViabilityDto,
    linker_eval: &LinkerEvalOutcome,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let linkers = match linker_eval {
        LinkerEvalOutcome::Unannotated => {
            out.push(ConstructDiagnosticItemDto::for_chain(
                chain,
                ConstructDiagnosticSeverity::Skipped,
                ConstructDiagnosticCategory::CleavageAndTermini,
                None,
                AuditDiagnosticCode::InterDomainLinkerSkipped,
                "Domain boundaries unannotated — abstaining from inter-domain linker strain and protease audit (fewer than 2 annotated .pdom domains, segmented 3D globules, or synthetic fusion linkers resolved).".to_owned(),
            ));
            return;
        }
        LinkerEvalOutcome::SingleDomain { label, span } => {
            out.push(ConstructDiagnosticItemDto::for_chain(
                chain,
                ConstructDiagnosticSeverity::Skipped,
                ConstructDiagnosticCategory::CleavageAndTermini,
                None,
                AuditDiagnosticCode::InterDomainLinkerSkipped,
                format!(
                    "Single-domain architecture ({label} [{}..={}]) — no inter-domain linker present.",
                    span.start_1based(),
                    span.end_1based(),
                ),
            ));
            return;
        }
        LinkerEvalOutcome::AdjacentOrOverlapping { domain_count } => {
            out.push(ConstructDiagnosticItemDto::for_chain(
                chain,
                ConstructDiagnosticSeverity::Skipped,
                ConstructDiagnosticCategory::CleavageAndTermini,
                None,
                AuditDiagnosticCode::InterDomainLinkerSkipped,
                format!(
                    "{domain_count} domains resolved with no inter-domain linker gap >= 4 aa (adjacent/overlapping domains)."
                ),
            ));
            return;
        }
        LinkerEvalOutcome::FilteredOut {
            domain_count,
            max_gap_aa,
        } => {
            out.push(ConstructDiagnosticItemDto::for_chain(
                chain,
                ConstructDiagnosticSeverity::Skipped,
                ConstructDiagnosticCategory::CleavageAndTermini,
                None,
                AuditDiagnosticCode::InterDomainLinkerSkipped,
                format!(
                    "{domain_count} domains resolved (max inter-domain gap = {max_gap_aa} aa), but 0 inter-domain linkers qualified after target-core/3D boundary and length (4..=60 aa) filtering."
                ),
            ));
            return;
        }
        LinkerEvalOutcome::Audited(linkers) => linkers,
    };
    for lnk in linkers {
        append_single_linker_diagnostic(chain, lnk, out);
    }
}

/// Closed 1-byte origin classifier for [`LinkerClass::HydrophobicCollapseRisk`] entries
/// (`size_of::<Option<Self>>() == 1`), separating native inter-domain hydrophobic hinges
/// (`Info`) from engineered synthetic hydrophobic linkers (`Warning`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum HydrophobicLinkerOrigin {
    NaturalDomainGap = 1,
    EngineeredSynthetic = 2,
}

const _: () = assert!(core::mem::size_of::<HydrophobicLinkerOrigin>() == 1);
const _: () = assert!(core::mem::size_of::<Option<HydrophobicLinkerOrigin>>() == 1);

fn classify_hydrophobic_linker_origin(
    chain: &ChainViabilityDto,
    lnk: &pvault_core::biophysics::InterDomainLinkerAuditDto,
) -> HydrophobicLinkerOrigin {
    let has_synthetic_spacer_motif = lnk.sequence.contains("GGGGS")
        || lnk.sequence.contains("EAAAK")
        || lnk.sequence.contains("GSAGSA");
    if has_synthetic_spacer_motif || chain.domains.len() < 2 {
        return HydrophobicLinkerOrigin::EngineeredSynthetic;
    }
    let mut intervals: Vec<(u16, u16)> = chain
        .domains
        .iter()
        .map(|d| (d.span.start_1based(), d.span.end_1based()))
        .collect();
    intervals.sort_unstable();
    let mut merged: Vec<(u16, u16)> = Vec::with_capacity(intervals.len());
    for (s, e) in intervals {
        if let Some(last) = merged.last_mut()
            && s <= last.1
        {
            last.1 = last.1.max(e);
        } else {
            merged.push((s, e));
        }
    }
    let in_natural_domain_gap = merged.windows(2).any(|w| {
        let gap_start = w[0].1.saturating_add(1);
        let gap_end = w[1].0.saturating_sub(1);
        let exact_gap = gap_start <= gap_end
            && lnk.span.start_1based() >= gap_start
            && lnk.span.end_1based() <= gap_end;
        // 3D-DSSP domain-boundary tightening (`evaluate_3d_anchored_inter_domain_linkers`) may
        // widen an inter-domain hinge slightly into the flanking coil ends of `w[0]` / `w[1]`
        // while remaining strictly interior between the two domain starts/ends.
        let dssp_tightened_gap = lnk.span.start_1based() > w[0].0
            && lnk.span.end_1based() < w[1].1
            && lnk.span.start_1based() <= w[1].0
            && lnk.span.end_1based() >= w[0].1;
        exact_gap || dssp_tightened_gap
    });
    if in_natural_domain_gap {
        HydrophobicLinkerOrigin::NaturalDomainGap
    } else {
        HydrophobicLinkerOrigin::EngineeredSynthetic
    }
}

fn append_single_linker_diagnostic(
    chain: &ChainViabilityDto,
    lnk: &pvault_core::biophysics::InterDomainLinkerAuditDto,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let l_start = lnk.span.start_1based();
    let l_end = lnk.span.end_1based();
    if lnk.is_geometrically_strained {
        out.push(
            ConstructDiagnosticItemDto::for_chain(
                chain,
                ConstructDiagnosticSeverity::Warning,
                ConstructDiagnosticCategory::CleavageAndTermini,
                Some(lnk.span),
                AuditDiagnosticCode::InterDomainLinkerLiability,
                format!(
                    "Inter-domain linker '{}' ({l_start}..={l_end}, class: {}) is shorter than 3D anchor distance ({:.1} Å); geometric strain risk.",
                    lnk.sequence,
                    lnk.linker_class,
                    lnk.end_to_end_distance_a.unwrap_or(0.0)
                ),
            )
            .with_remediation(
                "Extend flexible (G4S)n spacer length so contour length exceeds 3D anchor distance.",
            ),
        );
    } else if let Some(ref prot) = lnk.protease_liability {
        let (sev, rem) = match lnk.linker_class {
            LinkerClass::NaturalInterdomain => (
                ConstructDiagnosticSeverity::Info,
                "Add protease inhibitors during lysis if limited proteolysis is observed at this natural inter-domain linker.",
            ),
            LinkerClass::FlexibleGs
            | LinkerClass::RigidHelicalEaaak
            | LinkerClass::RigidProlinePapap
            | LinkerClass::HydrophobicCollapseRisk => (
                ConstructDiagnosticSeverity::Warning,
                "Replace dibasic/protease-sensitive synthetic linker motif with a neutral (GGGGS)n or (EAAAK)n spacer.",
            ),
        };
        out.push(
            ConstructDiagnosticItemDto::for_chain(
                chain,
                sev,
                ConstructDiagnosticCategory::CleavageAndTermini,
                Some(lnk.span),
                AuditDiagnosticCode::InterDomainLinkerLiability,
                format!(
                    "Inter-domain linker '{}' ({l_start}..={l_end}, class: {}) carries protease motif ({prot}).",
                    lnk.sequence, lnk.linker_class,
                ),
            )
            .with_remediation(rem),
        );
    } else {
        match lnk.linker_class {
            LinkerClass::HydrophobicCollapseRisk => {
                let (sev, origin_label, rem) = match classify_hydrophobic_linker_origin(chain, lnk)
                {
                    HydrophobicLinkerOrigin::NaturalDomainGap => (
                        ConstructDiagnosticSeverity::Info,
                        "Natural inter-domain linker",
                        "Replace with a polar (GGGGS)n or (EAAAK)n spacer if inter-domain hydrophobic collapse or aggregation is observed.",
                    ),
                    HydrophobicLinkerOrigin::EngineeredSynthetic => (
                        ConstructDiagnosticSeverity::Warning,
                        "Engineered inter-domain linker",
                        "Replace this hydrophobic linker with a polar (GGGGS)n or rigid helical (EAAAK)n spacer to prevent hydrophobic collapse and aggregation.",
                    ),
                };
                out.push(
                    ConstructDiagnosticItemDto::for_chain(
                        chain,
                        sev,
                        ConstructDiagnosticCategory::CleavageAndTermini,
                        Some(lnk.span),
                        AuditDiagnosticCode::InterDomainLinkerLiability,
                        format!(
                            "{origin_label} '{}' ({l_start}..={l_end}, class: {}) exhibits elevated hydrophobic composition (GRAVY > 0.50); hydrophobic collapse and self-association risk.",
                            lnk.sequence, lnk.linker_class,
                        ),
                    )
                    .with_remediation(rem),
                );
            }
            LinkerClass::FlexibleGs
            | LinkerClass::RigidHelicalEaaak
            | LinkerClass::RigidProlinePapap
            | LinkerClass::NaturalInterdomain => {
                out.push(make_chain_pass_diagnostic(
                    chain,
                    ConstructDiagnosticCategory::CleavageAndTermini,
                    Some(lnk.span),
                    AuditDiagnosticCode::InterDomainLinkerPass,
                    format!(
                        "Inter-domain linker '{}' ({l_start}..={l_end}, class: {}) passes geometric and protease checks.",
                        lnk.sequence, lnk.linker_class,
                    ),
                ));
            }
        }
    }
}

/// Returns `true` iff `ch` is one of the 13 canonical Varshavsky (2024) primary/secondary/tertiary
/// Arg/N-degron destabilizing N-terminal residues (`R, K, H, L, F, W, Y, I, D, E, N, Q, C`).
#[inline]
const fn is_varshavsky_arg_n_degron_char(ch: char) -> bool {
    matches!(
        ch,
        'R' | 'K' | 'H' | 'L' | 'F' | 'W' | 'Y' | 'I' | 'D' | 'E' | 'N' | 'Q' | 'C'
    )
}

/// Returns `true` iff bare initiator `Met1` prepending remains destabilizing in eukaryotes
/// (retaining `Met-Phi`/`Met-basic` or undergoing `MAP` excision to re-expose `Cys`/`Gly` or
/// `Pro`; `INV-MISSING-MET-NDEGRON-RECONCILE-4`).
#[inline]
const fn is_eukaryotic_bare_met_destabilized(
    first_res: char,
    nd: Option<&pvault_core::biophysics::NDegronAuditDto>,
) -> bool {
    if matches!(
        first_res,
        'R' | 'K' | 'L' | 'F' | 'W' | 'Y' | 'I' | 'C' | 'P'
    ) {
        return true;
    }
    match nd {
        Some(n) => {
            n.is_p1_prime_proline_degron()
                || n.is_p2_prime_proline_degron()
                || n.is_glycine_n_degron()
        }
        None => false,
    }
}

fn format_missing_initiator_met_remediation(
    first_res: char,
    nd: Option<&pvault_core::biophysics::NDegronAuditDto>,
    host: EffectiveExpressionHost,
) -> &'static str {
    let host_destabilizing = nd.is_some_and(|n| n.is_direct_destabilizing_for_host(host));
    let arg_or_pro = is_varshavsky_arg_n_degron_char(first_res) || first_res == 'P';
    if host.is_ecoli() {
        if first_res == 'P' {
            "Prepend Met-Ala (or subclone behind an N-terminal His6-TEV vector tag with a 2-aa Gly-Ser spacer, ENLYFQ|GS, since P1'=Pro sterically blocks flush cleavage) before direct E. coli cytosolic translation."
        } else if arg_or_pro || host_destabilizing {
            "Prepend initiator Met1 (or subclone behind an N-terminal cleavable His6-TEV vector tag leaving a benign Gly/Ser P1' spacer rather than flush tag cleavage) before direct E. coli cytosolic translation."
        } else {
            "Prepend initiator Met1 (or subclone behind an N-terminal His6-TEV / His6-SUMO vector tag) before direct E. coli cytosolic translation."
        }
    } else if first_res == 'P'
        || nd.is_some_and(pvault_core::biophysics::NDegronAuditDto::is_p1_prime_proline_degron)
    {
        "Prepend Met-Ala-Ala with a Kozak consensus context (or subclone behind a cleavable eukaryotic TEV expression vector tag with a 2-aa Gly-Ser spacer, ENLYFQ|GS, to avoid steric cleavage block and eukaryotic GID4 Pro/N-degron recognition) before direct cytosolic translation."
    } else if nd.is_some_and(pvault_core::biophysics::NDegronAuditDto::is_p2_prime_proline_degron) {
        "Prepend Met-Ala with a Kozak consensus context (or subclone behind a cleavable eukaryotic TEV expression vector tag leaving a stabilizing Ser/Ala P1' spacer, ENLYFQ|S, rather than flush tag cleavage) before direct cytosolic translation."
    } else if is_eukaryotic_bare_met_destabilized(first_res, nd) {
        "Prepend NatA-stabilized Met-Ala or Met-Ser with a Kozak consensus context (or subclone behind a cleavable eukaryotic TEV expression vector tag leaving a stabilizing Ser/Ala P1' spacer, ENLYFQ|S, rather than flush tag cleavage) before direct cytosolic translation."
    } else if arg_or_pro || host_destabilizing {
        "Prepend initiator Met1 with a Kozak consensus context (or subclone behind a cleavable eukaryotic TEV expression vector tag leaving a stabilizing Ser/Ala P1' spacer, ENLYFQ|S, rather than flush tag cleavage) before direct cytosolic translation."
    } else {
        "Prepend initiator Met1 with a Kozak consensus context (or subclone behind a cleavable eukaryotic expression vector tag) before direct cytosolic translation."
    }
}

pub(super) fn append_chain_nterm_and_cap_diagnostics(
    chain: &ChainViabilityDto,
    term_arch: &TerminalArchitecture<'_>,
    biology: ChainBiologyClass,
    raw_membrane_n_term_topology: MembraneNTermTopology,
    one_d_ctx: OneDDiagnosticsContext,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let policy = term_arch.policy;
    let intent = policy.intent;
    let is_cropped_slice = term_arch.is_cropped_slice;
    let Some(cp) = chain.cleavage_profile.as_ref() else {
        return;
    };
    let first_res = cp
        .mature_n_degron
        .as_ref()
        .map_or(cp.neo_n_terminus, |nd| nd.first_residue);
    let missing_met = intent == ConstructCompartmentIntent::Cytosolic
        && cp.detected_tags.is_empty()
        && cp.protease_site.is_none()
        && !biology.signal_peptide.is_active()
        && first_res != 'M'
        && first_res != '-';
    if missing_met {
        let start_1b = cp.mature_span.map_or(1, |s| s.start_1based());
        let met_span = ConstructSpan1::from_raw_1based(start_1b, start_1b);
        let met_remediation = format_missing_initiator_met_remediation(
            first_res,
            cp.mature_n_degron.as_ref(),
            policy.effective_host,
        );
        out.push(
            ConstructDiagnosticItemDto::for_chain(
                chain,
                ConstructDiagnosticSeverity::Info,
                ConstructDiagnosticCategory::CleavageAndTermini,
                met_span,
                AuditDiagnosticCode::MissingInitiatorMet,
                format!(
                    "Un-tagged cytosolic insert begins with '{first_res}' rather than initiator Met1 (common for cropped domain inserts prior to vector subcloning).",
                ),
            )
            .with_remediation(met_remediation),
        );
    }
    append_chain_n_degron_diagnostic(
        chain,
        policy,
        biology,
        raw_membrane_n_term_topology,
        missing_met,
        out,
    );
    append_chain_boundary_cap_diagnostic(chain, term_arch, biology, one_d_ctx, out);
    if is_cropped_slice && let Some(crop) = chain.soluble_core_crop.as_ref() {
        let plausible_removed: Vec<&pvault_core::biophysics::RemovedFunctionalMotifDto> = crop
            .removed_functional_motifs
            .iter()
            .filter(|m| {
                crate::crop_3d::is_removed_functional_motif_compartment_plausible(
                    m,
                    &crop.topology_spans,
                    intent,
                    raw_membrane_n_term_topology,
                    biology.signal_peptide.is_active(),
                )
            })
            .collect();
        if let Some(first) = plausible_removed.first() {
            let (cs, ce) = span_bounds_or_zero(crop.recommended_span);
            let summary = plausible_removed
                .iter()
                .map(|m| {
                    format!(
                        "{} [{}..={}]",
                        m.name,
                        m.span.start_1based(),
                        m.span.end_1based()
                    )
                })
                .collect::<Vec<_>>()
                .join(", ");
            out.push(
                ConstructDiagnosticItemDto::for_chain(
                    chain,
                    ConstructDiagnosticSeverity::Info,
                    ConstructDiagnosticCategory::CleavageAndTermini,
                    Some(first.span),
                    AuditDiagnosticCode::CropExcisesFunctionalMotif,
                    format!(
                        "Cropping to soluble core ({cs}..={ce}) excises {} terminal functional signaling motif(s): {summary}.",
                        plausible_removed.len(),
                    ),
                )
                .with_remediation(
                    "Retain the native terminal signaling motif (or co-express modifying enzymes such as NMT for N-myristoylation) if lipid/organelle targeting is required.",
                ),
            );
        }
    }
}

fn format_n_degron_half_life_clause(
    nd: &pvault_core::biophysics::NDegronAuditDto,
    host: EffectiveExpressionHost,
) -> String {
    match host {
        EffectiveExpressionHost::EColi => {
            format!("E. coli t1/2: {}", nd.ecoli_direct.estimated_half_life)
        }
        EffectiveExpressionHost::Mammalian
        | EffectiveExpressionHost::Insect
        | EffectiveExpressionHost::Yeast => format!(
            "{} eukaryotic t1/2: {}",
            host.display_label(),
            nd.eukaryotic_direct.estimated_half_life
        ),
        EffectiveExpressionHost::Unspecified => format!(
            "E. coli t1/2: {}, Eukaryotic t1/2: {}",
            nd.ecoli_direct.estimated_half_life, nd.eukaryotic_direct.estimated_half_life
        ),
    }
}

fn classify_n_degron_risk_severity_and_message(
    nd: &pvault_core::biophysics::NDegronAuditDto,
    host: EffectiveExpressionHost,
    has_cleavage_site: bool,
    missing_met: bool,
) -> (ConstructDiagnosticSeverity, String) {
    let is_primary_or_secondary = nd.is_primary_or_secondary_for_host(host);
    let hl_clause = format_n_degron_half_life_clause(nd, host);
    if has_cleavage_site && is_primary_or_secondary {
        let pathway_label = if host.is_ecoli() {
            "bacterial ClpS/Aat N-end rule proteolysis"
        } else if host.is_eukaryotic() {
            "eukaryotic UBR/ATE1 Arg/N-end rule proteolysis"
        } else {
            "Varshavsky Arg/N-end rule proteolysis"
        };
        (
            ConstructDiagnosticSeverity::Warning,
            format!(
                "Engineered post-cleavage neo-N-terminus ('{}{}') triggers {pathway_label} ({hl_clause}).",
                nd.first_residue, nd.penultimate_residue,
            ),
        )
    } else if has_cleavage_site {
        (
            ConstructDiagnosticSeverity::Info,
            format!(
                "Engineered post-cleavage neo-N-terminus ('{}{}') exposes a tertiary/proline N-degron signature ({hl_clause}); Warnings are reserved for primary/secondary Varshavsky Arg/N-end rule destabilizing residues.",
                nd.first_residue, nd.penultimate_residue,
            ),
        )
    } else if missing_met {
        (
            ConstructDiagnosticSeverity::Info,
            nd.format_uninitiated_risk_message_for_host(host),
        )
    } else {
        let cond_label = if host.is_ecoli() {
            "bacterial ClpS/Aat"
        } else if host.is_eukaryotic() {
            "eukaryotic"
        } else {
            "eukaryotic/post-cleavage"
        };
        (
            ConstructDiagnosticSeverity::Info,
            format!(
                "Intact native Met1 N-terminus ('{}{}') carries a conditional {cond_label} N-degron signature ({hl_clause}); Warnings are reserved for engineered post-cleavage neo-N-termini.",
                nd.first_residue, nd.penultimate_residue,
            ),
        )
    }
}

/// Single-authority predicate governing BOTH `N_DEGRON_SKIPPED` diagnostic emission and
/// `cleavage_profile.{mature_n_degron, n_degron_summary}` DTO clearing (`INV-PR3-RW16-NDEGRON-CLEAR-8`).
#[inline]
#[must_use]
pub(crate) fn is_cytosolic_n_degron_skipped(
    intent: ConstructCompartmentIntent,
    biology: ChainBiologyClass,
    raw_membrane_n_term_topology: MembraneNTermTopology,
) -> bool {
    intent == ConstructCompartmentIntent::Secreted
        || (intent == ConstructCompartmentIntent::Membrane
            && (biology.signal_peptide.is_active()
                || raw_membrane_n_term_topology
                    == MembraneNTermTopology::LumenalOrPeriplasmicOutside))
}

fn append_chain_n_degron_diagnostic(
    chain: &ChainViabilityDto,
    policy: AuditPolicyContext,
    biology: ChainBiologyClass,
    raw_membrane_n_term_topology: MembraneNTermTopology,
    missing_met: bool,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let intent = policy.intent;
    let host = policy.effective_host;
    let Some(cp) = chain.cleavage_profile.as_ref() else {
        return;
    };
    let nterm_span = cp.mature_span.and_then(|ms| {
        ConstructSpan1::from_raw_1based(
            ms.start_1based(),
            ms.start_1based().saturating_add(1).min(ms.end_1based()),
        )
    });
    // INV-PR3-RW16-NDEGRON-CLEAR-8: check skip predicate BEFORE unwrapping `cp.mature_n_degron`
    // because sequestered Secreted/Membrane chains clear `mature_n_degron = None`.
    if is_cytosolic_n_degron_skipped(intent, biology, raw_membrane_n_term_topology) {
        let recognin_label = if host.is_ecoli() {
            "bacterial ClpS/Aat"
        } else if host.is_eukaryotic() {
            "eukaryotic UBR/GID4"
        } else {
            "ClpS/UBR"
        };
        let msg = if intent == ConstructCompartmentIntent::Secreted {
            format!(
                "Cytosolic Arg/N-end rule ({recognin_label}) check skipped under Secreted intent: secretory/extracellular N-termini are sequestered from cytosolic N-recognins."
            )
        } else {
            format!(
                "Cytosolic Arg/N-end rule ({recognin_label}) check skipped under Membrane intent: N-terminus is predicted ER-lumenal/periplasmic (signal peptide or von Heijne positive-inside N_out topology)."
            )
        };
        out.push(ConstructDiagnosticItemDto::for_chain(
            chain,
            ConstructDiagnosticSeverity::Skipped,
            ConstructDiagnosticCategory::CleavageAndTermini,
            nterm_span,
            AuditDiagnosticCode::NDegronSkipped,
            msg,
        ));
        return;
    }
    let Some(nd) = cp.mature_n_degron.as_ref() else {
        return;
    };

    if nd.is_direct_destabilizing_for_host(host) {
        let (sev, msg) = classify_n_degron_risk_severity_and_message(
            nd,
            host,
            cp.cleavage_pos.is_some(),
            missing_met,
        );
        let remediation = if cp.cleavage_pos.is_some() {
            Some(
                nd.format_cleaved_neo_nterm_remediation_for_host(cp.protease_site.as_deref(), host),
            )
        } else {
            nd.format_non_cleaved_remediation_for_host(host)
        };
        out.push(
            ConstructDiagnosticItemDto::for_chain(
                chain,
                sev,
                ConstructDiagnosticCategory::CleavageAndTermini,
                nterm_span,
                AuditDiagnosticCode::NDegronHalfLifeRisk,
                msg,
            )
            .with_opt_remediation(remediation),
        );
    } else if !missing_met && !cp.nt_pyroglutamate_risk {
        let hl_clause = format_n_degron_half_life_clause(nd, host);
        let pass_prefix = if host.is_ecoli() {
            "Stabilizing E. coli N-terminus"
        } else if host.is_eukaryotic() {
            "Stabilizing eukaryotic N-terminus"
        } else {
            "Stabilizing N-terminus"
        };
        out.push(ConstructDiagnosticItemDto::for_chain(
            chain,
            ConstructDiagnosticSeverity::Pass,
            ConstructDiagnosticCategory::CleavageAndTermini,
            nterm_span,
            AuditDiagnosticCode::NTermHalfLifePass,
            format!(
                "{pass_prefix} ('{}{}'): {hl_clause} (no pyroglutamate cyclization risk).",
                nd.first_residue, nd.penultimate_residue,
            ),
        ));
    }
}

const MIN_BOUNDARY_CAP_SEQ_LEN: usize = 6;

/// Resolves the intent-safe `CropCore` action span (`1`-based inclusive) for a terminal boundary
/// cap defect (`P0-5`): under `Secreted`/`Membrane` intent with an intact native leading SP,
/// NEVER emit a `CropCore` action with `start > 1` that strips the native signal peptide (preserve
/// `1..=sn_e` if a genuine C-terminal trim exists, or omit the `CropCore` action entirely).
fn intent_safe_boundary_action_span(
    term_arch: &TerminalArchitecture<'_>,
    cap: &pvault_core::biophysics::TerminalBoundaryCapAuditDto,
    tc_s: u16,
    tc_e: u16,
    seq_len_u16: u16,
) -> Option<(u16, u16)> {
    if !cap.has_actionable_snap(tc_s, tc_e) {
        return None;
    }
    let (sn_s, sn_e) = span_bounds_or_zero(cap.snapped_span);
    let preserve_leading_sp = matches!(
        term_arch.policy.intent,
        ConstructCompartmentIntent::Secreted | ConstructCompartmentIntent::Membrane
    ) && (term_arch.raw_has_native_leading_sp
        || matches!(
            term_arch.signal_peptide,
            SignalPeptideOrderStatus::NativeLeading { .. }
        ));
    if preserve_leading_sp {
        let action_e = sn_e.min(seq_len_u16);
        if action_e < seq_len_u16 && action_e >= 1 {
            Some((1, action_e))
        } else {
            None
        }
    } else {
        Some((sn_s, sn_e))
    }
}

fn format_low_complexity_boundary_cap_skip_reason(
    low_h: super::LowComplexityEntropyEvidence,
) -> String {
    let floor = pvault_core::biophysics::SEG_APPLICABILITY_MIN_ENTROPY_BITS;
    match low_h {
        super::LowComplexityEntropyEvidence::Exact {
            shannon_entropy_bits,
        } => format!(
            "Extreme low-complexity/homopolymer composition (Wootton–Federhen 20-AA Shannon entropy H = {shannon_entropy_bits:.2} bits < {floor:.2} bits applicability floor); 1D terminal boundary cap check skipped."
        ),
        super::LowComplexityEntropyEvidence::ProvenCysHomopolymerBound => format!(
            "Extreme low-complexity/homopolymer composition (Wootton–Federhen 20-AA Shannon entropy upper bound H < {floor:.2} bits from Cys homopolymer composition); 1D terminal boundary cap check skipped."
        ),
    }
}

fn append_boundary_cap_defect_diagnostic(
    chain: &ChainViabilityDto,
    term_arch: &TerminalArchitecture<'_>,
    cp: &pvault_core::biophysics::CleavageMatureProfileDto,
    cap: &pvault_core::biophysics::TerminalBoundaryCapAuditDto,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let (tc_s, tc_e) = span_bounds_or_zero(cp.target_core_span);
    let offending_span = cap.offending_span(tc_s, tc_e);
    let seq_len_u16 = u16::try_from(chain.seq_len).unwrap_or(u16::MAX);
    let action_span = intent_safe_boundary_action_span(term_arch, cap, tc_s, tc_e, seq_len_u16);
    let remediation = if let Some((act_s, act_e)) = action_span {
        format!("Snap construct boundaries to loop-capped range {act_s}..={act_e}.")
    } else if cap.cuts_structured_element {
        "Extend construct boundaries outward to intact loop/domain boundaries to restore the severed secondary-structure element(s) rather than trimming further into the folded domain."
            .to_owned()
    } else {
        "Append a short polar loop cap (e.g., Gly-Ser) or fusion tag to shield exposed hydrophobic terminal residues."
            .to_owned()
    };
    let mut item = ConstructDiagnosticItemDto::for_chain(
        chain,
        ConstructDiagnosticSeverity::Warning,
        ConstructDiagnosticCategory::CleavageAndTermini,
        offending_span,
        AuditDiagnosticCode::TerminalBoundaryCap,
        cap.boundary_note.clone().unwrap_or_else(|| {
            "Terminal boundary cuts inside structured/hydrophobic segment.".to_owned()
        }),
    )
    .with_remediation(remediation);
    if let Some((act_s, act_e)) = action_span {
        item = item.with_action(DiagnosticActionKind::CropCore, format!("{act_s}:{act_e}"));
    }
    out.push(item);
}

fn append_chain_boundary_cap_diagnostic(
    chain: &ChainViabilityDto,
    term_arch: &TerminalArchitecture<'_>,
    biology: ChainBiologyClass,
    one_d_ctx: OneDDiagnosticsContext,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let intent = term_arch.policy.intent;
    let is_cropped_slice = term_arch.is_cropped_slice;
    if chain.seq_len < MIN_BOUNDARY_CAP_SEQ_LEN {
        out.push(ConstructDiagnosticItemDto::for_chain(
            chain,
            ConstructDiagnosticSeverity::Skipped,
            ConstructDiagnosticCategory::CleavageAndTermini,
            None,
            AuditDiagnosticCode::TerminalBoundaryCapSkipped,
            format!(
                "Sequence length ({} aa) is below the {MIN_BOUNDARY_CAP_SEQ_LEN}-aa minimum window for N/C-terminal hydrophobic overhang and loop-cap auditing; terminal boundary cap check skipped.",
                chain.seq_len
            ),
        ));
        return;
    }
    let (Some(cp), Some(cap), Some(crop)) = (
        chain.cleavage_profile.as_ref(),
        chain.boundary_cap_audit.as_ref(),
        chain.soluble_core_crop.as_ref(),
    ) else {
        return;
    };
    let (cs, ce) = span_bounds_or_zero(crop.recommended_span);
    let (sn_s, sn_e) = span_bounds_or_zero(cap.snapped_span);
    if crop.crop_applied {
        out.push(ConstructDiagnosticItemDto::for_chain(
            chain,
            ConstructDiagnosticSeverity::Skipped,
            ConstructDiagnosticCategory::CleavageAndTermini,
            crop.recommended_span,
            AuditDiagnosticCode::TerminalBoundaryCapSkipped,
            format!(
                "Full-length terminal boundary cap check superseded by recommended soluble core crop ({cs}..={ce})."
            ),
        ));
    } else if let Some(low_h) = super::LowComplexityEntropyEvidence::resolve(chain, one_d_ctx) {
        out.push(ConstructDiagnosticItemDto::for_chain(
            chain,
            ConstructDiagnosticSeverity::Skipped,
            ConstructDiagnosticCategory::CleavageAndTermini,
            None,
            AuditDiagnosticCode::TerminalBoundaryCapSkipped,
            format_low_complexity_boundary_cap_skip_reason(low_h),
        ));
    } else if cap.has_cap_defect() {
        // INV-D1-CLI-CASSETTE-8: when auditing the auto-cropper's own recommended core slice,
        // omit the self-contradictory `CroppedOnly` `TERMINAL_BOUNDARY_CAP` warning (and strictly
        // never emit a false `TERMINAL_BOUNDARY_CAP_PASS`).
        if is_cropped_slice {
            return;
        }
        // P0-5: under Cytosolic intent, do not emit a redundant `TERMINAL_BOUNDARY_CAP` warning
        // when the sole cap defect is the uncleaved SP already warned by `SIGNAL_PEPTIDE_IN_CYTOSOLIC`.
        if intent == ConstructCompartmentIntent::Cytosolic
            && biology.signal_peptide.is_active()
            && cap.is_solely_uncleaved_sp_defect()
        {
            return;
        }
        append_boundary_cap_defect_diagnostic(chain, term_arch, cp, cap, out);
    } else if !(chain.seq_len < 19 && chain.gravy.unwrap_or(0.0) >= 1.0) {
        out.push(ConstructDiagnosticItemDto::for_chain(
            chain,
            ConstructDiagnosticSeverity::Pass,
            ConstructDiagnosticCategory::CleavageAndTermini,
            cap.snapped_span,
            AuditDiagnosticCode::TerminalBoundaryCapPass,
            format!(
                "N/C-terminal boundaries ({sn_s}..={sn_e}) are cleanly loop-capped without hydrophobic overhang."
            ),
        ));
    }
}

pub(super) fn append_chain_signal_and_tm_diagnostics(
    input: &super::ChainDiagnosticsInput<'_>,
    term_arch: &TerminalArchitecture<'_>,
    bayesian_evidence: &crate::chain_eval::ChainBayesianEvidence,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let chain = input.chain;
    let policy = input.policy;
    let biology = input.biology;
    let crop_decision = input.crop_decision;
    let quaternary_interface_mask = input.quaternary_interface_mask;
    let intent = policy.intent;
    term_arch.append_signal_peptide_diagnostics(
        chain,
        crop_decision,
        bayesian_evidence.sp_vs_tm1.as_ref(),
        out,
    );
    append_chain_tm_diagnostics(
        chain,
        policy,
        biology,
        crop_decision,
        bayesian_evidence.strongest_tm_helix.as_ref(),
        out,
    );
    let Some(crop) = chain.soluble_core_crop.as_ref() else {
        return;
    };
    if crop.crop_applied
        && !quaternary_interface_mask.is_empty()
        && let Some(rec_span) = crop.recommended_span
    {
        let s0 = usize::from(rec_span.start_1based() - 1);
        let e0 = usize::from(rec_span.end_1based()).min(quaternary_interface_mask.len());
        let mut removed_interface = 0usize;
        let mut first_removed_1based = 0u16;
        let mut last_removed_1based = 0u16;
        for (idx, &m) in quaternary_interface_mask.as_bool_slice().iter().enumerate() {
            if !m || (idx >= s0 && idx < e0) {
                continue;
            }
            let pos_1based = u16::try_from(idx + 1).unwrap_or(u16::MAX);
            if crop.is_soluble_tm_or_leader_exempt(pos_1based, intent) {
                continue;
            }
            if removed_interface == 0 {
                first_removed_1based = pos_1based;
            }
            last_removed_1based = pos_1based;
            removed_interface += 1;
        }
        if removed_interface >= 3 {
            let has_excised_cc =
                chain.coiled_coils > 0 && crop.has_excised_coiled_coil_span(chain.seq_len);
            let (interface_desc, rem_desc) = if has_excised_cc {
                (
                    "oligomerization / coiled-coil heptad core residues",
                    "Retain the oligomerization / coiled-coil interface domain if native multimer assembly is required.",
                )
            } else {
                (
                    "inter-chain oligomerization interface residues",
                    "Retain the inter-chain oligomerization interface domain if native multimer assembly is required.",
                )
            };
            out.push(
                ConstructDiagnosticItemDto::for_chain(
                    chain,
                    ConstructDiagnosticSeverity::Warning,
                    ConstructDiagnosticCategory::TopologyAndIntent,
                    ConstructSpan1::from_raw_1based(first_removed_1based, last_removed_1based),
                    AuditDiagnosticCode::CropDisruptsOligomerInterface,
                    format!(
                        "Recommended soluble core crop ({}..={}) removes {removed_interface} protected {interface_desc}.",
                        rec_span.start_1based(),
                        rec_span.end_1based()
                    ),
                )
                .with_remediation(rem_desc),
            );
        }
    }
}

const fn membrane_tm_confirmed_host_context(host: EffectiveExpressionHost) -> &'static str {
    match host {
        EffectiveExpressionHost::Insect => {
            " in Insect (Sf9/High Five baculovirus) membrane expression"
        }
        EffectiveExpressionHost::Mammalian => " in Mammalian (HEK293/CHO) membrane expression",
        EffectiveExpressionHost::Yeast => " in Yeast membrane expression",
        EffectiveExpressionHost::EColi => " in E. coli inner-membrane expression",
        EffectiveExpressionHost::Unspecified => " for Membrane expression intent",
    }
}

fn with_opt_tm_posterior(
    item: ConstructDiagnosticItemDto,
    tm_posterior: Option<&pvault_core::biophysics::TmHelixPosterior>,
) -> ConstructDiagnosticItemDto {
    match tm_posterior {
        Some(post) => item.with_calibrated_evidence(
            pvault_core::biophysics::project_tm_helix_diagnostic_evidence(post),
        ),
        None => item,
    }
}

fn append_chain_tm_diagnostics(
    chain: &ChainViabilityDto,
    policy: AuditPolicyContext,
    biology: ChainBiologyClass,
    crop_decision: &CropDecision,
    tm_posterior: Option<&pvault_core::biophysics::TmHelixPosterior>,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let intent = policy.intent;
    let Some(crop) = chain.soluble_core_crop.as_ref() else {
        return;
    };
    let action_span = crop_decision_variant_span(crop_decision);
    let can_crop_tm = action_span.is_some() && !crop.contains_transmembrane_helix();
    let (cs, ce) = span_bounds_or_zero(crop.recommended_span);
    let (act_s, act_e) = span_bounds_or_zero(action_span);
    let preserves_native_sp = matches!(
        crop_decision,
        CropDecision::Recommended {
            preserve_native_sp_in_variant: true,
            ..
        }
    );
    let crop_payload = can_crop_tm.then(|| format!("{act_s}:{act_e}"));
    let offending_tm_span = crop.primary_tm_span();
    let cat = ConstructDiagnosticCategory::TopologyAndIntent;
    match (intent, chain.tm_helices) {
        (ConstructCompartmentIntent::Cytosolic, tm) if tm >= 1 => {
            let (rem, action_kind, action_payload) = if can_crop_tm {
                (
                    format!(
                        "Crop to soluble ectodomain/cytosolic core ({act_s}..={act_e}) or switch compartment intent to Membrane."
                    ),
                    Some(DiagnosticActionKind::CropCore),
                    crop_payload,
                )
            } else {
                (
                    "Switch compartment intent to Membrane (detergent/nanodisc) or swap to a soluble backup ortholog."
                        .to_owned(),
                    Some(DiagnosticActionKind::SwitchIntent),
                    Some("membrane".to_owned()),
                )
            };
            let item = ConstructDiagnosticItemDto::for_chain(
                chain,
                ConstructDiagnosticSeverity::Error,
                cat,
                offending_tm_span,
                AuditDiagnosticCode::TmInCytosolic,
                format!(
                    "{tm} α-helical transmembrane helix/helices detected (Hessa ΔG_app <= 0 kcal/mol) under Cytosolic expression intent."
                ),
            )
            .with_remediation(rem)
            .with_opt_action(action_kind, action_payload);
            out.push(with_opt_tm_posterior(item, tm_posterior));
        }
        (ConstructCompartmentIntent::Secreted, tm) if tm >= 1 => {
            let rem = if can_crop_tm && preserves_native_sp {
                format!(
                    "Truncate transmembrane anchor to cloneable secreted ectodomain ({act_s}..={act_e}, retaining native signal peptide; mature ectodomain {cs}..={ce}) for secreted expression."
                )
            } else if can_crop_tm {
                format!(
                    "Truncate transmembrane anchor to soluble ectodomain ({act_s}..={act_e}) for secreted expression."
                )
            } else {
                "Switch compartment intent to Membrane or truncate transmembrane anchor(s) to a soluble ectodomain."
                    .to_owned()
            };
            let item = ConstructDiagnosticItemDto::for_chain(
                chain,
                ConstructDiagnosticSeverity::Warning,
                cat,
                offending_tm_span,
                AuditDiagnosticCode::TmAnchorInSecreted,
                format!(
                    "{tm} mature-chain transmembrane anchor(s) detected under Secreted intent; construct will remain membrane-tethered."
                ),
            )
            .with_remediation(rem)
            .with_opt_action(
                can_crop_tm.then_some(DiagnosticActionKind::CropCore),
                crop_payload,
            );
            out.push(with_opt_tm_posterior(item, tm_posterior));
        }
        (ConstructCompartmentIntent::Membrane, tm) if tm >= 1 => {
            let host_context = membrane_tm_confirmed_host_context(policy.effective_host);
            out.push(make_chain_pass_diagnostic(
                chain,
                cat,
                offending_tm_span,
                AuditDiagnosticCode::TmTopologyConfirmed,
                format!(
                    "{tm} transmembrane helix/helices confirmed{host_context} (max 19-aa hydropathy = {:+.2}).",
                    chain.max_hydro_19.unwrap_or(0.0)
                ),
            ));
        }
        (_, 0) => append_zero_tm_intent_diagnostics(chain, intent, biology, out),
        _ => {}
    }
}

fn append_zero_tm_intent_diagnostics(
    chain: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    biology: ChainBiologyClass,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let cat = ConstructDiagnosticCategory::TopologyAndIntent;
    if biology.topology.is_outer_membrane_beta_barrel() {
        match intent {
            ConstructCompartmentIntent::Cytosolic => out.push(
                ConstructDiagnosticItemDto::for_chain(
                    chain,
                    ConstructDiagnosticSeverity::Warning,
                    cat,
                    None,
                    AuditDiagnosticCode::OmpBetaBarrelInCytosolic,
                    "Outer-membrane transmembrane β-barrel topology detected (Wimley 2003; PF01389/CL0193/outer_membrane) under Cytosolic intent; 0 α-helical TM spans does not indicate a soluble cytosolic protein.".to_owned(),
                )
                .with_remediation(
                    "Switch compartment intent to Membrane or refold outer-membrane β-barrel inclusion bodies into detergent micelles / liposomes (never treat the β-barrel as a soluble cytosolic core).",
                )
                .with_action(DiagnosticActionKind::SwitchIntent, "membrane"),
            ),
            ConstructCompartmentIntent::Membrane => out.push(make_chain_pass_diagnostic(
                chain,
                cat,
                None,
                AuditDiagnosticCode::OmpBetaBarrelTopologyConfirmed,
                "Outer-membrane transmembrane β-barrel topology confirmed (Wimley 2003; PF01389/CL0193/outer_membrane) for Membrane expression/refolding intent.".to_owned(),
            )),
            ConstructCompartmentIntent::Secreted => out.push(
                ConstructDiagnosticItemDto::for_chain(
                    chain,
                    ConstructDiagnosticSeverity::Warning,
                    cat,
                    None,
                    AuditDiagnosticCode::OmpBetaBarrelInSecreted,
                    "Outer-membrane transmembrane β-barrel topology detected under Secreted intent; β-barrel domains insert into outer membranes or require detergent/liposome refolding rather than soluble secretion.".to_owned(),
                )
                .with_remediation(
                    "Switch compartment intent to Membrane or express only a verified soluble periplasmic/accessory domain.",
                )
                .with_action(DiagnosticActionKind::SwitchIntent, "membrane"),
            ),
        }
        return;
    }
    match intent {
        ConstructCompartmentIntent::Membrane => out.push(
            ConstructDiagnosticItemDto::for_chain(
                chain,
                ConstructDiagnosticSeverity::Warning,
                cat,
                None,
                AuditDiagnosticCode::NoTmInMembraneIntent,
                "0 α-helical transmembrane helices (Hessa ΔG_app) and no outer-membrane β-barrel signature detected under Membrane intent; sequence has a soluble globular hydropathy profile.".to_owned(),
            )
            .with_remediation("Switch compartment intent to Cytosolic or Secreted (or verify non-canonical membrane association experimentally).")
            .with_action(DiagnosticActionKind::SwitchIntent, "cytosolic"),
        ),
        ConstructCompartmentIntent::Cytosolic if !biology.signal_peptide.is_active() => out.push(
            make_chain_pass_diagnostic(
                chain,
                cat,
                None,
                AuditDiagnosticCode::CytosolicSolubleTopologyPass,
                format!(
                    "0 α-helical transmembrane helices (Hessa ΔG_app; max 19-aa hydropathy = {:+.2}) and no secretory leader under Cytosolic intent.",
                    chain.max_hydro_19.unwrap_or(0.0)
                ),
            ),
        ),
        ConstructCompartmentIntent::Secreted => out.push(make_chain_pass_diagnostic(
            chain,
            cat,
            None,
            AuditDiagnosticCode::SecretedEctodomainTopologyPass,
            format!(
                "0 mature α-helical transmembrane anchors (Hessa ΔG_app; max 19-aa hydropathy = {:+.2}) under Secreted intent.",
                chain.max_hydro_19.unwrap_or(0.0)
            ),
        )),
        ConstructCompartmentIntent::Cytosolic => {}
    }
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum IdrLocusKind {
    ExcisedTerminal = 1,
    RetainedInternalWithinCrop = 2,
    RetainedFullLength = 3,
    RetainedTerminalAbstained = 4,
}

const _: () = assert!(core::mem::size_of::<Option<IdrLocusKind>>() == 1);

const TERMINAL_IDR_BOUNDARY_MARGIN_AA: u16 = 10;

/// Resolves the active biological window in full-length 1-based construct coordinates
/// (`ConstructSpan1`), aligned with `crop_3d::resolve_bio_target_window` and invariant across
/// raw (`crop.crop_applied == true`) and cropped (`is_cropped_slice == true`) views
/// (`INV-IDR-TERMINAL-TRUTHFULNESS-1`).
pub(crate) fn resolve_active_idr_window(
    chain: &ChainViabilityDto,
    is_cropped_slice: bool,
) -> Option<ConstructSpan1> {
    let crop = chain.soluble_core_crop.as_ref()?;
    let seq_len_u16 = u16::try_from(chain.seq_len).unwrap_or(u16::MAX);
    let base = if crop.crop_applied || is_cropped_slice {
        crop.recommended_span?
    } else {
        ConstructSpan1::from_raw_1based(1, seq_len_u16)?
    };
    let mut win_s = base.start_1based();
    let mut win_e = base.end_1based();
    if let Some(tc) = chain
        .cleavage_profile
        .as_ref()
        .and_then(|cp| cp.target_core_span)
    {
        let inter_s = win_s.max(tc.start_1based());
        let inter_e = win_e.min(tc.end_1based());
        if inter_s <= inter_e {
            win_s = inter_s;
            win_e = inter_e;
        }
    }
    if let Some(sp) = chain.signal_peptide_cleavage_pos {
        let post_sp = sp.get().saturating_add(1);
        if post_sp > win_s && post_sp <= win_e {
            win_s = post_sp;
        }
    }
    ConstructSpan1::from_raw_1based(win_s, win_e)
}

#[inline]
fn is_idr_adjacent_to_window_terminus(idr: ConstructSpan1, active_win: ConstructSpan1) -> bool {
    if idr.end_1based() < active_win.start_1based() || idr.start_1based() > active_win.end_1based()
    {
        return false;
    }
    let s = idr.start_1based().max(active_win.start_1based());
    let e = idr.end_1based().min(active_win.end_1based());
    s <= active_win
        .start_1based()
        .saturating_add(TERMINAL_IDR_BOUNDARY_MARGIN_AA)
        || e.saturating_add(TERMINAL_IDR_BOUNDARY_MARGIN_AA) >= active_win.end_1based()
}

fn classify_idr_locus(
    chain: &ChainViabilityDto,
    idr_span: Option<ConstructSpan1>,
    crop_decision: &CropDecision,
    is_cropped_slice: bool,
) -> IdrLocusKind {
    let crop = chain.soluble_core_crop.as_ref();
    let active_win = resolve_active_idr_window(chain, is_cropped_slice);
    let recommended_span = match *crop_decision {
        CropDecision::Recommended { span, .. } => Some(span),
        CropDecision::NotNeeded | CropDecision::Abstained { .. } => None,
    };
    if recommended_span.is_some() || is_cropped_slice {
        let effective_rec = recommended_span.or_else(|| crop.and_then(|c| c.recommended_span));
        if let (Some(idr), Some(rec)) = (idr_span, effective_rec)
            && idr.start_1based() >= rec.start_1based()
            && idr.end_1based() <= rec.end_1based()
        {
            if active_win.is_some_and(|win| is_idr_adjacent_to_window_terminus(idr, win)) {
                return IdrLocusKind::RetainedTerminalAbstained;
            }
            return IdrLocusKind::RetainedInternalWithinCrop;
        }
        return if is_cropped_slice {
            IdrLocusKind::RetainedTerminalAbstained
        } else {
            IdrLocusKind::ExcisedTerminal
        };
    }
    if let (Some(idr), Some(win)) = (idr_span, active_win)
        && is_idr_adjacent_to_window_terminus(idr, win)
    {
        return IdrLocusKind::RetainedTerminalAbstained;
    }
    IdrLocusKind::RetainedFullLength
}

fn format_long_idr_remediation_and_action(
    chain: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    idr_span: Option<ConstructSpan1>,
    crop_decision: &CropDecision,
    is_cropped_slice: bool,
) -> (String, Option<DiagnosticActionKind>, Option<String>) {
    let (cs, ce) = span_bounds_or_zero(
        chain
            .soluble_core_crop
            .as_ref()
            .and_then(|c| c.recommended_span),
    );
    let retains_membrane_tm = intent == ConstructCompartmentIntent::Membrane
        && chain
            .soluble_core_crop
            .as_ref()
            .is_some_and(pvault_core::biophysics::SolubleCoreCropDto::contains_transmembrane_helix);
    match classify_idr_locus(chain, idr_span, crop_decision, is_cropped_slice) {
        IdrLocusKind::ExcisedTerminal => {
            if let Some(action_span) = crop_decision_variant_span(crop_decision) {
                let (act_s, act_e) = (action_span.start_1based(), action_span.end_1based());
                let preserve_sp = matches!(
                    crop_decision,
                    CropDecision::Recommended {
                        preserve_native_sp_in_variant: true,
                        ..
                    }
                );
                let msg = if retains_membrane_tm && preserve_sp {
                    format!(
                        "Crop disordered terminal tail(s) to cloneable membrane core ({act_s}..={act_e}, preserving native signal peptide and transmembrane helix/helices; mature membrane core {cs}..={ce})."
                    )
                } else if retains_membrane_tm {
                    format!(
                        "Crop disordered terminal tail(s) to structured membrane core ({act_s}..={act_e}, keeping transmembrane helix/helices intact)."
                    )
                } else if preserve_sp {
                    format!(
                        "Crop disordered terminal tail(s) to cloneable secreted core ({act_s}..={act_e}, preserving native signal peptide; mature core {cs}..={ce})."
                    )
                } else {
                    format!(
                        "Crop disordered terminal tail(s) to structured core ({act_s}..={act_e})."
                    )
                };
                (
                    msg,
                    Some(DiagnosticActionKind::CropCore),
                    Some(format!("{act_s}:{act_e}")),
                )
            } else {
                (
                    "Terminal low-complexity/disordered tail was not auto-cropped into a cloneable variant; inspect 3D confidence and compartment topology before manual truncation."
                        .to_owned(),
                    None,
                    None,
                )
            }
        }
        IdrLocusKind::RetainedInternalWithinCrop => {
            let span_lbl = idr_span.map_or_else(
                || "internal linker".to_owned(),
                |s| format!("aa {}..={}", s.start_1based(), s.end_1based()),
            );
            (
                format!(
                    "Internal low-complexity/disordered linker ({span_lbl}) sits inside soluble core ({cs}..={ce}) and is not removed by terminal cropping; consider internal loop deletion (Δloop -> GGS) or isolated sub-domain constructs."
                ),
                None,
                None,
            )
        }
        IdrLocusKind::RetainedFullLength => {
            let span_lbl = idr_span.map_or_else(
                || "internal segment".to_owned(),
                |s| format!("aa {}..={}", s.start_1based(), s.end_1based()),
            );
            (
                format!(
                    "Internal low-complexity/disordered region ({span_lbl}) sits between N/C-terminal segments and is not removed by terminal cropping; consider internal loop deletion (Δloop -> GGS) or isolated sub-domain constructs."
                ),
                None,
                None,
            )
        }
        IdrLocusKind::RetainedTerminalAbstained => {
            let span_lbl = idr_span.map_or_else(
                || "terminal tail".to_owned(),
                |s| format!("aa {}..={}", s.start_1based(), s.end_1based()),
            );
            let msg = if crop_decision.abstention_reason().is_some() {
                format!(
                    "Terminal low-complexity/disordered tail ({span_lbl}) was retained because automated soluble-core cropping abstained (see SOLUBLE_CORE_CROP_SKIPPED); inspect 3D confidence and conserved motifs before manual terminal truncation."
                )
            } else {
                format!(
                    "Terminal low-complexity/disordered tail ({span_lbl}) was not auto-cropped; inspect 3D confidence, compartment boundaries, and conserved motifs before manual terminal truncation."
                )
            };
            (msg, None, None)
        }
    }
}

fn resolve_long_idr_span_and_provenance(
    crop: &pvault_core::biophysics::SolubleCoreCropDto,
) -> Option<(ConstructSpan1, DisorderSpanProvenance)> {
    // Emit `Confirmed3d` (`Warning`) strictly when active `crop.topology_spans` contains a pure
    // `Confirmed3d` span of length `>= 50 aa`, never absorbing adjacent `Fallback1d` residues
    // (`INV-1`). Otherwise fall back to the longest contiguous mixed-provenance union span `>= 50 aa`
    // as `Fallback1d` (`Info`).
    let best_confirmed = crop
        .topology_spans
        .iter()
        .filter(|sp| {
            sp.kind == TopologySpanKind::LowComplexityIdr
                && sp.provenance == Some(DisorderSpanProvenance::Confirmed3d)
                && sp.span.len_u16() >= 50
        })
        .map(|sp| sp.span)
        .max_by_key(|s| (s.len_u16(), core::cmp::Reverse(s.start_1based())));
    if let Some(span) = best_confirmed {
        return Some((span, DisorderSpanProvenance::Confirmed3d));
    }
    crop.longest_idr_span()
        .filter(|s| s.len_u16() >= 50)
        .map(|span| (span, DisorderSpanProvenance::Fallback1d))
}

fn build_long_disordered_segment_diagnostic(
    chain: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    crop_decision: &CropDecision,
    is_cropped_slice: bool,
) -> ConstructDiagnosticItemDto {
    let (idr_span, provenance) = chain.soluble_core_crop.as_ref().map_or(
        (None, DisorderSpanProvenance::Fallback1d),
        |crop| {
            resolve_long_idr_span_and_provenance(crop).map_or(
                (crop.longest_idr_span(), DisorderSpanProvenance::Fallback1d),
                |(sp, prov)| (Some(sp), prov),
            )
        },
    );
    let (severity, message, remediation, action_kind, action_payload) = match provenance {
        DisorderSpanProvenance::Confirmed3d => {
            let (rem, ak, ap) = format_long_idr_remediation_and_action(
                chain,
                intent,
                idr_span,
                crop_decision,
                is_cropped_slice,
            );
            let span_len = idr_span.map_or(chain.longest_idr, |s| s.len_u16());
            (
                ConstructDiagnosticSeverity::Warning,
                format!(
                    "3D-confirmed long disordered segment detected (longest 3D-confirmed IDR = {span_len} aa >= 50 aa); elevated proteolysis and crystallization risk."
                ),
                rem,
                ak,
                ap,
            )
        }
        DisorderSpanProvenance::Fallback1d => {
            let span_lbl = idr_span.map_or_else(
                || format!("{} aa", chain.longest_idr),
                |s| {
                    format!(
                        "aa {}..={} ({} aa)",
                        s.start_1based(),
                        s.end_1based(),
                        s.len_u16()
                    )
                },
            );
            (
                ConstructDiagnosticSeverity::Info,
                format!(
                    "1D fallback disorder prediction (TOP-IDP25 / SEG-20 over 3D-unobserved region {span_lbl} >= 50 aa); verify against AlphaFold/PDB 3D structure before truncating."
                ),
                "1D disorder predictors are INFO-only without 3D structural confirmation; run AlphaFold/ColabFold or inspect a full-length 3D template before manually cropping this region."
                    .to_owned(),
                None,
                None,
            )
        }
    };
    ConstructDiagnosticItemDto::for_chain(
        chain,
        severity,
        ConstructDiagnosticCategory::TopologyAndIntent,
        idr_span,
        AuditDiagnosticCode::LongDisorderedSegment,
        message,
    )
    .with_remediation(remediation)
    .with_opt_action(action_kind, action_payload)
}

fn is_high_aromatic_molar_absorptivity(chain: &ChainViabilityDto) -> bool {
    let Some(cp) = chain.cleavage_profile.as_ref() else {
        return false;
    };
    let len = usize::from(cp.mature_len).max(chain.seq_len);
    len > 0 && usize::try_from(cp.mature_a280_molar).unwrap_or(0) >= len.saturating_mul(1200)
}

/// Single-authority mature-frame homopolymer & aromatic insolubility guard executing across ALL
/// expression intents (`Cytosolic`, `Secreted`, `Membrane`). Returns `true` iff
/// `LOW_COMPLEXITY_HOMOPOLYMER` was emitted (which also suppresses `GlobularOrderAndHydropathyPass`).
fn append_low_complexity_homopolymer_diagnostic(
    chain: &ChainViabilityDto,
    one_d_ctx: OneDDiagnosticsContext,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) -> bool {
    let floor = pvault_core::biophysics::SEG_APPLICABILITY_MIN_ENTROPY_BITS;
    if let Some(low_h) = super::LowComplexityEntropyEvidence::resolve(chain, one_d_ctx) {
        let is_aromatic = one_d_ctx.aromatic_homopolymer_span.is_some()
            || is_high_aromatic_molar_absorptivity(chain);
        let entropy_clause = match low_h {
            super::LowComplexityEntropyEvidence::Exact {
                shannon_entropy_bits,
            } => format!(
                "Wootton–Federhen 20-AA Shannon entropy H = {shannon_entropy_bits:.2} bits < {floor:.2} bits"
            ),
            super::LowComplexityEntropyEvidence::ProvenCysHomopolymerBound => format!(
                "Wootton–Federhen 20-AA Shannon entropy upper bound H < {floor:.2} bits from Cys-dominated homopolymer composition"
            ),
        };
        let (msg, rem) = if is_aromatic {
            (
                format!(
                    "Extreme low-complexity aromatic homopolymer detected ({entropy_clause}; GRAVY = {:+.2}): poly-Trp/Tyr/Phe repeats drive severe π-stacking aggregation and insolubility despite negative Kyte–Doolittle GRAVY.",
                    chain.gravy.unwrap_or(0.0)
                ),
                "Replace or interrupt the extreme aromatic homopolymer tract before recombinant expression; Kyte–Doolittle GRAVY underestimates aromatic insolubility.",
            )
        } else {
            (
                format!(
                    "Extreme low-complexity/homopolymer composition detected ({entropy_clause}; {} aa): non-globular repeat sequence with severe synthesis, misfolding, or precipitation risk.",
                    chain.seq_len
                ),
                "Verify the input sequence is a genuine target polypeptide rather than a synthetic homopolymer or degenerate repeat tract before expression.",
            )
        };
        out.push(
            ConstructDiagnosticItemDto::for_chain(
                chain,
                ConstructDiagnosticSeverity::Warning,
                ConstructDiagnosticCategory::TopologyAndIntent,
                one_d_ctx.aromatic_homopolymer_span,
                AuditDiagnosticCode::LowComplexityHomopolymer,
                msg,
            )
            .with_remediation(rem),
        );
        return true;
    }
    if let Some(span) = one_d_ctx.aromatic_homopolymer_span {
        out.push(
            ConstructDiagnosticItemDto::for_chain(
                chain,
                ConstructDiagnosticSeverity::Warning,
                ConstructDiagnosticCategory::TopologyAndIntent,
                Some(span),
                AuditDiagnosticCode::LowComplexityHomopolymer,
                format!(
                    "Extreme aromatic homopolymer tract detected at aa {}..={} ({} aa of contiguous F/W/Y): severe π-stacking aggregation and inclusion-body insolubility risk despite negative Kyte–Doolittle GRAVY on Trp/Tyr.",
                    span.start_1based(),
                    span.end_1based(),
                    span.len_u16(),
                ),
            )
            .with_remediation(
                "Truncate or interrupt the contiguous aromatic (F/W/Y) repeat tract or verify construct boundaries before recombinant expression.",
            ),
        );
        return true;
    }
    false
}

fn append_chain_gravy_diagnostic(
    chain: &ChainViabilityDto,
    policy: AuditPolicyContext,
    one_d_ctx: OneDDiagnosticsContext,
    is_low_complexity_homopolymer: bool,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let intent = policy.intent;
    if intent == ConstructCompartmentIntent::Membrane {
        return;
    }
    let chain_gravy = chain.gravy.unwrap_or(0.0);
    let eval_gravy = if intent == ConstructCompartmentIntent::Secreted {
        one_d_ctx.mature_post_sp_gravy.unwrap_or(chain_gravy)
    } else {
        chain_gravy
    };
    if eval_gravy >= 0.10 {
        let hydro_tier = if eval_gravy >= 1.0 {
            "strongly hydrophobic / aggregation-prone"
        } else {
            "moderately hydrophobic"
        };
        let (msg, rem) = if intent == ConstructCompartmentIntent::Secreted {
            let rem = match policy.effective_host {
                EffectiveExpressionHost::EColi => {
                    "Consider periplasmic chaperone co-expression (Skp/FkpA) or a DsbC/MBP periplasmic carrier fusion if periplasmic aggregation occurs."
                }
                EffectiveExpressionHost::Insect => {
                    "Consider an insect baculovirus gp67-tagged carrier fusion or mild non-ionic surfactant (0.01–0.05% polysorbate-20/80) if secreted aggregation occurs."
                }
                EffectiveExpressionHost::Yeast => {
                    "Consider a yeast α-factor secreted carrier fusion or mild non-ionic surfactant (0.01–0.05% polysorbate-20/80) if secreted aggregation occurs."
                }
                EffectiveExpressionHost::Mammalian | EffectiveExpressionHost::Unspecified => {
                    "Consider a secretory carrier fusion (e.g., Fc or human serum albumin) or mild non-ionic surfactant (0.01–0.05% polysorbate-20/80) if secreted aggregation occurs."
                }
            };
            (
                format!(
                    "Elevated mature post-SP sequence GRAVY ({eval_gravy:+.2} >= +0.10) indicates {hydro_tier} secreted composition."
                ),
                rem,
            )
        } else {
            let rem = if policy.effective_host.is_ecoli() {
                "Consider a solubility fusion tag (His6-SUMO / His6-MBP) if inclusion bodies occur."
            } else {
                "Consider a eukaryotic solubility carrier (e.g., GFP/HaloTag or GST fusion) or glycerol/non-ionic surfactant buffer additives if cytosolic aggregation occurs."
            };
            (
                format!(
                    "Elevated sequence GRAVY ({eval_gravy:+.2} >= +0.10) indicates {hydro_tier} composition."
                ),
                rem,
            )
        };
        out.push(
            ConstructDiagnosticItemDto::for_chain(
                chain,
                ConstructDiagnosticSeverity::Info,
                ConstructDiagnosticCategory::TopologyAndIntent,
                None,
                AuditDiagnosticCode::PositiveGravyHydrophobic,
                msg,
            )
            .with_remediation(rem),
        );
    } else if chain.longest_idr < 50 && !is_low_complexity_homopolymer {
        out.push(make_chain_pass_diagnostic(
            chain,
            ConstructDiagnosticCategory::TopologyAndIntent,
            None,
            AuditDiagnosticCode::GlobularOrderAndHydropathyPass,
            format!(
                "Globular disorder/hydropathy within target range (longest IDR = {} aa < 50 aa, GRAVY = {eval_gravy:+.2}, aliphatic index = {:.1}).",
                chain.longest_idr,
                chain.aliphatic_index.unwrap_or(0.0)
            ),
        ));
    }
}

fn retained_cleaved_mature_span(
    chain: &ChainViabilityDto,
    act_s: u16,
    act_e: u16,
) -> Option<ConstructSpan1> {
    let cp = chain.cleavage_profile.as_ref()?;
    let ms = (cp.cleavage_pos.is_some() || cp.c_cleavage_pos.is_some())
        .then_some(cp.mature_span)
        .flatten()?;
    let s = ms.start_1based().max(act_s);
    let e = ms.end_1based().min(act_e);
    (s <= e && (s != act_s || e != act_e))
        .then(|| ConstructSpan1::from_raw_1based(s, e))
        .flatten()
}

fn append_soluble_core_crop_available_diagnostic(
    chain: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    crop_decision: &CropDecision,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let CropDecision::Recommended {
        span: rec_span,
        preserve_native_sp_in_variant,
        ..
    } = *crop_decision
    else {
        return;
    };
    let Some(action_span) = crop_decision_variant_span(crop_decision) else {
        return;
    };
    if out
        .iter()
        .any(|d| d.action_kind == Some(DiagnosticActionKind::CropCore))
    {
        return;
    }
    let Some(crop) = chain.soluble_core_crop.as_ref() else {
        return;
    };
    let (act_s, act_e) = (action_span.start_1based(), action_span.end_1based());
    let (cs, ce) = (rec_span.start_1based(), rec_span.end_1based());
    let retains_membrane_tm =
        intent == ConstructCompartmentIntent::Membrane && crop.contains_transmembrane_helix();
    let retained_cleaved_mature = (!preserve_native_sp_in_variant)
        .then(|| retained_cleaved_mature_span(chain, act_s, act_e))
        .flatten();
    let (msg, rem) = if retains_membrane_tm && preserve_native_sp_in_variant {
        (
            format!(
                "Recommended cloneable membrane core crop ({act_s}..={act_e}, retaining native signal peptide and transmembrane helix/helices; mature membrane core {cs}..={ce}) trims {} C-term disordered tail residue(s).",
                crop.trimmed_c_term_residues
            ),
            format!(
                "Crop construct to cloneable membrane core ({act_s}..={act_e}, preserving native signal peptide and transmembrane helix/helices)."
            ),
        )
    } else if retains_membrane_tm {
        (
            format!(
                "Recommended membrane core crop ({act_s}..={act_e}, retaining transmembrane helix/helices) trims {} N-term and {} C-term disordered tail residue(s).",
                crop.trimmed_n_term_residues, crop.trimmed_c_term_residues
            ),
            format!(
                "Crop construct to structured membrane core ({act_s}..={act_e}, keeping transmembrane helix/helices intact)."
            ),
        )
    } else if preserve_native_sp_in_variant {
        (
            format!(
                "Recommended cloneable core crop ({act_s}..={act_e}, retaining native signal peptide; mature core {cs}..={ce}) trims {} C-term disordered/TM overhang residue(s).",
                crop.trimmed_c_term_residues
            ),
            format!(
                "Crop construct to cloneable secreted core ({act_s}..={act_e}, preserving native signal peptide)."
            ),
        )
    } else if let Some(mat_sp) = retained_cleaved_mature {
        (
            format!(
                "Recommended cloneable soluble core crop ({act_s}..={act_e}, retaining cleavable tag; mature core {}..={}) trims {} N-term and {} C-term disordered/terminal overhang residue(s).",
                mat_sp.start_1based(),
                mat_sp.end_1based(),
                crop.trimmed_n_term_residues,
                crop.trimmed_c_term_residues
            ),
            format!(
                "Crop construct to cloneable soluble core ({act_s}..={act_e}, preserving cleavable tag)."
            ),
        )
    } else {
        (
            format!(
                "Recommended soluble core crop ({act_s}..={act_e}) trims {} N-term and {} C-term disordered/terminal overhang residue(s).",
                crop.trimmed_n_term_residues, crop.trimmed_c_term_residues
            ),
            format!("Crop construct to soluble core ({act_s}..={act_e})."),
        )
    };
    out.push(
        ConstructDiagnosticItemDto::for_chain(
            chain,
            ConstructDiagnosticSeverity::Info,
            ConstructDiagnosticCategory::TopologyAndIntent,
            Some(action_span),
            AuditDiagnosticCode::SolubleCoreCropAvailable,
            msg,
        )
        .with_remediation(rem)
        .with_action(DiagnosticActionKind::CropCore, format!("{act_s}:{act_e}")),
    );
}

pub(super) fn append_chain_disorder_and_gravy_diagnostics(
    chain: &ChainViabilityDto,
    policy: AuditPolicyContext,
    crop_decision: &CropDecision,
    one_d_ctx: OneDDiagnosticsContext,
    is_cropped_slice: bool,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let intent = policy.intent;
    if let CropDecision::Abstained { reason, span } = crop_decision {
        out.push(ConstructDiagnosticItemDto::for_chain(
            chain,
            ConstructDiagnosticSeverity::Skipped,
            ConstructDiagnosticCategory::TopologyAndIntent,
            *span,
            AuditDiagnosticCode::SolubleCoreCropSkipped,
            reason.clone(),
        ));
    }
    if chain.longest_idr >= 50 {
        out.push(build_long_disordered_segment_diagnostic(
            chain,
            intent,
            crop_decision,
            is_cropped_slice,
        ));
    }
    let is_low_complexity_homopolymer =
        append_low_complexity_homopolymer_diagnostic(chain, one_d_ctx, out);
    append_chain_gravy_diagnostic(chain, policy, one_d_ctx, is_low_complexity_homopolymer, out);
    if !is_cropped_slice {
        append_soluble_core_crop_available_diagnostic(chain, intent, crop_decision, out);
    }
}

fn format_buffer_escape_remediation(
    buf: &pvault_core::biophysics::IsoelectricBufferAuditDto,
) -> String {
    let ac = buf
        .recommended_acidic_buffer
        .zip(buf.recommended_acidic_charge);
    let ba = buf
        .recommended_basic_buffer
        .zip(buf.recommended_basic_charge);
    match (ac, ba) {
        (Some((ac_buf, ac_z)), Some((ba_buf, ba_z))) => {
            format!(
                "Shift buffer pH away from pI: {ac_buf} (Z = {ac_z:+.1}) or {ba_buf} (Z = {ba_z:+.1}) with >= 150 mM NaCl."
            )
        }
        (Some((esc_buf, esc_z)), None) | (None, Some((esc_buf, esc_z))) => {
            format!(
                "Shift buffer pH away from pI using {esc_buf} (Z = {esc_z:+.1}) with >= 150 mM NaCl."
            )
        }
        (None, None) => {
            "No standard non-chelating sulfonate buffer in pH 6.0..=8.5 achieves |pH - pI| > 0.50 and |Z| >= 1.50; use high ionic strength (300-500 mM NaCl + 5-10% glycerol) to screen aggregation."
                .to_owned()
        }
    }
}

const MULTIMER_PI_MONOMER_NOTE_SEP: &str = " Monomer note: ";

/// Reflection-symmetric extreme pH 7.40 isoelectric crash threshold (`INV-5`):
/// `|pI - 7.40| <= 0.30` (with `+1e-5` tolerance so IEEE-754 `7.10_f32` and `7.70_f32` classify
/// identically) AND `|Z(pH 7.40)| < 1.0`. Non-finite `(active_pi, net_charge_ph74)` fails closed.
#[inline]
fn is_extreme_ph74_isoelectric_crash(
    buf: &pvault_core::biophysics::IsoelectricBufferAuditDto,
) -> bool {
    if !buf.active_pi.is_finite() || !buf.net_charge_ph74.is_finite() {
        return true;
    }
    (f64::from(buf.active_pi) - 7.40_f64).abs() <= 0.30_f64 + 1e-5
        && f64::from(buf.net_charge_ph74.abs()) < 1.0_f64
}

fn format_ph74_buffer_remediation(
    buf: &pvault_core::biophysics::IsoelectricBufferAuditDto,
    stoichiometry: ComplexStoichiometryKind,
    complex_directive: Option<ComplexBufferDirective>,
) -> String {
    let esc = format_buffer_escape_remediation(buf);
    if stoichiometry.is_multimer() {
        let directive = complex_directive.unwrap_or(ComplexBufferDirective::NoJointSafeWindow);
        format!(
            "{}{MULTIMER_PI_MONOMER_NOTE_SEP}{esc}",
            directive.format_inline_supersede_clause()
        )
    } else {
        esc
    }
}

fn resolve_isoelectric_crash_severity_and_remediation(
    buf: &pvault_core::biophysics::IsoelectricBufferAuditDto,
    stoichiometry: ComplexStoichiometryKind,
    complex_directive: Option<ComplexBufferDirective>,
) -> (ConstructDiagnosticSeverity, String) {
    let rem = format_ph74_buffer_remediation(buf, stoichiometry, complex_directive);
    let sev = if !stoichiometry.is_multimer() && is_extreme_ph74_isoelectric_crash(buf) {
        ConstructDiagnosticSeverity::Warning
    } else {
        ConstructDiagnosticSeverity::Info
    };
    (sev, rem)
}

/// Reconciles already-emitted chain-level multimer `ISOELECTRIC_CRASH_PH74` / `LOW_NET_CHARGE_PH74`
/// cross-references against the evaluated complex [`ComplexBufferDirective`], inlining the
/// concrete co-lysis pH window and eliminating dangling `COMPLEX_BUFFER_PH_PASS` references
/// (`INV-W4B-HOMOMER-BUFFER-4`, `INV-PR3-RW9-INLINE-COLYSIS-PH-6`).
pub(crate) fn reconcile_chain_isoelectric_cross_refs(
    diagnostics: &mut [ConstructDiagnosticItemDto],
    directive: ComplexBufferDirective,
) {
    let inline_clause = directive.format_inline_supersede_clause();
    for diag in diagnostics {
        if diag.chain_id.is_none()
            || !matches!(
                diag.code,
                AuditDiagnosticCode::IsoelectricCrashPh74 | AuditDiagnosticCode::LowNetChargePh74
            )
        {
            continue;
        }
        let Some(ref mut rem) = diag.remediation else {
            continue;
        };
        if let Some((_, monomer_note)) = rem.split_once(MULTIMER_PI_MONOMER_NOTE_SEP) {
            *rem = format!("{inline_clause}{MULTIMER_PI_MONOMER_NOTE_SEP}{monomer_note}");
        }
    }
}

/// Resolves the reflection-symmetric pH 7.40 [`BufferZoneVerdict`] for `buf`, reconciling
/// `buf.in_precipitation_zone` (unrounded 17-knot interpolation) with `buf.buffer_zone_verdict()`
/// (exact `f32` bit-symmetric `|7.40 - pI| <= 0.50` across `6.90_f32` and `7.90_f32`):
/// - Non-finite `(active_pi, net_charge_ph74)` fails closed to `IsoelectricCrash`.
/// - Degenerate empty/default slices (`is_empty_slice() && !in_precipitation_zone`) classify as `Safe`.
/// - On non-empty curves or flagged audits, `BufferZoneVerdict::IsoelectricCrash` takes precedence
///   (preserving `6.90_f32`/`7.90_f32` symmetry), while boundary-rounded `Safe` with
///   `in_precipitation_zone == true` maps to `LowNetChargeOnly` (zero `PASS` contradiction).
#[inline]
fn resolve_reconciled_ph74_verdict(
    buf: &pvault_core::biophysics::IsoelectricBufferAuditDto,
) -> BufferZoneVerdict {
    if !buf.active_pi.is_finite() || !buf.net_charge_ph74.is_finite() {
        return BufferZoneVerdict::IsoelectricCrash;
    }
    if !buf.in_precipitation_zone && buf.is_empty_slice() {
        return BufferZoneVerdict::Safe;
    }
    match buf.buffer_zone_verdict() {
        BufferZoneVerdict::IsoelectricCrash => BufferZoneVerdict::IsoelectricCrash,
        BufferZoneVerdict::LowNetChargeOnly => BufferZoneVerdict::LowNetChargeOnly,
        BufferZoneVerdict::Safe if buf.in_precipitation_zone => BufferZoneVerdict::LowNetChargeOnly,
        BufferZoneVerdict::Safe => BufferZoneVerdict::Safe,
    }
}

/// Formats the canonical near-pI crash reason for an already-classified
/// [`BufferZoneVerdict::IsoelectricCrash`], deriving `near_pi` directly from the verdict so
/// `active_pi == 7.90_f32` matches `6.90_f32` symmetrically.
#[inline]
fn format_isoelectric_crash_reason(z_ph74: f32) -> &'static str {
    let low_z = !z_ph74.is_finite()
        || f64::from(z_ph74.abs()) < pvault_core::biophysics::ISOELECTRIC_CRASH_ABS_Z_FLOOR;
    if low_z {
        "|7.40 - pI| <= 0.50 and |Z| < 1.50 risk aggregation during IMAC/lysis"
    } else {
        "|7.40 - pI| <= 0.50 proximity to isoelectric point risks aggregation during IMAC/lysis"
    }
}

fn append_chain_ph74_buffer_diagnostic(
    chain: &ChainViabilityDto,
    stoichiometry: ComplexStoichiometryKind,
    complex_buffer_directive: Option<ComplexBufferDirective>,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let Some(buf) = chain.buffer_audit.as_ref() else {
        return;
    };
    let cys_note = if buf.non_titratable_cys_masked > 0 {
        format!(
            " ({} non-titratable disulfide/metal Cys masked)",
            buf.non_titratable_cys_masked
        )
    } else {
        String::new()
    };
    match resolve_reconciled_ph74_verdict(buf) {
        BufferZoneVerdict::IsoelectricCrash => {
            let reason = format_isoelectric_crash_reason(buf.net_charge_ph74);
            let (sev, rem) = resolve_isoelectric_crash_severity_and_remediation(
                buf,
                stoichiometry,
                complex_buffer_directive,
            );
            out.push(
                ConstructDiagnosticItemDto::for_chain(
                    chain,
                    sev,
                    ConstructDiagnosticCategory::BufferAndIsoelectric,
                    None,
                    AuditDiagnosticCode::IsoelectricCrashPh74,
                    format!(
                        "Isoelectric precipitation zone at pH 7.40: active pI = {:.2}{cys_note}, net charge Z(pH 7.40) = {:+.2} ({reason}).",
                        buf.active_pi, buf.net_charge_ph74
                    ),
                )
                .with_remediation(rem),
            );
        }
        BufferZoneVerdict::LowNetChargeOnly => {
            let chain_gravy = chain.gravy.unwrap_or(f32::NAN);
            let hydrophilic_soluble = chain
                .protein_sol_score
                .is_some_and(|s| s.is_finite() && s >= DLVO_LOW_CHARGE_HYDROPHILIC_SOL_FLOOR)
                && chain_gravy.is_finite()
                && chain_gravy < DLVO_LOW_CHARGE_HYDROPHILIC_GRAVY_CEILING;
            if hydrophilic_soluble {
                out.push(
                    ConstructDiagnosticItemDto::for_chain(
                        chain,
                        ConstructDiagnosticSeverity::Info,
                        ConstructDiagnosticCategory::BufferAndIsoelectric,
                        None,
                        AuditDiagnosticCode::LowNetChargePh74,
                        format!(
                            "Low net charge at pH 7.40 (Z = {:+.2}, |Z| < 1.50), but active pI = {:.2}{cys_note} clears pH 7.40 by > 0.50 and hydrophilic solubility is high (Protein-Sol = {:.2}, GRAVY = {:+.2}).",
                            buf.net_charge_ph74,
                            buf.active_pi,
                            chain.protein_sol_score.unwrap_or(0.0),
                            chain_gravy,
                        ),
                    )
                    .with_remediation(
                        "Maintain >= 150 mM NaCl in pH 7.40 lysis/SEC buffers (or shift pH away from pI if concentrating above 10 mg/mL).",
                    ),
                );
            } else {
                let rem =
                    format_ph74_buffer_remediation(buf, stoichiometry, complex_buffer_directive);
                out.push(
                    ConstructDiagnosticItemDto::for_chain(
                        chain,
                        ConstructDiagnosticSeverity::Info,
                        ConstructDiagnosticCategory::BufferAndIsoelectric,
                        None,
                        AuditDiagnosticCode::LowNetChargePh74,
                        format!(
                            "Low net charge at pH 7.40: active pI = {:.2}{cys_note} clears pH 7.40 by > 0.50, but net charge Z(pH 7.40) = {:+.2} (|Z| < 1.50 low net electrostatic repulsion; select buffer pH or salt to avoid aggregation during IMAC/lysis).",
                            buf.active_pi, buf.net_charge_ph74
                        ),
                    )
                    .with_remediation(rem),
                );
            }
        }
        BufferZoneVerdict::Safe => {
            out.push(make_chain_pass_diagnostic(
                chain,
                ConstructDiagnosticCategory::BufferAndIsoelectric,
                None,
                AuditDiagnosticCode::BufferSolubilityPh74Pass,
                format!(
                    "Safe pH 7.40 solubility buffer window: Bjellqvist sequence pI = {:.2}{cys_note}, net charge Z(pH 7.40) = {:+.2} (|pH - pI| > 0.50, |Z| >= 1.50).",
                    buf.active_pi, buf.net_charge_ph74
                ),
            ));
        }
    }
}

/// Emits a secondary `Info` `COFACTOR_SMALL_MOLECULE_LIGAND_NOTE` when a non-cropped chain binds
/// BOTH `>= 1` primary cofactor (`ProstheticMetalOrRedox | FoldingEssentialLigand |
/// ReversibleCatalyticSubstrate`) AND `>= 1` 3D-verified `SmallMoleculeLigandOrInhibitor`
/// (the exact complement of `multimer::pairing_and_cofactors::has_only_small_molecule_ligands`,
/// `INV-S3A-RW14-POLISH-9`).
fn append_secondary_small_molecule_ligand_note(
    chain: &ChainViabilityDto,
    is_cropped_slice: bool,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    use pvault_core::types::CofactorClass;

    if is_cropped_slice || chain.cofactors.is_empty() {
        return;
    }
    let has_primary = chain
        .cofactors
        .iter()
        .any(|c| c.cofactor_class != CofactorClass::SmallMoleculeLigandOrInhibitor);
    if !has_primary {
        return;
    }
    let mut verified_ligands: Vec<&str> = Vec::new();
    let mut first_span: Option<ConstructSpan1> = None;
    for cof in &chain.cofactors {
        if cof.cofactor_class == CofactorClass::SmallMoleculeLigandOrInhibitor && cof.verified_3d {
            if first_span.is_none() {
                first_span = cof.binding_span;
            }
            if !verified_ligands.contains(&cof.label.as_str()) {
                verified_ligands.push(cof.label.as_str());
            }
        }
    }
    if verified_ligands.is_empty() {
        return;
    }
    out.push(
        ConstructDiagnosticItemDto::for_chain(
            chain,
            ConstructDiagnosticSeverity::Info,
            ConstructDiagnosticCategory::ChemicalLiability,
            first_span,
            AuditDiagnosticCode::CofactorSmallMoleculeLigandNote,
            format!(
                "Secondary 3D-observed non-cofactor small-molecule ligand / inhibitor(s) bound alongside primary cofactor(s): {}. Pocket residues are protected from surface mutagenesis.",
                verified_ligands.join(", ")
            ),
        )
        .with_remediation(
            "Reference only; non-cofactor small-molecule ligands and synthetic inhibitors bound alongside primary cofactors do NOT require expression-media supplementation.",
        ),
    );
}

pub(super) fn append_chain_buffer_and_chemical_diagnostics(
    input: &ChainDiagnosticsInput<'_>,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    append_chain_ph74_buffer_diagnostic(
        input.chain,
        input.stoichiometry,
        input.one_d_ctx.complex_buffer_directive,
        out,
    );

    append_cytosolic_protein_sol_diagnostics(
        input.chain,
        input.policy,
        input.biology.topology,
        input.crop_decision,
        input.one_d_ctx.protein_sol_outcome,
        out,
    );
    append_poly_gln_amyloid_diagnostic(
        input.chain,
        input.policy,
        input.one_d_ctx.poly_gln_amyloid_span,
        out,
    );
    append_secondary_small_molecule_ligand_note(input.chain, input.is_cropped_slice, out);
    append_secreted_nglyc_diagnostics(
        input.chain,
        input.policy,
        input.biology.topology,
        input.raw_membrane_n_term_topology,
        input.nglyc_sites,
        out,
    );
}

fn append_poly_gln_amyloid_diagnostic(
    chain: &ChainViabilityDto,
    policy: AuditPolicyContext,
    poly_gln_span: Option<ConstructSpan1>,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let Some(span) = poly_gln_span else {
        return;
    };
    let run_len = span.len_u16();
    let rem = match (policy.intent, policy.effective_host) {
        (ConstructCompartmentIntent::Cytosolic, EffectiveExpressionHost::EColi) => {
            "Truncate or interrupt the poly-Q tract below 36 residues, or express fused to an N-terminal solubilizing chaperone (His6-MBP / His6-SUMO) for biochemical assays."
        }
        (ConstructCompartmentIntent::Secreted, EffectiveExpressionHost::EColi) => {
            "Truncate or interrupt the poly-Q tract below 36 residues, or fuse to a periplasmic solubility carrier (MBP / DsbC periplasmic fusion) for biochemical assays."
        }
        _ => {
            "Truncate or interrupt the poly-Q tract below 36 residues, or express fused to a host-compatible solubility carrier (e.g., GFP/HaloTag or GST fusion) for biochemical assays."
        }
    };
    out.push(
        ConstructDiagnosticItemDto::for_chain(
            chain,
            ConstructDiagnosticSeverity::Warning,
            ConstructDiagnosticCategory::ChemicalLiability,
            Some(span),
            AuditDiagnosticCode::PolyGlnAmyloidRisk,
            format!(
                "Amyloidogenic poly-glutamine tract detected ({run_len} consecutive Gln at aa {}..={} >= {} aa pathological polar-zipper threshold, Perutz et al. 1994); extreme beta-sheet fibrillization and inclusion-body aggregation risk.",
                span.start_1based(),
                span.end_1based(),
                pvault_core::biophysics::POLY_GLN_AMYLOID_THRESHOLD_AA,
            ),
        )
        .with_remediation(rem),
    );
}

fn cytosolic_protein_sol_skip_reason(
    chain: &ChainViabilityDto,
    policy: AuditPolicyContext,
    topology: ChainTopologyClass,
    crop_decision: &CropDecision,
    protein_sol_outcome: Option<pvault_core::biophysics::ProteinSolEvalOutcome>,
) -> Option<String> {
    use pvault_core::biophysics::{
        PROTEIN_SOL_MIN_RESIDUES, ProteinSolEvalOutcome, SEG_APPLICABILITY_MIN_ENTROPY_BITS,
    };

    let intent = policy.intent;
    if intent != ConstructCompartmentIntent::Cytosolic {
        return Some(format!(
            "Expression intent is '{}' (not Cytosolic); E. coli cell-free Protein-Sol (Hebditch et al., 2017) solubility prediction skipped.",
            intent.as_str()
        ));
    }
    if !policy.effective_host.is_ecoli() {
        return Some(format!(
            "Expression host is '{}' (not E. coli); E. coli cell-free Protein-Sol (Hebditch et al., 2017; Niwa et al., 2009 eSOL) solubility prediction skipped because the model is calibrated strictly for E. coli cytoplasm.",
            policy.effective_host.display_label()
        ));
    }
    // INV-PR3-RW15-CYTOSOLIC-MEMBRANE-RECONCILE-7: outer-membrane β-barrels and constructs with
    // active transmembrane helix spans are strictly outside E. coli cytosolic Protein-Sol's soluble
    // globular applicability domain.
    if topology.is_outer_membrane_beta_barrel() {
        return Some(
            "Outer-membrane β-barrel topology is outside the E. coli soluble cytoplasmic applicability domain of Protein-Sol (Hebditch et al., 2017); cytosolic solubility scoring skipped."
                .to_owned(),
        );
    }
    match protein_sol_outcome {
        Some(ProteinSolEvalOutcome::SkippedLowComplexity {
            shannon_entropy_bits,
        }) => {
            return Some(format!(
                "Extreme low-complexity/homopolymer composition (Wootton–Federhen 20-AA Shannon entropy H = {shannon_entropy_bits:.2} bits < {SEG_APPLICABILITY_MIN_ENTROPY_BITS:.2} bits applicability floor); E. coli globular Protein-Sol (Hebditch et al., 2017) solubility prediction skipped."
            ));
        }
        Some(ProteinSolEvalOutcome::SkippedTooShort { canonical_len }) => {
            return Some(format!(
                "Mature polypeptide canonical length ({canonical_len} aa) is below the Protein-Sol minimum ({PROTEIN_SOL_MIN_RESIDUES} aa); cytosolic expression solubility prediction skipped."
            ));
        }
        None | Some(ProteinSolEvalOutcome::Scored(_)) => {}
    }
    if let Some(crop) = chain.soluble_core_crop.as_ref()
        && is_unpartitionable_multipass_tm_in_cytosolic(
            intent,
            chain.tm_helices,
            crop,
            crop_decision,
        )
    {
        return Some(format!(
            "Multi-pass integral membrane topology ({} α-helical TM spans) is outside the E. coli soluble cytoplasmic applicability domain of Protein-Sol (Hebditch et al., 2017); cytosolic solubility scoring skipped.",
            chain.tm_helices
        ));
    }
    if chain.tm_helices >= 1 {
        return Some(format!(
            "Transmembrane topology ({} α-helical TM span(s) present on this slice) is outside the E. coli soluble cytoplasmic applicability domain of Protein-Sol (Hebditch et al., 2017); cytosolic solubility scoring skipped.",
            chain.tm_helices
        ));
    }
    if chain.protein_sol_score.is_some() {
        return None;
    }
    Some(format!(
        "Mature polypeptide length ({} aa) is below the Protein-Sol minimum ({PROTEIN_SOL_MIN_RESIDUES} aa); cytosolic expression solubility prediction skipped.",
        chain
            .cleavage_profile
            .as_ref()
            .map_or(0, |cp| cp.mature_len)
    ))
}

fn append_cytosolic_protein_sol_diagnostics(
    chain: &ChainViabilityDto,
    policy: AuditPolicyContext,
    topology: ChainTopologyClass,
    crop_decision: &CropDecision,
    protein_sol_outcome: Option<pvault_core::biophysics::ProteinSolEvalOutcome>,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    use pvault_core::biophysics::{PROTEIN_SOL_LOW_THRESHOLD, PROTEIN_SOL_POP_AVG_SCALED};

    let cat = ConstructDiagnosticCategory::BufferAndIsoelectric;
    if let Some(skip_msg) = cytosolic_protein_sol_skip_reason(
        chain,
        policy,
        topology,
        crop_decision,
        protein_sol_outcome,
    ) {
        out.push(ConstructDiagnosticItemDto::for_chain(
            chain,
            ConstructDiagnosticSeverity::Skipped,
            cat,
            None,
            AuditDiagnosticCode::CytosolicExpressionSolubilitySkipped,
            skip_msg,
        ));
        return;
    }
    let Some(score) = chain.protein_sol_score else {
        return;
    };

    let mature_span = chain
        .cleavage_profile
        .as_ref()
        .and_then(|cp| cp.mature_span);
    let attached_enhancer = chain
        .cleavage_profile
        .as_ref()
        .and_then(pvault_core::biophysics::CleavageMatureProfileDto::attached_solubility_enhancer);
    if score < PROTEIN_SOL_LOW_THRESHOLD {
        let (severity, msg, rem) = if let Some(enhancer) = attached_enhancer {
            (
                ConstructDiagnosticSeverity::Info,
                format!(
                    "Low predicted E. coli cytosolic solubility for mature cargo: Protein-Sol scaled score = {score:.3} (< {PROTEIN_SOL_LOW_THRESHOLD:.2}; E. coli population average = {PROTEIN_SOL_POP_AVG_SCALED:.2}). Solubility-enhancing fusion partner ({enhancer}) is attached to mitigate inclusion-body formation during expression."
                ),
                format!(
                    "Watch for post-cleavage precipitation once protease removes {enhancer}: keep the carrier attached during functional assays if possible, or screen cleavage buffers/pH/additives (150–300 mM NaCl, 5–10% glycerol, 16–18 °C) before tag removal."
                ),
            )
        } else {
            (
                ConstructDiagnosticSeverity::Warning,
                format!(
                    "Low predicted E. coli cytosolic solubility: Protein-Sol scaled score = {score:.3} (< {PROTEIN_SOL_LOW_THRESHOLD:.2}; E. coli population average = {PROTEIN_SOL_POP_AVG_SCALED:.2})."
                ),
                "Fuse to an N-terminal solubility enhancer (His6-MBP, His6-SUMO, or His6-Trx) and express at 16–18 °C (or screen soluble orthologs)."
                    .to_owned(),
            )
        };
        out.push(
            ConstructDiagnosticItemDto::for_chain(
                chain,
                severity,
                cat,
                mature_span,
                AuditDiagnosticCode::CytosolicExpressionSolubilityLow,
                msg,
            )
            .with_remediation(rem),
        );
    } else if score < PROTEIN_SOL_POP_AVG_SCALED {
        let rem = if let Some(enhancer) = attached_enhancer {
            format!(
                "Solubility-enhancing fusion partner ({enhancer}) is already attached; standard 18 °C expression is viable—monitor for post-cleavage precipitation after protease removes {enhancer}."
            )
        } else {
            "Standard E. coli expression is viable; consider 18 °C induction or a cleavable His6-SUMO tag if inclusion bodies occur."
                .to_owned()
        };
        out.push(
            ConstructDiagnosticItemDto::for_chain(
                chain,
                ConstructDiagnosticSeverity::Info,
                cat,
                mature_span,
                AuditDiagnosticCode::CytosolicExpressionSolubilityModerate,
                format!(
                    "Moderate predicted E. coli cytosolic solubility: Protein-Sol scaled score = {score:.3} ({PROTEIN_SOL_LOW_THRESHOLD:.2}..<{PROTEIN_SOL_POP_AVG_SCALED:.2}; E. coli population average = {PROTEIN_SOL_POP_AVG_SCALED:.2})."
                ),
            )
            .with_remediation(rem),
        );
    } else {
        out.push(make_chain_pass_diagnostic(
            chain,
            cat,
            mature_span,
            AuditDiagnosticCode::CytosolicExpressionSolubilityPass,
            format!(
                "Favorable predicted E. coli cytosolic solubility: Protein-Sol scaled score = {score:.3} (>= {PROTEIN_SOL_POP_AVG_SCALED:.2} E. coli population average)."
            ),
        ));
    }
}

/// Emits either a strictly 3D-overhang-corroborated organelle targeting / GPI-anchor maturation
/// advisory (`AuditDiagnosticCode::OrganelleTargetingSignalDetected`) or an explicit
/// `INV-SCI-EXTERNAL-ORACLE-1` `Skipped` abstention record when no qualifying experimental 3D
/// mature-structure reference is present (`INV-4`).
pub(super) fn append_chain_organelle_targeting_diagnostic(
    chain: &ChainViabilityDto,
    policy: AuditPolicyContext,
    outcome: OrganelleTargetingOutcome,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let cat = ConstructDiagnosticCategory::TopologyAndIntent;
    match outcome {
        OrganelleTargetingOutcome::NotApplicable | OrganelleTargetingOutcome::NoneDetected => {}
        OrganelleTargetingOutcome::Skipped(
            OrganelleTargetingAbstention::NoExperimental3dReference,
        ) => {
            out.push(ConstructDiagnosticItemDto::for_chain(
                chain,
                ConstructDiagnosticSeverity::Skipped,
                cat,
                None,
                AuditDiagnosticCode::OrganelleTargetingSignalDetected,
                "Organelle/GPI overhang check skipped: no experimental PDB 3D reference (>=80% id, >=40 aa).".to_owned(),
            ));
        }
        OrganelleTargetingOutcome::Detected {
            kind,
            overhang_span,
            mature_boundary_1based,
            template_pct_id,
        } => {
            let s = overhang_span.start_1based();
            let e = overhang_span.end_1based();
            let len = overhang_span.len_u16();
            let bound = mature_boundary_1based.get();
            let (severity, msg, rem) = match kind {
                OrganelleTargetingKind::MitochondrialTargetingSequence => (
                    ConstructDiagnosticSeverity::Warning,
                    format!(
                        "3D-overhang-corroborated N-terminal {} detected at aa {s}..={e} ({len} aa upstream of mature experimental PDB start at residue {bound}, {template_pct_id}% identity); uncleaved amphipathic Arg-rich MTS peptides are not processed in recombinant expression and degrade yield/solubility.",
                        kind.display_label()
                    ),
                    format!(
                        "Truncate the N-terminal mitochondrial targeting sequence (aa {s}..={e}) and initiate expression at mature residue {bound} (prepend initiator Met for cytosolic expression) to match the processed mature 3D fold."
                    ),
                ),
                OrganelleTargetingKind::ChloroplastTransitPeptide => (
                    ConstructDiagnosticSeverity::Warning,
                    format!(
                        "3D-overhang-corroborated N-terminal {} detected at aa {s}..={e} ({len} aa upstream of mature experimental PDB start at residue {bound}, {template_pct_id}% identity); uncleaved Ser/Thr-rich basic CTP transit peptides are not processed in recombinant expression.",
                        kind.display_label()
                    ),
                    format!(
                        "Truncate the N-terminal chloroplast transit peptide (aa {s}..={e}) and initiate expression at mature residue {bound} (prepend initiator Met for cytosolic expression) to match the processed mature 3D fold."
                    ),
                ),
                OrganelleTargetingKind::GpiAnchorPropeptide => {
                    if policy.intent == ConstructCompartmentIntent::Membrane {
                        (
                            ConstructDiagnosticSeverity::Info,
                            format!(
                                "3D-overhang-corroborated {} detected at aa {s}..={e} ({len} aa downstream of mature experimental PDB C-terminus at residue {bound}, {template_pct_id}% identity); eukaryotic GPI transamidase cleaves at the ω-site and attaches a plasma-membrane lipid anchor.",
                                kind.display_label()
                            ),
                            format!(
                                "Retain the C-terminal GPI-anchor propeptide (aa {s}..={e}) if native eukaryotic plasma-membrane GPI tethering is intended; otherwise truncate at mature residue {bound} to produce a soluble ectodomain."
                            ),
                        )
                    } else {
                        (
                            ConstructDiagnosticSeverity::Warning,
                            format!(
                                "3D-overhang-corroborated {} detected at aa {s}..={e} ({len} aa downstream of mature experimental PDB C-terminus at residue {bound}, {template_pct_id}% identity); retained C-terminal hydrophobic GPI propeptides tether secreted proteins to the membrane or drive aggregation in soluble expression.",
                                kind.display_label()
                            ),
                            format!(
                                "Truncate the C-terminal GPI-anchor propeptide (aa {s}..={e}) at mature residue {bound} to express a soluble mature ectodomain without hydrophobic membrane-anchor tethering."
                            ),
                        )
                    }
                }
            };
            out.push(
                ConstructDiagnosticItemDto::for_chain(
                    chain,
                    severity,
                    cat,
                    Some(overhang_span),
                    AuditDiagnosticCode::OrganelleTargetingSignalDetected,
                    msg,
                )
                .with_remediation(rem),
            );
        }
    }
}

fn append_fc_n297_only_nglyc_diagnostic(
    chain: &ChainViabilityDto,
    fc_sites: &[&ClassifiedNglycSite],
    intent_label: &str,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let Some(&first_fc) = fc_sites.first() else {
        return;
    };
    let first_span = first_fc.span;
    let best_site = fc_sites
        .iter()
        .copied()
        .max_by(|a, b| {
            a.posterior
                .p_glycosylated
                .total_cmp(&b.posterior.p_glycosylated)
                .then_with(|| b.span.start_1based().cmp(&a.span.start_1based()))
        })
        .unwrap_or(first_fc);
    let nglyc_ev = pvault_core::biophysics::project_nglyc_diagnostic_evidence(&best_site.posterior);
    out.push(
        ConstructDiagnosticItemDto::for_chain(
            chain,
            ConstructDiagnosticSeverity::Info,
            ConstructDiagnosticCategory::ChemicalLiability,
            Some(first_span),
            AuditDiagnosticCode::SecretedNGlycosylation,
            format!(
                "Conserved IgG Fc CH2 N297 N-linked glycosylation sequon active under {intent_label} expression intent ({}..={}): this canonical CH2 glycan stabilizes Fc domain conformation and governs FcγR/C1q effector function (Edelman 1969; Krapp et al., 2003; Jefferis 2009).",
                first_span.start_1based(),
                first_span.end_1based(),
            ),
        )
        .with_remediation(
            "Retain the conserved IgG Fc CH2 N297 sequon for standard mammalian expression and native Fc stability/effector function; mutate (N297A/N297Q/N297G) or use GnTI-/EndoH enzymatic deglycosylation only if an aglycosylated effector-silent Fc or crystallography-grade glycan homogeneity is explicitly desired.",
        )
        .with_calibrated_evidence(nglyc_ev),
    );
}

struct NglycDiagnosticEmitCtx<'a> {
    fab_var_sites: &'a [&'a ClassifiedNglycSite],
    standard_sites: &'a [&'a ClassifiedNglycSite],
    fc_n297_sites: &'a [&'a ClassifiedNglycSite],
    sequon_desc: &'a str,
    intent: ConstructCompartmentIntent,
    remediation: &'a str,
}

fn format_nglyc_message_and_remediation(
    ctx: &NglycDiagnosticEmitCtx<'_>,
    active_sites: &[&ClassifiedNglycSite],
    first_span: ConstructSpan1,
    is_fab_warning: bool,
) -> (String, String) {
    let high_cnt = active_sites
        .iter()
        .filter(|s| s.tier == NglycOccupancyTier::HighOccupancy)
        .count();
    let reduced_cnt = active_sites
        .iter()
        .filter(|s| s.tier == NglycOccupancyTier::ReducedOccupancy)
        .count();
    let tier_note = if reduced_cnt > 0 {
        format!(" [{high_cnt} high-occupancy, {reduced_cnt} reduced-occupancy OST tier]")
    } else {
        String::new()
    };
    let fc_note = if let Some(&fc) = ctx.fc_n297_sites.first() {
        format!(
            " (plus conserved IgG Fc CH2 N297 at {}..={}, which stabilizes CH2 and governs FcγR/C1q effector function)",
            fc.span.start_1based(),
            fc.span.end_1based(),
        )
    } else {
        String::new()
    };
    let intent_label = match ctx.intent {
        ConstructCompartmentIntent::Secreted => "Secreted",
        ConstructCompartmentIntent::Membrane => "Membrane",
        ConstructCompartmentIntent::Cytosolic => "Cytosolic",
    };
    let message = if is_fab_warning {
        let extra_std_note = if ctx.standard_sites.is_empty() {
            String::new()
        } else {
            format!(
                " plus {} non-variable-domain sequon(s)",
                ctx.standard_sites.len()
            )
        };
        format!(
            "{} Ig Fab variable-domain {} active under {intent_label} expression intent (first Fab variable sequon at {}..={}){extra_std_note}{tier_note}{fc_note}; Fab variable-domain N-glycans can sterically occlude antigen binding or introduce charge/mass heterogeneity.",
            ctx.fab_var_sites.len(),
            ctx.sequon_desc,
            first_span.start_1based(),
            first_span.end_1based(),
        )
    } else {
        format!(
            "{} {} PTM inventory site(s) active under {intent_label} expression intent (first at {}..={}){tier_note}{fc_note}.",
            active_sites.len(),
            ctx.sequon_desc,
            first_span.start_1based(),
            first_span.end_1based(),
        )
    };
    let base_rem = if is_fab_warning {
        "Audit whether Fab variable-domain N-glycosylation occludes the paratope or causes lot heterogeneity; mutate the variable-domain sequon (N->Q or S/T->A) if aglycosylated Fab binding homogeneity is required."
    } else {
        ctx.remediation
    };
    let combined_rem = if ctx.fc_n297_sites.is_empty() {
        base_rem.to_owned()
    } else {
        format!(
            "{base_rem} Retain the conserved IgG Fc CH2 N297 site for native Fc stability and effector function unless an aglycosylated effector-silent Fc (N297A/N297Q/N297G) is explicitly desired."
        )
    };
    (message, combined_rem)
}

fn append_standard_or_fab_nglyc_diagnostic(
    chain: &ChainViabilityDto,
    ctx: &NglycDiagnosticEmitCtx<'_>,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let is_fab_warning =
        ctx.intent == ConstructCompartmentIntent::Secreted && !ctx.fab_var_sites.is_empty();
    let active_sites: Vec<&ClassifiedNglycSite> = ctx
        .fab_var_sites
        .iter()
        .chain(ctx.standard_sites.iter())
        .copied()
        .collect();
    let Some(&first_site) = active_sites.first() else {
        return;
    };
    let first_span = first_site.span;
    let severity = if is_fab_warning {
        ConstructDiagnosticSeverity::Warning
    } else {
        ConstructDiagnosticSeverity::Info
    };
    let (message, combined_rem) =
        format_nglyc_message_and_remediation(ctx, &active_sites, first_span, is_fab_warning);
    let best_pool = if is_fab_warning {
        ctx.fab_var_sites
    } else {
        active_sites.as_slice()
    };
    let best_nglyc_site = best_pool
        .iter()
        .copied()
        .max_by(|a, b| {
            a.posterior
                .p_glycosylated
                .total_cmp(&b.posterior.p_glycosylated)
                .then_with(|| b.span.start_1based().cmp(&a.span.start_1based()))
        })
        .unwrap_or(first_site);
    let nglyc_ev =
        pvault_core::biophysics::project_nglyc_diagnostic_evidence(&best_nglyc_site.posterior);
    out.push(
        ConstructDiagnosticItemDto::for_chain(
            chain,
            severity,
            ConstructDiagnosticCategory::ChemicalLiability,
            Some(first_span),
            AuditDiagnosticCode::SecretedNGlycosylation,
            message,
        )
        .with_remediation(combined_rem)
        .with_calibrated_evidence(nglyc_ev),
    );
}

fn append_active_nglyc_outcome(
    chain: &ChainViabilityDto,
    nglyc_sites: &[ClassifiedNglycSite],
    tm_gated: bool,
    intent: ConstructCompartmentIntent,
    remediation: &str,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    use pvault_core::biophysics::BayesianDecisionTier;

    let intent_label = match intent {
        ConstructCompartmentIntent::Secreted => "Secreted",
        ConstructCompartmentIntent::Membrane => "Membrane",
        ConstructCompartmentIntent::Cytosolic => "Cytosolic",
    };
    let sequon_desc = if tm_gated {
        "lumenal/extracellular N-linked glycosylation sequon(s) (N-{P}-[ST]-{P}, >= 14 aa N-flank / >= 12 aa C-flank from TM boundaries)"
    } else {
        "N-linked glycosylation sequon(s) (N-{P}-[ST]-{P})"
    };
    let confident_lumenal: Vec<&ClassifiedNglycSite> = nglyc_sites
        .iter()
        .filter(|s| s.loop_sidedness_tier == BayesianDecisionTier::ConfidentPositive)
        .collect();
    if !confident_lumenal.is_empty() {
        let mut fc_n297_sites: Vec<&ClassifiedNglycSite> = Vec::new();
        let mut fab_var_sites: Vec<&ClassifiedNglycSite> = Vec::new();
        let mut standard_sites: Vec<&ClassifiedNglycSite> = Vec::new();
        for &site in &confident_lumenal {
            match site.role {
                NglycSiteRole::ConservedIgGFcCh2N297 => fc_n297_sites.push(site),
                NglycSiteRole::IgFabVariableDomain => fab_var_sites.push(site),
                NglycSiteRole::Standard => standard_sites.push(site),
            }
        }
        if fab_var_sites.is_empty() && standard_sites.is_empty() {
            append_fc_n297_only_nglyc_diagnostic(chain, &fc_n297_sites, intent_label, out);
        } else {
            append_standard_or_fab_nglyc_diagnostic(
                chain,
                &NglycDiagnosticEmitCtx {
                    fab_var_sites: &fab_var_sites,
                    standard_sites: &standard_sites,
                    fc_n297_sites: &fc_n297_sites,
                    sequon_desc,
                    intent,
                    remediation,
                },
                out,
            );
        }
    } else if nglyc_sites
        .iter()
        .any(|s| s.loop_sidedness_tier == BayesianDecisionTier::AmbiguousAbstain)
    {
        out.push(ConstructDiagnosticItemDto::for_chain(
            chain,
            ConstructDiagnosticSeverity::Skipped,
            ConstructDiagnosticCategory::ChemicalLiability,
            None,
            AuditDiagnosticCode::SecretedNglycSkipped,
            format!(
                "Transmembrane N-linked glycosylation loop sidedness lies in the Chow abstention band (0.20 < P_lumenal < 0.80) under {intent_label} intent; abstaining from lumenal vs. cytosolic sequon assignment ({} TM-cleared N-X-[S/T] motif(s)).",
                nglyc_sites.len()
            ),
        ));
    } else {
        let pass_desc = if tm_gated {
            format!(
                "0 lumenal/extracellular N-linked glycosylation sequons (N-{{P}}-[ST]-{{P}}, >= 14 aa N-flank / >= 12 aa C-flank from TM boundaries) detected under {intent_label} expression intent."
            )
        } else {
            format!(
                "0 N-linked glycosylation sequons (N-{{P}}-[ST]-{{P}}) detected under {intent_label} expression intent."
            )
        };
        out.push(make_chain_pass_diagnostic(
            chain,
            ConstructDiagnosticCategory::ChemicalLiability,
            None,
            AuditDiagnosticCode::SecretedNglycPass,
            pass_desc,
        ));
    }
}

fn secreted_nglyc_remediation(
    intent: ConstructCompartmentIntent,
    host: EffectiveExpressionHost,
) -> &'static str {
    match (intent, host) {
        (_, EffectiveExpressionHost::Yeast) => {
            "Yeast (P. pastoris / S. cerevisiae) hyper-mannosylates accessible N-X-[S/T] sequons with heterogeneous high-mannose N-glycans; mutate Asn->Gln, treat with EndoH, or express in glycoengineered yeast strains if uniform glycosylation is required."
        }
        (_, EffectiveExpressionHost::Insect) => {
            "Insect (Sf9 / High Five baculovirus) adds paucimannose N-glycans at accessible N-X-[S/T] sequons; treat with EndoH/PNGaseF or mutate Asn->Gln if glycan heterogeneity impedes crystallization."
        }
        (ConstructCompartmentIntent::Membrane, _) => {
            "Treat with EndoH/PNGaseF, express in GnTI- (HEK293S) cells, or mutate exposed Asn->Gln if glycan heterogeneity impedes structural characterization."
        }
        _ => {
            "Treat with EndoH/PNGaseF or mutate Asn->Gln if glycan heterogeneity impedes crystallization."
        }
    }
}

fn push_secreted_nglyc_skipped(
    chain: &ChainViabilityDto,
    message: String,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    out.push(ConstructDiagnosticItemDto::for_chain(
        chain,
        ConstructDiagnosticSeverity::Skipped,
        ConstructDiagnosticCategory::ChemicalLiability,
        None,
        AuditDiagnosticCode::SecretedNglycSkipped,
        message,
    ));
}

fn append_secreted_nglyc_diagnostics(
    chain: &ChainViabilityDto,
    policy: AuditPolicyContext,
    topology: crate::chain_eval::ChainTopologyClass,
    raw_membrane_n_term_topology: MembraneNTermTopology,
    nglyc_sites: &[ClassifiedNglycSite],
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    use pvault_core::biophysics::BayesianDecisionTier;

    let intent = policy.intent;
    let is_secreted_or_membrane = matches!(
        intent,
        ConstructCompartmentIntent::Secreted | ConstructCompartmentIntent::Membrane
    );
    if !policy.effective_host.has_eukaryotic_er_ost() && is_secreted_or_membrane {
        push_secreted_nglyc_skipped(
            chain,
            format!(
                "Expression host is 'E. coli' under '{}' intent; eukaryotic ER/Golgi OST N-linked glycosylation sequon check skipped (E. coli lacks eukaryotic ER oligosaccharyltransferase; {} N-X-[S/T] motif(s) are not glycosylated in bacterial periplasm or membranes).",
                intent.as_str(),
                nglyc_sites.len()
            ),
            out,
        );
        return;
    }

    if topology.is_outer_membrane_beta_barrel() && is_secreted_or_membrane {
        push_secreted_nglyc_skipped(
            chain,
            format!(
                "Outer-membrane bacterial β-barrel topology detected (Wimley 2003; PF01389/CL0193/outer_membrane); eukaryotic ER/Golgi N-linked glycosylation sequon check skipped ({} N-X-[S/T] motif(s) inactive in Gram-negative outer membranes).",
                nglyc_sites.len()
            ),
            out,
        );
        return;
    }

    let has_confident_lumenal_site = nglyc_sites
        .iter()
        .any(|s| s.loop_sidedness_tier == BayesianDecisionTier::ConfidentPositive);
    match intent {
        ConstructCompartmentIntent::Secreted => {
            if !has_confident_lumenal_site
                && chain.tm_helices > 0
                && raw_membrane_n_term_topology == MembraneNTermTopology::Indeterminate
            {
                push_secreted_nglyc_skipped(
                    chain,
                    format!(
                        "Transmembrane N-linked glycosylation orientation is indeterminate under Secreted intent (equal K+R positive-inside counts without signal peptide); abstaining from lumenal vs. cytosolic sequon assignment ({} TM-cleared N-X-[S/T] motif(s)).",
                        nglyc_sites.len()
                    ),
                    out,
                );
            } else {
                append_active_nglyc_outcome(
                    chain,
                    nglyc_sites,
                    chain.tm_helices > 0,
                    intent,
                    secreted_nglyc_remediation(intent, policy.effective_host),
                    out,
                );
            }
        }
        ConstructCompartmentIntent::Membrane => {
            if chain.tm_helices == 0
                || (!has_confident_lumenal_site
                    && raw_membrane_n_term_topology == MembraneNTermTopology::Indeterminate)
            {
                push_secreted_nglyc_skipped(
                    chain,
                    format!(
                        "Membrane N-linked glycosylation orientation is indeterminate (equal K+R positive-inside counts or 0 TM helices without signal peptide); abstaining from lumenal vs. cytosolic sequon assignment ({} TM-cleared N-X-[S/T] motif(s)).",
                        nglyc_sites.len()
                    ),
                    out,
                );
            } else {
                append_active_nglyc_outcome(
                    chain,
                    nglyc_sites,
                    true,
                    intent,
                    secreted_nglyc_remediation(intent, policy.effective_host),
                    out,
                );
            }
        }
        ConstructCompartmentIntent::Cytosolic => {
            push_secreted_nglyc_skipped(
                chain,
                format!(
                    "Expression intent is '{}' (not Secreted/Membrane); eukaryotic ER/Golgi N-linked glycosylation sequon check skipped ({} N-X-[S/T] motif(s) inactive).",
                    intent.as_str(),
                    nglyc_sites.len()
                ),
                out,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{LowComplexityEntropyEvidence, test_stub_chain};
    use super::*;
    use crate::chain_eval::{
        ChainAuditExecutionMode, ChainBiologyClass, ChainTopologyClass, ResolvedSignalPeptide,
    };

    #[test]
    fn pyrrolysine_diagnostic_emits_uag_amber_recoding_note() {
        let chain = test_stub_chain(1, "MtmB", 100);
        let mut out = Vec::new();
        let pos = [ConstructPos1::new(42).expect("42")];
        append_chain_pyrrolysine_diagnostic(&chain, &pos, &mut out);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].code, AuditDiagnosticCode::PyrrolysineUagRecodingRisk);
        assert!(
            out[0].message.contains("pyrrolysine (O)")
                && out[0].message.contains("UAG")
                && out[0]
                    .remediation
                    .as_deref()
                    .is_some_and(|r| r.contains("pylT") && r.contains("pylS")),
            "Unexpected pyrrolysine diagnostic: {:?}",
            out[0]
        );
    }

    #[test]
    fn omp_beta_barrel_exempts_eukaryotic_er_nglyc_under_membrane_and_secreted() {
        let chain = test_stub_chain(1, "OmpF", 362);
        for intent in [
            ConstructCompartmentIntent::Membrane,
            ConstructCompartmentIntent::Secreted,
        ] {
            let mut out = Vec::new();
            append_secreted_nglyc_diagnostics(
                &chain,
                AuditPolicyContext::new(
                    intent,
                    pvault_core::biophysics::ExpressionHost::Auto,
                    false,
                    false,
                ),
                ChainTopologyClass::OuterMembraneBetaBarrel,
                MembraneNTermTopology::Indeterminate,
                &[],
                &mut out,
            );
            assert_eq!(out.len(), 1);
            assert_eq!(out[0].code, AuditDiagnosticCode::SecretedNglycSkipped);
            assert_eq!(out[0].severity, ConstructDiagnosticSeverity::Skipped);
            assert!(
                out[0]
                    .message
                    .to_ascii_lowercase()
                    .contains("outer-membrane")
                    && out[0].message.contains("β-barrel"),
                "Expected OMP β-barrel exemption copy: {}",
                out[0].message
            );
        }
    }

    fn run_boundary_cap_diag(
        chain: &ChainViabilityDto,
        intent: ConstructCompartmentIntent,
        ctx: OneDDiagnosticsContext,
    ) -> Vec<ConstructDiagnosticItemDto> {
        let biology = ChainBiologyClass {
            topology: ChainTopologyClass::Globular,
            signal_peptide: ResolvedSignalPeptide::None,
            ig_class: crate::chain_eval::IgBiologyClass::None,
        };
        let term_arch = TerminalArchitecture::from_chain(
            chain,
            AuditPolicyContext::new(
                intent,
                pvault_core::biophysics::ExpressionHost::Auto,
                false,
                false,
            ),
            ChainAuditExecutionMode::FullProtein,
            biology.topology,
            biology.signal_peptide,
            false,
            false,
        );
        let mut out = Vec::new();
        append_chain_boundary_cap_diagnostic(chain, &term_arch, biology, ctx, &mut out);
        out
    }

    #[test]
    fn low_complexity_homopolymer_abstains_from_terminal_boundary_cap() {
        let mut chain = test_stub_chain(1, "MC50", 51);
        chain.cys_count = 50;
        let helix_cut_seq = format!("{}{}", "A".repeat(20), "GDKAEQSKDG".repeat(4));
        let overhang_res: Vec<pvault_core::types::Residue> = helix_cut_seq
            .bytes()
            .map(|b| pvault_core::types::Residue::from_ascii(b).expect("aa"))
            .collect();
        let poly = pvault_core::types::PolypeptideSlice::full_length(&overhang_res);
        let cap_dto = pvault_core::biophysics::evaluate_terminal_boundary_caps(poly, 10, 60);
        assert!(cap_dto.hydrophobic_overhang || cap_dto.cuts_structured_element);
        let mut crop_dto = pvault_core::biophysics::compute_soluble_core_crop(poly);
        crop_dto.crop_applied = false;
        chain.cleavage_profile = Some(pvault_core::biophysics::CleavageMatureProfileDto::default());
        chain.soluble_core_crop = Some(crop_dto);
        chain.boundary_cap_audit = Some(cap_dto);

        let exact_ctx = OneDDiagnosticsContext {
            protein_sol_outcome: Some(
                pvault_core::biophysics::ProteinSolEvalOutcome::SkippedLowComplexity {
                    shannon_entropy_bits: 0.21,
                },
            ),
            ..OneDDiagnosticsContext::default()
        };
        let out_exact =
            run_boundary_cap_diag(&chain, ConstructCompartmentIntent::Cytosolic, exact_ctx);
        assert_eq!(out_exact.len(), 1);
        assert_eq!(
            out_exact[0].code,
            AuditDiagnosticCode::TerminalBoundaryCapSkipped
        );
        assert!(out_exact[0].message.contains("0.21 bits"));

        // Non-Cytosolic Cys homopolymer bound (H < 0.50 without fabricated numeric H)
        let out_bound = run_boundary_cap_diag(
            &chain,
            ConstructCompartmentIntent::Secreted,
            OneDDiagnosticsContext::default(),
        );
        assert_eq!(out_bound.len(), 1);
        assert_eq!(
            out_bound[0].code,
            AuditDiagnosticCode::TerminalBoundaryCapSkipped
        );
        assert!(out_bound[0].message.contains("H < 0.50 bits"));
        assert_eq!(
            LowComplexityEntropyEvidence::resolve(&chain, OneDDiagnosticsContext::default()),
            Some(LowComplexityEntropyEvidence::ProvenCysHomopolymerBound)
        );

        // Real high-entropy protein still emits TerminalBoundaryCap warning
        chain.header = "Globular".to_owned();
        chain.cys_count = 1;
        let out_real = run_boundary_cap_diag(
            &chain,
            ConstructCompartmentIntent::Cytosolic,
            OneDDiagnosticsContext::default(),
        );
        assert_eq!(out_real.len(), 1);
        assert_eq!(out_real[0].code, AuditDiagnosticCode::TerminalBoundaryCap);
    }

    #[test]
    fn secondary_small_molecule_ligand_note_emits_only_alongside_primary_cofactor() {
        use pvault_core::types::CofactorClass;

        let mut chain = test_stub_chain(1, "Enz", 300);
        chain.cofactors = vec![
            crate::dto::CofactorAnnotationDto {
                label: "Zn2+".to_owned(),
                cofactor_class: CofactorClass::ProstheticMetalOrRedox,
                provenance: crate::dto::CofactorProvenance::PdbHolo,
                verified_3d: true,
                binding_span: None,
                chain_ids: Vec::new(),
                bayesian_posterior: None,
            },
            crate::dto::CofactorAnnotationDto {
                label: "STI".to_owned(),
                cofactor_class: CofactorClass::SmallMoleculeLigandOrInhibitor,
                provenance: crate::dto::CofactorProvenance::PdbHolo,
                verified_3d: true,
                binding_span: None,
                chain_ids: Vec::new(),
                bayesian_posterior: None,
            },
        ];
        let mut out = Vec::new();
        append_secondary_small_molecule_ligand_note(&chain, false, &mut out);
        assert_eq!(out.len(), 1);
        assert_eq!(
            out[0].code,
            AuditDiagnosticCode::CofactorSmallMoleculeLigandNote
        );
        assert!(out[0].message.contains("STI"));
        assert_eq!(out[0].severity, ConstructDiagnosticSeverity::Info);

        // When chain has ONLY small-molecule ligands (no primary cofactor), must abstain so
        // pairing_and_cofactors.rs does not get duplicated.
        let mut no_primary = test_stub_chain(2, "Kinase", 300);
        no_primary.cofactors = vec![chain.cofactors[1].clone()];
        let mut out2 = Vec::new();
        append_secondary_small_molecule_ligand_note(&no_primary, false, &mut out2);
        assert!(out2.is_empty());
    }
}
