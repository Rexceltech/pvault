//! 1D Biophysical, Cleavage/Termini, Linker, Topology, & Buffer/Chemical Diagnostic Builders
//! (`pvault_query::service::audit::diagnostics::one_d_and_topology`).

use super::sink::DiagnosticSink;
use super::{AuditIssueCode, AuditPassCode, AuditSkippedCode, AuditedSlice, format_capped_preview};
use crate::chain_eval::biology::CompartmentHintFlags;
use crate::chain_eval::outcomes::{CytosolicSpCompartmentGuidance, TagCassetteOutcome};
use crate::chain_eval::{
    ChainBiologyClass, ChainTopologyClass, ClassifiedNglycSite, ComplexOptOutCollapseMask,
    ComplexStoichiometryKind, CropDecision, EUKARYOTIC_OBLIGATE_NGLYC_MIN_SEQUONS,
    EukaryoticInProkaryoticReason, EvaluatedHostCompatibility, ExperimentalNTermOverhangOutcome,
    HostCompatibilityEmitSpans, HostCompatibilityOutcome, LinkerEvalOutcome,
    LowComplexityPresentation, NglycSiteRole, OneDDiagnosticsContext, OrganelleTargetingAbstention,
    OrganelleTargetingAudit, PositiveGravyOutcome, ProteinSolAuditOutcome, SequenceComplexityClass,
    SliceKind, Structural3dRegime, StructuredLiabilityMotif, TaxonomicKingdom,
    count_confident_mature_nglyc, evaluate_protein_sol_audit_outcome,
    is_cytosolic_n_degron_skipped,
};
use crate::crop_3d::{
    IdrLocusKind, classify_idr_locus, crop_decision_variant_span,
    evaluate_crop_interface_disruption, resolve_long_idr_span_and_provenance,
};
use crate::dto::{
    AuditIssueDto, AuditIssueSeverity, AuditPolicyContext, ChainViabilityDto, DiagnosticAction,
};
use crate::linkers_orthologs::{
    HydrophobicLinkerOrigin, ProteaseLinkerOrigin, classify_hydrophobic_linker_origin,
};
use crate::terminal_arch::{SignalPeptideOrderStatus, TerminalArchitecture};
use pvault_core::biophysics::{
    BayesianDecisionTier, CleavageMechanism, ConstructCompartmentIntent, DetectedTerminalTagDto,
    DisorderSpanProvenance, EffectiveExpressionHost, EngineeredProteaseKind, ExpressionHost,
    ExpressionLeaderKind, LinkerClass, MembraneNTermTopology, NDegronAuditDto, NglycOccupancyTier,
    TagTerminus, TerminalTagKind,
};
use pvault_core::types::{ConstructPos1, ConstructSpan1, Residue};

struct NonCanonicalRecodingSpec {
    code: AuditIssueCode,
    pos_prefix: &'static str,
    residue_desc: &'static str,
    mechanism_clause: &'static str,
    remediation: &'static str,
}

fn append_noncanonical_recoding_diagnostic(
    chain_id: u32,
    positions: &[ConstructPos1],
    spec: &NonCanonicalRecodingSpec,
    out: &mut DiagnosticSink,
) {
    use std::fmt::Write as _;

    let Some(&first_pos) = positions.first() else {
        return;
    };
    let preview = format_capped_preview(positions, 4, |buf, p| {
        let _ = write!(buf, "{}{}", spec.pos_prefix, p.get());
    });
    out.emit_issue(
        AuditIssueDto::for_chain(
            chain_id,
            AuditIssueSeverity::Warning,
            ConstructSpan1::try_new(first_pos, first_pos),
            spec.code,
            format!(
                "{} {} detected ({preview}): {}",
                positions.len(),
                spec.residue_desc,
                spec.mechanism_clause,
            ),
        )
        .with_remediation(spec.remediation),
    );
}

/// Emits an explicit `SELENOCYSTEINE_UGA_STOP_RISK` warning whenever a construct chain encodes
/// one or more selenocysteine (`U`) residues.
pub(super) fn append_chain_selenocysteine_diagnostic(
    chain: &ChainViabilityDto,
    selenocysteine_positions: &[ConstructPos1],
    out: &mut DiagnosticSink,
) {
    const SPEC: NonCanonicalRecodingSpec = NonCanonicalRecodingSpec {
        code: AuditIssueCode::SelenocysteineUgaStopRisk,
        pos_prefix: "Sec",
        residue_desc: "selenocysteine (U) residue(s)",
        mechanism_clause: "UGA stop-codon recoding is required for recombinant translation and will prematurely terminate without a compatible SECIS hairpin / SelB machinery.",
        remediation: "Co-express bacterial SelB/SelA/SelC with an engineered in-frame SECIS element (or eukaryotic 3'-UTR SECIS), or substitute U->C if thiol catalysis is acceptable.",
    };
    append_noncanonical_recoding_diagnostic(chain.chain_id, selenocysteine_positions, &SPEC, out);
}

/// Emits an explicit UAG-amber-recoding (`pylT`/`pylS`) warning whenever a construct chain encodes
/// one or more pyrrolysine (`O`) residues (`INV-S3A-SYN-GUARDS-8`).
pub(super) fn append_chain_pyrrolysine_diagnostic(
    chain: &ChainViabilityDto,
    pyrrolysine_positions: &[ConstructPos1],
    out: &mut DiagnosticSink,
) {
    const SPEC: NonCanonicalRecodingSpec = NonCanonicalRecodingSpec {
        code: AuditIssueCode::PyrrolysineUagRecodingRisk,
        pos_prefix: "Pyl",
        residue_desc: "pyrrolysine (O) residue(s)",
        mechanism_clause: "UAG amber stop-codon recoding requires an orthogonal pylT/pylS (tRNA^Pyl/PylRS) translation system and will terminate translation in standard expression hosts.",
        remediation: "Co-express an orthogonal pylT/pylS (tRNA^Pyl/PylRS) amber-suppression cassette with pyrrolysine or Boc-Lys analog supplementation, or substitute O->K if canonical lysine functionality is acceptable.",
    };
    append_noncanonical_recoding_diagnostic(chain.chain_id, pyrrolysine_positions, &SPEC, out);
}

fn append_blocked_protease_diagnostics(
    chain: &ChainViabilityDto,
    term_arch: &TerminalArchitecture<'_>,
    out: &mut DiagnosticSink,
) {
    if term_arch.blocked_protease_sites.is_empty() {
        return;
    }
    for site in term_arch.blocked_protease_sites {
        let term_label = match site.terminus {
            TagTerminus::NTerm => "N-terminal",
            TagTerminus::CTerm => "C-terminal",
        };
        let s1 = site.motif_span.start_1based();
        let e1 = site.motif_span.end_1based();
        let p1_pos = e1.saturating_add(1);
        let p1_ch = site.p1_prime.to_char();
        let protease_kind = EngineeredProteaseKind::from_protease_label(&site.label);
        let (message, remediation) = match (protease_kind, site.p1_prime) {
            (_, Residue::P) => (
                format!(
                    "{term_label} {} recognition site ({s1}..={e1}) is sterically blocked by '{p1_ch}' at P1' (position {p1_pos}); tag will not cleave cleanly and remains covalently attached.",
                    site.label,
                ),
                format!(
                    "Proline at P1' (position {p1_pos}) sterically blocks {} cleavage; redesign the junction before the target insert or select an alternative cleavage system compatible with your expression host.",
                    site.label,
                ),
            ),
            (EngineeredProteaseKind::FactorXa, Residue::R) => (
                format!(
                    "{term_label} {} recognition site ({s1}..={e1}) is blocked by '{p1_ch}' at P1' (position {p1_pos}; MEROPS S01.216); Factor Xa does not cleave efficiently before Arg/Pro and the tag remains covalently attached.",
                    site.label,
                ),
                format!(
                    "Arg at P1' (position {p1_pos}) impairs {} cleavage; redesign the cleavage junction or select an alternative protease system.",
                    site.label,
                ),
            ),
            (EngineeredProteaseKind::Hrv3c, _) => {
                let p2_pos = e1.saturating_add(2);
                (
                    format!(
                        "{term_label} {} recognition site ({s1}..={e1}) carries non-canonical '{p1_ch}P' at P1'/P2' (positions {p1_pos}..={p2_pos}, missing mandatory P1' Gly before Pro; Cordingley et al., 1990); PreScission/HRV-3C cleavage is severely impaired and tag remains covalently attached.",
                        site.label,
                    ),
                    format!(
                        "HRV-3C / PreScission requires canonical P1'|P2' Gly-Pro (LEVLFQ|GP) at positions {p1_pos}..={p2_pos}; verify the recognition motif or select an alternative cleavage system."
                    ),
                )
            }
            (_, _) => (
                format!(
                    "{term_label} {} recognition site ({s1}..={e1}) is blocked by '{p1_ch}' at P1' (position {p1_pos}); tag will not cleave cleanly and remains covalently attached.",
                    site.label,
                ),
                format!(
                    "P1' residue '{p1_ch}' at position {p1_pos} impairs {} cleavage; redesign the cleavage junction or select an alternative cleavage system.",
                    site.label,
                ),
            ),
        };
        out.emit_issue(
            AuditIssueDto::for_chain(
                chain.chain_id,
                AuditIssueSeverity::Warning,
                Some(site.motif_span),
                AuditIssueCode::BlockedProteaseCleavageSite,
                message,
            )
            .with_remediation(remediation),
        );
    }
}

pub(super) fn append_chain_cleavage_tag_diagnostics(
    chain: &ChainViabilityDto,
    term_arch: &TerminalArchitecture<'_>,
    liability_motifs: &[StructuredLiabilityMotif],
    out: &mut DiagnosticSink,
) {
    let Some(cp) = chain.cleavage_profile.as_ref() else {
        return;
    };
    let m_start = cp.mature_span.map_or(0, |s| s.start_1based());
    let endogenous_n_only = cp.n_cleavage_mechanism == CleavageMechanism::EndogenousSignalPeptidase
        && cp.c_protease_site.is_none();
    match TagCassetteOutcome::from_cleavage_profile(cp) {
        TagCassetteOutcome::CleavableSyntheticTag { synthetic_tags, .. } => {
            if endogenous_n_only {
                if !synthetic_tags.is_empty() && !term_arch.suppresses_retained_tag_pass() {
                    out.emit_pass_chain(chain.chain_id, AuditPassCode::RetainedAffinityTagDetected);
                }
            } else if !term_arch.is_misordered_behind_tag() {
                out.emit_pass_chain(chain.chain_id, AuditPassCode::CleavableTagDetected);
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
            out.emit_issue(AuditIssueDto::for_chain(
                chain.chain_id,
                AuditIssueSeverity::Info,
                cp.target_core_span,
                AuditIssueCode::BareAffinityTagCassette,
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
        TagCassetteOutcome::RetainedSyntheticTag { .. } => {
            if !term_arch.suppresses_retained_tag_pass() {
                out.emit_pass_chain(chain.chain_id, AuditPassCode::RetainedAffinityTagDetected);
            }
        }
        TagCassetteOutcome::NoSyntheticTags | TagCassetteOutcome::BlockedCleavageTag { .. } => {}
    }
    append_blocked_protease_diagnostics(chain, term_arch, out);
    append_neo_nterm_pyroglutamate_diagnostic(chain, cp, m_start, out);
    append_endogenous_protease_liability_diagnostics(chain, liability_motifs, out);
}

fn append_neo_nterm_pyroglutamate_diagnostic(
    chain: &ChainViabilityDto,
    cp: &pvault_core::biophysics::CleavageMatureProfileDto,
    m_start: u16,
    out: &mut DiagnosticSink,
) {
    if !cp.nt_pyroglutamate_risk {
        return;
    }
    let pyro_span = cp
        .mature_span
        .and_then(|s| ConstructSpan1::try_new(s.start(), s.start()));
    let (severity, msg, rem) = match cp.n_cleavage_mechanism {
        CleavageMechanism::EndogenousSignalPeptidase => {
            let sp_mech = cp.canonical_leader.map_or(
                "Signal peptidase I",
                ExpressionLeaderKind::cleavage_mechanism_label,
            );
            if cp.neo_n_terminus == 'Q' {
                (
                    AuditIssueSeverity::Warning,
                    format!(
                        "{sp_mech} cleavage exposes native N-terminal Gln (residue {m_start}), which spontaneously cyclizes to pyroglutamate (-17 Da mass shift and N-terminal charge loss)."
                    ),
                    "Monitor N-terminal pyroglutamate occupancy by intact-mass LC-MS (often near-quantitative and accepted for secreted biologics/mAbs) or mutate P1' Gln to Glu/Asp if an unmodified N-terminus is required.",
                )
            } else {
                (
                    AuditIssueSeverity::Info,
                    format!(
                        "{sp_mech} cleavage exposes native N-terminal Glu (residue {m_start}); slow partial cyclization to pyroglutamate (~1-5%, -18 Da) is standard on clinical antibodies and secreted proteins."
                    ),
                    "No sequence engineering required for standard secreted/mAb expression; monitor low-level pyro-Glu heterogeneity during analytical release (LC-MS / IEX) if critical.",
                )
            }
        }
        pvault_core::biophysics::CleavageMechanism::EngineeredTagProtease {
            p1_prime_blocked: false,
            ..
        } => (
            AuditIssueSeverity::Warning,
            format!(
                "Post-cleavage neo-N-terminus is '{}' (residue {m_start}); spontaneous cyclization to pyroglutamate causes -17/-18 Da mass and charge heterogeneity.",
                cp.neo_n_terminus
            ),
            "Verify whether N-terminal pyroglutamate heterogeneity is acceptable for downstream assays (confirm by intact-mass LC-MS), or adjust the cleavage junction / neo-N-terminal residue while preserving protease specificity.",
        ),
        pvault_core::biophysics::CleavageMechanism::None
        | pvault_core::biophysics::CleavageMechanism::EngineeredTagProtease {
            p1_prime_blocked: true,
            ..
        } => (
            AuditIssueSeverity::Warning,
            format!(
                "Uninitiated N-terminus is '{}' (residue {m_start}); exposed N-terminal Gln spontaneously cyclizes to pyroglutamate (-17 Da mass and charge heterogeneity; consistent with @n_term_pyro_gln).",
                cp.neo_n_terminus
            ),
            "Prepend initiator Met1 or adjust the N-terminal cleavage junction / residue if pyroglutamate charge heterogeneity is undesirable.",
        ),
    };
    out.emit_issue(
        AuditIssueDto::for_chain(
            chain.chain_id,
            severity,
            pyro_span,
            AuditIssueCode::NeoNtermPyroglutamate,
            msg,
        )
        .with_remediation(rem),
    );
}

fn append_endogenous_protease_liability_diagnostics(
    chain: &ChainViabilityDto,
    liability_motifs: &[StructuredLiabilityMotif],
    out: &mut DiagnosticSink,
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
        out.emit_issue(
            AuditIssueDto::for_chain(
                chain.chain_id,
                AuditIssueSeverity::Warning,
                first_span,
                AuditIssueCode::EndogenousProteaseCleavageSite,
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
    out: &mut DiagnosticSink,
) {
    let Some(cp) = chain.cleavage_profile.as_ref() else {
        return;
    };
    let Some(active_protease_site) = cp.display_protease_sites() else {
        return;
    };
    let mut colliding_hits: Vec<(&StructuredLiabilityMotif, &'static str)> = Vec::new();
    let mut colliding_proteases: Vec<&'static str> = Vec::new();
    for motif in liability_motifs {
        if let Some(protease_label) = motif.colliding_active_tag_protease(
            cp.n_protease_site.as_deref(),
            cp.c_protease_site.as_deref(),
            cp.mature_span,
        ) {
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
    out.emit_issue(
        AuditIssueDto::for_chain(
            chain.chain_id,
            AuditIssueSeverity::Warning,
            first_span,
            AuditIssueCode::EndogenousProteaseCleavageSite,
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
    out: &mut DiagnosticSink,
) {
    let linkers = match linker_eval {
        LinkerEvalOutcome::Unannotated => {
            out.emit_skipped_chain(
                chain.chain_id,
                AuditSkippedCode::InterDomainLinkerSkipped,
                "Domain boundaries unannotated — abstaining from inter-domain linker strain and protease audit (fewer than 2 annotated .pdom domains, segmented 3D globules, or synthetic fusion linkers resolved).",
            );
            return;
        }
        LinkerEvalOutcome::SingleDomain { label, span } => {
            out.emit_skipped_chain(
                chain.chain_id,
                AuditSkippedCode::InterDomainLinkerSkipped,
                format!(
                    "Single-domain architecture ({label} [{}..={}]) — no inter-domain linker present.",
                    span.start_1based(),
                    span.end_1based(),
                ),
            );
            return;
        }
        LinkerEvalOutcome::AdjacentOrOverlapping { domain_count } => {
            out.emit_skipped_chain(
                chain.chain_id,
                AuditSkippedCode::InterDomainLinkerSkipped,
                format!(
                    "{domain_count} domains resolved with no inter-domain linker gap >= 4 aa (adjacent/overlapping domains)."
                ),
            );
            return;
        }
        LinkerEvalOutcome::FilteredOut {
            domain_count,
            max_gap_aa,
        } => {
            out.emit_skipped_chain(
                chain.chain_id,
                AuditSkippedCode::InterDomainLinkerSkipped,
                format!(
                    "{domain_count} domains resolved (max inter-domain gap = {max_gap_aa} aa), but 0 inter-domain linkers qualified after target-core/3D boundary and length (4..=60 aa) filtering."
                ),
            );
            return;
        }
        LinkerEvalOutcome::Audited(linkers) => linkers,
    };
    for lnk in linkers {
        append_single_linker_diagnostic(chain, lnk, out);
    }
}

fn append_single_linker_diagnostic(
    chain: &ChainViabilityDto,
    lnk: &pvault_core::biophysics::InterDomainLinkerAuditDto,
    out: &mut DiagnosticSink,
) {
    let l_start = lnk.span.start_1based();
    let l_end = lnk.span.end_1based();
    if lnk.is_geometrically_strained {
        out.emit_issue(
            AuditIssueDto::for_chain(
                chain.chain_id,
                AuditIssueSeverity::Warning,
                Some(lnk.span),
                AuditIssueCode::InterDomainLinkerLiability,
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
        let (sev, rem) = match ProteaseLinkerOrigin::classify(lnk.linker_class, prot) {
            ProteaseLinkerOrigin::NaturalSingleTemplate => (
                AuditIssueSeverity::Info,
                "Add protease inhibitors during lysis if limited proteolysis is observed at this natural inter-domain linker.",
            ),
            ProteaseLinkerOrigin::EngineeredOrCompositeChimera => {
                if lnk.linker_class == LinkerClass::NaturalInterdomain {
                    (
                        AuditIssueSeverity::Warning,
                        "Replace the dibasic Furin-sensitive junction motif (R-x-[RK]-R-{P}) with a neutral (GGGGS)n or (EAAAK)n spacer, or mutate the P1 Arg before secreted expression.",
                    )
                } else {
                    (
                        AuditIssueSeverity::Warning,
                        "Replace dibasic/protease-sensitive synthetic linker motif with a neutral (GGGGS)n or (EAAAK)n spacer.",
                    )
                }
            }
        };
        out.emit_issue(
            AuditIssueDto::for_chain(
                chain.chain_id,
                sev,
                Some(lnk.span),
                AuditIssueCode::InterDomainLinkerLiability,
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
                let (sev, origin_label, rem) = match classify_hydrophobic_linker_origin(
                    &chain.domains,
                    lnk,
                ) {
                    HydrophobicLinkerOrigin::NaturalDomainGap => (
                        AuditIssueSeverity::Info,
                        "Natural inter-domain linker",
                        "Replace with a polar (GGGGS)n or (EAAAK)n spacer if inter-domain hydrophobic collapse or aggregation is observed.",
                    ),
                    HydrophobicLinkerOrigin::EngineeredSynthetic => (
                        AuditIssueSeverity::Warning,
                        "Engineered inter-domain linker",
                        "Replace this hydrophobic linker with a polar (GGGGS)n or rigid helical (EAAAK)n spacer to prevent hydrophobic collapse and aggregation.",
                    ),
                };
                out.emit_issue(
                    AuditIssueDto::for_chain(
                        chain.chain_id,
                        sev,
                        Some(lnk.span),
                        AuditIssueCode::InterDomainLinkerLiability,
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
                out.emit_pass_chain(chain.chain_id, AuditPassCode::InterDomainLinkerPass);
            }
        }
    }
}

fn format_missing_initiator_met_remediation(
    first_res: char,
    nd: Option<&NDegronAuditDto>,
    host: EffectiveExpressionHost,
) -> &'static str {
    let host_destabilizing = nd.is_some_and(|n| n.is_direct_destabilizing_for_host(host));
    let arg_or_pro =
        NDegronAuditDto::is_varshavsky_arg_n_degron_char(first_res) || first_res == 'P';
    if host.is_ecoli() {
        if first_res == 'P' {
            "Prepend Met-Ala (or subclone behind an N-terminal His6-TEV vector tag with a 2-aa Gly-Ser spacer, ENLYFQ|GS, since P1'=Pro sterically blocks flush cleavage) before direct E. coli cytosolic translation."
        } else if arg_or_pro || host_destabilizing {
            "Prepend initiator Met1 (or subclone behind an N-terminal cleavable His6-TEV vector tag leaving a benign Gly/Ser P1' spacer rather than flush tag cleavage) before direct E. coli cytosolic translation."
        } else {
            "Prepend initiator Met1 (or subclone behind an N-terminal His6-TEV / His6-SUMO vector tag) before direct E. coli cytosolic translation."
        }
    } else if first_res == 'P' || nd.is_some_and(NDegronAuditDto::is_p1_prime_proline_degron) {
        "Prepend Met-Ala-Ala with a Kozak consensus context (or subclone behind a cleavable eukaryotic TEV expression vector tag with a 2-aa Gly-Ser spacer, ENLYFQ|GS, to avoid steric cleavage block and eukaryotic GID4 Pro/N-degron recognition) before direct cytosolic translation."
    } else if nd.is_some_and(NDegronAuditDto::is_p2_prime_proline_degron) {
        "Prepend Met-Ala with a Kozak consensus context (or subclone behind a cleavable eukaryotic TEV expression vector tag leaving a stabilizing Ser/Ala P1' spacer, ENLYFQ|S, rather than flush tag cleavage) before direct cytosolic translation."
    } else if NDegronAuditDto::is_eukaryotic_bare_met_destabilized(first_res, nd) {
        "Prepend NatA-stabilized Met-Ala or Met-Ser with a Kozak consensus context (or subclone behind a cleavable eukaryotic TEV expression vector tag leaving a stabilizing Ser/Ala P1' spacer, ENLYFQ|S, rather than flush tag cleavage) before direct cytosolic translation."
    } else if arg_or_pro || host_destabilizing {
        "Prepend initiator Met1 with a Kozak consensus context (or subclone behind a cleavable eukaryotic TEV expression vector tag leaving a stabilizing Ser/Ala P1' spacer, ENLYFQ|S, rather than flush tag cleavage) before direct cytosolic translation."
    } else {
        "Prepend initiator Met1 with a Kozak consensus context (or subclone behind a cleavable eukaryotic expression vector tag) before direct cytosolic translation."
    }
}

fn emit_crop_excised_functional_motifs(
    chain: &ChainViabilityDto,
    policy: AuditPolicyContext,
    biology: ChainBiologyClass,
    raw_membrane_n_term_topology: MembraneNTermTopology,
    out: &mut DiagnosticSink,
) {
    let Some(crop) = chain.soluble_core_crop.as_ref() else {
        return;
    };
    let motif_ctx = crate::crop_3d::RemovedMotifPlausibilityCtx {
        intent: policy.intent,
        raw_membrane_n_term_topology,
        has_signal_peptide: biology.signal_peptide.is_active(),
        requested_host: policy.host,
        taxonomic_kingdom: biology.effective_taxonomic_kingdom(),
    };
    let plausible_removed: Vec<&pvault_core::biophysics::RemovedFunctionalMotifDto> = crop
        .removed_functional_motifs
        .iter()
        .filter(|m| {
            crate::crop_3d::is_removed_functional_motif_compartment_plausible(
                m,
                &crop.topology_spans,
                motif_ctx,
            )
        })
        .collect();
    let Some(first) = plausible_removed.first() else {
        return;
    };
    let (cs, ce) = crop
        .recommended_span
        .map_or((0, 0), |s| (s.start_1based(), s.end_1based()));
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
    out.emit_issue(
        AuditIssueDto::for_chain(
            chain.chain_id,
            AuditIssueSeverity::Info,
            Some(first.span),
            AuditIssueCode::CropExcisesFunctionalMotif,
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

pub(super) fn append_chain_nterm_and_cap_diagnostics(
    slice: &AuditedSlice<'_>,
    term_arch: &TerminalArchitecture<'_>,
    out: &mut DiagnosticSink,
) {
    let chain = slice.chain;
    let biology = slice.biology;
    let raw_membrane_n_term_topology = slice.raw_membrane_n_term_topology;
    let policy = term_arch.policy;
    let intent = policy.intent;
    let Some(cp) = chain.cleavage_profile.as_ref() else {
        return;
    };
    let first_res = cp
        .mature_n_degron
        .as_ref()
        .map_or(cp.neo_n_terminus, |nd| nd.first_residue);
    let missing_met = intent == ConstructCompartmentIntent::Cytosolic
        && cp.detected_tags.is_empty()
        && !cp.has_any_protease_site()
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
        out.emit_issue(
            AuditIssueDto::for_chain(
                chain.chain_id,
                AuditIssueSeverity::Info,
                met_span,
                AuditIssueCode::MissingInitiatorMet,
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
        slice.opt_out_collapse_mask,
        biology,
        raw_membrane_n_term_topology,
        missing_met,
        out,
    );
    append_chain_boundary_cap_diagnostic(
        chain,
        term_arch,
        biology,
        slice.structural_regime,
        slice.crop_decision,
        out,
    );
    if term_arch.slice_kind.is_cropped() {
        emit_crop_excised_functional_motifs(
            chain,
            policy,
            biology,
            raw_membrane_n_term_topology,
            out,
        );
    }
}

fn format_n_degron_half_life_clause(nd: &NDegronAuditDto, host: EffectiveExpressionHost) -> String {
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

fn classify_cleaved_n_degron_risk_severity_and_message(
    nd: &NDegronAuditDto,
    host: EffectiveExpressionHost,
) -> (AuditIssueSeverity, String) {
    let is_primary_or_secondary = nd.is_primary_or_secondary_for_host(host);
    let hl_clause = format_n_degron_half_life_clause(nd, host);
    if is_primary_or_secondary {
        let pathway_label = if host.is_ecoli() {
            "bacterial ClpS/Aat N-end rule proteolysis"
        } else if host.is_eukaryotic() {
            "eukaryotic UBR/ATE1 Arg/N-end rule proteolysis"
        } else {
            "Varshavsky Arg/N-end rule proteolysis"
        };
        (
            AuditIssueSeverity::Warning,
            format!(
                "Engineered post-cleavage neo-N-terminus ('{}{}') triggers {pathway_label} ({hl_clause}).",
                nd.first_residue, nd.penultimate_residue,
            ),
        )
    } else {
        (
            AuditIssueSeverity::Info,
            format!(
                "Engineered post-cleavage neo-N-terminus ('{}{}') exposes a tertiary/proline N-degron signature ({hl_clause}); Warnings are reserved for primary/secondary Varshavsky Arg/N-end rule destabilizing residues.",
                nd.first_residue, nd.penultimate_residue,
            ),
        )
    }
}

fn append_chain_n_degron_diagnostic(
    chain: &ChainViabilityDto,
    policy: AuditPolicyContext,
    opt_out_collapse_mask: ComplexOptOutCollapseMask,
    biology: ChainBiologyClass,
    raw_membrane_n_term_topology: MembraneNTermTopology,
    missing_met: bool,
    out: &mut DiagnosticSink,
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
    if is_cytosolic_n_degron_skipped(intent, biology, raw_membrane_n_term_topology) {
        if opt_out_collapse_mask.collapses_n_degron()
            && intent == ConstructCompartmentIntent::Secreted
        {
            return;
        }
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
        out.emit_skipped_chain(chain.chain_id, AuditSkippedCode::NDegronSkipped, msg);
        return;
    }
    if cp.cleavage_pos.is_none() {
        out.emit_skipped_chain(
            chain.chain_id,
            AuditSkippedCode::NDegronSkipped,
            "Cytosolic Arg/N-end rule screening skipped: no N-terminal protease or signal-peptide cleavage detected (Bachmair/Varshavsky N-degron rules apply strictly to cleaved neo-N-termini; intact native N-termini are governed by host Met-aminopeptidase and N-terminal acetylation).".to_owned(),
        );
        return;
    }
    let Some(nd) = cp.mature_n_degron.as_ref() else {
        return;
    };

    if nd.is_direct_destabilizing_for_host(host) {
        let is_engineered_tag_cut = matches!(
            cp.n_cleavage_mechanism,
            CleavageMechanism::EngineeredTagProtease { .. }
        );
        let (sev, msg, remediation) = if is_engineered_tag_cut {
            let hl_clause = format_n_degron_half_life_clause(nd, host);
            let protease_lbl = cp
                .n_protease_site
                .as_deref()
                .unwrap_or("engineered tag protease");
            let pathway_label = if host.is_ecoli() {
                "bacterial ClpS/Aat N-end rule proteolysis"
            } else if host.is_eukaryotic() {
                "eukaryotic UBR/ATE1 Arg/N-end rule proteolysis"
            } else {
                "Varshavsky Arg/N-end rule proteolysis"
            };
            (
                AuditIssueSeverity::Info,
                format!(
                    "Engineered tag cleavage ({protease_lbl}) exposes a destabilizing neo-N-terminus ('{}{}') under {pathway_label} ({hl_clause}) if cleaved in vivo; benign for standard in vitro post-purification tag removal.",
                    nd.first_residue, nd.penultimate_residue,
                ),
                format!(
                    "Benign for standard in vitro post-purification cleavage with purified {protease_lbl} (cytosolic N-end rule machinery is absent in vitro). Only modify the P1' junction if co-expressing the protease in vivo."
                ),
            )
        } else {
            let (sev, msg) = classify_cleaved_n_degron_risk_severity_and_message(nd, host);
            let remediation = nd
                .format_cleaved_neo_nterm_remediation_for_host(cp.n_protease_site.as_deref(), host);
            (sev, msg, remediation)
        };
        out.emit_issue(
            AuditIssueDto::for_chain(
                chain.chain_id,
                sev,
                nterm_span,
                AuditIssueCode::NDegronHalfLifeRisk,
                msg,
            )
            .with_remediation(remediation),
        );
    } else if !missing_met && !cp.nt_pyroglutamate_risk {
        out.emit_pass_chain(chain.chain_id, AuditPassCode::NTermHalfLifePass);
    }
}

const MIN_BOUNDARY_CAP_SEQ_LEN: usize = 6;

fn intent_safe_boundary_action_span(
    term_arch: &TerminalArchitecture<'_>,
    cap: &pvault_core::biophysics::TerminalBoundaryCapAuditDto,
    tc_s: u16,
    tc_e: u16,
    seq_len_u16: u16,
) -> Option<ConstructSpan1> {
    if !cap.has_actionable_snap(tc_s, tc_e) {
        return None;
    }
    let snapped = cap.snapped_span?;
    let preserve_leading_sp = matches!(
        term_arch.policy.intent,
        ConstructCompartmentIntent::Secreted | ConstructCompartmentIntent::Membrane
    ) && term_arch.preserves_native_leading_sp();
    if preserve_leading_sp {
        let action_e = snapped.end_1based().min(seq_len_u16);
        if action_e < seq_len_u16 && action_e >= 1 {
            ConstructSpan1::from_raw_1based(1, action_e)
        } else {
            None
        }
    } else {
        Some(snapped)
    }
}

fn format_low_complexity_boundary_cap_skip_reason(
    presentation: LowComplexityPresentation,
) -> String {
    let clause = presentation.entropy_clause();
    match presentation {
        LowComplexityPresentation::LowEntropyHomopolymer { .. } => format!(
            "Extreme low-complexity/homopolymer composition ({clause} applicability floor); 1D terminal boundary cap check skipped."
        ),
        LowComplexityPresentation::CysHomopolymerBound => format!(
            "Extreme low-complexity/homopolymer composition ({clause}); 1D terminal boundary cap check skipped."
        ),
        LowComplexityPresentation::DomainlessPeriodicTandemRepeat { .. } => format!(
            "Domainless periodic synthetic tandem-repeat composition (no resolved domains or 3D template; {clause}); 1D terminal boundary cap check skipped."
        ),
    }
}

fn append_boundary_cap_defect_diagnostic(
    chain: &ChainViabilityDto,
    term_arch: &TerminalArchitecture<'_>,
    cp: &pvault_core::biophysics::CleavageMatureProfileDto,
    cap: &pvault_core::biophysics::TerminalBoundaryCapAuditDto,
    out: &mut DiagnosticSink,
) {
    let (tc_s, tc_e) = cp
        .target_core_span
        .map_or((0, 0), |s| (s.start_1based(), s.end_1based()));
    let offending_span = cap.offending_span(tc_s, tc_e);
    let seq_len_u16 = u16::try_from(chain.seq_len).unwrap_or(u16::MAX);
    let action_span = intent_safe_boundary_action_span(term_arch, cap, tc_s, tc_e, seq_len_u16);
    let remediation = if let Some(act) = action_span {
        format!(
            "Snap construct boundaries to loop-capped range {}..={}.",
            act.start_1based(),
            act.end_1based()
        )
    } else if cap.cuts_structured_element {
        "Extend construct boundaries outward to intact loop/domain boundaries to restore the severed secondary-structure element(s) rather than trimming further into the folded domain."
            .to_owned()
    } else {
        "Append a short polar loop cap (e.g., Gly-Ser) or fusion tag to shield exposed hydrophobic terminal residues."
            .to_owned()
    };
    let item = AuditIssueDto::for_chain(
        chain.chain_id,
        AuditIssueSeverity::Warning,
        offending_span,
        AuditIssueCode::TerminalBoundaryCap,
        cap.boundary_note.clone().unwrap_or_else(|| {
            "Terminal boundary cuts inside structured/hydrophobic segment.".to_owned()
        }),
    )
    .with_remediation(remediation)
    .with_opt_typed_action(action_span.map(DiagnosticAction::CropCore));
    out.emit_issue(item);
}

pub(crate) fn append_chain_boundary_cap_diagnostic(
    chain: &ChainViabilityDto,
    term_arch: &TerminalArchitecture<'_>,
    biology: ChainBiologyClass,
    structural_regime: Structural3dRegime,
    crop_decision: &CropDecision,
    out: &mut DiagnosticSink,
) {
    let intent = term_arch.policy.intent;
    if chain.seq_len < MIN_BOUNDARY_CAP_SEQ_LEN {
        out.emit_skipped_chain(
            chain.chain_id,
            AuditSkippedCode::TerminalBoundaryCapSkipped,
            format!(
                "Sequence length ({} aa) is below the {MIN_BOUNDARY_CAP_SEQ_LEN}-aa minimum window for N/C-terminal hydrophobic overhang and loop-cap auditing; terminal boundary cap check skipped.",
                chain.seq_len
            ),
        );
        return;
    }
    let (Some(cp), Some(cap)) = (
        chain.cleavage_profile.as_ref(),
        chain.boundary_cap_audit.as_ref(),
    ) else {
        return;
    };
    if let CropDecision::Recommended { span, .. } = *crop_decision {
        out.emit_skipped_chain(
            chain.chain_id,
            AuditSkippedCode::TerminalBoundaryCapSkipped,
            format!(
                "Full-length terminal boundary cap check superseded by recommended soluble core crop ({}..={}).",
                span.start_1based(),
                span.end_1based(),
            ),
        );
    } else if let Some(low_cx) = LowComplexityPresentation::from_complexity(biology.complexity) {
        out.emit_skipped_chain(
            chain.chain_id,
            AuditSkippedCode::TerminalBoundaryCapSkipped,
            format_low_complexity_boundary_cap_skip_reason(low_cx),
        );
    } else if cap.has_cap_defect() {
        // INV-D1-CLI-CASSETTE-8: when auditing the auto-cropper's own recommended core slice,
        // omit the self-contradictory `CroppedOnly` `TERMINAL_BOUNDARY_CAP` warning (and strictly
        // never emit a false `TERMINAL_BOUNDARY_CAP_PASS`).
        if term_arch.slice_kind.is_cropped() {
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
    } else if !(structural_regime.is_severed_globular_core()
        || (chain.seq_len < 19 && chain.gravy.unwrap_or(0.0) >= 1.0))
    {
        out.emit_pass_chain(chain.chain_id, AuditPassCode::TerminalBoundaryCapPass);
    }
}

fn build_cytosolic_sp_remediation(
    chain: &ChainViabilityDto,
    topology: ChainTopologyClass,
    compartment_flags: CompartmentHintFlags,
    crop_decision: &CropDecision,
    (next_start, end_pos): (u16, u16),
) -> String {
    let sp_end = next_start.saturating_sub(1);
    // INV-PR3-RW15-CYTOSOLIC-MEMBRANE-RECONCILE-7: reconcile SP remediation with
    // `OMP_BETA_BARREL_IN_CYTOSOLIC` / uncroppable `TM_IN_CYTOSOLIC` by advising "Membrane"
    // rather than contradicting with "Secreted".
    if topology.is_outer_membrane_beta_barrel() {
        return format!(
            "If native outer-membrane β-barrel translocation is intended, consider switching compartment intent to Membrane (or stripping signal peptide 1..={sp_end} to {next_start}..={end_pos} for inclusion-body refolding in detergent/liposomes)."
        );
    }
    let croppable_tm_span = match *crop_decision {
        CropDecision::Recommended { span: rec, .. }
            if chain.tm_helices > 0
                && chain
                    .soluble_core_crop
                    .as_ref()
                    .is_some_and(|crop| !crop.contains_transmembrane_helix()) =>
        {
            Some(rec)
        }
        _ => None,
    };
    if chain.tm_helices > 0 && croppable_tm_span.is_none() {
        return format!(
            "Consider switching compartment intent to Membrane for native membrane translocation (or stripping the signal peptide to {next_start}..={end_pos} alongside transmembrane removal if a soluble ectodomain is intended)."
        );
    }
    let guidance = CytosolicSpCompartmentGuidance::classify(chain, compartment_flags);
    match (guidance, croppable_tm_span) {
        (CytosolicSpCompartmentGuidance::OrganelleTransitPeptideCandidate, Some(rec)) => format!(
            "Verify whether the N-terminal hydrophobic segment (1..={sp_end}) is a native mitochondrial/chloroplast organelle transit peptide (mTP/cTP) rather than a secretory signal peptide; if targeting cytosolic expression, crop the presequence to {next_start}..={end_pos} (downstream transmembrane anchor(s) also suggest soluble core crop {}..={}), or switch compartment intent to Membrane if native organelle-membrane insertion is intended.",
            rec.start_1based(),
            rec.end_1based(),
        ),
        (CytosolicSpCompartmentGuidance::OrganelleTransitPeptideCandidate, None) => format!(
            "Verify whether the N-terminal hydrophobic segment (1..={sp_end}) is a native mitochondrial/chloroplast organelle transit peptide (mTP/cTP) rather than a secretory signal peptide; if targeting cytosolic expression, consider cropping the presequence to {next_start}..={end_pos}."
        ),
        (CytosolicSpCompartmentGuidance::PureCytoplasmicHint, Some(rec)) => format!(
            "Verify whether the N-terminal hydrophobic segment (1..={sp_end}) is an unannotated hydrophobic N-terminal leader or organelle transit peptide (mTP/cTP) rather than a secretory signal peptide; for cytosolic retention, consider cropping to {next_start}..={end_pos} (downstream transmembrane anchor(s) also suggest soluble core crop {}..={}), or switch compartment intent to Membrane if membrane expression is intended.",
            rec.start_1based(),
            rec.end_1based(),
        ),
        (CytosolicSpCompartmentGuidance::PureCytoplasmicHint, None) => format!(
            "Verify whether the N-terminal hydrophobic segment (1..={sp_end}) is an unannotated hydrophobic N-terminal leader or organelle transit peptide (mTP/cTP) rather than a secretory signal peptide; for cytosolic retention, consider cropping the presequence to {next_start}..={end_pos}."
        ),
        (CytosolicSpCompartmentGuidance::SecretoryOrUnannotated, Some(rec)) => format!(
            "If cytosolic retention is intended, consider stripping the signal peptide (crop to {next_start}..={end_pos}; downstream transmembrane anchor(s) also suggest soluble core crop {}..={}), or switch compartment intent to Secreted.",
            rec.start_1based(),
            rec.end_1based(),
        ),
        (CytosolicSpCompartmentGuidance::SecretoryOrUnannotated, None) => format!(
            "If cytosolic retention is intended, consider stripping the signal peptide (crop to {next_start}..={end_pos}); otherwise switch compartment intent to Secreted."
        ),
    }
}

fn format_eukaryotic_in_prokaryotic_diagnostic(
    kingdom: TaxonomicKingdom,
    reason: EukaryoticInProkaryoticReason,
    mature_nglyc_count: u8,
    spans: HostCompatibilityEmitSpans,
) -> (Option<ConstructSpan1>, String, String) {
    let clade = kingdom.display_label();
    match reason {
        EukaryoticInProkaryoticReason::NativeSignalPeptideOnly => {
            let sp_desc = spans.sp_span.map_or_else(
                || "N-terminal".to_owned(),
                |sp| format!("({}..={})", sp.start_1based(), sp.end_1based()),
            );
            (
                spans.sp_span,
                format!(
                    "Native {clade} signal peptide {sp_desc} is incompatible with E. coli Sec/Tat periplasmic translocation under Secreted intent (von Heijne 1985, 1990; Rosano & Ceccarelli 2014)."
                ),
                format!(
                    "Consider replacing the native eukaryotic signal peptide {sp_desc} with a prokaryotic periplasmic leader (pelB or OmpA) for E. coli periplasmic export, or switching expression host to 'mammalian' (CHO/HEK293) or 'yeast' (P. pastoris/S. cerevisiae)."
                ),
            )
        }
        EukaryoticInProkaryoticReason::ObligateNGlycosylationOnly => (
            spans.first_nglyc_span,
            format!(
                "Secreted {clade} polypeptide carries {mature_nglyc_count} mature N-{{P}}-[ST]-{{P}} glycosylation sequons under E. coli host; E. coli lacks eukaryotic ER oligosaccharyltransferase (OST) and Golgi glycan maturation, risking misfolding, aggregation, or loss of bioactivity (Baneyx & Mujacic 2004; Rosano & Ceccarelli 2014; Khow & Suntrarachun 2012)."
            ),
            format!(
                "Consider switching expression host to 'mammalian' (CHO/HEK293) for native complex N-glycosylation or 'yeast' (P. pastoris/S. cerevisiae) if high-mannose glycans are acceptable; note that adding a prokaryotic pelB/OmpA leader alone does not supply eukaryotic OST N-glycosylation for the {mature_nglyc_count} mature sequon(s)."
            ),
        ),
        EukaryoticInProkaryoticReason::NativeSignalPeptideAndObligateNGlycosylation => {
            let sp_desc = spans.sp_span.map_or_else(
                || "N-terminal".to_owned(),
                |sp| format!("({}..={})", sp.start_1based(), sp.end_1based()),
            );
            (
                spans.sp_span.or(spans.first_nglyc_span),
                format!(
                    "Secreted {clade} glycoprotein carries both a native eukaryotic signal peptide {sp_desc} and {mature_nglyc_count} mature N-{{P}}-[ST]-{{P}} glycosylation sequons under E. coli host; E. coli lacks compatible eukaryotic ER Sec61 translocation and eukaryotic ER OST N-glycosylation machinery (von Heijne 1985, 1990; Baneyx & Mujacic 2004; Rosano & Ceccarelli 2014)."
                ),
                format!(
                    "Consider switching expression host to 'mammalian' (CHO/HEK293) or 'yeast' (P. pastoris/S. cerevisiae); note that swapping to a bacterial pelB/OmpA leader alone will not supply eukaryotic OST N-glycosylation for the {mature_nglyc_count} mature sequon(s)."
                ),
            )
        }
    }
}

fn emit_host_compatibility_diagnostic(
    chain: &ChainViabilityDto,
    host_compat: EvaluatedHostCompatibility,
    out: &mut DiagnosticSink,
) -> bool {
    let spans = host_compat.spans;
    let outcome = host_compat.outcome;
    match outcome {
        HostCompatibilityOutcome::Compatible => false,
        HostCompatibilityOutcome::CanonicalLeaderHostMismatch {
            leader_kind,
            expected_host,
            requested_host,
        } => {
            let Some(sp_span) = spans.sp_span else {
                return false;
            };
            let s1 = sp_span.start_1based();
            let e1 = sp_span.end_1based();
            let leader_label = leader_kind.display_label();
            let expected_label = expected_host.display_label();
            let requested_label = requested_host.display_label();
            let mech_note = if leader_kind == ExpressionLeaderKind::YeastMfAlphaPrepro {
                " (requires yeast trans-Golgi Kex2/Ste13 pro-peptide processing)"
            } else {
                ""
            };
            let recommended = ExpressionLeaderKind::recommended_leaders_for_host(requested_host);
            out.emit_issue(
                AuditIssueDto::for_chain(
                    chain.chain_id,
                    AuditIssueSeverity::Warning,
                    Some(sp_span),
                    AuditIssueCode::HostExpressionIncompatibility,
                    format!(
                        "Canonical {leader_label} secretion leader ({s1}..={e1}) targets {expected_label} expression{mech_note} and is incompatible with requested {requested_label} host."
                    ),
                )
                .with_remediation(format!(
                    "Consider replacing the {leader_label} leader ({s1}..={e1}) with a {requested_label}-compatible secretion leader (e.g., {recommended}), or switching expression host to '{expected_host_wire}'.",
                    expected_host_wire = expected_host.as_str(),
                )),
            );
            true
        }
        HostCompatibilityOutcome::EukaryoticSecretedBiologicInProkaryoticHost {
            kingdom,
            reason,
            mature_nglyc_count,
        } => {
            let (anchor_span, message, remediation) = format_eukaryotic_in_prokaryotic_diagnostic(
                kingdom,
                reason,
                mature_nglyc_count,
                spans,
            );
            out.emit_issue(
                AuditIssueDto::for_chain(
                    chain.chain_id,
                    AuditIssueSeverity::Warning,
                    anchor_span,
                    AuditIssueCode::HostExpressionIncompatibility,
                    message,
                )
                .with_remediation(remediation),
            );
            outcome.suppresses_signal_peptide_pass()
        }
    }
}

fn emit_cytosolic_sp_warning(
    chain: &ChainViabilityDto,
    ctx: &PresentSpRenderCtx<'_>,
    sp_span: ConstructSpan1,
    message: String,
    out: &mut DiagnosticSink,
) {
    let next_start = sp_span.end_1based().saturating_add(1);
    let end_pos = u16::try_from(chain.seq_len).unwrap_or(u16::MAX);
    let remediation = build_cytosolic_sp_remediation(
        chain,
        ctx.term_arch.topology,
        ctx.compartment_flags,
        ctx.crop_decision,
        (next_start, end_pos),
    );
    out.emit_issue(
        AuditIssueDto::for_chain(
            chain.chain_id,
            AuditIssueSeverity::Warning,
            Some(sp_span),
            AuditIssueCode::SignalPeptideInCytosolic,
            message,
        )
        .with_remediation(remediation)
        .with_opt_typed_action(
            ConstructSpan1::from_raw_1based(next_start, end_pos).map(DiagnosticAction::StripSignal),
        )
        .with_opt_calibrated_evidence(
            ctx.sp_posterior
                .map(|p| pvault_core::biophysics::project_sp_vs_tm1_diagnostic_evidence(p, false)),
        ),
    );
}

/// Cohesive rendering context for a detected signal peptide (`NativeLeading` or
/// `MisorderedBehindTag`), unifying the shared `Cytosolic` vs `Secreted | Membrane` dispatch.
struct PresentSpRenderCtx<'a> {
    term_arch: &'a TerminalArchitecture<'a>,
    compartment_flags: CompartmentHintFlags,
    crop_decision: &'a CropDecision,
    host_compatibility: EvaluatedHostCompatibility,
    sp_posterior: Option<&'a pvault_core::biophysics::NTermSpVsTm1Posterior>,
}

fn emit_present_sp_diagnostic(
    chain: &ChainViabilityDto,
    leading_tag_span: Option<ConstructSpan1>,
    sp_span: ConstructSpan1,
    ctx: &PresentSpRenderCtx<'_>,
    out: &mut DiagnosticSink,
) {
    let sp_start = sp_span.start_1based();
    let sp_end_u16 = sp_span.end_1based();
    match ctx.term_arch.policy.intent {
        ConstructCompartmentIntent::Cytosolic => {
            let message = match leading_tag_span {
                None => format!(
                    "Cleavable N-terminal signal peptide (1..{sp_end_u16}) retained under Cytosolic intent; uncleaved hydrophobic leader drives inclusion-body aggregation."
                ),
                Some(tag_span) => format!(
                    "Cleavable secretory signal peptide ({sp_start}..{sp_end_u16}) retained behind N-terminal tag cassette (1..{}) under Cytosolic intent; uncleaved hydrophobic leader drives inclusion-body aggregation.",
                    tag_span.end_1based()
                ),
            };
            emit_cytosolic_sp_warning(chain, ctx, sp_span, message, out);
        }
        ConstructCompartmentIntent::Secreted | ConstructCompartmentIntent::Membrane => {
            if let Some(tag_span) = leading_tag_span {
                let tag_end = tag_span.end_1based();
                let next_start = sp_end_u16.saturating_add(1);
                let end_pos = u16::try_from(chain.seq_len).unwrap_or(u16::MAX);
                let leader_span = ConstructSpan1::from_raw_1based(1, sp_end_u16);
                out.emit_issue(
                    AuditIssueDto::for_chain(
                        chain.chain_id,
                        AuditIssueSeverity::Warning,
                        leader_span,
                        AuditIssueCode::MisorderedTagBeforeSignalPeptide,
                        format!(
                            "N-terminal tag/fusion cassette (1..{tag_end}) precedes secretory signal peptide ({sp_start}..{sp_end_u16}); hydrophilic tags upstream of an ER/periplasmic leader impair SRP/Sec61 translocation or are cleaved off by Signal Peptidase I."
                        ),
                    )
                    .with_remediation(format!(
                        "Place the secretory signal peptide ({sp_start}..{sp_end_u16}) flush at residue 1 ahead of the affinity tag (SP-Tag-Target) or strip 1..={sp_end_u16} ({next_start}..={end_pos}) and supply an exogenous vector leader."
                    ))
                    .with_opt_typed_action(
                        ConstructSpan1::from_raw_1based(next_start, end_pos)
                            .map(DiagnosticAction::StripSignal),
                    )
                    .with_opt_calibrated_evidence(ctx.sp_posterior.map(|p| {
                        pvault_core::biophysics::project_sp_vs_tm1_diagnostic_evidence(p, false)
                    })),
                );
                let _ = emit_host_compatibility_diagnostic(chain, ctx.host_compatibility, out);
            } else if !emit_host_compatibility_diagnostic(chain, ctx.host_compatibility, out) {
                out.emit_pass_chain(chain.chain_id, AuditPassCode::SignalPeptideDetected);
            }
        }
    }
}

fn maybe_emit_missing_sp_in_secreted(
    chain: &ChainViabilityDto,
    term_arch: &TerminalArchitecture<'_>,
    crop_decision: &CropDecision,
    sp_posterior: Option<&pvault_core::biophysics::NTermSpVsTm1Posterior>,
    out: &mut DiagnosticSink,
) {
    if term_arch.policy.intent != ConstructCompartmentIntent::Secreted {
        return;
    }
    let preserves_native_sp = matches!(
        crop_decision,
        CropDecision::Recommended {
            preserve_native_sp_in_variant: true,
            ..
        }
    );
    if term_arch.slice_kind.is_cropped()
        && (term_arch.slice_kind.suppresses_missing_sp() || preserves_native_sp)
    {
        return;
    }
    let has_n_tag = term_arch
        .detected_tags
        .iter()
        .any(|t| t.terminus == TagTerminus::NTerm && t.kind != TerminalTagKind::SignalPeptide);
    let (leader_examples, host_remediation) = match term_arch.policy.effective_host {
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
    out.emit_issue(
        AuditIssueDto::for_chain(
            chain.chain_id,
            AuditIssueSeverity::Info,
            None,
            AuditIssueCode::MissingSignalPeptideInSecreted,
            note,
        )
        .with_remediation(host_remediation)
        .with_opt_calibrated_evidence(
            sp_posterior
                .map(|p| pvault_core::biophysics::project_sp_vs_tm1_diagnostic_evidence(p, true)),
        ),
    );
}

pub(crate) fn append_signal_peptide_diagnostics(
    chain: &ChainViabilityDto,
    term_arch: &TerminalArchitecture<'_>,
    compartment_flags: CompartmentHintFlags,
    crop_decision: &CropDecision,
    host_compatibility: EvaluatedHostCompatibility,
    sp_posterior: Option<&pvault_core::biophysics::NTermSpVsTm1Posterior>,
    out: &mut DiagnosticSink,
) {
    let ctx = PresentSpRenderCtx {
        term_arch,
        compartment_flags,
        crop_decision,
        host_compatibility,
        sp_posterior,
    };
    match ctx.term_arch.signal_peptide {
        SignalPeptideOrderStatus::NativeLeading { span } => {
            emit_present_sp_diagnostic(chain, None, span, &ctx, out);
        }
        SignalPeptideOrderStatus::MisorderedBehindTag {
            leading_tag_span,
            sp_span,
        } => {
            emit_present_sp_diagnostic(chain, Some(leading_tag_span), sp_span, &ctx, out);
        }
        SignalPeptideOrderStatus::Absent => {
            maybe_emit_missing_sp_in_secreted(
                chain,
                ctx.term_arch,
                ctx.crop_decision,
                ctx.sp_posterior,
                out,
            );
            let _ = emit_host_compatibility_diagnostic(chain, ctx.host_compatibility, out);
        }
    }
}

pub(super) fn append_chain_signal_and_tm_diagnostics(
    slice: &AuditedSlice<'_>,
    term_arch: &TerminalArchitecture<'_>,
    out: &mut DiagnosticSink,
) {
    let chain = slice.chain;
    let policy = slice.policy;
    let biology = slice.biology;
    let crop_decision = slice.crop_decision;
    let bayesian_evidence = &slice.bayesian_evidence;
    append_signal_peptide_diagnostics(
        chain,
        term_arch,
        biology.compartment_flags,
        crop_decision,
        slice.host_compatibility,
        bayesian_evidence.sp_vs_tm1.as_ref(),
        out,
    );
    append_chain_tm_diagnostics(
        chain,
        policy,
        slice.stoichiometry,
        biology,
        crop_decision,
        bayesian_evidence.strongest_tm_helix.as_ref(),
        out,
    );
    if let Some(disruption) = evaluate_crop_interface_disruption(
        chain,
        policy.intent,
        crop_decision,
        slice.quaternary_interface_mask,
    ) {
        let (interface_desc, rem_desc) = if disruption.has_excised_coiled_coil {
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
        out.emit_issue(
            AuditIssueDto::for_chain(
                chain.chain_id,
                AuditIssueSeverity::Warning,
                disruption.span,
                AuditIssueCode::CropDisruptsOligomerInterface,
                format!(
                    "Recommended soluble core crop ({}..={}) removes {} protected {interface_desc}.",
                    disruption.rec_span.start_1based(),
                    disruption.rec_span.end_1based(),
                    disruption.removed_count,
                ),
            )
            .with_remediation(rem_desc),
        );
    }
}

/// Shared single-authority constructor for `Warning: NO_TM_IN_MEMBRANE_INTENT`, called inline for
/// monomers and deferred post-Stage-3 in `diagnostics::multimer` for multimers (`INV-AUDIT-ADT-TRUST-7`).
#[must_use]
pub(super) fn build_no_tm_in_membrane_intent_issue(chain_id: u32) -> AuditIssueDto {
    AuditIssueDto::for_chain(
        chain_id,
        AuditIssueSeverity::Warning,
        None,
        AuditIssueCode::NoTmInMembraneIntent,
        "0 α-helical transmembrane helices (Hessa ΔG_app) and no outer-membrane β-barrel signature detected under Membrane intent; sequence has a soluble globular hydropathy profile.".to_owned(),
    )
    .with_remediation("Switch compartment intent to Cytosolic or Secreted (or verify non-canonical membrane association experimentally).")
    .with_typed_action(DiagnosticAction::SwitchIntent(
        ConstructCompartmentIntent::Cytosolic,
    ))
}

fn append_chain_tm_diagnostics(
    chain: &ChainViabilityDto,
    policy: AuditPolicyContext,
    stoichiometry: ComplexStoichiometryKind,
    biology: ChainBiologyClass,
    crop_decision: &CropDecision,
    tm_posterior: Option<&pvault_core::biophysics::TmHelixPosterior>,
    out: &mut DiagnosticSink,
) {
    let intent = policy.intent;
    let Some(crop) = chain.soluble_core_crop.as_ref() else {
        return;
    };
    let action_span = crop_decision_variant_span(crop_decision);
    let can_crop_tm = action_span.is_some() && !crop.contains_transmembrane_helix();
    let (cs, ce) = crop
        .recommended_span
        .map_or((0, 0), |s| (s.start_1based(), s.end_1based()));
    let (act_s, act_e) = action_span.map_or((0, 0), |s| (s.start_1based(), s.end_1based()));
    let preserves_native_sp = matches!(
        crop_decision,
        CropDecision::Recommended {
            preserve_native_sp_in_variant: true,
            ..
        }
    );
    let crop_action = if can_crop_tm {
        action_span.map(DiagnosticAction::CropCore)
    } else {
        None
    };
    let offending_tm_span = crop.primary_tm_span();
    let tm_evidence =
        tm_posterior.map(pvault_core::biophysics::project_tm_helix_diagnostic_evidence);
    match (intent, chain.tm_helices) {
        (_, 0) => append_zero_tm_intent_diagnostics(chain, intent, stoichiometry, biology, out),
        (ConstructCompartmentIntent::Cytosolic, tm) => {
            let (rem, action) = if let Some(act) = crop_action {
                (
                    format!(
                        "If soluble cytosolic expression is intended, consider cropping to the soluble ectodomain/cytosolic core ({act_s}..={act_e}); otherwise switch compartment intent to Membrane."
                    ),
                    Some(act),
                )
            } else {
                (
                    "Consider switching compartment intent to Membrane (detergent/nanodisc) or evaluating a soluble backup ortholog."
                        .to_owned(),
                    Some(DiagnosticAction::SwitchIntent(
                        ConstructCompartmentIntent::Membrane,
                    )),
                )
            };
            out.emit_issue(
                AuditIssueDto::for_chain(
                    chain.chain_id,
                    AuditIssueSeverity::Error,
                    offending_tm_span,
                    AuditIssueCode::TmInCytosolic,
                    format!(
                        "{tm} α-helical transmembrane helix/helices detected (Hessa ΔG_app <= 0 kcal/mol) under Cytosolic expression intent."
                    ),
                )
                .with_remediation(rem)
                .with_opt_typed_action(action)
                .with_opt_calibrated_evidence(tm_evidence),
            );
        }
        (ConstructCompartmentIntent::Secreted, tm) => {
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
            out.emit_issue(
                AuditIssueDto::for_chain(
                    chain.chain_id,
                    AuditIssueSeverity::Warning,
                    offending_tm_span,
                    AuditIssueCode::TmAnchorInSecreted,
                    format!(
                        "{tm} mature-chain transmembrane anchor(s) detected under Secreted intent; construct will remain membrane-tethered."
                    ),
                )
                .with_remediation(rem)
                .with_opt_typed_action(crop_action)
                .with_opt_calibrated_evidence(tm_evidence),
            );
        }
        (ConstructCompartmentIntent::Membrane, _) => {
            out.emit_pass_chain(chain.chain_id, AuditPassCode::TmTopologyConfirmed);
        }
    }
}

fn append_zero_tm_intent_diagnostics(
    chain: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    stoichiometry: ComplexStoichiometryKind,
    biology: ChainBiologyClass,
    out: &mut DiagnosticSink,
) {
    if biology.topology.is_outer_membrane_beta_barrel() {
        match intent {
            ConstructCompartmentIntent::Cytosolic => out.emit_issue(
                AuditIssueDto::for_chain(
                    chain.chain_id,
                    AuditIssueSeverity::Warning,
                    None,
                    AuditIssueCode::OmpBetaBarrelInCytosolic,
                    "Outer-membrane transmembrane β-barrel topology detected (Wimley 2003; PF01389/CL0193/outer_membrane) under Cytosolic intent; 0 α-helical TM spans does not indicate a soluble cytosolic protein.".to_owned(),
                )
                .with_remediation(
                    "Switch compartment intent to Membrane or refold outer-membrane β-barrel inclusion bodies into detergent micelles / liposomes (never treat the β-barrel as a soluble cytosolic core).",
                )
                .with_typed_action(DiagnosticAction::SwitchIntent(
                    ConstructCompartmentIntent::Membrane,
                )),
            ),
            ConstructCompartmentIntent::Membrane => {
                out.emit_pass_chain(chain.chain_id, AuditPassCode::OmpBetaBarrelTopologyConfirmed);
            }
            ConstructCompartmentIntent::Secreted => out.emit_issue(
                AuditIssueDto::for_chain(
                    chain.chain_id,
                    AuditIssueSeverity::Warning,
                    None,
                    AuditIssueCode::OmpBetaBarrelInSecreted,
                    "Outer-membrane transmembrane β-barrel topology detected under Secreted intent; β-barrel domains insert into outer membranes or require detergent/liposome refolding rather than soluble secretion.".to_owned(),
                )
                .with_remediation(
                    "Switch compartment intent to Membrane or express only a verified soluble periplasmic/accessory domain.",
                )
                .with_typed_action(DiagnosticAction::SwitchIntent(
                    ConstructCompartmentIntent::Membrane,
                )),
            ),
        }
        return;
    }
    match intent {
        ConstructCompartmentIntent::Membrane => {
            // Multimers defer 0-TM Membrane-intent checks to `finalize_complex_level_evaluation`
            // so soluble accessory subunits bridged by a verified PDB co-complex to a TM-positive
            // partner (e.g., `HLA-A` + `B2M`) suppress `NO_TM_IN_MEMBRANE_INTENT` permutation-invariantly.
            if !stoichiometry.is_multimer() {
                out.emit_issue(build_no_tm_in_membrane_intent_issue(chain.chain_id));
            }
        }
        ConstructCompartmentIntent::Secreted => {
            out.emit_pass_chain(
                chain.chain_id,
                AuditPassCode::SecretedEctodomainTopologyPass,
            );
        }
        ConstructCompartmentIntent::Cytosolic => {}
    }
}

enum CropVariantCopyKind {
    MembraneWithSp {
        act_s: u16,
        act_e: u16,
        cs: u16,
        ce: u16,
    },
    Membrane {
        act_s: u16,
        act_e: u16,
    },
    SecretedWithSp {
        act_s: u16,
        act_e: u16,
        cs: u16,
        ce: u16,
    },
    CleavedTag {
        act_s: u16,
        act_e: u16,
        mat_span: ConstructSpan1,
    },
    Soluble {
        act_s: u16,
        act_e: u16,
    },
}

impl CropVariantCopyKind {
    fn classify(
        chain: &ChainViabilityDto,
        intent: ConstructCompartmentIntent,
        crop_decision: &CropDecision,
        action_span: ConstructSpan1,
        include_cleaved_tag: bool,
    ) -> Self {
        let (act_s, act_e) = (action_span.start_1based(), action_span.end_1based());
        let (cs, ce) = match *crop_decision {
            CropDecision::Recommended { span, .. } => (span.start_1based(), span.end_1based()),
            CropDecision::NotNeeded | CropDecision::Abstained { .. } => chain
                .soluble_core_crop
                .as_ref()
                .and_then(|c| c.recommended_span)
                .map_or((0, 0), |s| (s.start_1based(), s.end_1based())),
        };
        let preserve_sp = matches!(
            crop_decision,
            CropDecision::Recommended {
                preserve_native_sp_in_variant: true,
                ..
            }
        );
        let retains_membrane_tm = intent == ConstructCompartmentIntent::Membrane
            && chain.soluble_core_crop.as_ref().is_some_and(
                pvault_core::biophysics::SolubleCoreCropDto::contains_transmembrane_helix,
            );
        if retains_membrane_tm && preserve_sp {
            Self::MembraneWithSp {
                act_s,
                act_e,
                cs,
                ce,
            }
        } else if retains_membrane_tm {
            Self::Membrane { act_s, act_e }
        } else if preserve_sp {
            Self::SecretedWithSp {
                act_s,
                act_e,
                cs,
                ce,
            }
        } else if include_cleaved_tag
            && let Some(mat_span) = retained_cleaved_mature_span(chain, act_s, act_e)
        {
            Self::CleavedTag {
                act_s,
                act_e,
                mat_span,
            }
        } else {
            Self::Soluble { act_s, act_e }
        }
    }
}

fn format_long_idr_remediation_and_action(
    chain: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    idr_span: Option<ConstructSpan1>,
    crop_decision: &CropDecision,
    slice_kind: SliceKind,
) -> (String, Option<DiagnosticAction>) {
    let (cs, ce) = chain
        .soluble_core_crop
        .as_ref()
        .and_then(|c| c.recommended_span)
        .map_or((0, 0), |s| (s.start_1based(), s.end_1based()));
    match classify_idr_locus(chain, idr_span, crop_decision, slice_kind) {
        IdrLocusKind::ExcisedTerminal => {
            if let Some(action_span) = crop_decision_variant_span(crop_decision) {
                let msg = match CropVariantCopyKind::classify(
                    chain,
                    intent,
                    crop_decision,
                    action_span,
                    false,
                ) {
                    CropVariantCopyKind::MembraneWithSp {
                        act_s,
                        act_e,
                        cs,
                        ce,
                    } => format!(
                        "Crop disordered terminal tail(s) to cloneable membrane core ({act_s}..={act_e}, preserving native signal peptide and transmembrane helix/helices; mature membrane core {cs}..={ce})."
                    ),
                    CropVariantCopyKind::Membrane { act_s, act_e } => format!(
                        "Crop disordered terminal tail(s) to structured membrane core ({act_s}..={act_e}, keeping transmembrane helix/helices intact)."
                    ),
                    CropVariantCopyKind::SecretedWithSp {
                        act_s,
                        act_e,
                        cs,
                        ce,
                    } => format!(
                        "Crop disordered terminal tail(s) to cloneable secreted core ({act_s}..={act_e}, preserving native signal peptide; mature core {cs}..={ce})."
                    ),
                    CropVariantCopyKind::Soluble { act_s, act_e }
                    | CropVariantCopyKind::CleavedTag { act_s, act_e, .. } => format!(
                        "Crop disordered terminal tail(s) to structured core ({act_s}..={act_e})."
                    ),
                };
                (msg, Some(DiagnosticAction::CropCore(action_span)))
            } else {
                (
                    "Terminal low-complexity/disordered tail was not auto-cropped into a cloneable variant; inspect 3D confidence and compartment topology before manual truncation."
                        .to_owned(),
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
            (msg, None)
        }
    }
}

fn append_long_disordered_segment_diagnostic(
    chain: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    crop_decision: &CropDecision,
    slice_kind: SliceKind,
    out: &mut DiagnosticSink,
) {
    let (idr_span, provenance) = chain.soluble_core_crop.as_ref().map_or(
        (None, DisorderSpanProvenance::Fallback1d),
        |crop| {
            resolve_long_idr_span_and_provenance(crop).map_or(
                (crop.longest_idr_span(), DisorderSpanProvenance::Fallback1d),
                |(sp, prov)| (Some(sp), prov),
            )
        },
    );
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
    let (severity, message, remediation, action) = match provenance {
        DisorderSpanProvenance::Confirmed3d => {
            let (rem, act) = format_long_idr_remediation_and_action(
                chain,
                intent,
                idr_span,
                crop_decision,
                slice_kind,
            );
            let span_len = idr_span.map_or(chain.longest_idr, |s| s.len_u16());
            (
                AuditIssueSeverity::Warning,
                format!(
                    "3D-confirmed long disordered segment detected (longest 3D-confirmed IDR = {span_len} aa >= 50 aa); elevated proteolysis and crystallization risk."
                ),
                rem,
                act,
            )
        }
        DisorderSpanProvenance::Moderate3dWith1dSignal => (
            AuditIssueSeverity::Info,
            format!(
                "Moderate-confidence / mixed 3D region with 1D disorder signal ({span_lbl} >= 50 aa, below the >= 50 aa pure pLDDT < 50 3D-confirmed threshold); inspect per-residue 3D confidence before truncating."
            ),
            "Region is covered by a 3D template at moderate confidence (pLDDT 50-70 or fragmented < 50 aa pLDDT < 50 sub-runs); inspect local per-residue 3D confidence, secondary structure, and functional motifs before manually cropping."
                .to_owned(),
            None,
        ),
        DisorderSpanProvenance::Fallback1d => {
            let has_full_3d_coverage = chain
                .surface_audit
                .as_ref()
                .and_then(|sa| sa.template_coverage_pct)
                .is_some_and(|cov| cov >= 90);
            if has_full_3d_coverage {
                (
                    AuditIssueSeverity::Info,
                    format!(
                        "Moderate-confidence / mixed 3D region with 1D disorder signal ({span_lbl} >= 50 aa, below the >= 50 aa pure pLDDT < 50 3D-confirmed threshold); inspect per-residue 3D confidence before truncating."
                    ),
                    "Region is covered by a 3D template at moderate confidence (pLDDT 50-70 or fragmented < 50 aa pLDDT < 50 sub-runs); inspect local per-residue 3D confidence, secondary structure, and functional motifs before manually cropping."
                        .to_owned(),
                    None,
                )
            } else {
                (
                    AuditIssueSeverity::Info,
                    format!(
                        "1D fallback disorder prediction (TOP-IDP25 / SEG-20 over 3D-unobserved region {span_lbl} >= 50 aa); verify against AlphaFold/PDB 3D structure before truncating."
                    ),
                    "1D disorder predictors are INFO-only without 3D structural confirmation; run AlphaFold/ColabFold or inspect a full-length 3D template before manually cropping this region."
                        .to_owned(),
                    None,
                )
            }
        }
    };
    out.emit_issue(
        AuditIssueDto::for_chain(
            chain.chain_id,
            severity,
            idr_span,
            AuditIssueCode::LongDisorderedSegment,
            message,
        )
        .with_remediation(remediation)
        .with_opt_typed_action(action),
    );
}

fn resolve_low_complexity_homopolymer_issue(
    chain: &ChainViabilityDto,
    complexity: SequenceComplexityClass,
    one_d_ctx: OneDDiagnosticsContext,
) -> Option<(Option<ConstructSpan1>, String, &'static str)> {
    let aromatic_span = one_d_ctx.tract_hazards.aromatic_run_span;
    if let Some(low_cx) = LowComplexityPresentation::from_complexity(complexity) {
        let is_periodic = matches!(
            low_cx,
            LowComplexityPresentation::DomainlessPeriodicTandemRepeat { .. }
        );
        let is_aromatic = one_d_ctx.tract_hazards.is_aromatic_insoluble(chain);
        let entropy_clause = low_cx.entropy_clause();
        let gravy = chain.gravy.unwrap_or(0.0);
        let seq_len = chain.seq_len;
        let (msg, rem) = match (is_periodic, is_aromatic) {
            (true, true) => (
                format!(
                    "Domainless periodic aromatic tandem-repeat sequence detected (no resolved Pfam/DOMAK domains or 3D structural template; {entropy_clause}; GRAVY = {gravy:+.2}): aromatic tandem repeats drive severe π-stacking aggregation and insolubility."
                ),
                "Replace or interrupt the aromatic tandem-repeat tract before recombinant expression.",
            ),
            (true, false) => (
                format!(
                    "Domainless periodic synthetic tandem-repeat sequence detected (no resolved Pfam/DOMAK domains or 3D structural template; {entropy_clause}; {seq_len} aa): low-complexity engineered linker or repeat tract without a folded globular domain."
                ),
                "Verify that this sequence is an intentional standalone synthetic linker/repeat tract or attach a folded globular target domain before expression.",
            ),
            (false, true) => (
                format!(
                    "Extreme low-complexity aromatic homopolymer detected ({entropy_clause}; GRAVY = {gravy:+.2}): poly-Trp/Tyr/Phe repeats drive severe π-stacking aggregation and insolubility despite negative Kyte–Doolittle GRAVY."
                ),
                "Replace or interrupt the extreme aromatic homopolymer tract before recombinant expression; Kyte–Doolittle GRAVY underestimates aromatic insolubility.",
            ),
            (false, false) => (
                format!(
                    "Extreme low-complexity/homopolymer composition detected ({entropy_clause}; {seq_len} aa): non-globular repeat sequence with severe synthesis, misfolding, or precipitation risk."
                ),
                "Verify the input sequence is a genuine target polypeptide rather than a synthetic homopolymer or degenerate repeat tract before expression.",
            ),
        };
        return Some((aromatic_span, msg, rem));
    }
    aromatic_span.map(|span| {
        (
            Some(span),
            format!(
                "Extreme aromatic homopolymer tract detected at aa {}..={} ({} aa of contiguous F/W/Y): severe π-stacking aggregation and inclusion-body insolubility risk despite negative Kyte–Doolittle GRAVY on Trp/Tyr.",
                span.start_1based(),
                span.end_1based(),
                span.len_u16(),
            ),
            "Truncate or interrupt the contiguous aromatic (F/W/Y) repeat tract or verify construct boundaries before recombinant expression.",
        )
    })
}

/// Single-authority mature-frame homopolymer & aromatic insolubility renderer executing across ALL
/// expression intents (`Cytosolic`, `Secreted`, `Membrane`).
fn append_low_complexity_homopolymer_diagnostic(
    chain: &ChainViabilityDto,
    complexity: SequenceComplexityClass,
    one_d_ctx: OneDDiagnosticsContext,
    out: &mut DiagnosticSink,
) {
    if let Some((span, msg, rem)) =
        resolve_low_complexity_homopolymer_issue(chain, complexity, one_d_ctx)
    {
        out.emit_issue(
            AuditIssueDto::for_chain(
                chain.chain_id,
                AuditIssueSeverity::Warning,
                span,
                AuditIssueCode::LowComplexityHomopolymer,
                msg,
            )
            .with_remediation(rem),
        );
    }
}

fn append_chain_gravy_diagnostic(slice: &AuditedSlice<'_>, out: &mut DiagnosticSink) {
    let chain = slice.chain;
    let policy = slice.policy;
    let intent = policy.intent;
    match slice.positive_gravy_outcome {
        PositiveGravyOutcome::Abstained => {}
        PositiveGravyOutcome::PositiveGravyWarning { eval_gravy } => {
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
            out.emit_issue(
                AuditIssueDto::for_chain(
                    chain.chain_id,
                    AuditIssueSeverity::Info,
                    None,
                    AuditIssueCode::PositiveGravyHydrophobic,
                    msg,
                )
                .with_remediation(rem),
            );
        }
        PositiveGravyOutcome::GlobularOrderAndHydropathyPass => {
            out.emit_pass_chain(
                chain.chain_id,
                AuditPassCode::GlobularOrderAndHydropathyPass,
            );
        }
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
    out: &mut DiagnosticSink,
) {
    let Some(action_span) = crop_decision_variant_span(crop_decision) else {
        return;
    };
    if out.has_crop_core_action() {
        return;
    }
    let Some(crop) = chain.soluble_core_crop.as_ref() else {
        return;
    };
    let (msg, rem) = match CropVariantCopyKind::classify(
        chain,
        intent,
        crop_decision,
        action_span,
        true,
    ) {
        CropVariantCopyKind::MembraneWithSp {
            act_s,
            act_e,
            cs,
            ce,
        } => (
            format!(
                "Recommended cloneable membrane core crop ({act_s}..={act_e}, retaining native signal peptide and transmembrane helix/helices; mature membrane core {cs}..={ce}) trims {} C-term disordered tail residue(s).",
                crop.trimmed_c_term_residues
            ),
            format!(
                "Crop construct to cloneable membrane core ({act_s}..={act_e}, preserving native signal peptide and transmembrane helix/helices)."
            ),
        ),
        CropVariantCopyKind::Membrane { act_s, act_e } => (
            format!(
                "Recommended membrane core crop ({act_s}..={act_e}, retaining transmembrane helix/helices) trims {} N-term and {} C-term disordered tail residue(s).",
                crop.trimmed_n_term_residues, crop.trimmed_c_term_residues
            ),
            format!(
                "Crop construct to structured membrane core ({act_s}..={act_e}, keeping transmembrane helix/helices intact)."
            ),
        ),
        CropVariantCopyKind::SecretedWithSp {
            act_s,
            act_e,
            cs,
            ce,
        } => (
            format!(
                "Recommended cloneable core crop ({act_s}..={act_e}, retaining native signal peptide; mature core {cs}..={ce}) trims {} C-term disordered/TM overhang residue(s).",
                crop.trimmed_c_term_residues
            ),
            format!(
                "Crop construct to cloneable secreted core ({act_s}..={act_e}, preserving native signal peptide)."
            ),
        ),
        CropVariantCopyKind::CleavedTag {
            act_s,
            act_e,
            mat_span,
        } => (
            format!(
                "Recommended cloneable soluble core crop ({act_s}..={act_e}, retaining cleavable tag; mature core {}..={}) trims {} N-term and {} C-term disordered/terminal overhang residue(s).",
                mat_span.start_1based(),
                mat_span.end_1based(),
                crop.trimmed_n_term_residues,
                crop.trimmed_c_term_residues
            ),
            format!(
                "Crop construct to cloneable soluble core ({act_s}..={act_e}, preserving cleavable tag)."
            ),
        ),
        CropVariantCopyKind::Soluble { act_s, act_e } => (
            format!(
                "Recommended soluble core crop ({act_s}..={act_e}) trims {} N-term and {} C-term disordered/terminal overhang residue(s).",
                crop.trimmed_n_term_residues, crop.trimmed_c_term_residues
            ),
            format!("Crop construct to soluble core ({act_s}..={act_e})."),
        ),
    };
    out.emit_issue(
        AuditIssueDto::for_chain(
            chain.chain_id,
            AuditIssueSeverity::Info,
            Some(action_span),
            AuditIssueCode::SolubleCoreCropAvailable,
            msg,
        )
        .with_remediation(rem)
        .with_typed_action(DiagnosticAction::CropCore(action_span)),
    );
}

pub(super) fn append_chain_disorder_and_gravy_diagnostics(
    slice: &AuditedSlice<'_>,
    out: &mut DiagnosticSink,
) {
    let chain = slice.chain;
    let policy = slice.policy;
    let crop_decision = slice.crop_decision;
    let one_d_ctx = slice.one_d_ctx;
    let intent = policy.intent;
    if let CropDecision::Abstained { reason, .. } = crop_decision {
        out.emit_skipped_chain(
            chain.chain_id,
            AuditSkippedCode::SolubleCoreCropSkipped,
            reason.clone(),
        );
    }
    if chain.longest_idr >= 50 {
        append_long_disordered_segment_diagnostic(
            chain,
            intent,
            crop_decision,
            slice.slice_kind,
            out,
        );
    }
    append_low_complexity_homopolymer_diagnostic(chain, slice.biology.complexity, one_d_ctx, out);
    append_chain_gravy_diagnostic(slice, out);
    if !slice.slice_kind.is_cropped() {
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
                "Consider shifting buffer pH away from pI: {ac_buf} (Z = {ac_z:+.1}) or {ba_buf} (Z = {ba_z:+.1}) with >= 150 mM NaCl."
            )
        }
        (Some((esc_buf, esc_z)), None) | (None, Some((esc_buf, esc_z))) => {
            format!(
                "Consider shifting buffer pH away from pI using {esc_buf} (Z = {esc_z:+.1}) with >= 150 mM NaCl."
            )
        }
        (None, None) => {
            "Consider higher ionic strength (300-500 mM NaCl + 5-10% glycerol) or screening buffer pH away from the isoelectric point to reduce aggregation."
                .to_owned()
        }
    }
}

/// Emits chain-level pH 7.40 Bjellqvist isoelectric diagnostic (`ISOELECTRIC_CRASH_PH74` or
/// `BufferSolubilityPh74Pass`) strictly for `ConstructCompartmentIntent::Cytosolic` chains using
/// the canonical `pvault-core` centi-pH SSOT (`INV-W3B-BUFFER-SSOT-1`; zero buffer-conflict
/// warnings on `Secreted` or `Membrane`; zero unnormalized `|Z| < 1.50` heuristics).
fn emit_chain_ph74_buffer_diagnostic(
    chain_id: u32,
    intent: ConstructCompartmentIntent,
    buf_opt: Option<&pvault_core::biophysics::IsoelectricBufferAuditDto>,
    stoichiometry: ComplexStoichiometryKind,
    out: &mut DiagnosticSink,
) {
    if intent != ConstructCompartmentIntent::Cytosolic {
        return;
    }
    let Some(buf) = buf_opt else {
        return;
    };
    if buf.is_empty_slice() {
        out.emit_pass_chain(chain_id, AuditPassCode::BufferSolubilityPh74Pass);
        return;
    }
    if buf.crashes_1d_at_ph74() {
        let cys_note = if buf.non_titratable_cys_masked > 0 {
            format!(
                " ({} non-titratable disulfide/metal Cys masked)",
                buf.non_titratable_cys_masked
            )
        } else {
            String::new()
        };
        let (sev, cutoff_label) = if !stoichiometry.is_multimer()
            && pvault_core::biophysics::is_extreme_ph74_isoelectric_crash(buf.active_pi)
        {
            (AuditIssueSeverity::Warning, "<= 0.30")
        } else {
            (AuditIssueSeverity::Info, "<= 0.50")
        };
        out.emit_issue(
            AuditIssueDto::for_chain(
                chain_id,
                sev,
                None,
                AuditIssueCode::IsoelectricCrashPh74,
                format!(
                    "Isoelectric precipitation zone at pH 7.40: active pI = {:.2}{cys_note}, net charge Z(pH 7.40) = {:+.2} (|7.40 - pI| {cutoff_label} proximity to isoelectric point risks aggregation during IMAC/lysis).",
                    buf.active_pi, buf.net_charge_ph74
                ),
            )
            .with_remediation(format_buffer_escape_remediation(buf)),
        );
    } else {
        out.emit_pass_chain(chain_id, AuditPassCode::BufferSolubilityPh74Pass);
    }
}

pub(super) fn append_chain_buffer_and_chemical_diagnostics(
    slice: &AuditedSlice<'_>,
    out: &mut DiagnosticSink,
) {
    emit_chain_ph74_buffer_diagnostic(
        slice.chain.chain_id,
        slice.policy.intent,
        slice.chain.buffer_audit.as_ref(),
        slice.stoichiometry,
        out,
    );

    if !slice
        .opt_out_collapse_mask
        .collapses_cytosolic_protein_sol()
    {
        append_cytosolic_protein_sol_diagnostics(
            slice.chain,
            slice.policy,
            slice.biology,
            slice.crop_decision,
            slice.one_d_ctx.protein_sol_outcome,
            out,
        );
    }
    append_poly_gln_amyloid_diagnostic(
        slice.chain,
        slice.policy,
        slice.one_d_ctx.tract_hazards.poly_gln_span,
        out,
    );
    if !slice.opt_out_collapse_mask.collapses_secreted_nglyc() {
        append_secreted_nglyc_diagnostics(
            slice.chain,
            slice.policy,
            slice.biology,
            slice.raw_membrane_n_term_topology,
            slice.nglyc_sites,
            out,
        );
    }
}

fn append_poly_gln_amyloid_diagnostic(
    chain: &ChainViabilityDto,
    policy: AuditPolicyContext,
    poly_gln_span: Option<ConstructSpan1>,
    out: &mut DiagnosticSink,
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
    out.emit_issue(
        AuditIssueDto::for_chain(
            chain.chain_id,
            AuditIssueSeverity::Warning,
            Some(span),
            AuditIssueCode::PolyGlnAmyloidRisk,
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

fn format_protein_sol_low_complexity_skip(low_cx: LowComplexityPresentation) -> String {
    let clause = low_cx.entropy_clause();
    match low_cx {
        LowComplexityPresentation::DomainlessPeriodicTandemRepeat { .. } => format!(
            "Domainless periodic synthetic tandem-repeat composition (no resolved domains or 3D template; {clause}) is outside the E. coli soluble globular applicability domain of Protein-Sol (Hebditch et al., 2017); cytosolic solubility scoring skipped."
        ),
        LowComplexityPresentation::LowEntropyHomopolymer { .. } => format!(
            "Extreme low-complexity/homopolymer composition ({clause} applicability floor); E. coli globular Protein-Sol (Hebditch et al., 2017) solubility prediction skipped."
        ),
        LowComplexityPresentation::CysHomopolymerBound => format!(
            "Extreme low-complexity/homopolymer composition ({clause}); E. coli globular Protein-Sol (Hebditch et al., 2017) solubility prediction skipped."
        ),
    }
}

fn append_cytosolic_protein_sol_diagnostics(
    chain: &ChainViabilityDto,
    policy: AuditPolicyContext,
    biology: ChainBiologyClass,
    crop_decision: &CropDecision,
    protein_sol_outcome: Option<pvault_core::biophysics::ProteinSolEvalOutcome>,
    out: &mut DiagnosticSink,
) {
    use pvault_core::biophysics::{
        PROTEIN_SOL_LOW_THRESHOLD, PROTEIN_SOL_MIN_RESIDUES, PROTEIN_SOL_POP_AVG_SCALED,
        SEG_APPLICABILITY_MIN_ENTROPY_BITS,
    };

    let skip_msg = match evaluate_protein_sol_audit_outcome(
        chain,
        policy,
        biology,
        crop_decision,
        protein_sol_outcome,
    ) {
        ProteinSolAuditOutcome::SkippedNonCytosolicIntent(intent) => format!(
            "Expression intent is '{}' (not Cytosolic); E. coli cell-free Protein-Sol (Hebditch et al., 2017) solubility prediction skipped.",
            intent.as_str()
        ),
        ProteinSolAuditOutcome::SkippedNonEcoliHost(host) => format!(
            "Expression host is '{}' (not E. coli); E. coli cell-free Protein-Sol (Hebditch et al., 2017; Niwa et al., 2009 eSOL) solubility prediction skipped because the model is calibrated strictly for E. coli cytoplasm.",
            host.display_label()
        ),
        ProteinSolAuditOutcome::SkippedOuterMembraneBetaBarrel => {
            "Outer-membrane β-barrel topology is outside the E. coli soluble cytoplasmic applicability domain of Protein-Sol (Hebditch et al., 2017); cytosolic solubility scoring skipped."
                .to_owned()
        }
        ProteinSolAuditOutcome::SkippedLowComplexity(low_cx) => {
            format_protein_sol_low_complexity_skip(low_cx)
        }
        ProteinSolAuditOutcome::SkippedSegLowComplexity {
            shannon_entropy_bits,
        } => format!(
            "Extreme low-complexity/homopolymer composition (Wootton–Federhen 20-AA Shannon entropy H = {shannon_entropy_bits:.2} bits < {SEG_APPLICABILITY_MIN_ENTROPY_BITS:.2} bits applicability floor); E. coli globular Protein-Sol (Hebditch et al., 2017) solubility prediction skipped."
        ),
        ProteinSolAuditOutcome::SkippedTooShortCanonical { canonical_len } => format!(
            "Mature polypeptide canonical length ({canonical_len} aa) is below the Protein-Sol minimum ({PROTEIN_SOL_MIN_RESIDUES} aa); cytosolic expression solubility prediction skipped."
        ),
        ProteinSolAuditOutcome::SkippedMultiPassTm { tm_helices } => format!(
            "Multi-pass integral membrane topology ({tm_helices} α-helical TM spans) is outside the E. coli soluble cytoplasmic applicability domain of Protein-Sol (Hebditch et al., 2017); cytosolic solubility scoring skipped."
        ),
        ProteinSolAuditOutcome::SkippedTmPresent { tm_helices } => format!(
            "Transmembrane topology ({tm_helices} α-helical TM span(s) present on this slice) is outside the E. coli soluble cytoplasmic applicability domain of Protein-Sol (Hebditch et al., 2017); cytosolic solubility scoring skipped."
        ),
        ProteinSolAuditOutcome::SkippedTooShortMature { mature_len } => format!(
            "Mature polypeptide length ({mature_len} aa) is below the Protein-Sol minimum ({PROTEIN_SOL_MIN_RESIDUES} aa); cytosolic expression solubility prediction skipped."
        ),
        ProteinSolAuditOutcome::NonFiniteAbstain => return,
        ProteinSolAuditOutcome::Pass => {
            // INV-AUDIT-RETIRE-PSOL-MODERATE-4: binary partition at `PROTEIN_SOL_LOW_THRESHOLD` (0.35);
            // `0.35..0.45` falls inside 1D regression noise and passes cleanly while keeping numeric
            // `chain.protein_sol_score` populated on the DTO.
            out.emit_pass_chain(
                chain.chain_id,
                AuditPassCode::CytosolicExpressionSolubilityPass,
            );
            return;
        }
        ProteinSolAuditOutcome::LowSolubility { score } => {
            let mature_span = chain
                .cleavage_profile
                .as_ref()
                .and_then(|cp| cp.mature_span);
            let attached_enhancer = chain
                .cleavage_profile
                .as_ref()
                .and_then(pvault_core::biophysics::CleavageMatureProfileDto::attached_solubility_enhancer);
            let (severity, msg, rem) = if let Some(enhancer) = attached_enhancer {
                (
                    AuditIssueSeverity::Info,
                    format!(
                        "Low predicted E. coli cytosolic solubility for mature cargo: Protein-Sol scaled score = {score:.3} (< {PROTEIN_SOL_LOW_THRESHOLD:.2}; E. coli population average = {PROTEIN_SOL_POP_AVG_SCALED:.2}). Solubility-enhancing fusion partner ({enhancer}) is attached to mitigate inclusion-body formation during expression."
                    ),
                    format!(
                        "Watch for post-cleavage precipitation once protease removes {enhancer}: keep the carrier attached during functional assays if possible, or screen cleavage buffers/pH/additives (150–300 mM NaCl, 5–10% glycerol, 16–18 °C) before tag removal."
                    ),
                )
            } else {
                (
                    AuditIssueSeverity::Warning,
                    format!(
                        "Low predicted E. coli cytosolic solubility: Protein-Sol scaled score = {score:.3} (< {PROTEIN_SOL_LOW_THRESHOLD:.2}; E. coli population average = {PROTEIN_SOL_POP_AVG_SCALED:.2})."
                    ),
                    "Fuse to an N-terminal solubility enhancer (His6-MBP, His6-SUMO, or His6-Trx) and express at 16–18 °C (or screen soluble orthologs)."
                        .to_owned(),
                )
            };
            out.emit_issue(
                AuditIssueDto::for_chain(
                    chain.chain_id,
                    severity,
                    mature_span,
                    AuditIssueCode::CytosolicExpressionSolubilityLow,
                    msg,
                )
                .with_remediation(rem),
            );
            return;
        }
    };
    out.emit_skipped_chain(
        chain.chain_id,
        AuditSkippedCode::CytosolicExpressionSolubilitySkipped,
        skip_msg,
    );
}

pub(super) const ORGANELLE_NO_EXP_3D_SKIP_REASON: &str = "Mature-PDB N-terminal overhang check skipped: no experimental PDB 3D reference (>=80% id, >=40 aa).";

/// Emits objective experimental mature-PDB N-terminal overhang findings and eukaryotic `Secreted`
/// C-terminal `[KH]DEL` ER-retention motif warnings (`AuditIssueCode::OrganelleTargetingSignalDetected`),
/// or an explicit `INV-SCI-EXTERNAL-ORACLE-1` `Skipped` abstention record
/// (`AuditSkippedCode::OrganelleTargetingCheckSkipped`) when no qualifying experimental 3D
/// mature-structure reference is present and no ER-retention motif was found (`INV-4`,
/// `INV-AUDIT-STAGE-SSOT-4`).
pub(super) fn append_chain_organelle_targeting_diagnostic(
    chain: &ChainViabilityDto,
    audit: &OrganelleTargetingAudit,
    opt_out_collapse_mask: ComplexOptOutCollapseMask,
    out: &mut DiagnosticSink,
) {
    match &audit.pdb_n_overhang {
        ExperimentalNTermOverhangOutcome::NotApplicable
        | ExperimentalNTermOverhangOutcome::NoneDetected => {}
        ExperimentalNTermOverhangOutcome::Skipped(
            OrganelleTargetingAbstention::NoExperimental3dReference,
        ) => {
            if audit.er_retention.is_none() && !opt_out_collapse_mask.defers_organelle_skip() {
                out.emit_skipped_chain(
                    chain.chain_id,
                    AuditSkippedCode::OrganelleTargetingCheckSkipped,
                    ORGANELLE_NO_EXP_3D_SKIP_REASON,
                );
            }
        }
        ExperimentalNTermOverhangOutcome::Detected {
            template_accession,
            overhang_span,
            mature_boundary_1based,
            template_pct_id,
            has_organelle_hint,
        } => {
            let s = overhang_span.start_1based();
            let e = overhang_span.end_1based();
            let len = overhang_span.len_u16();
            let bound = mature_boundary_1based.get();
            let severity = if *has_organelle_hint {
                AuditIssueSeverity::Warning
            } else {
                AuditIssueSeverity::Info
            };
            let hint_note = if *has_organelle_hint {
                " Curated organelle compartment annotations indicate a probable transit/targeting presequence that is not processed in recombinant expression."
            } else {
                " Verify whether this N-terminal extension is an uncleaved targeting presequence, propeptide, or native disordered region."
            };
            let msg = format!(
                "Experimental mature PDB template {template_accession} ({template_pct_id}% identity) starts at residue {bound}, leaving an unmodeled N-terminal overhang at aa {s}..={e} ({len} aa).{hint_note}"
            );
            let rem = format!(
                "If aa {s}..={e} is an uncleaved organelle transit peptide or propeptide, truncate it and initiate expression at mature residue {bound} (prepend initiator Met for cytosolic expression) to match experimental template {template_accession}."
            );
            out.emit_issue(
                AuditIssueDto::for_chain(
                    chain.chain_id,
                    severity,
                    Some(*overhang_span),
                    AuditIssueCode::OrganelleTargetingSignalDetected,
                    msg,
                )
                .with_remediation(rem),
            );
        }
    }

    if let Some(hit) = audit.er_retention {
        let motif = hit.label();
        let s = hit.motif_span.start_1based();
        let e = hit.motif_span.end_1based();
        let msg = format!(
            "C-terminal ER-retention signal {motif} (Munro & Pelham 1987; Raykhel et al. 2007) detected at aa {s}..={e} under eukaryotic Secreted intent; KDELR receptors retrieve tagged proteins from the Golgi back to the ER lumen, blocking extracellular secretion."
        );
        let rem = format!(
            "Delete or mutate the C-terminal {motif} signal (aa {s}..={e}), or append a non-KDELR C-terminal affinity tag downstream of residue {e} to block ER retrieval and restore secretion."
        );
        out.emit_issue(
            AuditIssueDto::for_chain(
                chain.chain_id,
                AuditIssueSeverity::Warning,
                Some(hit.motif_span),
                AuditIssueCode::OrganelleTargetingSignalDetected,
                msg,
            )
            .with_remediation(rem),
        );
    }
}

fn select_strongest_nglyc_evidence(
    sites: &[&ClassifiedNglycSite],
    fallback: &ClassifiedNglycSite,
) -> pvault_core::biophysics::CalibratedDiagnosticEvidence {
    let best = sites
        .iter()
        .copied()
        .max_by(|a, b| {
            a.posterior
                .p_glycosylated
                .total_cmp(&b.posterior.p_glycosylated)
                .then_with(|| b.span.start_1based().cmp(&a.span.start_1based()))
        })
        .unwrap_or(fallback);
    pvault_core::biophysics::project_nglyc_diagnostic_evidence(&best.posterior)
}

fn append_fc_n297_only_nglyc_diagnostic(
    chain: &ChainViabilityDto,
    fc_sites: &[&ClassifiedNglycSite],
    intent_label: &str,
    out: &mut DiagnosticSink,
) {
    let Some(&first_fc) = fc_sites.first() else {
        return;
    };
    let first_span = first_fc.span;
    let nglyc_ev = select_strongest_nglyc_evidence(fc_sites, first_fc);
    out.emit_issue(
        AuditIssueDto::for_chain(
            chain.chain_id,
            AuditIssueSeverity::Info,
            Some(first_span),
            AuditIssueCode::SecretedNGlycosylation,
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
    out: &mut DiagnosticSink,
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
        AuditIssueSeverity::Warning
    } else {
        AuditIssueSeverity::Info
    };
    let (message, combined_rem) =
        format_nglyc_message_and_remediation(ctx, &active_sites, first_span, is_fab_warning);
    let best_pool = if is_fab_warning {
        ctx.fab_var_sites
    } else {
        active_sites.as_slice()
    };
    let nglyc_ev = select_strongest_nglyc_evidence(best_pool, first_site);
    out.emit_issue(
        AuditIssueDto::for_chain(
            chain.chain_id,
            severity,
            Some(first_span),
            AuditIssueCode::SecretedNGlycosylation,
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
    out: &mut DiagnosticSink,
) {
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
        out.emit_skipped_chain(
            chain.chain_id,
            AuditSkippedCode::SecretedNglycSkipped,
            format!(
                "Transmembrane N-linked glycosylation loop sidedness lies in the Chow abstention band (0.20 < P_lumenal < 0.80) under {intent_label} intent; abstaining from lumenal vs. cytosolic sequon assignment ({} TM-cleared N-X-[S/T] motif(s)).",
                nglyc_sites.len()
            ),
        );
    } else {
        out.emit_pass_chain(chain.chain_id, AuditPassCode::SecretedNglycPass);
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

fn format_ecoli_secreted_nglyc_skip_message(
    policy: AuditPolicyContext,
    biology: ChainBiologyClass,
    nglyc_sites: &[ClassifiedNglycSite],
) -> String {
    let (confident_mature_cnt, _) = count_confident_mature_nglyc(nglyc_sites);
    let host_warn_note = if policy.host == ExpressionHost::EColi
        && policy.intent == ConstructCompartmentIntent::Secreted
        && biology.authoritative_kingdom.is_eukaryotic()
        && confident_mature_cnt >= EUKARYOTIC_OBLIGATE_NGLYC_MIN_SEQUONS
    {
        "; see HOST_EXPRESSION_INCOMPATIBILITY warning for eukaryotic glycoprotein host guidance"
    } else {
        ""
    };
    format!(
        "Expression host is 'E. coli' under '{}' intent; eukaryotic ER/Golgi OST N-linked glycosylation sequon check skipped (E. coli lacks eukaryotic ER oligosaccharyltransferase; {} N-X-[S/T] motif(s) are not glycosylated in bacterial periplasm or membranes{host_warn_note}).",
        policy.intent.as_str(),
        nglyc_sites.len()
    )
}

pub(crate) fn append_secreted_nglyc_diagnostics(
    chain: &ChainViabilityDto,
    policy: AuditPolicyContext,
    biology: ChainBiologyClass,
    raw_membrane_n_term_topology: MembraneNTermTopology,
    nglyc_sites: &[ClassifiedNglycSite],
    out: &mut DiagnosticSink,
) {
    let topology = biology.topology;
    let intent = policy.intent;
    let is_secreted_or_membrane = matches!(
        intent,
        ConstructCompartmentIntent::Secreted | ConstructCompartmentIntent::Membrane
    );
    if !policy.effective_host.has_eukaryotic_er_ost() && is_secreted_or_membrane {
        out.emit_skipped_chain(
            chain.chain_id,
            AuditSkippedCode::SecretedNglycSkipped,
            format_ecoli_secreted_nglyc_skip_message(policy, biology, nglyc_sites),
        );
        return;
    }

    if topology.is_outer_membrane_beta_barrel() && is_secreted_or_membrane {
        out.emit_skipped_chain(
            chain.chain_id,
            AuditSkippedCode::SecretedNglycSkipped,
            format!(
                "Outer-membrane bacterial β-barrel topology detected (Wimley 2003; PF01389/CL0193/outer_membrane); eukaryotic ER/Golgi N-linked glycosylation sequon check skipped ({} N-X-[S/T] motif(s) inactive in Gram-negative outer membranes).",
                nglyc_sites.len()
            ),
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
                out.emit_skipped_chain(
                    chain.chain_id,
                    AuditSkippedCode::SecretedNglycSkipped,
                    format!(
                        "Transmembrane N-linked glycosylation orientation is indeterminate under Secreted intent (equal K+R positive-inside counts without signal peptide); abstaining from lumenal vs. cytosolic sequon assignment ({} TM-cleared N-X-[S/T] motif(s)).",
                        nglyc_sites.len()
                    ),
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
                out.emit_skipped_chain(
                    chain.chain_id,
                    AuditSkippedCode::SecretedNglycSkipped,
                    format!(
                        "Membrane N-linked glycosylation orientation is indeterminate (equal K+R positive-inside counts or 0 TM helices without signal peptide); abstaining from lumenal vs. cytosolic sequon assignment ({} TM-cleared N-X-[S/T] motif(s)).",
                        nglyc_sites.len()
                    ),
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
            out.emit_skipped_chain(
                chain.chain_id,
                AuditSkippedCode::SecretedNglycSkipped,
                format!(
                    "Expression intent is '{}' (not Secreted/Membrane); eukaryotic ER/Golgi N-linked glycosylation sequon check skipped ({} N-X-[S/T] motif(s) inactive).",
                    intent.as_str(),
                    nglyc_sites.len()
                ),
            );
        }
    }
}

#[cfg(test)]
mod wave2_presentation_and_origin_tests {
    use super::*;
    use crate::chain_eval::COMPOSITE_CHIMERA_FURIN_LIABILITY_LABEL;

    #[test]
    fn low_complexity_presentation_partitions_disjointly_at_500_milli_bits() {
        assert_eq!(
            LowComplexityPresentation::from_complexity(SequenceComplexityClass::Normal),
            None
        );
        assert_eq!(
            LowComplexityPresentation::from_complexity(SequenceComplexityClass::LowComplexity {
                shannon_entropy_milli_bits: None,
            }),
            Some(LowComplexityPresentation::CysHomopolymerBound)
        );
        // `biology.rs` rounds H in [0.4995, 0.5000) to Some(500) -> MUST stay LowEntropyHomopolymer
        assert_eq!(
            LowComplexityPresentation::from_complexity(SequenceComplexityClass::LowComplexity {
                shannon_entropy_milli_bits: Some(500),
            }),
            Some(LowComplexityPresentation::LowEntropyHomopolymer { bits: 0.5 })
        );
        // Stage 4 periodic tandem repeat clamps strictly to >= 501 -> DomainlessPeriodicTandemRepeat
        assert_eq!(
            LowComplexityPresentation::from_complexity(SequenceComplexityClass::LowComplexity {
                shannon_entropy_milli_bits: Some(501),
            }),
            Some(LowComplexityPresentation::DomainlessPeriodicTandemRepeat { bits: 0.501 })
        );
        let skip_500 = format_low_complexity_boundary_cap_skip_reason(
            LowComplexityPresentation::LowEntropyHomopolymer { bits: 0.50 },
        );
        assert!(skip_500.contains("homopolymer"));
        let skip_501 = format_low_complexity_boundary_cap_skip_reason(
            LowComplexityPresentation::DomainlessPeriodicTandemRepeat { bits: 0.72 },
        );
        assert!(skip_501.contains("periodic synthetic tandem-repeat"));
    }

    #[test]
    fn protease_linker_origin_single_authority_separates_natural_from_composite_chimera() {
        assert_eq!(
            ProteaseLinkerOrigin::classify(
                LinkerClass::NaturalInterdomain,
                COMPOSITE_CHIMERA_FURIN_LIABILITY_LABEL,
            ),
            ProteaseLinkerOrigin::EngineeredOrCompositeChimera
        );
        assert_eq!(
            ProteaseLinkerOrigin::classify(
                LinkerClass::NaturalInterdomain,
                "Furin/PCSK endoprotease cleavage site (R-x-[RK]-R-{P})",
            ),
            ProteaseLinkerOrigin::NaturalSingleTemplate
        );
        for cls in [
            LinkerClass::FlexibleGs,
            LinkerClass::RigidHelicalEaaak,
            LinkerClass::RigidProlinePapap,
            LinkerClass::HydrophobicCollapseRisk,
        ] {
            assert_eq!(
                ProteaseLinkerOrigin::classify(
                    cls,
                    "Furin/PCSK endoprotease cleavage site (R-x-[RK]-R-{P})"
                ),
                ProteaseLinkerOrigin::EngineeredOrCompositeChimera
            );
        }
    }

    #[test]
    fn deduplicated_low_complexity_and_aromatic_branches_preserve_exact_copy() {
        let mut chain = crate::tests::fixtures::test_stub_chain(1, "lc_test", 40);
        chain.gravy = Some(-0.90);
        let run_span = ConstructSpan1::from_raw_1based(5, 20);
        let arom_ctx = OneDDiagnosticsContext {
            tract_hazards: crate::chain_eval::biology::TractHazards {
                aromatic_run_span: run_span,
                ..crate::chain_eval::biology::TractHazards::default()
            },
            ..OneDDiagnosticsContext::default()
        };

        // 1. Periodic + aromatic
        let (sp1, msg1, _) = resolve_low_complexity_homopolymer_issue(
            &chain,
            SequenceComplexityClass::LowComplexity {
                shannon_entropy_milli_bits: Some(720),
            },
            arom_ctx,
        )
        .expect("periodic aromatic");
        assert_eq!(sp1, run_span);
        assert!(msg1.starts_with("Domainless periodic aromatic tandem-repeat sequence detected"));

        // 2. Periodic + non-aromatic
        let (sp2, msg2, _) = resolve_low_complexity_homopolymer_issue(
            &chain,
            SequenceComplexityClass::LowComplexity {
                shannon_entropy_milli_bits: Some(720),
            },
            OneDDiagnosticsContext::default(),
        )
        .expect("periodic synthetic");
        assert_eq!(sp2, None);
        assert!(msg2.starts_with("Domainless periodic synthetic tandem-repeat sequence detected"));

        // 3. Homopolymer + aromatic
        let (_, msg3, _) = resolve_low_complexity_homopolymer_issue(
            &chain,
            SequenceComplexityClass::LowComplexity {
                shannon_entropy_milli_bits: Some(400),
            },
            arom_ctx,
        )
        .expect("homopolymer aromatic");
        assert!(msg3.starts_with("Extreme low-complexity aromatic homopolymer detected"));

        // 4. Homopolymer + non-aromatic
        let (_, msg4, _) = resolve_low_complexity_homopolymer_issue(
            &chain,
            SequenceComplexityClass::LowComplexity {
                shannon_entropy_milli_bits: Some(400),
            },
            OneDDiagnosticsContext::default(),
        )
        .expect("homopolymer non-aromatic");
        assert!(msg4.starts_with("Extreme low-complexity/homopolymer composition detected"));

        // 5. Normal complexity + standalone aromatic run
        let (sp5, msg5, _) = resolve_low_complexity_homopolymer_issue(
            &chain,
            SequenceComplexityClass::Normal,
            arom_ctx,
        )
        .expect("standalone aromatic");
        assert_eq!(sp5, run_span);
        assert!(msg5.starts_with("Extreme aromatic homopolymer tract detected at aa 5..=20"));
    }
}
