//! Factual 1D Biophysical, Cleavage/Termini, Signal-Peptide, & TM Topology Diagnostic Builders
//! (`pvault_audit::diagnostics::one_d_and_topology`).

use super::sink::DiagnosticSink;
use super::{AuditIssueCode, AuditPassCode, AuditSkippedCode, AuditedSlice, format_capped_preview};
use crate::chain_eval::biology::CompartmentHintFlags;
use crate::chain_eval::outcomes::{CytosolicSpCompartmentGuidance, TagCassetteOutcome};
use crate::chain_eval::{
    ChainBiologyClass, ChainTopologyClass, ComplexStoichiometryKind, LowComplexityPresentation,
    OneDDiagnosticsContext, SequenceComplexityClass, StructuredLiabilityMotif,
};
use crate::dto::{
    AuditIssueDto, AuditIssueSeverity, AuditPolicyContext, ChainViabilityDto,
    CleavageMatureProfileDto, DiagnosticAction,
};
use crate::terminal_arch::{SignalPeptideOrderStatus, TerminalArchitecture};
use pvault_core::biophysics::{
    CleavageMechanism, ConstructCompartmentIntent, EffectiveExpressionHost, EngineeredProteaseKind,
    ExpressionLeaderKind, TagTerminus,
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
    coord_map: &crate::fasta_input::RawToExpressedCoordMap,
    spec: &NonCanonicalRecodingSpec,
    out: &mut DiagnosticSink,
) {
    use std::fmt::Write as _;

    let Some(&first_pos) = positions.first() else {
        return;
    };
    let preview = format_capped_preview(positions, 4, |buf, p| {
        let exp = p.get();
        let raw = coord_map.expressed_to_raw(*p);
        if raw == u32::from(exp) {
            let _ = write!(buf, "{}{raw}", spec.pos_prefix);
        } else {
            let _ = write!(buf, "{}{raw} (expressed {exp})", spec.pos_prefix);
        }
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

/// Emits a Stage-4 `PARENT_DOMAIN_SLICE_OFFSET` warning when a vault parent resolved to a
/// domain-sliced `/start-end` entry without a canonical full-length `.p3d` upgrade
/// (`INV-W1-NO-CHIMERA-ALIAS-2`). Emitted post-seeding so `replace_with_seeded_chains` never
/// erases it.
pub(super) fn append_parent_domain_slice_offset_diagnostic(
    chain: &ChainViabilityDto,
    domain_slice_span: Option<pvault_core::types::CanonicalSpan1>,
    out: &mut DiagnosticSink,
) {
    let Some(span) = domain_slice_span else {
        return;
    };
    let s1 = span.start_1based();
    let e1 = span.end_1based();
    let shift_clause = if s1 > 1 {
        let shift = s1 - 1;
        format!(
            "parent residue numbering is shifted by -{shift} relative to canonical 1-based UniProt coordinates (canonical residue {s1} is position 1 in the domain slice)"
        )
    } else {
        format!(
            "parent sequence is C-terminally domain-sliced to canonical residues 1..={e1} without full-length canonical coverage"
        )
    };
    out.emit_issue(
        AuditIssueDto::for_chain(
            chain.chain_id,
            AuditIssueSeverity::Warning,
            None,
            AuditIssueCode::ParentDomainSliceOffset,
            format!(
                "Resolved parent from a domain-sliced vault entry ({s1}..={e1}) without a canonical full-length .p3d reference sequence; {shift_clause}."
            ),
        )
        .with_remediation(
            "Attach a companion structures.p3d vault with canonical full-length tiles, query a full-length vault (e.g., sprot2503 or uniref30_2601), or supply the full-length parent sequence via FASTA to use canonical 1-based UniProt coordinates.",
        ),
    );
}

/// Emits an explicit `SELENOCYSTEINE_UGA_STOP_RISK` warning whenever a construct chain encodes
/// one or more selenocysteine (`U`) residues.
pub(super) fn append_chain_selenocysteine_diagnostic(
    chain: &ChainViabilityDto,
    selenocysteine_positions: &[ConstructPos1],
    coord_map: &crate::fasta_input::RawToExpressedCoordMap,
    out: &mut DiagnosticSink,
) {
    const SPEC: NonCanonicalRecodingSpec = NonCanonicalRecodingSpec {
        code: AuditIssueCode::SelenocysteineUgaStopRisk,
        pos_prefix: "Sec",
        residue_desc: "selenocysteine (U) residue(s)",
        mechanism_clause: "UGA stop-codon recoding is required for recombinant translation and will prematurely terminate without a compatible SECIS hairpin / SelB machinery.",
        remediation: "Co-express bacterial SelB/SelA/SelC with an engineered in-frame SECIS element (or eukaryotic 3'-UTR SECIS), or substitute U->C if thiol catalysis is acceptable.",
    };
    append_noncanonical_recoding_diagnostic(
        chain.chain_id,
        selenocysteine_positions,
        coord_map,
        &SPEC,
        out,
    );
}

/// Emits an explicit UAG-amber-recoding (`pylT`/`pylS`) warning whenever a construct chain encodes
/// one or more pyrrolysine (`O`) residues (`INV-S3A-SYN-GUARDS-8`).
pub(super) fn append_chain_pyrrolysine_diagnostic(
    chain: &ChainViabilityDto,
    pyrrolysine_positions: &[ConstructPos1],
    coord_map: &crate::fasta_input::RawToExpressedCoordMap,
    out: &mut DiagnosticSink,
) {
    const SPEC: NonCanonicalRecodingSpec = NonCanonicalRecodingSpec {
        code: AuditIssueCode::PyrrolysineUagRecodingRisk,
        pos_prefix: "Pyl",
        residue_desc: "pyrrolysine (O) residue(s)",
        mechanism_clause: "UAG amber stop-codon recoding requires an orthogonal pylT/pylS (tRNA^Pyl/PylRS) translation system and will terminate translation in standard expression hosts.",
        remediation: "Co-express an orthogonal pylT/pylS (tRNA^Pyl/PylRS) amber-suppression cassette with pyrrolysine or Boc-Lys analog supplementation, or substitute O->K if canonical lysine functionality is acceptable.",
    };
    append_noncanonical_recoding_diagnostic(
        chain.chain_id,
        pyrrolysine_positions,
        coord_map,
        &SPEC,
        out,
    );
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
        TagCassetteOutcome::RetainedSyntheticTag { .. } => {
            if !term_arch.suppresses_retained_tag_pass() {
                out.emit_pass_chain(chain.chain_id, AuditPassCode::RetainedAffinityTagDetected);
            }
        }
        TagCassetteOutcome::NoSyntheticTags
        | TagCassetteOutcome::BareTagCassette { .. }
        | TagCassetteOutcome::BlockedCleavageTag { .. } => {}
    }
    append_blocked_protease_diagnostics(chain, term_arch, out);
    append_neo_nterm_pyroglutamate_diagnostic(chain, cp, m_start, out);
    append_endogenous_protease_liability_diagnostics(chain, liability_motifs, out);
}

fn append_neo_nterm_pyroglutamate_diagnostic(
    chain: &ChainViabilityDto,
    cp: &CleavageMatureProfileDto,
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
        CleavageMechanism::EngineeredTagProtease {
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
        CleavageMechanism::None
        | CleavageMechanism::EngineeredTagProtease {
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
    let furin_hits: Vec<&StructuredLiabilityMotif> = liability_motifs
        .iter()
        .filter(|m| m.is_secreted_synthetic_linker_furin())
        .collect();
    if !furin_hits.is_empty() {
        let first_span = furin_hits.iter().find_map(|m| m.span);
        let summary = furin_hits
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
                    "{} secretory Furin/PCSK endoprotease cleavage motif(s) (R-x-[RK]-R-{{P}}; Duckert et al., 2004) detected in engineered linker: {summary}.",
                    furin_hits.len()
                ),
            )
            .with_remediation(
                "Secretory-pathway Furin/PCSK proteases can clip exposed R-x-[RK]-R-{P} motifs in engineered inter-domain or C-terminal tag linkers during Golgi transit; disrupt the P4/P1 Arg or P2 Lys/Arg residues (e.g., replace with neutral Gly/Ser) if intact single-chain expression is required.",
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

fn format_missing_initiator_met_remediation(
    first_res: char,
    host: EffectiveExpressionHost,
) -> &'static str {
    if host.is_ecoli() {
        if first_res == 'P' {
            "Prepend Met-Ala (or subclone behind an N-terminal His6-TEV vector tag with a 2-aa Gly-Ser spacer, ENLYFQ|GS, since P1'=Pro sterically blocks flush cleavage) before direct E. coli cytosolic translation."
        } else {
            "Prepend initiator Met1 (or subclone behind an N-terminal His6-TEV / His6-SUMO vector tag) before direct E. coli cytosolic translation."
        }
    } else if first_res == 'P' {
        "Prepend initiator Met1 with a Kozak consensus context (or subclone behind a cleavable eukaryotic vector tag with a 2-aa Gly-Ser spacer, ENLYFQ|GS, since P1'=Pro sterically blocks flush cleavage) before direct cytosolic translation."
    } else {
        "Prepend initiator Met1 with a Kozak consensus context (or subclone behind a cleavable eukaryotic expression vector tag) before direct cytosolic translation."
    }
}

pub(super) fn append_chain_nterm_diagnostics(
    slice: &AuditedSlice<'_>,
    term_arch: &TerminalArchitecture<'_>,
    out: &mut DiagnosticSink,
) {
    let chain = slice.chain;
    let biology = slice.biology;
    let policy = term_arch.policy;
    let Some(cp) = chain.cleavage_profile.as_ref() else {
        return;
    };
    let first_res = cp.neo_n_terminus;
    let missing_met = policy.intent == ConstructCompartmentIntent::Cytosolic
        && cp.detected_tags.is_empty()
        && !cp.has_any_protease_site()
        && !biology.signal_peptide.is_active()
        && first_res != 'M'
        && first_res != '-';
    if missing_met {
        let start_1b = cp.mature_span.map_or(1, |s| s.start_1based());
        let met_span = ConstructSpan1::from_raw_1based(start_1b, start_1b);
        out.emit_issue(
            AuditIssueDto::for_chain(
                chain.chain_id,
                AuditIssueSeverity::Info,
                met_span,
                AuditIssueCode::MissingInitiatorMet,
                format!(
                    "Un-tagged cytosolic insert begins with '{first_res}' rather than initiator Met1 (common for domain inserts prior to vector subcloning).",
                ),
            )
            .with_remediation(format_missing_initiator_met_remediation(
                first_res,
                policy.effective_host,
            )),
        );
    }
}

fn build_cytosolic_sp_remediation(
    chain: &ChainViabilityDto,
    topology: ChainTopologyClass,
    compartment_flags: CompartmentHintFlags,
    (next_start, end_pos): (u16, u16),
) -> String {
    let sp_end = next_start.saturating_sub(1);
    if topology.is_outer_membrane_beta_barrel() {
        return format!(
            "If native outer-membrane β-barrel translocation is intended, consider switching compartment intent to Membrane (or stripping signal peptide 1..={sp_end} to {next_start}..={end_pos} for inclusion-body refolding in detergent/liposomes)."
        );
    }
    let guidance = CytosolicSpCompartmentGuidance::classify(chain, compartment_flags);
    if chain.tm_helices > 0 {
        return match guidance {
            CytosolicSpCompartmentGuidance::OrganelleTransitPeptideCandidate => format!(
                "Verify whether the N-terminal hydrophobic segment (1..={sp_end}) is a native mitochondrial/chloroplast organelle transit peptide (mTP/cTP) rather than a secretory signal peptide; switch compartment intent to Membrane if native organelle-membrane insertion is intended, or strip the presequence to {next_start}..={end_pos} alongside transmembrane removal for cytosolic expression."
            ),
            CytosolicSpCompartmentGuidance::PureCytoplasmicHint
            | CytosolicSpCompartmentGuidance::SecretoryOrUnannotated => format!(
                "Consider switching compartment intent to Membrane for native membrane translocation (or stripping the signal peptide to {next_start}..={end_pos} alongside transmembrane removal if a soluble ectodomain is intended)."
            ),
        };
    }
    match guidance {
        CytosolicSpCompartmentGuidance::OrganelleTransitPeptideCandidate => format!(
            "Verify whether the N-terminal hydrophobic segment (1..={sp_end}) is a native mitochondrial/chloroplast organelle transit peptide (mTP/cTP) rather than a secretory signal peptide; if targeting cytosolic expression, consider stripping the presequence to {next_start}..={end_pos}."
        ),
        CytosolicSpCompartmentGuidance::PureCytoplasmicHint => format!(
            "Verify whether the N-terminal hydrophobic segment (1..={sp_end}) is an unannotated hydrophobic N-terminal leader or organelle transit peptide (mTP/cTP) rather than a secretory signal peptide; for cytosolic retention, consider stripping to {next_start}..={end_pos}."
        ),
        CytosolicSpCompartmentGuidance::SecretoryOrUnannotated => format!(
            "If cytosolic retention is intended, consider stripping the signal peptide to {next_start}..={end_pos}; otherwise switch compartment intent to Secreted."
        ),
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

struct PresentSpRenderCtx<'a> {
    term_arch: &'a TerminalArchitecture<'a>,
    compartment_flags: CompartmentHintFlags,
    sp_posterior: Option<&'a pvault_core::biophysics::NTermSpVsTm1Posterior>,
}

fn incompatible_canonical_leader(
    chain: &ChainViabilityDto,
    policy: AuditPolicyContext,
) -> Option<ExpressionLeaderKind> {
    let leader = chain.cleavage_profile.as_ref()?.canonical_leader?;
    let host = policy.host;
    (host != pvault_core::biophysics::ExpressionHost::Auto && host != leader.expected_host())
        .then_some(leader)
}

fn emit_host_expression_incompatibility_warning(
    chain_id: u32,
    leader: ExpressionLeaderKind,
    policy: AuditPolicyContext,
    span: Option<ConstructSpan1>,
    out: &mut DiagnosticSink,
) {
    let expected = leader.expected_host();
    out.emit_issue(
        AuditIssueDto::for_chain(
            chain_id,
            AuditIssueSeverity::Warning,
            span,
            AuditIssueCode::HostExpressionIncompatibility,
            format!(
                "Canonical {} secretory leader ({} host) is incompatible with explicit target expression host {}; translocation and signal-peptidase processing are host-specific.",
                leader.display_label(),
                expected.display_label(),
                policy.host.display_label(),
            ),
        )
        .with_remediation(format!(
            "Replace the {} leader with a canonical {}-compatible secretion signal peptide (or switch target expression host to {}).",
            leader.display_label(),
            policy.host.display_label(),
            expected.display_label(),
        )),
    );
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
    let mismatched_leader = incompatible_canonical_leader(chain, ctx.term_arch.policy);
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
            if let Some(leader) = mismatched_leader {
                emit_host_expression_incompatibility_warning(
                    chain.chain_id,
                    leader,
                    ctx.term_arch.policy,
                    Some(sp_span),
                    out,
                );
            }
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
                if let Some(leader) = mismatched_leader {
                    emit_host_expression_incompatibility_warning(
                        chain.chain_id,
                        leader,
                        ctx.term_arch.policy,
                        Some(sp_span),
                        out,
                    );
                }
            } else if let Some(leader) = mismatched_leader {
                emit_host_expression_incompatibility_warning(
                    chain.chain_id,
                    leader,
                    ctx.term_arch.policy,
                    Some(sp_span),
                    out,
                );
            } else {
                out.emit_pass_chain(chain.chain_id, AuditPassCode::SignalPeptideDetected);
            }
        }
    }
}

pub(crate) fn append_signal_peptide_diagnostics(
    chain: &ChainViabilityDto,
    term_arch: &TerminalArchitecture<'_>,
    compartment_flags: CompartmentHintFlags,
    sp_posterior: Option<&pvault_core::biophysics::NTermSpVsTm1Posterior>,
    out: &mut DiagnosticSink,
) {
    let ctx = PresentSpRenderCtx {
        term_arch,
        compartment_flags,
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
        SignalPeptideOrderStatus::OrganelleTransitConflict { raw_span } => {
            if let Some(leader) = incompatible_canonical_leader(chain, term_arch.policy) {
                emit_host_expression_incompatibility_warning(
                    chain.chain_id,
                    leader,
                    term_arch.policy,
                    Some(raw_span),
                    out,
                );
            }
            out.emit_issue(
                AuditIssueDto::for_chain(
                    chain.chain_id,
                    AuditIssueSeverity::Info,
                    Some(raw_span),
                    AuditIssueCode::OrganelleTransitPeptideConflict,
                    format!(
                        "1D Sec/SPI signal-peptide HMM hit ({}..={}) conflicts with organelle/mitochondrial compartment hints (mitochondrial or chloroplast transit peptide overlap); ER Signal Peptidase I cleavage was not applied and the intact polypeptide was retained.",
                        raw_span.start_1based(),
                        raw_span.end_1based(),
                    ),
                )
                .with_remediation(
                    "If expressing in an oxidizing secreted compartment, replace the native transit peptide with an exogenous canonical secretory leader (e.g., IgK or HSA); otherwise verify cytosolic/intracellular intent.",
                ),
            );
        }
        SignalPeptideOrderStatus::Absent => {
            if let Some(leader) = incompatible_canonical_leader(chain, term_arch.policy) {
                emit_host_expression_incompatibility_warning(
                    chain.chain_id,
                    leader,
                    term_arch.policy,
                    None,
                    out,
                );
            }
            if compartment_flags.is_bacterial_envelope_non_cytosolic()
                && let Some(unmodeled_n_span) = chain
                    .unmodeled_3d_spans
                    .iter()
                    .copied()
                    .find(|sp| sp.start_1based() == 1 && sp.len_u16() >= 10)
            {
                out.emit_skipped_chain(
                    chain.chain_id,
                    AuditSkippedCode::NonSecSpiLeaderSkipped,
                    format!(
                        "Unmodeled N-terminal segment ({}..={}, {} aa) in a bacterial periplasmic/outer-membrane protein was not scored as a signal peptide; the 1D signal-peptide HMM covers Sec/SPI leaders only and does not model Sec/SPII lipoprotein or Tat twin-arginine leaders.",
                        unmodeled_n_span.start_1based(),
                        unmodeled_n_span.end_1based(),
                        unmodeled_n_span.len_u16(),
                    ),
                );
            }
        }
    }
}

/// Formats the canonical buffer-formulation remediation string for a crashing Bjellqvist `pI`.
#[must_use]
pub(super) fn format_isoelectric_crash_remediation(
    buf: &pvault_core::biophysics::IsoelectricBufferAuditDto,
) -> String {
    let pi = buf.active_pi;
    match (buf.recommended_acidic_buffer, buf.recommended_basic_buffer) {
        (Some(acidic), Some(basic)) => format!(
            "Consider formulating >= 1.0 pH unit away from pI {pi:.2} (e.g., acidic {acidic} or basic {basic}) and verify solubility empirically with salt/cosolvents."
        ),
        (Some(acidic), None) => format!(
            "Consider formulating >= 1.0 pH unit away from pI {pi:.2} (e.g., acidic {acidic}) and verify solubility empirically."
        ),
        (None, Some(basic)) => format!(
            "Consider formulating >= 1.0 pH unit away from pI {pi:.2} (e.g., basic {basic}) and verify solubility empirically."
        ),
        (None, None) => format!(
            "Consider formulating >= 1.0 pH unit away from pI {pi:.2} and verify solubility empirically with ionic strength or cosolvents."
        ),
    }
}

/// Emits factual `Info: ISOELECTRIC_CRASH_PH74` for a single chain from its finalized
/// `IsoelectricBufferAuditDto` whenever `active_pi` falls within `±0.50 pH` of physiological
/// `pH 7.40` (`INV-7`, `INV-W3B-BUFFER-SSOT-1`).
pub(super) fn append_isoelectric_crash_diagnostic_for_audit(
    chain_id: u32,
    buf: &pvault_core::biophysics::IsoelectricBufferAuditDto,
    out: &mut DiagnosticSink,
) {
    if !buf.crashes_1d_at_ph74() {
        return;
    }
    let pi = buf.active_pi;
    out.emit_issue(
        AuditIssueDto::for_chain(
            chain_id,
            AuditIssueSeverity::Info,
            None,
            AuditIssueCode::IsoelectricCrashPh74,
            format!(
                "Calculated mature isoelectric point (pI {pi:.2}) lies within +/-0.50 pH units of physiological pH 7.40 (net charge {:+.1}); neutral PBS/Tris buffers carry elevated isoelectric precipitation risk.",
                buf.net_charge_ph74,
            ),
        )
        .with_remediation(format_isoelectric_crash_remediation(buf)),
    );
}

/// Emits factual `Info: ISOELECTRIC_CRASH_PH74` whenever a monomer chain's mature Bjellqvist
/// isoelectric point falls within `±0.50 pH` of physiological `pH 7.40` (`INV-7`,
/// `INV-W3B-BUFFER-SSOT-1`). Multimer chains are emitted post-Stage-3 in `diagnostics::multimer`
/// after covalent disulfide-linked connected-component partitioning.
pub(super) fn append_chain_isoelectric_crash_diagnostic(
    chain: &ChainViabilityDto,
    out: &mut DiagnosticSink,
) {
    let Some(buf) = chain.buffer_audit.as_ref() else {
        return;
    };
    append_isoelectric_crash_diagnostic_for_audit(chain.chain_id, buf, out);
}

pub(super) fn append_chain_signal_and_tm_diagnostics(
    slice: &AuditedSlice<'_>,
    term_arch: &TerminalArchitecture<'_>,
    out: &mut DiagnosticSink,
) {
    let chain = slice.chain;
    let policy = slice.policy;
    let biology = slice.biology;
    let bayesian_evidence = &slice.bayesian_evidence;
    append_signal_peptide_diagnostics(
        chain,
        term_arch,
        biology.compartment_flags,
        bayesian_evidence.sp_vs_tm1.as_ref(),
        out,
    );
    append_chain_tm_diagnostics(
        chain,
        policy,
        slice.stoichiometry,
        biology,
        slice.primary_tm_span,
        bayesian_evidence.strongest_tm_helix.as_ref(),
        out,
    );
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
    offending_tm_span: Option<ConstructSpan1>,
    tm_posterior: Option<&pvault_core::biophysics::TmHelixPosterior>,
    out: &mut DiagnosticSink,
) {
    let intent = policy.intent;
    let tm_evidence =
        tm_posterior.map(pvault_core::biophysics::project_tm_helix_diagnostic_evidence);
    match (intent, chain.tm_helices) {
        (_, 0) => append_zero_tm_intent_diagnostics(chain, intent, stoichiometry, biology, out),
        (ConstructCompartmentIntent::Cytosolic, tm) => {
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
                .with_remediation(
                    "Switch compartment intent to Membrane (detergent/nanodisc) or truncate the transmembrane segment(s) if expressing a soluble domain.",
                )
                .with_typed_action(DiagnosticAction::SwitchIntent(
                    ConstructCompartmentIntent::Membrane,
                ))
                .with_opt_calibrated_evidence(tm_evidence),
            );
        }
        (ConstructCompartmentIntent::Secreted, tm) => {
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
                .with_remediation(
                    "Switch compartment intent to Membrane or truncate transmembrane anchor(s) to a soluble ectodomain.",
                )
                .with_typed_action(DiagnosticAction::SwitchIntent(
                    ConstructCompartmentIntent::Membrane,
                ))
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
                    "Outer-membrane transmembrane β-barrel topology detected (Wimley 2003) under Cytosolic intent; 0 α-helical TM spans does not indicate a soluble cytosolic protein.".to_owned(),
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
pub(super) fn append_low_complexity_homopolymer_diagnostic(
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chain_eval::ChainTopologyClass;
    use pvault_core::biophysics::ConstructPreFlightStatus;

    #[test]
    fn spot_fix_9a_omp_beta_barrel_in_cytosolic_omits_hardcoded_ompa_pfam_citation() {
        let chain = ChainViabilityDto::new_stub(
            1,
            None,
            "VDAC1_or_OmpF".to_owned(),
            280,
            ConstructPreFlightStatus::NoIssuesFound,
        );
        let mut sink = DiagnosticSink::default();
        append_zero_tm_intent_diagnostics(
            &chain,
            ConstructCompartmentIntent::Cytosolic,
            ComplexStoichiometryKind::Monomer,
            ChainBiologyClass {
                topology: ChainTopologyClass::OuterMembraneBetaBarrel,
                ..ChainBiologyClass::default()
            },
            &mut sink,
        );
        let emissions = sink.into_emissions();
        let issue = emissions
            .iter()
            .filter_map(|e| e.as_issue())
            .find(|i| i.code == AuditIssueCode::OmpBetaBarrelInCytosolic)
            .expect("OMP_BETA_BARREL_IN_CYTOSOLIC must be emitted");
        assert!(
            !issue.message.contains("PF01389")
                && !issue.message.contains("CL0193")
                && !issue.message.contains("outer_membrane"),
            "Non-OmpA β-barrels must not cite hardcoded OmpA Pfam/clan IDs: {}",
            issue.message
        );
    }
}
