//! Factual 1D Biophysical, Cleavage/Termini, Signal-Peptide, & TM Topology Diagnostic Builders
//! (`pvault_audit::diagnostics::one_d_and_topology`).

use super::sink::DiagnosticSink;
use super::{
    AuditConflictCode, AuditObservationCode, AuditSkippedCode, AuditedSlice, format_capped_preview,
};
use crate::chain_eval::biology::CompartmentHintFlags;
use crate::chain_eval::{
    ChainBiologyClass, ComplexStoichiometryKind, LowComplexityPresentation, MembraneZeroTmPolicy,
    OneDDiagnosticsContext, SequenceComplexityClass, StructuredLiabilityMotif,
};
use crate::dto::{
    AuditConflictDto, AuditObservationDto, AuditPolicyContext, ChainViabilityDto,
    CleavageMatureProfileDto, DiagnosticAction,
};
use crate::terminal_arch::{SignalPeptideOrderStatus, TerminalArchitecture};
use pvault_core::biophysics::{
    CleavageMechanism, ConstructCompartmentIntent, EngineeredProteaseKind, ExpressionLeaderKind,
    TagTerminus,
};
use pvault_core::types::{ConstructPos1, ConstructSpan1, Residue};

struct NonCanonicalRecodingSpec {
    code: AuditConflictCode,
    pos_prefix: &'static str,
    residue_desc: &'static str,
    mechanism_clause: &'static str,
}

fn append_noncanonical_recoding_diagnostic(
    chain_id: u32,
    positions: &[ConstructPos1],
    coord_map: &crate::fasta_input::RawToExpressedCoordMap,
    spec: &NonCanonicalRecodingSpec,
    out: &mut DiagnosticSink,
) {
    use std::fmt::Write as _;

    if positions.is_empty() {
        return;
    }
    let preview = format_capped_preview(positions, 4, |buf, p| {
        let exp = p.get();
        let raw = coord_map.expressed_to_raw(*p);
        if raw == u32::from(exp) {
            let _ = write!(buf, "{}{raw}", spec.pos_prefix);
        } else {
            let _ = write!(buf, "{}{raw} (expressed {exp})", spec.pos_prefix);
        }
    });
    let spans: Vec<ConstructSpan1> = positions
        .iter()
        .filter_map(|&pos| ConstructSpan1::try_new(pos, pos))
        .collect();
    out.emit_conflict(AuditConflictDto::for_chain(
        chain_id,
        spans,
        spec.code,
        format!(
            "{} {} detected ({preview}): {}",
            positions.len(),
            spec.residue_desc,
            spec.mechanism_clause,
        ),
    ));
}

/// Emits a Stage-4 `PARENT_DOMAIN_SLICE_OFFSET` observation when a vault parent resolved to a
/// domain-sliced `/start-end` entry without a canonical full-length `.p3d` upgrade
/// (`INV-W1-NO-CHIMERA-ALIAS-2`).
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
    out.emit_observation(AuditObservationDto::for_chain(
        chain.chain_id,
        Vec::new(),
        AuditObservationCode::ParentDomainSliceOffset,
        format!(
            "Resolved parent from a domain-sliced vault entry ({s1}..={e1}) without a canonical full-length .p3d reference sequence; {shift_clause}."
        ),
    ));
}

/// Emits an explicit `SELENOCYSTEINE_UGA_STOP_RISK` conflict whenever a construct chain encodes
/// one or more selenocysteine (`U`) residues.
pub(super) fn append_chain_selenocysteine_diagnostic(
    chain: &ChainViabilityDto,
    selenocysteine_positions: &[ConstructPos1],
    coord_map: &crate::fasta_input::RawToExpressedCoordMap,
    out: &mut DiagnosticSink,
) {
    const SPEC: NonCanonicalRecodingSpec = NonCanonicalRecodingSpec {
        code: AuditConflictCode::SelenocysteineUgaStopRisk,
        pos_prefix: "Sec",
        residue_desc: "selenocysteine (U) residue(s)",
        mechanism_clause: "UGA stop-codon recoding is required for recombinant translation and will prematurely terminate without a compatible SECIS hairpin / SelB machinery.",
    };
    append_noncanonical_recoding_diagnostic(
        chain.chain_id,
        selenocysteine_positions,
        coord_map,
        &SPEC,
        out,
    );
}

/// Emits an explicit UAG-amber-recoding (`pylT`/`pylS`) conflict whenever a construct chain encodes
/// one or more pyrrolysine (`O`) residues (`INV-S3A-SYN-GUARDS-8`).
pub(super) fn append_chain_pyrrolysine_diagnostic(
    chain: &ChainViabilityDto,
    pyrrolysine_positions: &[ConstructPos1],
    coord_map: &crate::fasta_input::RawToExpressedCoordMap,
    out: &mut DiagnosticSink,
) {
    const SPEC: NonCanonicalRecodingSpec = NonCanonicalRecodingSpec {
        code: AuditConflictCode::PyrrolysineUagRecodingRisk,
        pos_prefix: "Pyl",
        residue_desc: "pyrrolysine (O) residue(s)",
        mechanism_clause: "UAG amber stop-codon recoding requires an orthogonal pylT/pylS (tRNA^Pyl/PylRS) translation system and will terminate translation in standard expression hosts.",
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
        let message = match (protease_kind, site.p1_prime) {
            (_, Residue::P) => format!(
                "{term_label} {} recognition site ({s1}..={e1}) is sterically blocked by '{p1_ch}' at P1' (position {p1_pos}); tag will not cleave cleanly and remains covalently attached.",
                site.label,
            ),
            (EngineeredProteaseKind::FactorXa, Residue::R) => format!(
                "{term_label} {} recognition site ({s1}..={e1}) is blocked by '{p1_ch}' at P1' (position {p1_pos}; MEROPS S01.216); Factor Xa does not cleave efficiently before Arg/Pro and the tag remains covalently attached.",
                site.label,
            ),
            (EngineeredProteaseKind::Hrv3c, _) => {
                let p2_pos = e1.saturating_add(2);
                format!(
                    "{term_label} {} recognition site ({s1}..={e1}) carries non-canonical '{p1_ch}P' at P1'/P2' (positions {p1_pos}..={p2_pos}, missing mandatory P1' Gly before Pro; Cordingley et al., 1990); PreScission/HRV-3C cleavage is severely impaired and tag remains covalently attached.",
                    site.label,
                )
            }
            (_, _) => format!(
                "{term_label} {} recognition site ({s1}..={e1}) is blocked by '{p1_ch}' at P1' (position {p1_pos}); tag will not cleave cleanly and remains covalently attached.",
                site.label,
            ),
        };
        out.emit_conflict(AuditConflictDto::for_chain_span(
            chain.chain_id,
            Some(site.motif_span),
            AuditConflictCode::BlockedProteaseCleavageSite,
            message,
        ));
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
    let msg = match cp.n_cleavage_mechanism {
        CleavageMechanism::EndogenousSignalPeptidase => {
            let sp_mech = cp.canonical_leader.map_or(
                "Signal peptidase I",
                ExpressionLeaderKind::cleavage_mechanism_label,
            );
            if cp.neo_n_terminus == 'Q' {
                format!(
                    "{sp_mech} cleavage exposes native N-terminal Gln (residue {m_start}), which spontaneously cyclizes to pyroglutamate (-17 Da mass shift and N-terminal charge loss)."
                )
            } else {
                format!(
                    "{sp_mech} cleavage exposes native N-terminal Glu (residue {m_start}); slow partial cyclization to pyroglutamate (~1-5%, -18 Da) is observed on secreted proteins and antibodies."
                )
            }
        }
        CleavageMechanism::EngineeredTagProtease {
            p1_prime_blocked: false,
            ..
        } => format!(
            "Post-cleavage neo-N-terminus is '{}' (residue {m_start}); spontaneous cyclization to pyroglutamate causes -17/-18 Da mass and charge heterogeneity.",
            cp.neo_n_terminus
        ),
        CleavageMechanism::None
        | CleavageMechanism::EngineeredTagProtease {
            p1_prime_blocked: true,
            ..
        } => format!(
            "Uninitiated N-terminus is '{}' (residue {m_start}); exposed N-terminal Gln spontaneously cyclizes to pyroglutamate (-17 Da mass and charge heterogeneity; consistent with @n_term_pyro_gln).",
            cp.neo_n_terminus
        ),
    };
    out.emit_observation(AuditObservationDto::for_chain_span(
        chain.chain_id,
        pyro_span,
        AuditObservationCode::NeoNtermPyroglutamate,
        msg,
    ));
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
        let spans: Vec<ConstructSpan1> = actionable_hits.iter().filter_map(|m| m.span).collect();
        let summary = actionable_hits
            .iter()
            .map(|m| m.display.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        // Native wild-type SEA-domain autoproteolysis stays an observation (`0.0000` WT FPR).
        out.emit_observation(AuditObservationDto::for_chain(
            chain.chain_id,
            spans,
            AuditObservationCode::NativeAutoproteolyticMotif,
            format!(
                "{} native autoproteolytic processing motif(s) detected: {summary}.",
                actionable_hits.len()
            ),
        ));
    }
    let furin_hits: Vec<&StructuredLiabilityMotif> = liability_motifs
        .iter()
        .filter(|m| m.is_secreted_synthetic_linker_furin())
        .collect();
    if !furin_hits.is_empty() {
        let spans: Vec<ConstructSpan1> = furin_hits.iter().filter_map(|m| m.span).collect();
        let summary = furin_hits
            .iter()
            .map(|m| m.display.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        out.emit_conflict(AuditConflictDto::for_chain(
            chain.chain_id,
            spans,
            AuditConflictCode::EndogenousProteaseCleavageSite,
            format!(
                "{} secretory Furin/PCSK endoprotease cleavage motif(s) (R-x-[RK]-R-{{P}}; Duckert et al., 2004) detected in engineered linker under explicit eukaryotic host: {summary}; Golgi cleavage will sever the fusion.",
                furin_hits.len()
            ),
        ));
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
            &cp.detected_tags,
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
    let spans: Vec<ConstructSpan1> = colliding_hits.iter().filter_map(|(m, _)| m.span).collect();
    let summary = colliding_hits
        .iter()
        .map(|(m, _)| m.display.as_str())
        .collect::<Vec<_>>()
        .join(", ");
    let protease_names = colliding_proteases.join(" / ");
    out.emit_conflict(AuditConflictDto::for_chain(
        chain.chain_id,
        spans,
        AuditConflictCode::InternalTagProteaseCollision,
        format!(
            "Internal cargo protease motif {summary} collides with engineered {protease_names} tag cleavage ({active_protease_site}); enzymatic tag removal will cleave inside the mature polypeptide."
        ),
    ));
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
        out.emit_observation(AuditObservationDto::for_chain_span(
            chain.chain_id,
            met_span,
            AuditObservationCode::MissingInitiatorMet,
            format!(
                "Un-tagged cytosolic insert begins with '{first_res}' rather than initiator Met1 (common for domain inserts prior to vector subcloning).",
            ),
        ));
    }
}

fn emit_cytosolic_sp_conflict(
    chain: &ChainViabilityDto,
    ctx: &PresentSpRenderCtx<'_>,
    sp_span: ConstructSpan1,
    message: String,
    out: &mut DiagnosticSink,
) {
    let calibrated_evidence = ctx
        .nterm_evidence
        .map(|ev| pvault_core::biophysics::project_nterm_topology_diagnostic_evidence(ev, false));
    // INV-W11-SP-POSTERIOR-SSOT-2: defense-in-depth invariant — never emit a hard
    // `SIGNAL_PEPTIDE_IN_CYTOSOLIC` conflict when calibrated `posterior_probability < 0.50`
    // (or non-finite). Canonical recombinant leaders carry `nterm_evidence == None` and always emit.
    if let Some(ref ev) = calibrated_evidence
        && ev
            .posterior_probability
            .is_some_and(|p| !p.is_finite() || p < 0.50)
    {
        return;
    }
    let next_start = sp_span.end_1based().saturating_add(1);
    let end_pos = u16::try_from(chain.seq_len).unwrap_or(u16::MAX);
    out.emit_conflict(
        AuditConflictDto::for_chain_span(
            chain.chain_id,
            Some(sp_span),
            AuditConflictCode::SignalPeptideInCytosolic,
            message,
        )
        .with_opt_typed_action(
            ConstructSpan1::from_raw_1based(next_start, end_pos).map(DiagnosticAction::StripSignal),
        )
        .with_opt_calibrated_evidence(calibrated_evidence),
    );
}

struct PresentSpRenderCtx<'a> {
    term_arch: &'a TerminalArchitecture<'a>,
    nterm_evidence: Option<&'a pvault_core::biophysics::NtermTopologyEvidence>,
}

fn incompatible_canonical_leader(
    chain: &ChainViabilityDto,
    policy: AuditPolicyContext,
) -> Option<ExpressionLeaderKind> {
    let leader = chain.cleavage_profile.as_ref()?.canonical_leader?;
    leader
        .is_incompatible_with_host(policy.host)
        .then_some(leader)
}

fn emit_host_expression_incompatibility_conflict(
    chain_id: u32,
    leader: ExpressionLeaderKind,
    policy: AuditPolicyContext,
    span: Option<ConstructSpan1>,
    out: &mut DiagnosticSink,
) {
    let Some(host) = policy.host else {
        return;
    };
    let expected = leader.expected_host();
    out.emit_conflict(AuditConflictDto::for_chain_span(
        chain_id,
        span,
        AuditConflictCode::HostExpressionIncompatibility,
        format!(
            "Canonical {} secretory leader ({} host) is incompatible with explicit target expression host {}; translocation and signal-peptidase processing are host-specific.",
            leader.display_label(),
            expected.display_label(),
            host.display_label(),
        ),
    ));
}

fn emit_present_sp_diagnostic(
    chain: &ChainViabilityDto,
    leading_tag_span: Option<ConstructSpan1>,
    sp_span: ConstructSpan1,
    cleavage_competence: crate::terminal_arch::SpCleavageCompetence,
    ctx: &PresentSpRenderCtx<'_>,
    out: &mut DiagnosticSink,
) {
    let sp_start = sp_span.start_1based();
    let sp_end_u16 = sp_span.end_1based();
    let mismatched_leader = incompatible_canonical_leader(chain, ctx.term_arch.policy);
    match ctx.term_arch.policy.intent {
        ConstructCompartmentIntent::Cytosolic => {
            let message = match (leading_tag_span, cleavage_competence) {
                (None, crate::terminal_arch::SpCleavageCompetence::Cleavable) => format!(
                    "Cleavable N-terminal signal peptide (1..{sp_end_u16}) retained under Cytosolic intent; uncleaved hydrophobic leader drives inclusion-body aggregation."
                ),
                (None, crate::terminal_arch::SpCleavageCompetence::Blocked) => format!(
                    "N-terminal signal peptide (1..{sp_end_u16}, SPase I cleavage blocked) retained under Cytosolic intent; uncleaved hydrophobic leader drives inclusion-body aggregation."
                ),
                (Some(tag_span), crate::terminal_arch::SpCleavageCompetence::Cleavable) => format!(
                    "Cleavable secretory signal peptide ({sp_start}..{sp_end_u16}) retained behind N-terminal tag cassette (1..{}) under Cytosolic intent; uncleaved hydrophobic leader drives inclusion-body aggregation.",
                    tag_span.end_1based()
                ),
                (Some(tag_span), crate::terminal_arch::SpCleavageCompetence::Blocked) => format!(
                    "Secretory signal peptide ({sp_start}..{sp_end_u16}, SPase I cleavage blocked) retained behind N-terminal tag cassette (1..{}) under Cytosolic intent; uncleaved hydrophobic leader drives inclusion-body aggregation.",
                    tag_span.end_1based()
                ),
            };
            emit_cytosolic_sp_conflict(chain, ctx, sp_span, message, out);
            if let Some(leader) = mismatched_leader {
                emit_host_expression_incompatibility_conflict(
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
                out.emit_conflict(
                    AuditConflictDto::for_chain_span(
                        chain.chain_id,
                        leader_span,
                        AuditConflictCode::MisorderedTagBeforeSignalPeptide,
                        format!(
                            "N-terminal tag/fusion cassette (1..{tag_end}) precedes secretory signal peptide ({sp_start}..{sp_end_u16}); hydrophilic tags upstream of an ER/periplasmic leader impair SRP/Sec61 translocation or are cleaved off by Signal Peptidase I."
                        ),
                    )
                    .with_opt_typed_action(
                        ConstructSpan1::from_raw_1based(next_start, end_pos)
                            .map(DiagnosticAction::StripSignal),
                    )
                    .with_opt_calibrated_evidence(ctx.nterm_evidence.map(|ev| {
                        pvault_core::biophysics::project_nterm_topology_diagnostic_evidence(
                            ev, false,
                        )
                    })),
                );
                if let Some(leader) = mismatched_leader {
                    emit_host_expression_incompatibility_conflict(
                        chain.chain_id,
                        leader,
                        ctx.term_arch.policy,
                        Some(sp_span),
                        out,
                    );
                }
            } else if let Some(leader) = mismatched_leader {
                emit_host_expression_incompatibility_conflict(
                    chain.chain_id,
                    leader,
                    ctx.term_arch.policy,
                    Some(sp_span),
                    out,
                );
            } else if let Some(host) = ctx.term_arch.policy.host
                && chain
                    .cleavage_profile
                    .as_ref()
                    .and_then(|cp| cp.canonical_leader)
                    .is_none()
            {
                // A8 #3 (`INV-W9B-1`, `INV-W2B-SKIP-BIJECTION-3`): native non-canonical SP
                // cross-host translocation compatibility is unmodeled — surface dedicated
                // `NATIVE_LEADER_HOST_UNMODELED` (`partial`) distinct from omitted-host
                // `HOST_COMPATIBILITY_SKIPPED` (`not_evaluated`).
                out.emit_skipped_chain(
                    chain.chain_id,
                    AuditSkippedCode::NativeLeaderHostUnmodeled,
                    format!(
                        "Native non-canonical signal peptide (aa {sp_start}..={sp_end_u16}) compatibility with explicit expression host {} is unmodeled (host leader checks validate canonical recombinant leaders only: pelB, OmpA, IgK, CD33, IL-2, HSA, gp67, melittin, yeast MFα prepro).",
                        host.display_label(),
                    ),
                );
            }
        }
    }
}

/// Closed 1-byte classifier of unmodeled N-terminal leaders outside the Sec/SPI-only 1D HMM
/// scope (`B3`, `INV-W6-ADT-NICHE-5`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum UnscoredNtermLeaderKind {
    /// Bacterial periplasmic or outer-membrane leader (Sec/SPII lipoprotein or Tat twin-arginine).
    BacterialNonSecSpi = 1,
    /// Eukaryotic mitochondrial or chloroplast/plastid organelle transit peptide (excluding
    /// multi-compartment nuclear/ER IDR proteins such as `P53_HUMAN`).
    EukaryoticOrganelleTransit = 2,
}

const _: () = {
    assert!(core::mem::size_of::<UnscoredNtermLeaderKind>() == 1);
    assert!(core::mem::size_of::<Option<UnscoredNtermLeaderKind>>() == 1);
};

impl UnscoredNtermLeaderKind {
    /// Deterministic precedence: `BacterialNonSecSpi` before `EukaryoticOrganelleTransit`.
    #[inline]
    #[must_use]
    pub(crate) const fn classify(flags: CompartmentHintFlags) -> Option<Self> {
        if flags.is_bacterial_envelope_non_cytosolic() {
            Some(Self::BacterialNonSecSpi)
        } else if flags.is_organelle_non_secretory()
            && !flags.contains(CompartmentHintFlags::NUCLEUS)
            && !flags.contains(CompartmentHintFlags::NUCLEAR_ADJECTIVE)
        {
            Some(Self::EukaryoticOrganelleTransit)
        } else {
            None
        }
    }

    pub(crate) fn format_skipped_message(self, span: ConstructSpan1) -> String {
        match self {
            Self::BacterialNonSecSpi => format!(
                "Unmodeled N-terminal segment ({}..={}, {} aa) in a bacterial periplasmic/outer-membrane protein was not scored as a signal peptide; the 1D signal-peptide HMM covers Sec/SPI leaders only and does not model Sec/SPII lipoprotein or Tat twin-arginine leaders. Reported mature_mw_da and mature_len therefore reflect the uncleaved precursor.",
                span.start_1based(),
                span.end_1based(),
                span.len_u16(),
            ),
            Self::EukaryoticOrganelleTransit => format!(
                "Unmodeled N-terminal segment ({}..={}, {} aa) in a strictly mitochondrial/plastid protein may contain an unmodeled organelle transit peptide; organelle mTP/cTP cleavage is not modeled, so reported mature_mw_da and mature_len reflect the uncleaved input.",
                span.start_1based(),
                span.end_1based(),
                span.len_u16(),
            ),
        }
    }
}

pub(crate) fn format_pvtopo_non_sec_spi_message(
    sig: pvault_core::biophysics::pvtopo::PvTopoSortingSignal,
) -> String {
    use pvault_core::biophysics::PVTOPO05_DISPLAY_LABEL;
    use pvault_core::biophysics::pvtopo::TopoSortingKind;
    let end1 = sig.cleavage_end0.max(1);
    match sig.kind {
        TopoSortingKind::SecSpii => format!(
            "{PVTOPO05_DISPLAY_LABEL} predicted a bacterial Sec/SPII lipoprotein signal peptide (1..={end1}, {end1} aa); Sec/SPI SPase I cleavage was not applied, so reported mature_mw_da and mature_len reflect the uncleaved precursor."
        ),
        TopoSortingKind::Tat => format!(
            "{PVTOPO05_DISPLAY_LABEL} predicted a bacterial Tat twin-arginine signal peptide (1..={end1}, {end1} aa); Sec/SPI SPase I cleavage was not applied, so reported mature_mw_da and mature_len reflect the uncleaved precursor."
        ),
        TopoSortingKind::Mtp => format!(
            "{PVTOPO05_DISPLAY_LABEL} predicted a mitochondrial transit peptide (mTP, 1..={end1}, {end1} aa); Sec/SPI SPase I cleavage was not applied, so reported mature_mw_da and mature_len reflect the uncleaved precursor."
        ),
        TopoSortingKind::Ctp => format!(
            "{PVTOPO05_DISPLAY_LABEL} predicted a chloroplast/plastid transit peptide (cTP, 1..={end1}, {end1} aa); Sec/SPI SPase I cleavage was not applied, so reported mature_mw_da and mature_len reflect the uncleaved precursor."
        ),
        TopoSortingKind::SecSpi => String::new(),
    }
}

/// `TargetP` 2.0 (Almagro Armenteros et al., 2019 *Life Sci. Alliance*) canonical upper presequence
/// lengths guarding curated organelle N-terminal unmodeled overhang detection against misclassifying
/// full unmodeled N-terminal globular domains (`INV-W14B-MTP-ABSTENTION-AND-COVERAGE-PARITY-5`).
const MAX_TARGETP2_MTP_LEN_AA: u16 = 70;
const MAX_TARGETP2_CTP_LEN_AA: u16 = 100;

fn emit_cleavage_check_skipped_for_uncleaved_leader(
    chain_id: u32,
    leader_desc: &str,
    out: &mut DiagnosticSink,
) {
    out.emit_skipped_chain(
        chain_id,
        AuditSkippedCode::CleavageCheckSkipped,
        format!(
            "Endogenous cleavage of {leader_desc} is unmodeled (Sec/SPI SPase I only); reported mature_mw_da, mature_pi, and mature_len reflect the uncleaved precursor."
        ),
    );
}

fn find_bounded_curated_organelle_nterm_span(
    chain: &ChainViabilityDto,
    compartment_flags: CompartmentHintFlags,
    require_experimental_3d: bool,
    min_len: u16,
) -> Option<ConstructSpan1> {
    if require_experimental_3d
        && !chain.surface_audit.as_ref().is_some_and(|s| {
            s.template_source
                .is_some_and(pvault_core::types::StructureSource::is_experimental)
        })
    {
        return None;
    }
    let is_chloro_or_plastid = compartment_flags.contains(CompartmentHintFlags::CHLOROPLAST)
        || compartment_flags.contains(CompartmentHintFlags::PLASTID_THYLAKOID);
    let max_len = if is_chloro_or_plastid {
        MAX_TARGETP2_CTP_LEN_AA
    } else {
        MAX_TARGETP2_MTP_LEN_AA
    };
    let seq_len = chain.seq_len;
    chain.unmodeled_3d_spans.iter().copied().find(|&sp| {
        let len = sp.len_u16();
        sp.start_1based() == 1
            && len >= min_len
            && len <= max_len
            && usize::from(len).saturating_mul(2) < seq_len
            && chain.domains.iter().all(|d| !d.span.overlaps(sp))
    })
}

fn emit_pvtopo_cytosolic_organelle_transit_conflict(
    chain: &ChainViabilityDto,
    signal: pvault_core::biophysics::pvtopo::PvTopoSortingSignal,
    posterior: f32,
    out: &mut DiagnosticSink,
) {
    use pvault_core::biophysics::pvtopo::TopoSortingKind;

    let seq_len_u16 = u16::try_from(chain.seq_len).unwrap_or(u16::MAX);
    let end1 = signal.cleavage_end0.max(1).min(seq_len_u16);
    let sp_span = ConstructSpan1::from_raw_1based(1, end1);
    let strip_action = ConstructSpan1::from_raw_1based(end1.saturating_add(1), seq_len_u16)
        .map(DiagnosticAction::StripSignal);
    let (leader_label, detail) = match signal.kind {
        TopoSortingKind::Ctp => (
            "chloroplast/plastid transit peptide (cTP)",
            "PVTOPO05 calibrated cTP N-terminal posterior",
        ),
        _ => (
            "mitochondrial transit peptide (mTP)",
            "PVTOPO05 calibrated mTP N-terminal posterior",
        ),
    };
    let p_clamped = posterior.clamp(0.0, 1.0);
    let p_eps = p_clamped.clamp(1e-6_f32, 1.0_f32 - 1e-6_f32);
    let cal_ev = pvault_core::biophysics::CalibratedDiagnosticEvidence {
        posterior_probability: Some(p_clamped),
        evidence_terms: vec![pvault_core::biophysics::DiagnosticEvidenceTermDto {
            source: pvault_core::biophysics::PVTOPO05_EVIDENCE_SOURCE.to_owned(),
            delta_log_odds: (p_eps / (1.0_f32 - p_eps)).ln(),
            detail: detail.to_owned(),
        }],
    };
    out.emit_conflict(
        AuditConflictDto::for_chain_span(
            chain.chain_id,
            sp_span,
            AuditConflictCode::OrganelleTransitPeptideInCytosolic,
            format!(
                "{} predicted an uncleaved amphipathic {leader_label} (1..={end1}, {end1} aa) retained under Cytosolic expression intent (organelle MPP/SPP processing is absent in cytosol), shifting mature MW/pI and impairing folding or solubility.",
                pvault_core::biophysics::PVTOPO05_DISPLAY_LABEL,
            ),
        )
        .with_opt_typed_action(strip_action)
        .with_calibrated_evidence(cal_ev),
    );
    emit_cleavage_check_skipped_for_uncleaved_leader(chain.chain_id, leader_label, out);
}

fn emit_pvtopo_cytosolic_bacterial_leader_conflict(
    chain: &ChainViabilityDto,
    signal: pvault_core::biophysics::pvtopo::PvTopoSortingSignal,
    posterior: f32,
    out: &mut DiagnosticSink,
) {
    use pvault_core::biophysics::pvtopo::TopoSortingKind;

    let seq_len_u16 = u16::try_from(chain.seq_len).unwrap_or(u16::MAX);
    let end1 = signal.cleavage_end0.max(1).min(seq_len_u16);
    let sp_span = ConstructSpan1::from_raw_1based(1, end1);
    let strip_action = ConstructSpan1::from_raw_1based(end1.saturating_add(1), seq_len_u16)
        .map(DiagnosticAction::StripSignal);
    let (leader_label, detail) = match signal.kind {
        TopoSortingKind::SecSpii => (
            "bacterial Sec/SPII lipoprotein export leader",
            "PVTOPO05 calibrated Sec/SPII N-terminal posterior",
        ),
        _ => (
            "bacterial Tat twin-arginine export leader",
            "PVTOPO05 calibrated Tat N-terminal posterior",
        ),
    };
    let p_clamped = posterior.clamp(0.0, 1.0);
    let p_eps = p_clamped.clamp(1e-6_f32, 1.0_f32 - 1e-6_f32);
    let cal_ev = pvault_core::biophysics::CalibratedDiagnosticEvidence {
        posterior_probability: Some(p_clamped),
        evidence_terms: vec![pvault_core::biophysics::DiagnosticEvidenceTermDto {
            source: pvault_core::biophysics::PVTOPO05_EVIDENCE_SOURCE.to_owned(),
            delta_log_odds: (p_eps / (1.0_f32 - p_eps)).ln(),
            detail: detail.to_owned(),
        }],
    };
    out.emit_conflict(
        AuditConflictDto::for_chain_span(
            chain.chain_id,
            sp_span,
            AuditConflictCode::SignalPeptideInCytosolic,
            format!(
                "{} predicted a {leader_label} (1..={end1}, {end1} aa) retained under Cytosolic intent; uncleaved hydrophobic/export leader drives misfolding or periplasmic mis-targeting.",
                pvault_core::biophysics::PVTOPO05_DISPLAY_LABEL,
            ),
        )
        .with_opt_typed_action(strip_action)
        .with_calibrated_evidence(cal_ev),
    );
    emit_cleavage_check_skipped_for_uncleaved_leader(chain.chain_id, leader_label, out);
}

fn emit_pvtopo_evaluated_non_sec_spi_leader(
    chain: &ChainViabilityDto,
    policy: AuditPolicyContext,
    signal: pvault_core::biophysics::pvtopo::PvTopoSortingSignal,
    posterior: f32,
    out: &mut DiagnosticSink,
) {
    use pvault_core::biophysics::pvtopo::TopoSortingKind;

    if policy.intent == ConstructCompartmentIntent::Cytosolic
        && matches!(signal.kind, TopoSortingKind::SecSpii | TopoSortingKind::Tat)
        && posterior.is_finite()
        && posterior >= crate::chain_eval::pvtopo::SP_HARD_CONFLICT_MIN_POSTERIOR
    {
        emit_pvtopo_cytosolic_bacterial_leader_conflict(chain, signal, posterior, out);
        return;
    }
    if policy.intent == ConstructCompartmentIntent::Cytosolic
        && matches!(signal.kind, TopoSortingKind::Mtp | TopoSortingKind::Ctp)
        && posterior.is_finite()
        && posterior >= crate::chain_eval::pvtopo::SP_HARD_CONFLICT_MIN_POSTERIOR
    {
        let seq_len_u16 = u16::try_from(chain.seq_len).unwrap_or(u16::MAX);
        let end1 = signal.cleavage_end0.max(1).min(seq_len_u16);
        let max_len = if signal.kind == TopoSortingKind::Ctp {
            MAX_TARGETP2_CTP_LEN_AA
        } else {
            MAX_TARGETP2_MTP_LEN_AA
        };
        if end1 <= max_len && usize::from(end1).saturating_mul(2) < chain.seq_len {
            emit_pvtopo_cytosolic_organelle_transit_conflict(chain, signal, posterior, out);
            return;
        }
    }
    out.emit_skipped_chain(
        chain.chain_id,
        AuditSkippedCode::NonSecSpiLeaderSkipped,
        format_pvtopo_non_sec_spi_message(signal),
    );
    let cleavage_label = match signal.kind {
        TopoSortingKind::SecSpii => "bacterial Sec/SPII lipoprotein leader",
        TopoSortingKind::Tat => "bacterial Tat twin-arginine leader",
        TopoSortingKind::Mtp => "mitochondrial transit peptide (mTP)",
        TopoSortingKind::Ctp => "chloroplast/plastid transit peptide (cTP)",
        TopoSortingKind::SecSpi => "non-Sec/SPI leader",
    };
    emit_cleavage_check_skipped_for_uncleaved_leader(chain.chain_id, cleavage_label, out);
}

fn emit_unavailable_pvtopo_non_sec_spi_leader(
    chain: &ChainViabilityDto,
    compartment_flags: CompartmentHintFlags,
    out: &mut DiagnosticSink,
) {
    let Some(leader_kind) = UnscoredNtermLeaderKind::classify(compartment_flags) else {
        return;
    };
    let unmodeled_n_span = match leader_kind {
        UnscoredNtermLeaderKind::EukaryoticOrganelleTransit => {
            let min_len = if compartment_flags.contains(CompartmentHintFlags::CYTOPLASM) {
                15
            } else {
                10
            };
            find_bounded_curated_organelle_nterm_span(chain, compartment_flags, false, min_len)
        }
        UnscoredNtermLeaderKind::BacterialNonSecSpi => chain
            .unmodeled_3d_spans
            .iter()
            .copied()
            .find(|sp| sp.start_1based() == 1 && sp.len_u16() >= 10),
    };
    let Some(unmodeled_n_span) = unmodeled_n_span else {
        return;
    };
    out.emit_skipped_chain(
        chain.chain_id,
        AuditSkippedCode::NonSecSpiLeaderSkipped,
        leader_kind.format_skipped_message(unmodeled_n_span),
    );
    let cleavage_label = match leader_kind {
        UnscoredNtermLeaderKind::BacterialNonSecSpi => {
            "bacterial non-Sec/SPI leader (Sec/SPII or Tat)"
        }
        UnscoredNtermLeaderKind::EukaryoticOrganelleTransit => {
            "organelle transit peptide (mTP/cTP)"
        }
    };
    emit_cleavage_check_skipped_for_uncleaved_leader(chain.chain_id, cleavage_label, out);
}

fn emit_non_sec_spi_leader_skipped(
    chain: &ChainViabilityDto,
    policy: AuditPolicyContext,
    compartment_flags: CompartmentHintFlags,
    pvtopo_leader_evidence: super::PvTopoLeaderEvidence,
    out: &mut DiagnosticSink,
) {
    match pvtopo_leader_evidence {
        super::PvTopoLeaderEvidence::EvaluatedNonSecSpiLeader { signal, posterior } => {
            emit_pvtopo_evaluated_non_sec_spi_leader(chain, policy, signal, posterior, out);
        }
        super::PvTopoLeaderEvidence::EvaluatedNoNonSecSpiLeader => {
            // INV-W14B-MTP-ABSTENTION-AND-COVERAGE-PARITY-5 & INV-W15B-ORGANELLE-TRANSIT-EPISTEMIC-SPLIT-3:
            // Strictly organelle-only curated compartment hints + experimental crystal N-terminal
            // unmodeled overhang bounded by TargetP 2.0 presequence limits with zero `.pdom` overlap
            // (`SOD2`) abstain cleanly via `NON_SEC_SPI_LEADER_SKIPPED` + `CLEAVAGE_CHECK_SKIPPED`
            // ONLY (zero observation, zero `StripSignal` action).
            if compartment_flags.is_strictly_organelle_only()
                && let Some(unmodeled_n_span) =
                    find_bounded_curated_organelle_nterm_span(chain, compartment_flags, true, 10)
            {
                out.emit_skipped_chain(
                    chain.chain_id,
                    AuditSkippedCode::NonSecSpiLeaderSkipped,
                    UnscoredNtermLeaderKind::EukaryoticOrganelleTransit
                        .format_skipped_message(unmodeled_n_span),
                );
                emit_cleavage_check_skipped_for_uncleaved_leader(
                    chain.chain_id,
                    "organelle transit peptide (mTP/cTP)",
                    out,
                );
            }
        }
        super::PvTopoLeaderEvidence::Unavailable => {
            emit_unavailable_pvtopo_non_sec_spi_leader(chain, compartment_flags, out);
        }
    }
}

fn emit_sp_cleavage_blocked_conflict(
    chain: &ChainViabilityDto,
    policy: AuditPolicyContext,
    raw_span: ConstructSpan1,
    blocked_pos: ConstructPos1,
    blocked_residue: Residue,
    cleavage_slot: pvault_core::biophysics::SpCleavageBlockSlot,
    out: &mut DiagnosticSink,
) {
    if let Some(leader) = incompatible_canonical_leader(chain, policy) {
        emit_host_expression_incompatibility_conflict(
            chain.chain_id,
            leader,
            policy,
            Some(raw_span),
            out,
        );
    }
    let slot_label = match cleavage_slot {
        pvault_core::biophysics::SpCleavageBlockSlot::MinusOneP1 => "-1 (P1)",
        pvault_core::biophysics::SpCleavageBlockSlot::MinusThreeP3 => "-3 (P3)",
    };
    out.emit_conflict(AuditConflictDto::for_chain_span(
        chain.chain_id,
        Some(raw_span),
        AuditConflictCode::SignalPeptideCleavageBlocked,
        format!(
            "Signal Peptidase I (SPase I) cleavage of Sec/SPI signal peptide ({}..={}) is blocked by '{}' at position {} ({slot_label}, violating the von Heijne 1986 (-3, -1) small-neutral rule); signal peptide cleavage was withheld and the uncleaved preprotein was retained.",
            raw_span.start_1based(),
            raw_span.end_1based(),
            blocked_residue.to_char(),
            blocked_pos.get(),
        ),
    ));
}

fn emit_sp_organelle_transit_observation(
    chain: &ChainViabilityDto,
    policy: AuditPolicyContext,
    raw_span: ConstructSpan1,
    sp_source: pvault_core::biophysics::NtermEvidenceSource,
    out: &mut DiagnosticSink,
) {
    if let Some(leader) = incompatible_canonical_leader(chain, policy) {
        emit_host_expression_incompatibility_conflict(
            chain.chain_id,
            leader,
            policy,
            Some(raw_span),
            out,
        );
    }
    let predictor_label = match sp_source {
        pvault_core::biophysics::NtermEvidenceSource::Pvtopo05 => "PVTOPO05 Sec/SPI prediction",
        pvault_core::biophysics::NtermEvidenceSource::SignalpHmm => {
            "1D Sec/SPI signal-peptide HMM hit"
        }
    };
    out.emit_observation(AuditObservationDto::for_chain_span(
        chain.chain_id,
        Some(raw_span),
        AuditObservationCode::OrganelleLeaderCleavageWithheld,
        format!(
            "{predictor_label} ({}..={}) overlaps organelle/mitochondrial compartment hints (mitochondrial or chloroplast transit peptide overlap); ER Signal Peptidase I cleavage was withheld and the intact polypeptide was retained.",
            raw_span.start_1based(),
            raw_span.end_1based(),
        ),
    ));
    emit_cleavage_check_skipped_for_uncleaved_leader(
        chain.chain_id,
        "organelle transit peptide (mTP/cTP)",
        out,
    );
}

fn emit_host_incompatible_leader_order_and_conflict(
    chain: &ChainViabilityDto,
    policy: AuditPolicyContext,
    leader: pvault_core::biophysics::ExpressionLeaderKind,
    raw_span: ConstructSpan1,
    out: &mut DiagnosticSink,
) {
    if matches!(
        policy.intent,
        ConstructCompartmentIntent::Secreted | ConstructCompartmentIntent::Membrane
    ) && raw_span.start_1based() > 1
    {
        let tag_end = raw_span.start_1based().saturating_sub(1).max(1);
        let sp_start = raw_span.start_1based();
        let sp_end = raw_span.end_1based();
        let next_start = sp_end.saturating_add(1);
        let end_pos = u16::try_from(chain.seq_len).unwrap_or(u16::MAX);
        let leader_span = ConstructSpan1::from_raw_1based(1, sp_end);
        out.emit_conflict(
            AuditConflictDto::for_chain_span(
                chain.chain_id,
                leader_span,
                AuditConflictCode::MisorderedTagBeforeSignalPeptide,
                format!(
                    "N-terminal tag/fusion cassette (1..{tag_end}) precedes secretory signal peptide ({sp_start}..{sp_end}); hydrophilic tags upstream of an ER/periplasmic leader impair SRP/Sec61 translocation or are cleaved off by Signal Peptidase I."
                ),
            )
            .with_opt_typed_action(
                ConstructSpan1::from_raw_1based(next_start, end_pos)
                    .map(DiagnosticAction::StripSignal),
            ),
        );
    }
    emit_host_expression_incompatibility_conflict(
        chain.chain_id,
        leader,
        policy,
        Some(raw_span),
        out,
    );
}

pub(crate) fn append_signal_peptide_diagnostics(
    chain: &ChainViabilityDto,
    term_arch: &TerminalArchitecture<'_>,
    compartment_flags: CompartmentHintFlags,
    nterm_evidence: Option<&pvault_core::biophysics::NtermTopologyEvidence>,
    pvtopo_leader_evidence: super::PvTopoLeaderEvidence,
    out: &mut DiagnosticSink,
) {
    let ctx = PresentSpRenderCtx {
        term_arch,
        nterm_evidence,
    };
    let default_sp_source = if matches!(
        pvtopo_leader_evidence,
        super::PvTopoLeaderEvidence::Unavailable
    ) {
        pvault_core::biophysics::NtermEvidenceSource::SignalpHmm
    } else {
        pvault_core::biophysics::NtermEvidenceSource::Pvtopo05
    };
    let sp_source = nterm_evidence.map_or(default_sp_source, |ev| ev.source);
    match ctx.term_arch.signal_peptide {
        SignalPeptideOrderStatus::NativeLeading {
            span,
            cleavage_competence,
        } => {
            emit_present_sp_diagnostic(chain, None, span, cleavage_competence, &ctx, out);
        }
        SignalPeptideOrderStatus::MisorderedBehindTag {
            leading_tag_span,
            sp_span,
            cleavage_competence,
        } => {
            emit_present_sp_diagnostic(
                chain,
                Some(leading_tag_span),
                sp_span,
                cleavage_competence,
                &ctx,
                out,
            );
        }
        SignalPeptideOrderStatus::CleavageBlocked {
            raw_span,
            blocked_pos,
            blocked_residue,
            cleavage_slot,
        } => emit_sp_cleavage_blocked_conflict(
            chain,
            term_arch.policy,
            raw_span,
            blocked_pos,
            blocked_residue,
            cleavage_slot,
            out,
        ),
        SignalPeptideOrderStatus::OrganelleTransitConflict { raw_span } => {
            emit_sp_organelle_transit_observation(
                chain,
                term_arch.policy,
                raw_span,
                sp_source,
                out,
            );
        }
        SignalPeptideOrderStatus::HostIncompatibleLeader { leader, raw_span } => {
            emit_host_incompatible_leader_order_and_conflict(
                chain,
                term_arch.policy,
                leader,
                raw_span,
                out,
            );
        }
        SignalPeptideOrderStatus::Absent => {
            if let Some(leader) = incompatible_canonical_leader(chain, term_arch.policy) {
                emit_host_expression_incompatibility_conflict(
                    chain.chain_id,
                    leader,
                    term_arch.policy,
                    None,
                    out,
                );
            }
            emit_non_sec_spi_leader_skipped(
                chain,
                term_arch.policy,
                compartment_flags,
                pvtopo_leader_evidence,
                out,
            );
        }
    }
}

/// Closed outcome of redox-honest `ISOELECTRIC_CRASH_PH74` evaluation for an oxidizing monomer or
/// covalent multi-chain complex (`INV-CRIT6-REDOX-ISOELECTRIC-1`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub(super) enum IsoelectricRedoxOutcome {
    /// Verified 3D structural disulfides shift `pI` strictly outside `[6.90, 7.90]`: suppress the
    /// false reduced-state `ISOELECTRIC_CRASH_PH74` observation.
    SuppressVerifiedOxidizedSafe,
    /// Emit `ISOELECTRIC_CRASH_PH74` with standard reduced-state wording (reducing cytosol,
    /// 3D-verified `0` structural disulfides, `< 2` sequence-only Cys, or oxidation still in band).
    EmitReducedStandard,
    /// Verified 3D structural disulfides are present, and BOTH reduced and oxidized `pI` lie inside
    /// `[6.90, 7.90]`: emit `ISOELECTRIC_CRASH_PH74` disclosing both states.
    EmitBothReducedAndOxidizedInBand { ox_pi: f32, ox_z74: f32 },
    /// Sequence-only (`No3dSurface`) oxidizing construct with `>= 2` mature cysteines where full
    /// disulfide oxidation would shift `pI` outside `[6.90, 7.90]`: keep emitting
    /// `ISOELECTRIC_CRASH_PH74` and append a factual redox-uncertainty note.
    EmitSequenceOnlyRedoxUncertain { max_ox_pi: f32 },
}

/// Evaluates [`IsoelectricRedoxOutcome`] for a single chain (`chains = &[ci]`) or a covalent
/// multi-chain complex (`chains.len() >= 2`) after confirming `buf.crashes_1d_at_ph74()`
/// (`INV-CRIT6-REDOX-ISOELECTRIC-1`, `INV-W15A-REDUCED-TIER1-PHYSICS-1`).
#[must_use]
pub(super) fn evaluate_isoelectric_redox_outcome(
    intent: ConstructCompartmentIntent,
    chains: &[pvault_core::biophysics::CovalentChainChargeInput],
    any_verified_3d: bool,
    aggregate_verified_disulfide_cys: u32,
    aggregate_total_cys: u32,
) -> IsoelectricRedoxOutcome {
    if intent == ConstructCompartmentIntent::Cytosolic || chains.is_empty() {
        return IsoelectricRedoxOutcome::EmitReducedStandard;
    }
    if any_verified_3d {
        if aggregate_verified_disulfide_cys == 0 {
            return IsoelectricRedoxOutcome::EmitReducedStandard;
        }
        let Some((ox_pi, ox_z74)) =
            pvault_core::biophysics::evaluate_covalent_complex_masked_pi_and_charge_ph74(
                chains,
                aggregate_verified_disulfide_cys,
            )
        else {
            return IsoelectricRedoxOutcome::EmitReducedStandard;
        };
        if !pvault_core::biophysics::is_in_ph74_isoelectric_zone(ox_pi) {
            return IsoelectricRedoxOutcome::SuppressVerifiedOxidizedSafe;
        }
        return IsoelectricRedoxOutcome::EmitBothReducedAndOxidizedInBand { ox_pi, ox_z74 };
    }
    if aggregate_total_cys < 2 {
        return IsoelectricRedoxOutcome::EmitReducedStandard;
    }
    let max_masked = (aggregate_total_cys / 2).saturating_mul(2);
    let Some((max_ox_pi, _)) =
        pvault_core::biophysics::evaluate_covalent_complex_masked_pi_and_charge_ph74(
            chains, max_masked,
        )
    else {
        return IsoelectricRedoxOutcome::EmitReducedStandard;
    };
    if pvault_core::biophysics::is_in_ph74_isoelectric_zone(max_ox_pi) {
        IsoelectricRedoxOutcome::EmitReducedStandard
    } else {
        IsoelectricRedoxOutcome::EmitSequenceOnlyRedoxUncertain { max_ox_pi }
    }
}

/// Emits redox-honest factual `ISOELECTRIC_CRASH_PH74` observation for a single chain from its
/// finalized strictly reduced `IsoelectricBufferAuditDto` (`INV-7`, `INV-W3B-BUFFER-SSOT-1`,
/// `INV-W15A-REDUCED-TIER1-PHYSICS-1`, `INV-CRIT6-REDOX-ISOELECTRIC-1`).
pub(super) fn append_isoelectric_crash_diagnostic_for_audit(
    chain_id: u32,
    buf: &pvault_core::biophysics::IsoelectricBufferAuditDto,
    intent: ConstructCompartmentIntent,
    mature_charge_input: Option<pvault_core::biophysics::CovalentChainChargeInput>,
    disulfide_redox: crate::chain_eval::outcomes::DisulfideRedoxAuthority,
    out: &mut DiagnosticSink,
) {
    if !buf.crashes_1d_at_ph74() {
        return;
    }
    let outcome = match mature_charge_input {
        Some(ci) => {
            let (any_verified_3d, verified_cys) = match disulfide_redox {
                crate::chain_eval::outcomes::DisulfideRedoxAuthority::No3dSurface => (false, 0u32),
                crate::chain_eval::outcomes::DisulfideRedoxAuthority::Verified3d {
                    structural_disulfide_cys,
                } => (
                    true,
                    u32::from(structural_disulfide_cys).min(ci.free_cys_count),
                ),
            };
            evaluate_isoelectric_redox_outcome(
                intent,
                core::slice::from_ref(&ci),
                any_verified_3d,
                verified_cys,
                ci.free_cys_count,
            )
        }
        None => IsoelectricRedoxOutcome::EmitReducedStandard,
    };
    let pi = buf.active_pi;
    let z74 = buf.net_charge_ph74;
    let detail = match outcome {
        IsoelectricRedoxOutcome::SuppressVerifiedOxidizedSafe => return,
        IsoelectricRedoxOutcome::EmitReducedStandard => format!(
            "Calculated mature isoelectric point (pI {pi:.2}) lies within +/-0.50 pH units of physiological pH 7.40 (net charge {z74:+.1}); neutral PBS/Tris buffers carry elevated isoelectric precipitation risk.",
        ),
        IsoelectricRedoxOutcome::EmitBothReducedAndOxidizedInBand { ox_pi, ox_z74 } => format!(
            "Calculated mature isoelectric point (reduced pI {pi:.2}, net charge {z74:+.1}; disulfide-oxidized pI {ox_pi:.2}, net charge {ox_z74:+.1}) lies within +/-0.50 pH units of physiological pH 7.40; neutral PBS/Tris buffers carry elevated isoelectric precipitation risk.",
        ),
        IsoelectricRedoxOutcome::EmitSequenceOnlyRedoxUncertain { max_ox_pi } => format!(
            "Calculated mature isoelectric point (pI {pi:.2}) lies within +/-0.50 pH units of physiological pH 7.40 (net charge {z74:+.1}); neutral PBS/Tris buffers carry elevated isoelectric precipitation risk (reduced sequence state; full disulfide oxidation shifts pI to ~{max_ox_pi:.2}, outside the pH 7.40 +/-0.50 band).",
        ),
    };
    out.emit_observation(AuditObservationDto::for_chain(
        chain_id,
        Vec::new(),
        AuditObservationCode::IsoelectricCrashPh74,
        detail,
    ));
}

/// Emits factual `ISOELECTRIC_CRASH_PH74` observation whenever a monomer chain's mature Bjellqvist
/// isoelectric point falls within `±0.50 pH` of physiological `pH 7.40` (`INV-7`,
/// `INV-W3B-BUFFER-SSOT-1`, `INV-CRIT6-REDOX-ISOELECTRIC-1`). Multimer chains are emitted
/// post-Stage-3 in `diagnostics::multimer` after covalent disulfide-linked connected-component
/// partitioning.
pub(super) fn append_chain_isoelectric_crash_diagnostic(
    chain: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    mature_charge_input: Option<pvault_core::biophysics::CovalentChainChargeInput>,
    disulfide_redox: crate::chain_eval::outcomes::DisulfideRedoxAuthority,
    out: &mut DiagnosticSink,
) {
    let Some(buf) = chain.buffer_audit.as_ref() else {
        return;
    };
    append_isoelectric_crash_diagnostic_for_audit(
        chain.chain_id,
        buf,
        intent,
        mature_charge_input,
        disulfide_redox,
        out,
    );
}

pub(super) fn append_chain_signal_and_tm_diagnostics(
    slice: &AuditedSlice<'_>,
    term_arch: &TerminalArchitecture<'_>,
    out: &mut DiagnosticSink,
) {
    append_signal_peptide_diagnostics(
        slice.chain,
        term_arch,
        slice.biology.compartment_flags,
        slice.bayesian_evidence.nterm_topology.as_ref(),
        slice.pvtopo_leader_evidence,
        out,
    );
    append_chain_tm_diagnostics(slice, out);
}

/// Shared single-authority constructor for `NO_TM_IN_MEMBRANE_INTENT` conflict, called inline for
/// monomers and deferred post-Stage-3 in `diagnostics::multimer` for multimers with actual
/// per-chain `topo_source` provenance (`INV-AUDIT-ADT-TRUST-7`, `INV-W8-10`,
/// `INV-W1-PVTOPO-TM-AUTHORITY-3`). Returns `None` strictly for prokaryotic Sec/SPII lipobox
/// lipoproteins.
#[must_use]
pub(super) fn build_no_tm_in_membrane_intent_conflict_for_source(
    chain_id: u32,
    zero_tm_policy: MembraneZeroTmPolicy,
    source: pvault_core::biophysics::NtermEvidenceSource,
) -> Option<AuditConflictDto> {
    let method_tag = match source {
        pvault_core::biophysics::NtermEvidenceSource::Pvtopo05 => {
            pvault_core::biophysics::PVTOPO05_DISPLAY_LABEL
        }
        pvault_core::biophysics::NtermEvidenceSource::SignalpHmm => "Hessa ΔG_app",
    };
    match zero_tm_policy {
        MembraneZeroTmPolicy::AbstainProkaryoticLipobox => None,
        MembraneZeroTmPolicy::ConflictSwitchToSecreted => Some(
            AuditConflictDto::for_chain(
                chain_id,
                Vec::new(),
                AuditConflictCode::NoTmInMembraneIntent,
                format!(
                    "0 α-helical transmembrane helices ({method_tag}) and no outer-membrane β-barrel signature detected under Membrane intent; secretory signal peptide, disulfide, or extracellular/GPI-anchor cues indicate an extracellular or lipid-anchored secreted protein rather than an integral transmembrane protein."
                ),
            )
            .with_typed_action(DiagnosticAction::SwitchIntent(
                ConstructCompartmentIntent::Secreted,
            )),
        ),
        MembraneZeroTmPolicy::ConflictSwitchToCytosolic => Some(
            AuditConflictDto::for_chain(
                chain_id,
                Vec::new(),
                AuditConflictCode::NoTmInMembraneIntent,
                format!(
                    "0 α-helical transmembrane helices ({method_tag}) and no outer-membrane β-barrel signature detected under Membrane intent; sequence has a soluble globular hydropathy profile."
                ),
            )
            .with_typed_action(DiagnosticAction::SwitchIntent(
                ConstructCompartmentIntent::Cytosolic,
            )),
        ),
    }
}

fn emit_tm_conflict_withheld_skipped(
    chain_id: u32,
    tm: u8,
    intent: ConstructCompartmentIntent,
    topo_source: pvault_core::biophysics::NtermEvidenceSource,
    out: &mut DiagnosticSink,
) {
    // INV-W1-PVTOPO-TM-AUTHORITY-3: Never silently swallow a retained TM helix under
    // Cytosolic/Secreted intent — emit an explicit `TOPOLOGY_CHECK_SKIPPED` witness so
    // `no_modeled_flags` cannot misreport a withheld TM conflict as green.
    let method_label = match topo_source {
        pvault_core::biophysics::NtermEvidenceSource::Pvtopo05 => {
            pvault_core::biophysics::PVTOPO05_DISPLAY_LABEL
        }
        pvault_core::biophysics::NtermEvidenceSource::SignalpHmm => "legacy 1D Hessa + 3D Bayes",
    };
    let intent_label = match intent {
        ConstructCompartmentIntent::Cytosolic => "Cytosolic",
        ConstructCompartmentIntent::Secreted => "Secreted",
        ConstructCompartmentIntent::Membrane => "Membrane",
    };
    out.emit_skipped_chain(
        chain_id,
        AuditSkippedCode::TopologyCheckSkipped,
        format!(
            "{tm} candidate transmembrane helix/helices retained on chain, but {intent_label}-intent TM conflict was withheld because the strongest TM posterior ({method_label}) abstained or fell below the 0.50 admission floor."
        ),
    );
}

fn cytosolic_tm_method_clause(
    topo_source: pvault_core::biophysics::NtermEvidenceSource,
    strongest_tm_helix: Option<&pvault_core::biophysics::TmHelixPosterior>,
) -> &'static str {
    match topo_source {
        pvault_core::biophysics::NtermEvidenceSource::Pvtopo05 => {
            pvault_core::biophysics::PVTOPO05_DISPLAY_LABEL
        }
        pvault_core::biophysics::NtermEvidenceSource::SignalpHmm => {
            let has_3d_slab = strongest_tm_helix.is_some_and(|h| {
                h.evidence_terms.as_slice().iter().any(|t| {
                    matches!(
                        t.kind,
                        pvault_core::biophysics::EvidenceTermKind::Membrane3dSlab
                            | pvault_core::biophysics::EvidenceTermKind::AfdbMembrane3dSlab
                    )
                })
            });
            if has_3d_slab {
                "Hessa ΔG_app + 3D membrane-slab"
            } else {
                "Hessa ΔG_app <= 0 kcal/mol"
            }
        }
    }
}

fn append_chain_tm_diagnostics(slice: &AuditedSlice<'_>, out: &mut DiagnosticSink) {
    let chain = slice.chain;
    let intent = slice.policy.intent;
    let topo_source = slice.bayesian_evidence.topology_predictor_source;
    let tm_evidence = slice
        .bayesian_evidence
        .strongest_tm_helix
        .as_ref()
        .map(pvault_core::biophysics::project_tm_helix_diagnostic_evidence);
    // INV-W13-TM-POSTERIOR-SSOT-1: defense-in-depth gate matching `emit_cytosolic_sp_conflict` —
    // never emit `TM_IN_CYTOSOLIC` / `TM_ANCHOR_IN_SECRETED` when calibrated `strongest_tm_helix`
    // is `Abstained`, non-finite, or `< 0.50` (including projected `posterior_probability < 0.50`).
    let tm_posterior_blocks_conflict = slice
        .bayesian_evidence
        .strongest_tm_helix
        .as_ref()
        .is_some_and(|post| !crate::chain_eval::spine::tm_helix_posterior_passes_admission(post))
        || tm_evidence
            .as_ref()
            .and_then(|ev| ev.posterior_probability)
            .is_some_and(|p| {
                !p.is_finite() || p < crate::chain_eval::pvtopo::TM_HARD_CONFLICT_MIN_POSTERIOR
            });
    match (intent, chain.tm_helices) {
        (_, 0) => append_zero_tm_intent_diagnostics(
            chain,
            intent,
            slice.stoichiometry,
            slice.biology,
            slice.membrane_zero_tm_policy,
            topo_source,
            out,
        ),
        (ConstructCompartmentIntent::Cytosolic | ConstructCompartmentIntent::Secreted, tm)
            if tm_posterior_blocks_conflict =>
        {
            emit_tm_conflict_withheld_skipped(chain.chain_id, tm, intent, topo_source, out);
        }
        (ConstructCompartmentIntent::Cytosolic, tm) => {
            let method_clause = cytosolic_tm_method_clause(
                topo_source,
                slice.bayesian_evidence.strongest_tm_helix.as_ref(),
            );
            out.emit_conflict(
                AuditConflictDto::for_chain(
                    chain.chain_id,
                    slice.tm_spans.to_vec(),
                    AuditConflictCode::TmInCytosolic,
                    format!(
                        "{tm} α-helical transmembrane helix/helices detected ({method_clause}) under Cytosolic expression intent."
                    ),
                )
                .with_typed_action(DiagnosticAction::SwitchIntent(
                    ConstructCompartmentIntent::Membrane,
                ))
                .with_opt_calibrated_evidence(tm_evidence),
            );
        }
        (ConstructCompartmentIntent::Secreted, tm) => {
            out.emit_conflict(
                AuditConflictDto::for_chain(
                    chain.chain_id,
                    slice.tm_spans.to_vec(),
                    AuditConflictCode::TmAnchorInSecreted,
                    format!(
                        "{tm} mature-chain transmembrane anchor(s) detected under Secreted intent; construct will remain membrane-tethered."
                    ),
                )
                .with_typed_action(DiagnosticAction::SwitchIntent(
                    ConstructCompartmentIntent::Membrane,
                ))
                .with_opt_calibrated_evidence(tm_evidence),
            );
        }
        (ConstructCompartmentIntent::Membrane, _) => {}
    }
}

fn append_zero_tm_intent_diagnostics(
    chain: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    stoichiometry: ComplexStoichiometryKind,
    biology: ChainBiologyClass,
    zero_tm_policy: MembraneZeroTmPolicy,
    topo_source: pvault_core::biophysics::NtermEvidenceSource,
    out: &mut DiagnosticSink,
) {
    if biology.topology.is_outer_membrane_beta_barrel() {
        match intent {
            ConstructCompartmentIntent::Cytosolic => out.emit_conflict(
                AuditConflictDto::for_chain(
                    chain.chain_id,
                    Vec::new(),
                    AuditConflictCode::OmpBetaBarrelInCytosolic,
                    "Outer-membrane transmembrane β-barrel topology detected (Wimley 2003) under Cytosolic intent; 0 α-helical TM spans does not indicate a soluble cytosolic protein.".to_owned(),
                )
                .with_typed_action(DiagnosticAction::SwitchIntent(
                    ConstructCompartmentIntent::Membrane,
                )),
            ),
            ConstructCompartmentIntent::Membrane => out.emit_observation(
                AuditObservationDto::for_chain(
                    chain.chain_id,
                    Vec::new(),
                    AuditObservationCode::OuterMembraneBetaBarrelDetected,
                    "Outer-membrane transmembrane β-barrel topology detected (Wimley 2003); compatible with Membrane intent (0 α-helical TM spans expected for β-barrel OMPs; requires outer-membrane insertion or detergent/liposome refolding).".to_owned(),
                ),
            ),
            ConstructCompartmentIntent::Secreted => out.emit_conflict(
                AuditConflictDto::for_chain(
                    chain.chain_id,
                    Vec::new(),
                    AuditConflictCode::OmpBetaBarrelInSecreted,
                    "Outer-membrane transmembrane β-barrel topology detected under Secreted intent; β-barrel domains insert into outer membranes or require detergent/liposome refolding rather than soluble secretion.".to_owned(),
                )
                .with_typed_action(DiagnosticAction::SwitchIntent(
                    ConstructCompartmentIntent::Membrane,
                )),
            ),
        }
        return;
    }
    if intent == ConstructCompartmentIntent::Membrane
        && !stoichiometry.is_multimer()
        && let Some(conflict) = build_no_tm_in_membrane_intent_conflict_for_source(
            chain.chain_id,
            zero_tm_policy,
            topo_source,
        )
    {
        out.emit_conflict(conflict);
    }
}

fn resolve_low_complexity_homopolymer_observation(
    chain: &ChainViabilityDto,
    complexity: SequenceComplexityClass,
    one_d_ctx: OneDDiagnosticsContext,
) -> Option<(Vec<ConstructSpan1>, String)> {
    let mut tract_spans: Vec<ConstructSpan1> = Vec::new();
    if let Some(sp) = one_d_ctx.tract_hazards.aromatic_run_span {
        tract_spans.push(sp);
    }
    if let Some(sp) = one_d_ctx.tract_hazards.poly_gln_span {
        tract_spans.push(sp);
    }
    if let Some(low_cx) = LowComplexityPresentation::from_complexity(complexity) {
        let is_periodic = matches!(
            low_cx,
            LowComplexityPresentation::DomainlessPeriodicTandemRepeat { .. }
        );
        let is_aromatic = one_d_ctx.tract_hazards.is_aromatic_insoluble(chain);
        let entropy_clause = low_cx.entropy_clause();
        let gravy = chain.gravy.unwrap_or(0.0);
        let seq_len = chain.seq_len;
        let msg = match (is_periodic, is_aromatic) {
            (true, true) => format!(
                "Domainless periodic aromatic tandem-repeat sequence detected (no resolved Pfam/DOMAK domains or 3D structural template; {entropy_clause}; GRAVY = {gravy:+.2}): aromatic tandem repeats drive severe π-stacking aggregation and insolubility."
            ),
            (true, false) => format!(
                "Domainless periodic synthetic tandem-repeat sequence detected (no resolved Pfam/DOMAK domains or 3D structural template; {entropy_clause}; {seq_len} aa): low-complexity engineered linker or repeat tract without a folded globular domain."
            ),
            (false, true) => format!(
                "Extreme low-complexity aromatic homopolymer detected ({entropy_clause}; GRAVY = {gravy:+.2}): poly-Trp/Tyr/Phe repeats drive severe π-stacking aggregation and insolubility despite negative Kyte–Doolittle GRAVY."
            ),
            (false, false) => format!(
                "Extreme low-complexity/homopolymer composition detected ({entropy_clause}; {seq_len} aa): non-globular repeat sequence with severe synthesis, misfolding, or precipitation risk."
            ),
        };
        return Some((tract_spans, msg));
    }
    one_d_ctx.tract_hazards.aromatic_run_span.map(|span| {
        (
            tract_spans,
            format!(
                "Extreme aromatic homopolymer tract detected at aa {}..={} ({} aa of contiguous F/W/Y): severe π-stacking aggregation and inclusion-body insolubility risk despite negative Kyte–Doolittle GRAVY on Trp/Tyr.",
                span.start_1based(),
                span.end_1based(),
                span.len_u16(),
            ),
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
    if let Some((spans, msg)) =
        resolve_low_complexity_homopolymer_observation(chain, complexity, one_d_ctx)
    {
        out.emit_observation(AuditObservationDto::for_chain(
            chain.chain_id,
            spans,
            AuditObservationCode::LowComplexityHomopolymer,
            msg,
        ));
    }
}

/// Emits factual [`AuditObservationCode::LocalizationMotifDiscordance`] whenever a chain carries a
/// canonical C-terminal `ExPASy` `PS00014` (`@kdel`) ER-luminal retrieval signal AND `PVTOPO05 LOC10`
/// ranks `extracellular` as its top predicted compartment (`INV-W2B-LOC10-FACTUAL-4`).
///
/// Raw calibrated `PVTOPO05 LOC10` probabilities on `chain.subcellular_localization` are never
/// modified.
pub(super) fn append_localization_motif_discordance_diagnostic(
    chain: &ChainViabilityDto,
    c_term_kdel: Option<super::CTermKdelMotif>,
    out: &mut DiagnosticSink,
) {
    use crate::dto::SubcellularCompartmentDto;

    let Some(kdel) = c_term_kdel else {
        return;
    };
    let Some(loc) = chain.subcellular_localization.as_ref() else {
        return;
    };
    let Some(top) = loc.top_compartments.first() else {
        return;
    };
    if top.compartment != SubcellularCompartmentDto::Extracellular {
        return;
    }
    let p_ext = top.probability;
    let p_er = loc
        .compartments
        .iter()
        .chain(loc.top_compartments.iter())
        .find(|s| s.compartment == SubcellularCompartmentDto::Er)
        .map_or(0.0_f32, |s| s.probability);
    let motif_str: String = kdel.tetrapeptide.iter().collect();
    out.emit_observation(AuditObservationDto::for_chain_span(
        chain.chain_id,
        Some(kdel.span),
        AuditObservationCode::LocalizationMotifDiscordance,
        format!(
            "Canonical C-terminal ER retrieval motif @kdel (PROSITE PS00014: {motif_str} at aa {}..={}) contradicts PVTOPO05 LOC10 top prediction extracellular (p={p_ext:.3} vs. er p={p_er:.3}); ER-luminal soluble proteins share Sec/SPI signal peptides with secreted proteins and rely on C-terminal KDEL-receptor retrieval (raw LOC10 probabilities preserved unmodified).",
            kdel.span.start_1based(),
            kdel.span.end_1based(),
        ),
    ));
}

/// Emits `HOST_COMPATIBILITY_SKIPPED` strictly when `host` was omitted (`None`), guaranteeing
/// `audit_checks.leader_and_host == NotEvaluated` with zero permanent PTM boilerplate when an
/// explicit `host` is supplied (`INV-W9-EXPLICIT-HOST-3`, `INV-W9-SKIPPED-BIJECTION-2`).
pub(crate) fn emit_host_compatibility_skipped(
    host: Option<pvault_core::biophysics::ExpressionHost>,
    out: &mut DiagnosticSink,
) {
    if host.is_none() {
        out.emit_skipped_complex(
            AuditSkippedCode::HostCompatibilitySkipped,
            "Expression host was not specified; host-specific bacterial/eukaryotic leader compatibility and codon optimization checks were skipped (specify host 'e_coli', 'mammalian', 'insect', or 'yeast' to evaluate).".to_owned(),
        );
    }
}

/// Returns the 1-based cleavage end of an active Sec/SPI signal peptide (either a canonical
/// recombinant expression leader like `pelB`/`OmpA`/`IgK`/`gp67`, `PVTOPO01 v3` when loaded,
/// or 1D `SignalP-HMM` fallback strictly when `topo_model` is `None`; `P1-6`,
/// `INV-W1-PVTOPO-TM-AUTHORITY-3`).
#[inline]
#[must_use]
fn active_secreted_sp_end(
    topo_model: Option<&pvault_query::service::MappedPvTopoModel>,
    residues: &[pvault_core::types::Residue],
) -> Option<u16> {
    if let Some(hit) =
        pvault_core::biophysics::detect_canonical_expression_leader_with_core(residues)
    {
        return Some(hit.cleavage_end);
    }
    if let Some(model) = topo_model {
        return crate::chain_eval::pvtopo::detect_wt_sp_end_with_pvtopo(model, residues);
    }
    pvault_core::biophysics::compute_soluble_core_crop(
        pvault_core::types::PolypeptideSlice::full_length(residues),
    )
    .signal_peptide_cleavage_pos
    .map(ConstructPos1::get)
}

fn emit_single_construct_sp_deleted_conflicts(
    input: &crate::AuditCoreRequest<'_>,
    topo_model: Option<&pvault_query::service::MappedPvTopoModel>,
    out: &mut DiagnosticSink,
) {
    if input.seeded_from_parent {
        return;
    }
    for (idx, parent_opt) in input.resolved_parents.iter().enumerate() {
        let Some(parent) = parent_opt.as_ref() else {
            continue;
        };
        let Some(valid) = input
            .prepared
            .get(idx)
            .and_then(crate::PreparedChainState::as_valid_chain)
        else {
            continue;
        };
        let seq = valid.expressed_chain.residues.as_slice();
        let Some(sp_end) = active_secreted_sp_end(topo_model, &parent.residues) else {
            continue;
        };
        let sp_end_usize = usize::from(sp_end);
        if seq.len() >= sp_end_usize && seq[..sp_end_usize] == parent.residues[..sp_end_usize] {
            continue;
        }
        if active_secreted_sp_end(topo_model, seq).is_some()
            || crate::chain_eval::biology::detect_wt_anchored_spase_i_cleavage_block(
                &parent.residues,
                seq,
                sp_end,
            )
            .is_some()
            || !crate::linkers_orthologs::are_sequences_homologous_blosum62(&parent.residues, seq)
        {
            continue;
        }
        let chain_id = u32::try_from(idx + 1).unwrap_or(1);
        let span_end = sp_end.min(u16::try_from(seq.len().max(1)).unwrap_or(u16::MAX));
        out.emit_conflict(AuditConflictDto::for_chain_span(
            chain_id,
            ConstructSpan1::from_raw_1based(1, span_end),
            AuditConflictCode::SecretedSignalPeptideDeleted,
            format!(
                "Submitted construct under Secreted intent deleted or disrupted parent '{}' Sec/SPI signal peptide (aa 1..={sp_end}) without substituting an active replacement signal peptide; construct will fail to enter the secretory pathway.",
                parent.label,
            ),
        ));
    }
}

fn emit_batch_sp_deleted_conflicts(
    input: &crate::AuditCoreRequest<'_>,
    topo_model: Option<&pvault_query::service::MappedPvTopoModel>,
    out: &mut DiagnosticSink,
) {
    let Some(batch_seqs) = input.query.batch_construct_seqs else {
        return;
    };
    let primary_parent_ref = input
        .resolved_parents
        .first()
        .and_then(Option::as_ref)
        .map(|p| (p.label.as_str(), p.residues.as_slice()));
    let primary_chain_ref = input
        .prepared
        .first()
        .and_then(crate::PreparedChainState::as_valid_chain)
        .map(|p| {
            (
                p.expressed_chain.header.as_str(),
                p.expressed_chain.residues.as_slice(),
            )
        });
    let Some((ref_label, ref_residues)) = primary_parent_ref.or(primary_chain_ref) else {
        return;
    };
    let Some(sp_end) = active_secreted_sp_end(topo_model, ref_residues) else {
        return;
    };
    let sp_end_usize = usize::from(sp_end);
    let mature_ref = ref_residues.get(sp_end_usize..).unwrap_or(&[]);
    let mut offending_labels: Vec<String> = Vec::new();
    for (idx, raw) in batch_seqs.iter().enumerate() {
        if input.invalid_entry_indices.binary_search(&idx).is_ok() {
            continue;
        }
        let Ok((label, var_res)) =
            pvault_core::epistasis::parse_labeled_construct_sequence_tolerant(raw.as_ref(), idx)
        else {
            continue;
        };
        if var_res.len() >= sp_end_usize && var_res[..sp_end_usize] == ref_residues[..sp_end_usize]
        {
            continue;
        }
        if active_secreted_sp_end(topo_model, &var_res).is_some()
            || crate::chain_eval::biology::detect_wt_anchored_spase_i_cleavage_block(
                ref_residues,
                &var_res,
                sp_end,
            )
            .is_some()
        {
            continue;
        }
        if !mature_ref.is_empty()
            && !crate::linkers_orthologs::are_sequences_homologous_blosum62(mature_ref, &var_res)
        {
            continue;
        }
        offending_labels.push(label);
    }
    if offending_labels.is_empty() {
        return;
    }
    let preview = super::format_capped_preview(&offending_labels, 4, |buf, lbl| {
        buf.push_str(lbl);
    });
    let count = offending_labels.len();
    out.emit_conflict(AuditConflictDto::for_chain_span(
        1,
        ConstructSpan1::from_raw_1based(1, sp_end),
        AuditConflictCode::SecretedSignalPeptideDeleted,
        format!(
            "{count} batch variant(s) ({preview}) under Secreted intent deleted or disrupted reference '{ref_label}' Sec/SPI signal peptide (aa 1..={sp_end}) without substituting an active replacement signal peptide; affected variant(s) will fail to enter the secretory pathway."
        ),
    ));
}

/// Emits `SECRETED_SIGNAL_PEPTIDE_DELETED` under `intent == Secreted` with unified `AND`
/// semantics across both single-construct (`parent + sequence`) and batch (`--mutations` /
/// `construct_seqs`) modes (`P1-6`, `INV-W1-PVTOPO-TM-AUTHORITY-3`):
/// - Fires iff the reference parent carries a confirmed active Sec/SPI signal peptide (`1..=sp_end`),
///   the construct/variant altered or deleted `1..=sp_end`, AND the resulting sequence lacks an
///   active Sec/SPI signal peptide (so heterologous SP swaps like `pelB`/`OmpA` emit zero conflict).
pub(crate) fn emit_secreted_signal_peptide_deleted_conflicts(
    input: &crate::AuditCoreRequest<'_>,
    topo_model: Option<&pvault_query::service::MappedPvTopoModel>,
    out: &mut DiagnosticSink,
) {
    if input.query.intent != ConstructCompartmentIntent::Secreted {
        return;
    }
    emit_single_construct_sp_deleted_conflicts(input, topo_model, out);
    emit_batch_sp_deleted_conflicts(input, topo_model, out);
}
