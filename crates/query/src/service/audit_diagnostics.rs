//! Construct Audit Diagnostic Prose Formatting (`pvault_query::service::audit_diagnostics`).
//!
//! Translates 1D biophysical, cleavage/termini, 3D surface/redox, evolutionary conservation,
//! and PDB novelty audit metrics into structured [`ConstructDiagnosticItemDto`] records with
//! remediation prose and one-click [`DiagnosticActionKind`] payloads.

use super::ConstructRescueReportDto;
use super::audit::{
    ChainSurfaceAuditDto, ChainViabilityDto, ConstructDiagnosticItemDto, ConstructNoveltyStatus,
    DiagnosticActionKind, SharedPdbAssemblyDto,
};
use crate::reader::ViolationSeverityTier;
use pvault_core::biophysics::{
    ConstructCompartmentIntent, ConstructDiagnosticCategory, ConstructDiagnosticSeverity,
    SolubleCoreCropDto,
};

pub(super) fn build_single_chain_diagnostics(
    chain: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    include_rescue: bool,
    nglyc_spans: &[[u16; 2]],
    quaternary_interface_mask: &[bool],
) -> Vec<ConstructDiagnosticItemDto> {
    let mut out = Vec::new();
    append_chain_cleavage_tag_diagnostics(chain, &mut out);
    append_chain_nterm_and_cap_diagnostics(chain, intent, &mut out);
    append_chain_linker_diagnostics(chain, &mut out);
    append_chain_signal_and_tm_diagnostics(chain, intent, quaternary_interface_mask, &mut out);
    append_chain_disorder_and_gravy_diagnostics(chain, intent, &mut out);
    append_chain_buffer_and_chemical_diagnostics(chain, intent, nglyc_spans, &mut out);
    append_chain_surface_and_cys_diagnostics(chain, intent, &mut out);
    append_chain_evolutionary_diagnostics(chain, include_rescue, &mut out);
    out
}

fn append_chain_cleavage_tag_diagnostics(
    chain: &ChainViabilityDto,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let cp = &chain.cleavage_profile;
    if !cp.detected_tags.is_empty() || cp.protease_site.is_some() {
        let mut parts = cp.detected_tags.clone();
        if let Some(ref ps) = cp.protease_site {
            parts.push(format!("{ps} cleavage"));
        }
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Pass,
            category: ConstructDiagnosticCategory::CleavageAndTermini,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: Some([cp.mature_start_1based, cp.mature_end_1based]),
            code: "CLEAVABLE_TAG_DETECTED".to_owned(),
            message: format!(
                "Detected {} (expressed {} aa, {:.1} kDa, pI {:.2} -> mature {}..={} [{} aa], {:.1} kDa, pI {:.2}, A280 = {} M^-1 cm^-1).",
                parts.join(" + "),
                cp.expressed_len,
                cp.expressed_mw_da / 1000.0,
                cp.expressed_pi,
                cp.mature_start_1based,
                cp.mature_end_1based,
                cp.mature_len,
                cp.mature_mw_da / 1000.0,
                cp.mature_pi,
                cp.mature_a280_molar,
            ),
            remediation: None,
            action_kind: None,
            action_payload: None,
        });
    }
    if cp.nt_pyroglutamate_risk {
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Warning,
            category: ConstructDiagnosticCategory::CleavageAndTermini,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: Some([cp.mature_start_1based, cp.mature_start_1based]),
            code: "NEO_NTERM_PYROGLUTAMATE".to_owned(),
            message: format!(
                "Post-cleavage neo-N-terminus is '{}' (residue {}); spontaneous cyclization to pyroglutamate causes -17/-18 Da mass and charge heterogeneity.",
                cp.neo_n_terminus, cp.mature_start_1based
            ),
            remediation: Some(
                "Insert a Gly-Ser spacer after the protease site or mutate the neo-N-terminal Gln/Glu."
                    .to_owned(),
            ),
            action_kind: None,
            action_payload: None,
        });
    }
    append_endogenous_protease_liability_diagnostics(chain, out);
}

fn parse_bracket_span_1based(raw: &str) -> Option<[u16; 2]> {
    let lb = raw.rfind('[')?;
    let rb = raw[lb..].find(']')? + lb;
    let inner = &raw[(lb + 1)..rb];
    let (s_str, e_str) = inner.split_once("..=")?;
    Some([s_str.parse().ok()?, e_str.parse().ok()?])
}

fn append_endogenous_protease_liability_diagnostics(
    chain: &ChainViabilityDto,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let protease_hits: Vec<&String> = chain
        .liability_motifs
        .iter()
        .filter(|m| {
            m.starts_with("@furin_dibasic")
                || m.starts_with("@dibasic_kr")
                || m.starts_with("@sea_autoproteolysis")
        })
        .collect();
    if protease_hits.is_empty() {
        return;
    }
    let first_span = protease_hits
        .iter()
        .find_map(|m| parse_bracket_span_1based(m));
    let summary = protease_hits
        .iter()
        .map(|s| s.as_str())
        .collect::<Vec<_>>()
        .join(", ");
    out.push(ConstructDiagnosticItemDto {
        severity: ConstructDiagnosticSeverity::Warning,
        category: ConstructDiagnosticCategory::CleavageAndTermini,
        chain_index: Some(chain.chain_index),
        chain_header: Some(chain.header.clone()),
        span_1based: first_span,
        code: "ENDOGENOUS_PROTEASE_CLEAVAGE_SITE".to_owned(),
        message: format!(
            "{} internal protease/autoproteolytic processing motif(s) detected: {summary}.",
            protease_hits.len()
        ),
        remediation: Some(
            "Verify whether internal proprotein cleavage (e.g., Furin R-X-[KR]-R or SEA-domain Gly|Ser autoproteolysis) is desired or mutate the cleavage motif for single-chain integrity."
                .to_owned(),
        ),
        action_kind: None,
        action_payload: None,
    });
}

fn append_chain_linker_diagnostics(
    chain: &ChainViabilityDto,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    if chain.inter_domain_linkers.is_empty() {
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Skipped,
            category: ConstructDiagnosticCategory::CleavageAndTermini,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: None,
            code: "INTER_DOMAIN_LINKER_SKIPPED".to_owned(),
            message: "Single-domain construct with no synthetic fusion linker motif or multi-domain boundary gap; inter-domain linker strain and protease audit skipped.".to_owned(),
            remediation: None,
            action_kind: None,
            action_payload: None,
        });
        return;
    }
    for lnk in &chain.inter_domain_linkers {
        if lnk.is_geometrically_strained {
            out.push(ConstructDiagnosticItemDto {
                severity: ConstructDiagnosticSeverity::Warning,
                category: ConstructDiagnosticCategory::CleavageAndTermini,
                chain_index: Some(chain.chain_index),
                chain_header: Some(chain.header.clone()),
                span_1based: Some([lnk.start_1based, lnk.end_1based]),
                code: "INTER_DOMAIN_LINKER_LIABILITY".to_owned(),
                message: format!(
                    "Inter-domain linker '{}' ({}..={}, class: {}) is shorter than 3D anchor distance ({:.1} Å); geometric strain risk.",
                    lnk.sequence,
                    lnk.start_1based,
                    lnk.end_1based,
                    lnk.linker_class,
                    lnk.end_to_end_distance_a.unwrap_or(0.0)
                ),
                remediation: Some(
                    "Extend flexible (G4S)n spacer length so contour length exceeds 3D anchor distance."
                        .to_owned(),
                ),
                action_kind: None,
                action_payload: None,
            });
        } else if let Some(ref prot) = lnk.protease_liability {
            out.push(ConstructDiagnosticItemDto {
                severity: ConstructDiagnosticSeverity::Warning,
                category: ConstructDiagnosticCategory::CleavageAndTermini,
                chain_index: Some(chain.chain_index),
                chain_header: Some(chain.header.clone()),
                span_1based: Some([lnk.start_1based, lnk.end_1based]),
                code: "INTER_DOMAIN_LINKER_LIABILITY".to_owned(),
                message: format!(
                    "Inter-domain linker '{}' ({}..={}, class: {}) carries protease liability ({prot}).",
                    lnk.sequence,
                    lnk.start_1based,
                    lnk.end_1based,
                    lnk.linker_class,
                ),
                remediation: Some(
                    "Replace dibasic/protease-sensitive linker motif with a neutral (GGGGS)n or (EAAAK)n spacer."
                        .to_owned(),
                ),
                action_kind: None,
                action_payload: None,
            });
        } else {
            out.push(make_chain_pass_diagnostic(
                chain,
                ConstructDiagnosticCategory::CleavageAndTermini,
                Some([lnk.start_1based, lnk.end_1based]),
                "INTER_DOMAIN_LINKER_PASS",
                format!(
                    "Inter-domain linker '{}' ({}..={}, class: {}) passes geometric and protease checks.",
                    lnk.sequence,
                    lnk.start_1based,
                    lnk.end_1based,
                    lnk.linker_class,
                ),
            ));
        }
    }
}

fn append_chain_nterm_and_cap_diagnostics(
    chain: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let cp = &chain.cleavage_profile;
    let missing_met = intent == ConstructCompartmentIntent::Cytosolic
        && cp.detected_tags.is_empty()
        && !chain.has_signal_peptide
        && cp.mature_n_degron.first_residue != 'M'
        && cp.mature_n_degron.first_residue != '-';
    if missing_met {
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Warning,
            category: ConstructDiagnosticCategory::CleavageAndTermini,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: Some([1, 1]),
            code: "MISSING_INITIATOR_MET".to_owned(),
            message: format!(
                "Un-tagged cytosolic construct begins with '{}' instead of initiator Met1.",
                cp.mature_n_degron.first_residue
            ),
            remediation: Some(
                "Prepend initiator Met1 (or an N-terminal His6-TEV / His6-SUMO tag) for direct cytosolic translation."
                    .to_owned(),
            ),
            action_kind: None,
            action_payload: None,
        });
    }
    let nd = &cp.mature_n_degron;
    let degron_risk =
        nd.ecoli_direct.tier.is_destabilizing() || nd.eukaryotic_direct.tier.is_destabilizing();
    if degron_risk {
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Warning,
            category: ConstructDiagnosticCategory::CleavageAndTermini,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: Some([
                cp.mature_start_1based,
                cp.mature_start_1based
                    .saturating_add(1)
                    .min(cp.mature_end_1based),
            ]),
            code: "N_DEGRON_HALF_LIFE_RISK".to_owned(),
            message: format!(
                "Exposed N-terminus ('{}{}') triggers N-degron proteolysis (E. coli t1/2: {}, Eukaryotic t1/2: {}).",
                nd.first_residue,
                nd.penultimate_residue,
                nd.ecoli_direct.estimated_half_life,
                nd.eukaryotic_direct.estimated_half_life,
            ),
            remediation: Some(nd.recommendation.clone()),
            action_kind: None,
            action_payload: None,
        });
    } else if !missing_met && !cp.nt_pyroglutamate_risk {
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Pass,
            category: ConstructDiagnosticCategory::CleavageAndTermini,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: Some([
                cp.mature_start_1based,
                cp.mature_start_1based
                    .saturating_add(1)
                    .min(cp.mature_end_1based),
            ]),
            code: "N_TERM_HALF_LIFE_PASS".to_owned(),
            message: format!(
                "Stabilizing N-terminus ('{}{}'): E. coli t1/2 {}, Eukaryotic t1/2 {} (no pyroglutamate cyclization risk).",
                nd.first_residue,
                nd.penultimate_residue,
                nd.ecoli_direct.estimated_half_life,
                nd.eukaryotic_direct.estimated_half_life,
            ),
            remediation: None,
            action_kind: None,
            action_payload: None,
        });
    }
    append_chain_boundary_cap_diagnostic(chain, out);
}

fn append_chain_boundary_cap_diagnostic(
    chain: &ChainViabilityDto,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let cp = &chain.cleavage_profile;
    let cap = &chain.boundary_cap_audit;
    if cap.has_cap_defect() {
        let offending_span =
            cap.offending_span_1based(cp.mature_start_1based, cp.mature_end_1based);
        let actionable = cap.has_actionable_snap(cp.mature_start_1based, cp.mature_end_1based);
        let remediation = if actionable {
            format!(
                "Snap construct boundaries to loop-capped range {}..={}.",
                cap.snapped_start_1based, cap.snapped_end_1based
            )
        } else {
            "Append a short polar loop cap (e.g., Gly-Ser) or fusion tag to shield exposed hydrophobic terminal residues."
                .to_owned()
        };
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Warning,
            category: ConstructDiagnosticCategory::CleavageAndTermini,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: offending_span,
            code: "TERMINAL_BOUNDARY_CAP".to_owned(),
            message: cap.boundary_note.clone().unwrap_or_else(|| {
                "Terminal boundary cuts inside structured/hydrophobic segment.".to_owned()
            }),
            remediation: Some(remediation),
            action_kind: actionable.then(|| DiagnosticActionKind::CropCore.into()),
            action_payload: actionable
                .then(|| format!("{}:{}", cap.snapped_start_1based, cap.snapped_end_1based)),
        });
    } else if !chain.soluble_core_crop.crop_applied {
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Pass,
            category: ConstructDiagnosticCategory::CleavageAndTermini,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: Some([cap.snapped_start_1based, cap.snapped_end_1based]),
            code: "TERMINAL_BOUNDARY_CAP_PASS".to_owned(),
            message: format!(
                "N/C-terminal boundaries ({}..={}) are cleanly loop-capped without hydrophobic overhang.",
                cap.snapped_start_1based, cap.snapped_end_1based
            ),
            remediation: None,
            action_kind: None,
            action_payload: None,
        });
    }
}

fn append_chain_signal_and_tm_diagnostics(
    chain: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    quaternary_interface_mask: &[bool],
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    append_chain_signal_diagnostics(chain, intent, out);
    append_chain_tm_diagnostics(chain, intent, out);
    let crop = &chain.soluble_core_crop;
    if crop.crop_applied && !quaternary_interface_mask.is_empty() {
        let s0 = usize::from(crop.recommended_start_pos.saturating_sub(1));
        let e0 = usize::from(crop.recommended_end_pos).min(quaternary_interface_mask.len());
        let mut removed_interface = 0usize;
        let mut first_removed_1based = 0u16;
        let mut last_removed_1based = 0u16;
        for (idx, &m) in quaternary_interface_mask.iter().enumerate() {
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
            out.push(ConstructDiagnosticItemDto {
                severity: ConstructDiagnosticSeverity::Warning,
                category: ConstructDiagnosticCategory::TopologyAndIntent,
                chain_index: Some(chain.chain_index),
                chain_header: Some(chain.header.clone()),
                span_1based: Some([first_removed_1based, last_removed_1based]),
                code: "CROP_DISRUPTS_OLIGOMER_INTERFACE".to_owned(),
                message: format!(
                    "Recommended 1D soluble core crop ({}..={}) removes {removed_interface} protected {interface_desc}.",
                    crop.recommended_start_pos, crop.recommended_end_pos
                ),
                remediation: Some(rem_desc.to_owned()),
                action_kind: None,
                action_payload: None,
            });
        }
    }
}

fn append_chain_signal_diagnostics(
    chain: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    if let Some(sp_end) = chain.signal_peptide_cleavage_pos {
        let next_start = u16::from(sp_end).saturating_add(1);
        let end_pos = u16::try_from(chain.seq_len).unwrap_or(u16::MAX);
        match intent {
            ConstructCompartmentIntent::Cytosolic => {
                let crop = &chain.soluble_core_crop;
                let remediation = if chain.tm_helices > 0
                    && crop.crop_applied
                    && !crop.contains_transmembrane_helix()
                {
                    format!(
                        "Strip N-terminal signal peptide (crop to {next_start}..={end_pos}; downstream transmembrane anchor(s) also require soluble core crop {}..={}) or switch compartment intent to Secreted.",
                        crop.recommended_start_pos, crop.recommended_end_pos
                    )
                } else {
                    format!(
                        "Strip N-terminal signal peptide (crop to {next_start}..={end_pos}) or switch compartment intent to Secreted."
                    )
                };
                out.push(ConstructDiagnosticItemDto {
                    severity: ConstructDiagnosticSeverity::Warning,
                    category: ConstructDiagnosticCategory::TopologyAndIntent,
                    chain_index: Some(chain.chain_index),
                    chain_header: Some(chain.header.clone()),
                    span_1based: Some([1, u16::from(sp_end)]),
                    code: "SIGNAL_PEPTIDE_IN_CYTOSOLIC".to_owned(),
                    message: format!(
                        "Cleavable N-terminal signal peptide (1..{sp_end}) retained under Cytosolic intent; uncleaved hydrophobic leader drives inclusion-body aggregation."
                    ),
                    remediation: Some(remediation),
                    action_kind: Some(DiagnosticActionKind::StripSignal.into()),
                    action_payload: Some(format!("{next_start}:{end_pos}")),
                });
            }
            ConstructCompartmentIntent::Secreted | ConstructCompartmentIntent::Membrane => {
                out.push(ConstructDiagnosticItemDto {
                    severity: ConstructDiagnosticSeverity::Pass,
                    category: ConstructDiagnosticCategory::TopologyAndIntent,
                    chain_index: Some(chain.chain_index),
                    chain_header: Some(chain.header.clone()),
                    span_1based: Some([1, u16::from(sp_end)]),
                    code: "SIGNAL_PEPTIDE_DETECTED".to_owned(),
                    message: format!(
                        "Cleavable N-terminal secretory signal peptide verified (1..{sp_end}); mature polypeptide begins at residue {next_start}."
                    ),
                    remediation: None,
                    action_kind: None,
                    action_payload: None,
                });
            }
        }
    }
}

fn make_chain_pass_diagnostic(
    chain: &ChainViabilityDto,
    category: ConstructDiagnosticCategory,
    span_1based: Option<[u16; 2]>,
    code: &str,
    message: String,
) -> ConstructDiagnosticItemDto {
    let resolved_span = span_1based.or_else(|| {
        let cp = &chain.cleavage_profile;
        (cp.mature_end_1based >= cp.mature_start_1based && cp.mature_end_1based >= 1)
            .then_some([cp.mature_start_1based, cp.mature_end_1based])
    });
    ConstructDiagnosticItemDto {
        severity: ConstructDiagnosticSeverity::Pass,
        category,
        chain_index: Some(chain.chain_index),
        chain_header: Some(chain.header.clone()),
        span_1based: resolved_span,
        code: code.to_owned(),
        message,
        remediation: None,
        action_kind: None,
        action_payload: None,
    }
}

fn append_chain_tm_diagnostics(
    chain: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let crop = &chain.soluble_core_crop;
    let can_crop_tm = crop.crop_applied && !crop.contains_transmembrane_helix();
    let crop_payload = can_crop_tm.then(|| {
        format!(
            "{}:{}",
            crop.recommended_start_pos, crop.recommended_end_pos
        )
    });
    let offending_tm_span = crop.primary_tm_span_1based();
    let cat = ConstructDiagnosticCategory::TopologyAndIntent;
    match (intent, chain.tm_helices) {
        (ConstructCompartmentIntent::Cytosolic, tm) if tm >= 1 => {
            let rem = if can_crop_tm {
                format!(
                    "Crop to soluble ectodomain/cytosolic core ({}..={}) or switch compartment intent to Membrane.",
                    crop.recommended_start_pos, crop.recommended_end_pos
                )
            } else {
                "Switch compartment intent to Membrane (detergent/nanodisc) or swap to a soluble backup ortholog."
                    .to_owned()
            };
            out.push(ConstructDiagnosticItemDto {
                severity: ConstructDiagnosticSeverity::Error,
                category: cat,
                chain_index: Some(chain.chain_index),
                chain_header: Some(chain.header.clone()),
                span_1based: offending_tm_span,
                code: "TM_IN_CYTOSOLIC".to_owned(),
                message: format!(
                    "{tm} transmembrane helix/helices detected (19-aa Kyte-Doolittle >= 1.60) under Cytosolic expression intent."
                ),
                remediation: Some(rem),
                action_kind: can_crop_tm.then(|| DiagnosticActionKind::CropCore.into()),
                action_payload: crop_payload,
            });
        }
        (ConstructCompartmentIntent::Secreted, tm) if tm >= 1 => {
            let rem = if can_crop_tm {
                format!(
                    "Truncate transmembrane anchor to soluble ectodomain ({}..={}) for secreted expression.",
                    crop.recommended_start_pos, crop.recommended_end_pos
                )
            } else {
                "Switch compartment intent to Membrane or truncate transmembrane anchor(s) to a soluble ectodomain."
                    .to_owned()
            };
            out.push(ConstructDiagnosticItemDto {
                severity: ConstructDiagnosticSeverity::Warning,
                category: cat,
                chain_index: Some(chain.chain_index),
                chain_header: Some(chain.header.clone()),
                span_1based: offending_tm_span,
                code: "TM_ANCHOR_IN_SECRETED".to_owned(),
                message: format!(
                    "{tm} mature-chain transmembrane anchor(s) detected under Secreted intent; construct will remain membrane-tethered."
                ),
                remediation: Some(rem),
                action_kind: can_crop_tm.then(|| DiagnosticActionKind::CropCore.into()),
                action_payload: crop_payload,
            });
        }
        (ConstructCompartmentIntent::Membrane, 0) => {
            out.push(ConstructDiagnosticItemDto {
                severity: ConstructDiagnosticSeverity::Warning,
                category: cat,
                chain_index: Some(chain.chain_index),
                chain_header: Some(chain.header.clone()),
                span_1based: None,
                code: "NO_TM_IN_MEMBRANE_INTENT".to_owned(),
                message: "0 transmembrane helices detected under Membrane intent; sequence has a soluble globular hydropathy profile.".to_owned(),
                remediation: Some("Switch compartment intent to Cytosolic or Secreted.".to_owned()),
                action_kind: Some(DiagnosticActionKind::SwitchIntent.into()),
                action_payload: Some("cytosolic".to_owned()),
            });
        }
        (ConstructCompartmentIntent::Membrane, tm) => out.push(make_chain_pass_diagnostic(
            chain,
            cat,
            offending_tm_span,
            "TM_TOPOLOGY_CONFIRMED",
            format!("{tm} transmembrane helix/helices confirmed for Membrane expression intent (max 19-aa hydropathy = {:+.2}).", chain.max_hydro_19),
        )),
        (ConstructCompartmentIntent::Cytosolic, 0) if !chain.has_signal_peptide => out.push(
            make_chain_pass_diagnostic(
                chain,
                cat,
                None,
                "CYTOSOLIC_SOLUBLE_TOPOLOGY_PASS",
                format!("0 transmembrane helices (max 19-aa hydropathy = {:+.2} < 1.60) and no secretory leader under Cytosolic intent.", chain.max_hydro_19),
            ),
        ),
        (ConstructCompartmentIntent::Secreted, 0) => out.push(make_chain_pass_diagnostic(
            chain,
            cat,
            None,
            "SECRETED_ECTODOMAIN_TOPOLOGY_PASS",
            format!("0 mature transmembrane anchors (max 19-aa hydropathy = {:+.2} < 1.60) under Secreted intent.", chain.max_hydro_19),
        )),
        _ => {}
    }
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum IdrLocusKind {
    ExcisedTerminal = 1,
    RetainedInternalWithinCrop = 2,
    RetainedFullLength = 3,
}

const _: () = assert!(core::mem::size_of::<Option<IdrLocusKind>>() == 1);

fn classify_idr_locus(crop: &SolubleCoreCropDto, idr_span: Option<[u16; 2]>) -> IdrLocusKind {
    if !crop.crop_applied {
        return IdrLocusKind::RetainedFullLength;
    }
    if let Some([idr_s, idr_e]) = idr_span
        && idr_s >= crop.recommended_start_pos
        && idr_e <= crop.recommended_end_pos
    {
        return IdrLocusKind::RetainedInternalWithinCrop;
    }
    IdrLocusKind::ExcisedTerminal
}

fn append_chain_disorder_and_gravy_diagnostics(
    chain: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let crop = &chain.soluble_core_crop;
    if chain.longest_idr >= 50 {
        let idr_span = crop.longest_idr_span_1based();
        let locus = classify_idr_locus(crop, idr_span);
        let (remediation, action_kind, action_payload) = match locus {
            IdrLocusKind::ExcisedTerminal => (
                format!(
                    "Crop disordered terminal tail(s) to structured core ({}..={}).",
                    crop.recommended_start_pos, crop.recommended_end_pos
                ),
                Some(DiagnosticActionKind::CropCore.into()),
                Some(format!(
                    "{}:{}",
                    crop.recommended_start_pos, crop.recommended_end_pos
                )),
            ),
            IdrLocusKind::RetainedInternalWithinCrop => {
                let span_lbl = idr_span.map_or_else(
                    || "internal linker".to_owned(),
                    |[s, e]| format!("aa {s}..={e}"),
                );
                (
                    format!(
                        "Internal low-complexity/disordered linker ({span_lbl}) sits inside soluble core ({}..={}) and is not removed by terminal cropping; consider internal loop deletion (Δloop -> GGS) or isolated sub-domain constructs.",
                        crop.recommended_start_pos, crop.recommended_end_pos
                    ),
                    None,
                    None,
                )
            }
            IdrLocusKind::RetainedFullLength => {
                let span_lbl = idr_span.map_or_else(
                    || "internal segment".to_owned(),
                    |[s, e]| format!("aa {s}..={e}"),
                );
                (
                    format!(
                        "Internal low-complexity/disordered region ({span_lbl}) sits between N/C-terminal segments and is not removed by terminal cropping; consider internal loop deletion (Δloop -> GGS) or isolated sub-domain constructs."
                    ),
                    None,
                    None,
                )
            }
        };
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Warning,
            category: ConstructDiagnosticCategory::TopologyAndIntent,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: idr_span,
            code: "LONG_DISORDERED_SEGMENT".to_owned(),
            message: format!(
                "Long low-complexity/disordered region detected (longest IDR = {} aa >= 50 aa); elevated proteolysis and crystallization risk.",
                chain.longest_idr
            ),
            remediation: Some(remediation),
            action_kind,
            action_payload,
        });
    }

    if chain.gravy > 0.0 && intent != ConstructCompartmentIntent::Membrane {
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Warning,
            category: ConstructDiagnosticCategory::TopologyAndIntent,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: None,
            code: "POSITIVE_GRAVY_HYDROPHOBIC".to_owned(),
            message: format!(
                "Positive GRAVY ({:+.2}) indicates net hydrophobic sequence; elevated inclusion-body risk.",
                chain.gravy
            ),
            remediation: Some(
                "Use a solubility fusion tag (His6-SUMO / His6-MBP) or apply PROSS surface solubilization."
                    .to_owned(),
            ),
            action_kind: None,
            action_payload: None,
        });
    } else if chain.longest_idr < 50 {
        out.push(make_chain_pass_diagnostic(
            chain,
            ConstructDiagnosticCategory::TopologyAndIntent,
            None,
            "GLOBULAR_ORDER_AND_HYDROPATHY_PASS",
            format!(
                "Globular disorder/hydropathy within target range (longest IDR = {} aa < 50 aa, GRAVY = {:+.2}, aliphatic index = {:.1}).",
                chain.longest_idr, chain.gravy, chain.aliphatic_index
            ),
        ));
    }
}

fn append_chain_buffer_and_chemical_diagnostics(
    chain: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    nglyc_spans: &[[u16; 2]],
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let buf = &chain.buffer_audit;
    let is_1d_crash = (buf.active_pi - 7.4).abs() <= 0.5 || buf.net_charge_ph74.abs() < 2.0;
    if is_1d_crash {
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Warning,
            category: ConstructDiagnosticCategory::BufferAndIsoelectric,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: None,
            code: "ISOELECTRIC_CRASH_PH74".to_owned(),
            message: format!(
                "Isoelectric precipitation zone at pH 7.4: active pI = {:.2}, net charge Z(pH 7.4) = {:+.1} (|Z| < 2.0 risks aggregation during IMAC/lysis).",
                buf.active_pi, buf.net_charge_ph74
            ),
            remediation: Some(format!(
                "Shift buffer pH away from pI: {} (Z = {:+.1}) or {} (Z = {:+.1}) with >= 150 mM NaCl.",
                buf.recommended_acidic_buffer,
                buf.charge_mes_ph60,
                buf.recommended_basic_buffer,
                buf.charge_bicine_ph85
            )),
            action_kind: None,
            action_payload: None,
        });
    } else if let Some(pi_3d) = buf.isoelectric_point_3d
        && (pi_3d - 7.4).abs() <= 0.5
    {
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Warning,
            category: ConstructDiagnosticCategory::BufferAndIsoelectric,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: None,
            code: "ISOELECTRIC_3D_SHIFT_CRASH".to_owned(),
            message: format!(
                "PROPKA-lite 3D burial desolvation / salt-bridge network shifts folded pI_3D to {:.2} (1D pI = {:.2}), entering the pH 7.4 precipitation zone.",
                pi_3d, buf.active_pi
            ),
            remediation: Some(format!(
                "Use {} or {} with >= 150 mM NaCl to maintain electrostatic repulsion in the folded state.",
                buf.recommended_acidic_buffer, buf.recommended_basic_buffer
            )),
            action_kind: None,
            action_payload: None,
        });
    } else {
        let pi3d_note = buf
            .isoelectric_point_3d
            .map(|p| format!(", folded pI_3D = {p:.2}"))
            .unwrap_or_default();
        out.push(make_chain_pass_diagnostic(
            chain,
            ConstructDiagnosticCategory::BufferAndIsoelectric,
            None,
            "BUFFER_SOLUBILITY_PH74_PASS",
            format!(
                "Safe pH 7.4 solubility buffer window: 1D sequence pI = {:.2}{pi3d_note}, net charge Z(pH 7.4) = {:+.1} (|Z| >= 2.0).",
                buf.active_pi, buf.net_charge_ph74
            ),
        ));
    }

    append_chain_chemical_degradation_diagnostics(chain, intent, nglyc_spans, out);
}

fn append_chain_chemical_degradation_diagnostics(
    chain: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    nglyc_spans: &[[u16; 2]],
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    if let Some(first) = chain.chemical_liabilities.first() {
        let rapid_site = chain
            .chemical_liabilities
            .iter()
            .find(|s| s.estimated_half_life_days_ph74_37c.is_some_and(|t| t < 5.0));
        let preview: Vec<String> = chain
            .chemical_liabilities
            .iter()
            .take(4)
            .map(|s| {
                let hl_str = s
                    .estimated_half_life_days_ph74_37c
                    .map(|t| format!(", t1/2={t:.1}d"))
                    .unwrap_or_default();
                format!(
                    "{}{} ({}{hl_str})",
                    s.motif,
                    s.pos_1based,
                    s.mechanism.replace('_', " ")
                )
            })
            .collect();
        let (sev, code, target_pos) = if let Some(rapid) = rapid_site {
            (
                ConstructDiagnosticSeverity::Warning,
                "DEAMIDATION_RAPID_HALF_LIFE_WARN",
                rapid.pos_1based,
            )
        } else {
            (
                ConstructDiagnosticSeverity::Warning,
                "COIL_CHEMICAL_DEGRADATION",
                first.pos_1based,
            )
        };
        out.push(ConstructDiagnosticItemDto {
            severity: sev,
            category: ConstructDiagnosticCategory::ChemicalLiability,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: Some([target_pos, target_pos.saturating_add(1)]),
            code: code.to_owned(),
            message: format!(
                "{} coil/surface-exposed chemical degradation site(s) detected: {}.",
                chain.chemical_liabilities.len(),
                preview.join(", ")
            ),
            remediation: Some(
                "Consider conservative substitution (e.g., Asn->Gln or Asp->Glu) at rapid deamidation/isomerization loop hotspots."
                    .to_owned(),
            ),
            action_kind: None,
            action_payload: None,
        });
    } else {
        out.push(make_chain_pass_diagnostic(
            chain,
            ConstructDiagnosticCategory::ChemicalLiability,
            None,
            "NO_COIL_CHEMICAL_LIABILITIES_PASS",
            "0 coil/surface-exposed deamidation (NG/NS), Asp isomerization (DG/DS), or acid-cleavage (DP) hotspots detected.".to_owned(),
        ));
    }
    append_secreted_nglyc_diagnostics(chain, intent, nglyc_spans, out);
}

fn append_secreted_nglyc_diagnostics(
    chain: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    nglyc_spans: &[[u16; 2]],
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    if intent == ConstructCompartmentIntent::Secreted {
        if let Some(&first_span) = nglyc_spans.first() {
            out.push(ConstructDiagnosticItemDto {
                severity: ConstructDiagnosticSeverity::Warning,
                category: ConstructDiagnosticCategory::ChemicalLiability,
                chain_index: Some(chain.chain_index),
                chain_header: Some(chain.header.clone()),
                span_1based: Some(first_span),
                code: "SECRETED_N_GLYCOSYLATION".to_owned(),
                message: format!(
                    "{} N-linked glycosylation sequon(s) (N-{{P}}-[ST]-{{P}}) active under Secreted expression intent (first at {}..={}).",
                    nglyc_spans.len(),
                    first_span[0],
                    first_span[1]
                ),
                remediation: Some(
                    "Treat with EndoH/PNGaseF or mutate Asn->Gln if glycan heterogeneity impedes crystallization."
                        .to_owned(),
                ),
                action_kind: None,
                action_payload: None,
            });
        } else {
            out.push(make_chain_pass_diagnostic(
                chain,
                ConstructDiagnosticCategory::ChemicalLiability,
                None,
                "SECRETED_NGLYC_PASS",
                "0 N-linked glycosylation sequons (N-{P}-[ST]-{P}) detected under Secreted expression intent.".to_owned(),
            ));
        }
    } else {
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Skipped,
            category: ConstructDiagnosticCategory::ChemicalLiability,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: None,
            code: "SECRETED_NGLYC_SKIPPED".to_owned(),
            message: format!(
                "Expression intent is '{}' (not Secreted); eukaryotic ER/Golgi N-linked glycosylation sequon check skipped ({} N-X-[S/T] motif(s) inactive).",
                intent.as_str(),
                nglyc_spans.len()
            ),
            remediation: None,
            action_kind: None,
            action_payload: None,
        });
    }
}

fn append_chain_surface_and_cys_diagnostics(
    chain: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    if let Some(ref surf) = chain.surface_audit {
        append_chain_3d_surface_diagnostics(chain, surf, intent, out);
        return;
    }
    out.push(ConstructDiagnosticItemDto {
        severity: ConstructDiagnosticSeverity::Skipped,
        category: ConstructDiagnosticCategory::SurfaceAndDisulfide,
        chain_index: Some(chain.chain_index),
        chain_header: Some(chain.header.clone()),
        span_1based: None,
        code: "SURFACE_3D_SKIPPED".to_owned(),
        message: "No linked .p3d 3D structure resolved for this chain; 3D SAP-8Å hydrophobic patch, PROPKA-lite 3D pI, Debye dipole, and 3D disulfide geometry checks skipped.".to_owned(),
        remediation: None,
        action_kind: None,
        action_payload: None,
    });
    if chain.cys_count >= 8 && intent == ConstructCompartmentIntent::Cytosolic {
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Warning,
            category: ConstructDiagnosticCategory::SurfaceAndDisulfide,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: None,
            code: "CYSTEINE_REDOX_RISK".to_owned(),
            message: format!(
                "High cysteine count ({} Cys) under reducing Cytosolic intent; disulfide scrambling risk.",
                chain.cys_count
            ),
            remediation: Some(
                "Express in disulfide-isomerase chaperone strain (SHuffle / Origami) or switch to Secreted pathway if disulfides are native."
                    .to_owned(),
            ),
            action_kind: None,
            action_payload: None,
        });
    } else if chain.cys_count % 2 == 1 && intent == ConstructCompartmentIntent::Secreted {
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Warning,
            category: ConstructDiagnosticCategory::SurfaceAndDisulfide,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: None,
            code: "ODD_CYSTEINE_COUNT_SECRETED".to_owned(),
            message: format!(
                "Odd cysteine count ({} Cys) under oxidizing Secreted intent leaves at least 1 unpaired thiol.",
                chain.cys_count
            ),
            remediation: Some(
                "Identify and mutate the unpaired free cysteine to Ser/Ala to prevent intermolecular dimerization."
                    .to_owned(),
            ),
            action_kind: None,
            action_payload: None,
        });
    } else {
        out.push(make_chain_pass_diagnostic(
            chain,
            ConstructDiagnosticCategory::SurfaceAndDisulfide,
            None,
            "CYSTEINE_1D_COUNT_PASS",
            format!(
                "1D cysteine count ({} Cys) is compatible with {} expression intent.",
                chain.cys_count,
                intent.as_str()
            ),
        ));
    }
}

fn append_chain_3d_cys_and_disulfide_diagnostics(
    chain: &ChainViabilityDto,
    surf: &ChainSurfaceAuditDto,
    intent: ConstructCompartmentIntent,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) -> bool {
    let cys_warn = !surf.exposed_free_cysteines.is_empty()
        && matches!(
            intent,
            ConstructCompartmentIntent::Cytosolic | ConstructCompartmentIntent::Secreted
        );
    if cys_warn {
        let first_cys = surf.exposed_free_cysteines[0].residue_1based;
        let metal_clause = if surf.metal_coordinated_cysteines_count > 0 {
            format!(
                ", {} metal-coordinated Cys",
                surf.metal_coordinated_cysteines_count
            )
        } else {
            String::new()
        };
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Warning,
            category: ConstructDiagnosticCategory::SurfaceAndDisulfide,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: Some([first_cys, first_cys]),
            code: "EXPOSED_FREE_CYSTEINE_3D".to_owned(),
            message: format!(
                "{} unpaired solvent-exposed free-thiol cysteine(s) detected in 3D structure (HSE-up <= 12; {} disulfide pair(s){metal_clause}, {} buried free Cys).",
                surf.exposed_free_cysteines.len(),
                surf.disulfide_pairs.len(),
                surf.buried_free_cysteines_count
            ),
            remediation: Some(
                "Mutate exposed free Cys to Ser/Ala or maintain 1-5 mM TCEP/DTT in purification buffers."
                    .to_owned(),
            ),
            action_kind: None,
            action_payload: None,
        });
    }
    let disulfide_cytosolic_warn =
        !surf.disulfide_pairs.is_empty() && intent == ConstructCompartmentIntent::Cytosolic;
    if disulfide_cytosolic_warn {
        let first_pair = &surf.disulfide_pairs[0];
        let pairs_str = surf
            .disulfide_pairs
            .iter()
            .map(|p| {
                format!(
                    "Cys{}-Cys{} ({:.2} Å)",
                    p.res_i_1based, p.res_j_1based, p.cb_distance_a
                )
            })
            .collect::<Vec<_>>()
            .join(", ");
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Warning,
            category: ConstructDiagnosticCategory::SurfaceAndDisulfide,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: Some([first_pair.res_i_1based, first_pair.res_j_1based]),
            code: "DISULFIDE_IN_CYTOSOLIC".to_owned(),
            message: format!(
                "{} structural disulfide bridge(s) detected in 3D ({pairs_str}) under reducing Cytosolic intent; native disulfides will not oxidize in standard E. coli cytoplasm (trxB+/gor+).",
                surf.disulfide_pairs.len()
            ),
            remediation: Some(
                "Express in an oxidizing cytoplasm strain (SHuffle / Origami trxB-/gor-) or switch compartment intent to Secreted."
                    .to_owned(),
            ),
            action_kind: Some(DiagnosticActionKind::SwitchIntent.into()),
            action_payload: Some("secreted".to_owned()),
        });
    }
    cys_warn || disulfide_cytosolic_warn
}

fn append_chain_3d_surface_diagnostics(
    chain: &ChainViabilityDto,
    surf: &ChainSurfaceAuditDto,
    intent: ConstructCompartmentIntent,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let any_cys_or_ss_warn =
        append_chain_3d_cys_and_disulfide_diagnostics(chain, surf, intent, out);
    let sap_warn = !surf.surface_aggregation_patches.is_empty();
    if sap_warn {
        let first_patch = surf.surface_aggregation_patches[0].residue_1based;
        let pross_payload = format_pross_rescue_payload(chain.construct_rescue.as_ref());
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Warning,
            category: ConstructDiagnosticCategory::SurfaceAndDisulfide,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: Some([first_patch, first_patch]),
            code: "SURFACE_HYDROPHOBIC_PATCH_SAP".to_owned(),
            message: format!(
                "{} solvent-exposed hydrophobic patch residue(s) with SAP-8Å >= 1.25 (max SAP-8Å = {:.2}).",
                surf.surface_aggregation_patches.len(),
                surf.max_sap_8a
            ),
            remediation: Some(if let Some(ref muts) = pross_payload {
                format!("Apply evolutionarily tolerated PROSS surface solubilizing mutation(s): {muts}.")
            } else {
                "Consider surface solubilizing point mutations on high-SAP hydrophobic residues.".to_owned()
            }),
            action_kind: pross_payload
                .as_ref()
                .map(|_| DiagnosticActionKind::ApplyPross.into()),
            action_payload: pross_payload,
        });
    }
    append_chain_3d_electrostatic_diagnostics(chain, surf, out);
    if !any_cys_or_ss_warn && !sap_warn && !surf.high_viscosity_dipole_risk {
        let metal_note = if surf.metal_coordinated_cysteines_count > 0 {
            format!(
                ", {} metal-coordinated Cys",
                surf.metal_coordinated_cysteines_count
            )
        } else {
            String::new()
        };
        out.push(make_chain_pass_diagnostic(
            chain,
            ConstructDiagnosticCategory::SurfaceAndDisulfide,
            None,
            "SURFACE_3D_AND_CYS_PASS",
            format!(
                "3D surface, dipole ({:.1} D), and cysteine redox check passed (max SAP-8Å = {:.2} < 1.25, 0 exposed free Cys, {} disulfide pair(s){metal_note}).",
                surf.dipole_moment_debye,
                surf.max_sap_8a,
                surf.disulfide_pairs.len()
            ),
        ));
    }
}

fn append_chain_3d_electrostatic_diagnostics(
    chain: &ChainViabilityDto,
    surf: &ChainSurfaceAuditDto,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    if surf.high_viscosity_dipole_risk {
        let first_ep = surf
            .electrostatic_patches
            .first()
            .map(|p| [p.residue_1based, p.residue_1based]);
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Warning,
            category: ConstructDiagnosticCategory::SurfaceAndDisulfide,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: first_ep,
            code: "ELECTROSTATIC_DIPOLE_VISCOSITY_RISK".to_owned(),
            message: format!(
                "High 3D electrostatic dipole moment ({:.1} D, {:.1} D/100 aa) with opposite-polarity surface patches ({} patch residue(s)) risks head-to-tail self-association and high viscosity.",
                surf.dipole_moment_debye,
                surf.dipole_per_100aa,
                surf.electrostatic_patches.len()
            ),
            remediation: Some(
                "Maintain >= 150-300 mM NaCl ionic strength or neutralize intense surface charge patch residues."
                    .to_owned(),
            ),
            action_kind: None,
            action_payload: None,
        });
    } else if let Some(first_ep) = surf.electrostatic_patches.first() {
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Warning,
            category: ConstructDiagnosticCategory::SurfaceAndDisulfide,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: Some([first_ep.residue_1based, first_ep.residue_1based]),
            code: "ELECTROSTATIC_SURFACE_PATCH".to_owned(),
            message: format!(
                "{} intense solvent-exposed electrostatic patch residue(s) detected (|Phi| >= {:.2}; top: {}{} Phi = {:+.2}, dipole = {:.1} D).",
                surf.electrostatic_patches.len(),
                pvault_3d::ELECTROSTATIC_PATCH_PHI_THRESHOLD,
                first_ep.residue,
                first_ep.residue_1based,
                first_ep.potential_phi,
                surf.dipole_moment_debye
            ),
            remediation: Some(
                "Include >= 150 mM NaCl in purification/storage buffers to screen concentrated surface charge patches."
                    .to_owned(),
            ),
            action_kind: None,
            action_payload: None,
        });
    }
}

fn format_pross_rescue_payload(rescue: Option<&ConstructRescueReportDto>) -> Option<String> {
    rescue
        .filter(|r| !r.pross_rescue_mutations.is_empty())
        .map(|r| {
            r.pross_rescue_mutations
                .iter()
                .map(|m| format!("{}{}{}", m.wt_aa, m.position_1based, m.target_aa))
                .collect::<Vec<_>>()
                .join(",")
        })
}

fn append_chain_evolutionary_diagnostics(
    chain: &ChainViabilityDto,
    include_rescue: bool,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let cat = ConstructDiagnosticCategory::EvolutionaryEpistasis;
    if let Some(first_v) = chain.violations.first() {
        let has_critical = chain
            .violations
            .iter()
            .any(|v| v.severity_tier == ViolationSeverityTier::UltraconservedError);
        let span_pos = first_v
            .query_pos_1based
            .unwrap_or(first_v.centroid_col_1based);
        let (sev, code, rem) = if has_critical {
            (
                ConstructDiagnosticSeverity::Error,
                "ULTRACONSERVED_VIOLATION",
                "Restore wild-type clade consensus residue(s) at ultraconserved / active-site / cofactor-contact positions.",
            )
        } else {
            (
                ConstructDiagnosticSeverity::Warning,
                "CONSERVED_COLUMN_VIOLATION",
                "Inspect conservative or moderate-entropy clade substitutions if wild-type consensus stability is required.",
            )
        };
        let cofactor_tag = if first_v.in_cofactor_contact {
            ", cofactor contact"
        } else {
            ""
        };
        out.push(ConstructDiagnosticItemDto {
            severity: sev,
            category: cat,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: Some([span_pos, span_pos]),
            code: code.to_owned(),
            message: format!(
                "{} conserved clade column violation(s) detected (top: column {} expects '{}', H = {:.2} bits{cofactor_tag}).",
                chain.violations.len(),
                first_v.centroid_col_1based,
                first_v.conserved_residue,
                first_v.shannon_entropy_bits,
            ),
            remediation: Some(rem.to_owned()),
            action_kind: None,
            action_payload: None,
        });
    } else if chain.homolog_count > 0 {
        let delta_str = chain
            .construct_fitness
            .as_ref()
            .map(|f| format!(", ΔE = {:+.2}", f.delta_e_total))
            .unwrap_or_default();
        out.push(make_chain_pass_diagnostic(
            chain,
            cat,
            None,
            "CLADE_CONSERVATION_PASS",
            format!("0 conserved clade or cofactor-contact column violations across {} homologs (Neff = {:.1}{delta_str}).", chain.homolog_count, chain.neff),
        ));
    } else {
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Skipped,
            category: cat,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: None,
            code: "CLADE_CONSERVATION_SKIPPED".to_owned(),
            message: "No homologous cluster matched in the active vault (Neff = 1.0); clade column conservation and co-evolutionary epistasis checks skipped.".to_owned(),
            remediation: None,
            action_kind: None,
            action_payload: None,
        });
    }
    if !include_rescue {
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Skipped,
            category: cat,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: None,
            code: "PROSS_RESCUE_SKIPPED".to_owned(),
            message: "3D PROSS surface solubilization and SERp entropy-patch rescue disabled by query option (--no-rescue).".to_owned(),
            remediation: None,
            action_kind: None,
            action_payload: None,
        });
    } else if chain.surface_audit.is_none() {
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Skipped,
            category: cat,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: None,
            code: "PROSS_RESCUE_SKIPPED".to_owned(),
            message: "No linked .p3d 3D structure resolved for this chain; 3D PROSS surface solubilization and SERp patch rescue skipped.".to_owned(),
            remediation: None,
            action_kind: None,
            action_payload: None,
        });
    }
    append_backup_ortholog_diagnostic(chain, out);
}

fn append_backup_ortholog_diagnostic(
    chain: &ChainViabilityDto,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    if let Some(top_orth) = chain.backup_orthologs.first() {
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Pass,
            category: ConstructDiagnosticCategory::EvolutionaryEpistasis,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: None,
            code: "SOLUBLE_ORTHOLOG_RESCUE_AVAILABLE".to_owned(),
            message: format!(
                "{} soluble 0-TM backup ortholog(s) available in cluster (top: {} [{}], {} aa, GRAVY {:+.2}, {} Cys).",
                chain.backup_orthologs.len(),
                top_orth.accession,
                top_orth.taxon_label,
                top_orth.seq_len,
                top_orth.gravy,
                top_orth.cys_count
            ),
            remediation: Some(format!(
                "Swap construct to soluble ortholog {} if wild-type expression fails.",
                top_orth.accession
            )),
            action_kind: Some(DiagnosticActionKind::SwapOrtholog.into()),
            action_payload: Some(top_orth.accession.clone()),
        });
    }
}

pub(super) fn append_novelty_diagnostics(
    novelty_status: ConstructNoveltyStatus,
    novelty_note: &str,
    shared_pdb_assemblies: &[SharedPdbAssemblyDto],
    diagnostics: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let top_pdb = shared_pdb_assemblies.first().map(|a| a.pdb_id.clone());
    match novelty_status {
        ConstructNoveltyStatus::AlreadySolved => {
            diagnostics.push(ConstructDiagnosticItemDto {
                severity: ConstructDiagnosticSeverity::Warning,
                category: ConstructDiagnosticCategory::StructuralNovelty,
                chain_index: None,
                chain_header: None,
                span_1based: None,
                code: "PDB_ALREADY_SOLVED".to_owned(),
                message: novelty_note.to_owned(),
                remediation: top_pdb.as_ref().map(|id| {
                    format!(
                        "Inspect existing experimental PDB structure {id} before de novo folding."
                    )
                }),
                action_kind: top_pdb
                    .as_ref()
                    .map(|_| DiagnosticActionKind::OpenPdb.into()),
                action_payload: top_pdb,
            });
        }
        ConstructNoveltyStatus::HomologComplexKnown => {
            diagnostics.push(ConstructDiagnosticItemDto {
                severity: ConstructDiagnosticSeverity::Pass,
                category: ConstructDiagnosticCategory::StructuralNovelty,
                chain_index: None,
                chain_header: None,
                span_1based: None,
                code: "PDB_HOMOLOG_TEMPLATE_AVAILABLE".to_owned(),
                message: novelty_note.to_owned(),
                remediation: None,
                action_kind: top_pdb
                    .as_ref()
                    .map(|_| DiagnosticActionKind::OpenPdb.into()),
                action_payload: top_pdb,
            });
        }
        ConstructNoveltyStatus::NovelMonomer | ConstructNoveltyStatus::NovelComplex => {
            diagnostics.push(ConstructDiagnosticItemDto {
                severity: ConstructDiagnosticSeverity::Pass,
                category: ConstructDiagnosticCategory::StructuralNovelty,
                chain_index: None,
                chain_header: None,
                span_1based: None,
                code: "PDB_NOVEL_TARGET_PASS".to_owned(),
                message: novelty_note.to_owned(),
                remediation: None,
                action_kind: None,
                action_payload: None,
            });
        }
        ConstructNoveltyStatus::None => {}
    }
}
