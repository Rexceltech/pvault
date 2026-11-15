//! 1D Biophysical, Cleavage/Termini, Linker, Topology, & Buffer/Chemical Diagnostic Builders
//! (`pvault_query::service::audit::diagnostics::one_d_and_topology`).

use super::super::dto::{ChainViabilityDto, ConstructDiagnosticItemDto, DiagnosticActionKind};
use super::make_chain_pass_diagnostic;
use pvault_core::biophysics::{
    ConstructCompartmentIntent, ConstructDiagnosticCategory, ConstructDiagnosticSeverity,
    SolubleCoreCropDto, TopologySpanKind,
};

pub(super) fn append_chain_cleavage_tag_diagnostics(
    chain: &ChainViabilityDto,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let cp = &chain.cleavage_profile;
    if let Some(ref ps) = cp.protease_site {
        let mut parts = cp.detected_tags.clone();
        parts.push(format!("{ps} cleavage"));
        let core_note = if cp.target_core_start_1based != cp.mature_start_1based
            || cp.target_core_end_1based != cp.mature_end_1based
        {
            format!(
                "; target core {}..={}",
                cp.target_core_start_1based, cp.target_core_end_1based
            )
        } else {
            String::new()
        };
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Pass,
            category: ConstructDiagnosticCategory::CleavageAndTermini,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: Some([cp.mature_start_1based, cp.mature_end_1based]),
            code: "CLEAVABLE_TAG_DETECTED".to_owned(),
            message: format!(
                "Detected {} (expressed {} aa, {:.1} kDa, pI {:.2} -> mature {}..={} [{} aa], {:.1} kDa, pI {:.2}, A280 = {} M^-1 cm^-1{core_note}).",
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
    } else if !cp.detected_tags.is_empty() {
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Pass,
            category: ConstructDiagnosticCategory::CleavageAndTermini,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: Some([cp.target_core_start_1based, cp.target_core_end_1based]),
            code: "RETAINED_AFFINITY_TAG_DETECTED".to_owned(),
            message: format!(
                "Detected {} with no enzymatic cleavage site; tag remains covalently retained on mature polypeptide (1..={} [{} aa], {:.1} kDa, pI {:.2}, A280 = {} M^-1 cm^-1; tag-free target core {}..={}).",
                cp.detected_tags.join(" + "),
                cp.expressed_len,
                cp.mature_len,
                cp.mature_mw_da / 1000.0,
                cp.mature_pi,
                cp.mature_a280_molar,
                cp.target_core_start_1based,
                cp.target_core_end_1based,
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

pub(super) fn append_chain_linker_diagnostics(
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
            let is_natural = lnk.linker_class == "natural_interdomain";
            let (sev, rem) = if is_natural {
                (
                    ConstructDiagnosticSeverity::Info,
                    "Add protease inhibitors during lysis if limited proteolysis is observed at this natural inter-domain linker.",
                )
            } else {
                (
                    ConstructDiagnosticSeverity::Warning,
                    "Replace dibasic/protease-sensitive synthetic linker motif with a neutral (GGGGS)n or (EAAAK)n spacer.",
                )
            };
            out.push(ConstructDiagnosticItemDto {
                severity: sev,
                category: ConstructDiagnosticCategory::CleavageAndTermini,
                chain_index: Some(chain.chain_index),
                chain_header: Some(chain.header.clone()),
                span_1based: Some([lnk.start_1based, lnk.end_1based]),
                code: "INTER_DOMAIN_LINKER_LIABILITY".to_owned(),
                message: format!(
                    "Inter-domain linker '{}' ({}..={}, class: {}) carries protease motif ({prot}).",
                    lnk.sequence,
                    lnk.start_1based,
                    lnk.end_1based,
                    lnk.linker_class,
                ),
                remediation: Some(rem.to_owned()),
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

pub(super) fn append_chain_nterm_and_cap_diagnostics(
    chain: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let cp = &chain.cleavage_profile;
    let missing_met = intent == ConstructCompartmentIntent::Cytosolic
        && cp.detected_tags.is_empty()
        && cp.protease_site.is_none()
        && !chain.has_signal_peptide
        && cp.mature_n_degron.first_residue != 'M'
        && cp.mature_n_degron.first_residue != '-';
    if missing_met {
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Info,
            category: ConstructDiagnosticCategory::CleavageAndTermini,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: Some([1, 1]),
            code: "MISSING_INITIATOR_MET".to_owned(),
            message: format!(
                "Un-tagged cytosolic insert begins with '{}' rather than initiator Met1 (common for cropped domain inserts prior to vector subcloning).",
                cp.mature_n_degron.first_residue
            ),
            remediation: Some(
                "Prepend initiator Met1 (or subclone behind an N-terminal His6-TEV / His6-SUMO vector tag) before direct cytosolic translation."
                    .to_owned(),
            ),
            action_kind: None,
            action_payload: None,
        });
    }
    append_chain_n_degron_diagnostic(chain, intent, missing_met, out);
    append_chain_boundary_cap_diagnostic(chain, out);
}

fn append_chain_n_degron_diagnostic(
    chain: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    missing_met: bool,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let cp = &chain.cleavage_profile;
    let nd = &cp.mature_n_degron;
    let degron_risk =
        nd.ecoli_direct.tier.is_destabilizing() || nd.eukaryotic_direct.tier.is_destabilizing();
    let nterm_span = [
        cp.mature_start_1based,
        cp.mature_start_1based
            .saturating_add(1)
            .min(cp.mature_end_1based),
    ];
    if degron_risk {
        let conditional_met1_cytosolic = intent == ConstructCompartmentIntent::Cytosolic
            && cp.detected_tags.is_empty()
            && cp.protease_site.is_none()
            && nd.first_residue == 'M'
            && !nd.ecoli_direct.tier.is_destabilizing();
        let (sev, msg) = if conditional_met1_cytosolic {
            (
                ConstructDiagnosticSeverity::Info,
                format!(
                    "Retained native Met1 ('{}{}') is stable in E. coli ({}) but exposes a conditional N-degron in eukaryotic cytosol ({}) or after flush Ulp1/SUMO cleavage.",
                    nd.first_residue,
                    nd.penultimate_residue,
                    nd.ecoli_direct.estimated_half_life,
                    nd.eukaryotic_direct.estimated_half_life,
                ),
            )
        } else if missing_met {
            (
                ConstructDiagnosticSeverity::Info,
                format!(
                    "Uninitiated cropped insert begins with destabilizing residue '{}{}' (E. coli t1/2: {}, Eukaryotic t1/2: {}); avoid flush Ulp1/SUMO cleavage that would expose '{}' directly, and instead prepend Met1/Met-Gly or use TEV/HRV-3C.",
                    nd.first_residue,
                    nd.penultimate_residue,
                    nd.ecoli_direct.estimated_half_life,
                    nd.eukaryotic_direct.estimated_half_life,
                    nd.first_residue,
                ),
            )
        } else {
            (
                ConstructDiagnosticSeverity::Warning,
                format!(
                    "Exposed N-terminus ('{}{}') triggers N-degron proteolysis (E. coli t1/2: {}, Eukaryotic t1/2: {}).",
                    nd.first_residue,
                    nd.penultimate_residue,
                    nd.ecoli_direct.estimated_half_life,
                    nd.eukaryotic_direct.estimated_half_life,
                ),
            )
        };
        out.push(ConstructDiagnosticItemDto {
            severity: sev,
            category: ConstructDiagnosticCategory::CleavageAndTermini,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: Some(nterm_span),
            code: "N_DEGRON_HALF_LIFE_RISK".to_owned(),
            message: msg,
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
            span_1based: Some(nterm_span),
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
}

fn append_chain_boundary_cap_diagnostic(
    chain: &ChainViabilityDto,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let cp = &chain.cleavage_profile;
    let cap = &chain.boundary_cap_audit;
    if cap.has_cap_defect() {
        let offending_span =
            cap.offending_span_1based(cp.target_core_start_1based, cp.target_core_end_1based);
        let actionable =
            cap.has_actionable_snap(cp.target_core_start_1based, cp.target_core_end_1based);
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
    } else {
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Skipped,
            category: ConstructDiagnosticCategory::CleavageAndTermini,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: Some([
                chain.soluble_core_crop.recommended_start_pos,
                chain.soluble_core_crop.recommended_end_pos,
            ]),
            code: "TERMINAL_BOUNDARY_CAP_SKIPPED".to_owned(),
            message: format!(
                "Full-length terminal boundary cap check superseded by recommended soluble core crop ({}..={}).",
                chain.soluble_core_crop.recommended_start_pos,
                chain.soluble_core_crop.recommended_end_pos
            ),
            remediation: None,
            action_kind: None,
            action_payload: None,
        });
    }
}

pub(super) fn append_chain_signal_and_tm_diagnostics(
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

fn resolve_signal_peptide_span_1based(chain: &ChainViabilityDto, sp_end: u16) -> [u16; 2] {
    chain
        .soluble_core_crop
        .topology_spans
        .iter()
        .find(|s| s.kind == TopologySpanKind::SignalPeptide)
        .map_or([1, sp_end], |s| [s.start_pos, s.end_pos])
}

fn append_chain_signal_diagnostics(
    chain: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    if let Some(sp_end) = chain.signal_peptide_cleavage_pos {
        let [sp_start, sp_end_u16] = resolve_signal_peptide_span_1based(chain, sp_end);
        let next_start = sp_end_u16.saturating_add(1);
        let end_pos = u16::try_from(chain.seq_len).unwrap_or(u16::MAX);
        match intent {
            ConstructCompartmentIntent::Cytosolic => {
                let crop = &chain.soluble_core_crop;
                let remediation = if chain.tm_helices > 0
                    && crop.crop_applied
                    && !crop.contains_transmembrane_helix()
                {
                    format!(
                        "Strip signal peptide (crop to {next_start}..={end_pos}; downstream transmembrane anchor(s) also require soluble core crop {}..={}) or switch compartment intent to Secreted.",
                        crop.recommended_start_pos, crop.recommended_end_pos
                    )
                } else {
                    format!(
                        "Strip signal peptide (crop to {next_start}..={end_pos}) or switch compartment intent to Secreted."
                    )
                };
                let msg = if sp_start > 1 {
                    format!(
                        "Cleavable secretory signal peptide ({sp_start}..{sp_end_u16}) retained behind N-terminal tag cassette (1..{}) under Cytosolic intent; uncleaved hydrophobic leader drives inclusion-body aggregation.",
                        sp_start.saturating_sub(1)
                    )
                } else {
                    format!(
                        "Cleavable N-terminal signal peptide (1..{sp_end_u16}) retained under Cytosolic intent; uncleaved hydrophobic leader drives inclusion-body aggregation."
                    )
                };
                out.push(ConstructDiagnosticItemDto {
                    severity: ConstructDiagnosticSeverity::Warning,
                    category: ConstructDiagnosticCategory::TopologyAndIntent,
                    chain_index: Some(chain.chain_index),
                    chain_header: Some(chain.header.clone()),
                    span_1based: Some([sp_start, sp_end_u16]),
                    code: "SIGNAL_PEPTIDE_IN_CYTOSOLIC".to_owned(),
                    message: msg,
                    remediation: Some(remediation),
                    action_kind: Some(DiagnosticActionKind::StripSignal.into()),
                    action_payload: Some(format!("{next_start}:{end_pos}")),
                });
            }
            ConstructCompartmentIntent::Secreted | ConstructCompartmentIntent::Membrane => {
                if sp_start > 1 {
                    out.push(ConstructDiagnosticItemDto {
                        severity: ConstructDiagnosticSeverity::Warning,
                        category: ConstructDiagnosticCategory::TopologyAndIntent,
                        chain_index: Some(chain.chain_index),
                        chain_header: Some(chain.header.clone()),
                        span_1based: Some([1, sp_end_u16]),
                        code: "MISORDERED_TAG_BEFORE_SIGNAL_PEPTIDE".to_owned(),
                        message: format!(
                            "N-terminal tag cassette (1..{}) precedes secretory signal peptide ({sp_start}..{sp_end_u16}); hydrophilic tags upstream of an ER/periplasmic leader impair SRP/Sec61 translocation or are cleaved off by Signal Peptidase I.",
                            sp_start.saturating_sub(1)
                        ),
                        remediation: Some(format!(
                            "Place the secretory signal peptide at residue 1 ahead of the affinity tag (SP-Tag-Target) or strip 1..={sp_end_u16} ({next_start}..={end_pos}) and supply an exogenous vector leader."
                        )),
                        action_kind: Some(DiagnosticActionKind::StripSignal.into()),
                        action_payload: Some(format!("{next_start}:{end_pos}")),
                    });
                } else {
                    out.push(ConstructDiagnosticItemDto {
                        severity: ConstructDiagnosticSeverity::Pass,
                        category: ConstructDiagnosticCategory::TopologyAndIntent,
                        chain_index: Some(chain.chain_index),
                        chain_header: Some(chain.header.clone()),
                        span_1based: Some([1, sp_end_u16]),
                        code: "SIGNAL_PEPTIDE_DETECTED".to_owned(),
                        message: format!(
                            "Cleavable N-terminal secretory signal peptide verified (1..{sp_end_u16}); mature polypeptide begins at residue {next_start}."
                        ),
                        remediation: None,
                        action_kind: None,
                        action_payload: None,
                    });
                }
            }
        }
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
        (ConstructCompartmentIntent::Membrane, tm) if tm >= 1 => out.push(make_chain_pass_diagnostic(
            chain,
            cat,
            offending_tm_span,
            "TM_TOPOLOGY_CONFIRMED",
            format!(
                "{tm} transmembrane helix/helices confirmed for Membrane expression intent (max 19-aa hydropathy = {:+.2}).",
                chain.max_hydro_19
            ),
        )),
        (_, 0) => append_zero_tm_intent_diagnostics(chain, intent, out),
        _ => {}
    }
}

fn append_zero_tm_intent_diagnostics(
    chain: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let cat = ConstructDiagnosticCategory::TopologyAndIntent;
    match intent {
        ConstructCompartmentIntent::Membrane => out.push(ConstructDiagnosticItemDto {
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
        }),
        ConstructCompartmentIntent::Cytosolic if !chain.has_signal_peptide => out.push(
            make_chain_pass_diagnostic(
                chain,
                cat,
                None,
                "CYTOSOLIC_SOLUBLE_TOPOLOGY_PASS",
                format!(
                    "0 transmembrane helices (max 19-aa hydropathy = {:+.2} < 1.60) and no secretory leader under Cytosolic intent.",
                    chain.max_hydro_19
                ),
            ),
        ),
        ConstructCompartmentIntent::Secreted => out.push(make_chain_pass_diagnostic(
            chain,
            cat,
            None,
            "SECRETED_ECTODOMAIN_TOPOLOGY_PASS",
            format!(
                "0 mature transmembrane anchors (max 19-aa hydropathy = {:+.2} < 1.60) under Secreted intent.",
                chain.max_hydro_19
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

pub(super) fn append_chain_disorder_and_gravy_diagnostics(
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

    if chain.gravy >= 0.10 && intent != ConstructCompartmentIntent::Membrane {
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Info,
            category: ConstructDiagnosticCategory::TopologyAndIntent,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: None,
            code: "POSITIVE_GRAVY_HYDROPHOBIC".to_owned(),
            message: format!(
                "Elevated sequence GRAVY ({:+.2} >= +0.10) indicates moderately hydrophobic composition.",
                chain.gravy
            ),
            remediation: Some(
                "Consider a solubility fusion tag (His6-SUMO / His6-MBP) if inclusion bodies occur."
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

fn format_buffer_escape_remediation(
    buf: &pvault_core::biophysics::IsoelectricBufferAuditDto,
    folded_3d: bool,
) -> String {
    let ac = buf
        .recommended_acidic_buffer
        .zip(buf.recommended_acidic_charge);
    let ba = buf
        .recommended_basic_buffer
        .zip(buf.recommended_basic_charge);
    match (ac, ba) {
        (Some((ac_buf, ac_z)), Some((ba_buf, ba_z))) => {
            if folded_3d {
                format!(
                    "Use {ac_buf} (Z = {ac_z:+.1}) or {ba_buf} (Z = {ba_z:+.1}) with >= 150 mM NaCl to maintain electrostatic repulsion in the folded state."
                )
            } else {
                format!(
                    "Shift buffer pH away from pI: {ac_buf} (Z = {ac_z:+.1}) or {ba_buf} (Z = {ba_z:+.1}) with >= 150 mM NaCl."
                )
            }
        }
        (Some((esc_buf, esc_z)), None) | (None, Some((esc_buf, esc_z))) => {
            if folded_3d {
                format!(
                    "Use {esc_buf} (Z = {esc_z:+.1}) with >= 150 mM NaCl to maintain electrostatic repulsion in the folded state."
                )
            } else {
                format!(
                    "Shift buffer pH away from pI using {esc_buf} (Z = {esc_z:+.1}) with >= 150 mM NaCl."
                )
            }
        }
        (None, None) => {
            "No standard non-chelating sulfonate buffer in pH 6.0..=8.5 achieves |pH - pI| > 0.50 and |Z| >= 1.50; use high ionic strength (300-500 mM NaCl + 5-10% glycerol) to screen aggregation."
                .to_owned()
        }
    }
}

fn format_ph74_crash_reason(pi: f32, z_ph74: Option<f32>, label_3d: bool) -> &'static str {
    let near_pi = (7.40_f64 - f64::from(pi)).abs() <= 0.50;
    let low_z = z_ph74.is_some_and(|z| f64::from(z).abs() < 1.50);
    match (near_pi, low_z, label_3d) {
        (true, true, false) => {
            "|7.40 - pI| <= 0.50 and |Z| < 1.50 risk aggregation during IMAC/lysis"
        }
        (true, false, false) => {
            "|7.40 - pI| <= 0.50 proximity to isoelectric point risks aggregation during IMAC/lysis"
        }
        (false, true, false) => {
            "|Z| < 1.50 low net electrostatic repulsion risks aggregation during IMAC/lysis"
        }
        (true, true, true) => {
            "|7.40 - pI_3D| <= 0.50 and |Z_3D| < 1.50 risk folded-state aggregation"
        }
        (true, false, true) => {
            "|7.40 - pI_3D| <= 0.50 proximity to folded isoelectric point risks aggregation"
        }
        (false, true, true) => "|Z_3D| < 1.50 low folded electrostatic repulsion risks aggregation",
        (false, false, _) => "precipitation-zone proximity risks aggregation during IMAC/lysis",
    }
}

pub(super) fn append_chain_buffer_and_chemical_diagnostics(
    chain: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    nglyc_spans: &[[u16; 2]],
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let buf = &chain.buffer_audit;
    if buf.crashes_1d_at_ph74() {
        let reason = format_ph74_crash_reason(buf.active_pi, Some(buf.net_charge_ph74), false);
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Warning,
            category: ConstructDiagnosticCategory::BufferAndIsoelectric,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: None,
            code: "ISOELECTRIC_CRASH_PH74".to_owned(),
            message: format!(
                "Isoelectric precipitation zone at pH 7.40: active pI = {:.2}, net charge Z(pH 7.40) = {:+.2} ({reason}).",
                buf.active_pi, buf.net_charge_ph74
            ),
            remediation: Some(format_buffer_escape_remediation(buf, false)),
            action_kind: None,
            action_payload: None,
        });
    } else if let Some((pi_3d, z_eff_opt)) = buf.crashes_3d_at_ph74() {
        let z_eff_detail = z_eff_opt
            .map(|z| format!(", effective folded Z_3D(pH 7.4) = {z:+.2}"))
            .unwrap_or_default();
        let reason = format_ph74_crash_reason(pi_3d, z_eff_opt, true);
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Warning,
            category: ConstructDiagnosticCategory::BufferAndIsoelectric,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: None,
            code: "ISOELECTRIC_3D_SHIFT_CRASH".to_owned(),
            message: format!(
                "PROPKA-lite 3D burial desolvation / salt-bridge network shifts folded pI_3D to {pi_3d:.2} (1D pI = {:.2}{z_eff_detail}), entering the pH 7.40 precipitation zone ({reason}).",
                buf.active_pi
            ),
            remediation: Some(format_buffer_escape_remediation(buf, true)),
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
                "Safe pH 7.40 solubility buffer window: 1D sequence pI = {:.2}{pi3d_note}, net charge Z(pH 7.40) = {:+.1} (|pH - pI| > 0.50, |Z| >= 1.5).",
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
        let total_sites = chain.chemical_liabilities.len();
        let more_suffix = if total_sites > preview.len() {
            format!(" (+{} more)", total_sites - preview.len())
        } else {
            String::new()
        };
        let (code, target_pos) = if let Some(rapid) = rapid_site {
            ("DEAMIDATION_HOTSPOT_INFO", rapid.pos_1based)
        } else {
            ("COIL_CHEMICAL_DEGRADATION", first.pos_1based)
        };
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Info,
            category: ConstructDiagnosticCategory::ChemicalLiability,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: Some([target_pos, target_pos.saturating_add(1)]),
            code: code.to_owned(),
            message: format!(
                "{total_sites} coil/surface-exposed chemical degradation site(s) detected: {}{more_suffix}.",
                preview.join(", ")
            ),
            remediation: Some(
                "Formulate storage buffers at pH 6.0-6.8 (4 C / -80 C) or substitute Asn->Gln / Asp->Glu only if long-term 37 C shelf stability is required."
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
