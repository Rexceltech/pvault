//! 3D Surface/Cysteine/Electrostatic, Evolutionary Conservation, & PDB Novelty Diagnostic Builders
//! (`pvault_query::service::audit::diagnostics::surface_and_evolution`).

use super::super::super::ConstructRescueReportDto;
use super::super::dto::{
    ChainSurfaceAuditDto, ChainViabilityDto, ConstructColumnViolationDto, ConstructDefectKind,
    ConstructDiagnosticItemDto, ConstructNoveltyStatus, DiagnosticActionKind, SharedPdbAssemblyDto,
};
use super::super::multimer_novelty::is_o2_labile_fes_hint;
use super::make_chain_pass_diagnostic;
use crate::reader::ViolationSeverityTier;
use pvault_core::biophysics::{
    ConstructCompartmentIntent, ConstructDiagnosticCategory, ConstructDiagnosticSeverity,
};

pub(super) fn append_chain_surface_and_cys_diagnostics(
    chain: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    post_sp_cys_count: u16,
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
        let (message, remediation) = if chain.cofactor_hints.is_empty() {
            (
                format!(
                    "High cysteine count ({} Cys) under reducing Cytosolic intent; maintain reducing thiol buffer hygiene.",
                    chain.cys_count
                ),
                "Maintain 1-5 mM TCEP/DTT in purification and storage buffers (use SHuffle/Origami or Secreted pathway only if native structural disulfides are confirmed)."
                    .to_owned(),
            )
        } else {
            (
                format!(
                    "High cysteine count ({} Cys) with cofactor/metal-coordination motif(s) ({}) under reducing Cytosolic intent.",
                    chain.cys_count,
                    chain.cofactor_hints.join(", ")
                ),
                "Maintain 1-5 mM TCEP/DTT reducing buffer hygiene with appropriate metal/cofactor supplementation; do NOT express in oxidizing SHuffle/Origami strains or Secreted pathway."
                    .to_owned(),
            )
        };
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Info,
            category: ConstructDiagnosticCategory::SurfaceAndDisulfide,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: None,
            code: "CYSTEINE_REDOX_RISK".to_owned(),
            message,
            remediation: Some(remediation),
            action_kind: None,
            action_payload: None,
        });
    } else if post_sp_cys_count % 2 == 1 && intent == ConstructCompartmentIntent::Secreted {
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Warning,
            category: ConstructDiagnosticCategory::SurfaceAndDisulfide,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: None,
            code: "ODD_CYSTEINE_COUNT_SECRETED".to_owned(),
            message: format!(
                "Odd mature cysteine count ({post_sp_cys_count} Cys) under oxidizing Secreted intent leaves at least 1 unpaired thiol."
            ),
            remediation: Some(
                "Identify and mutate the unpaired free cysteine to Ser/Ala to prevent intermolecular dimerization."
                    .to_owned(),
            ),
            action_kind: None,
            action_payload: None,
        });
    } else {
        let effective_cys = if intent == ConstructCompartmentIntent::Secreted {
            post_sp_cys_count
        } else {
            chain.cys_count
        };
        out.push(make_chain_pass_diagnostic(
            chain,
            ConstructDiagnosticCategory::SurfaceAndDisulfide,
            None,
            "CYSTEINE_1D_COUNT_PASS",
            format!(
                "1D cysteine count ({effective_cys} Cys) is compatible with {} expression intent.",
                intent.as_str()
            ),
        ));
    }
}

fn format_free_cys_preview(surf: &ChainSurfaceAuditDto, total_free: usize) -> String {
    let shown = surf.exposed_free_cysteines.len().min(4);
    let preview = surf
        .exposed_free_cysteines
        .iter()
        .take(shown)
        .map(|c| format!("Cys{}", c.residue_1based))
        .collect::<Vec<_>>()
        .join(", ");
    if total_free > shown {
        format!(" [{preview} (+{} more)]", total_free - shown)
    } else if !preview.is_empty() {
        format!(" [{preview}]")
    } else {
        String::new()
    }
}

fn append_chain_3d_cys_and_disulfide_diagnostics(
    chain: &ChainViabilityDto,
    surf: &ChainSurfaceAuditDto,
    intent: ConstructCompartmentIntent,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) -> bool {
    let cys_diag = !surf.exposed_free_cysteines.is_empty()
        && matches!(
            intent,
            ConstructCompartmentIntent::Cytosolic | ConstructCompartmentIntent::Secreted
        );
    if cys_diag {
        let first_cys = surf.exposed_free_cysteines[0].residue_1based;
        let total_free = usize::from(surf.exposed_free_cysteines_total_count)
            .max(surf.exposed_free_cysteines.len());
        let preview_clause = format_free_cys_preview(surf, total_free);
        let metal_clause = if surf.metal_coordinated_cysteines_count > 0 {
            format!(
                ", {} metal-coordinated Cys",
                surf.metal_coordinated_cysteines_count
            )
        } else {
            String::new()
        };
        let (severity, remediation) = if intent == ConstructCompartmentIntent::Secreted {
            (
                ConstructDiagnosticSeverity::Warning,
                "Mutate exposed unpaired free Cys to Ser/Ala to prevent intermolecular disulfide scrambling in the secretory pathway.",
            )
        } else {
            (
                ConstructDiagnosticSeverity::Info,
                "Maintain 1-5 mM TCEP/DTT reducing buffer hygiene during purification and storage.",
            )
        };
        out.push(ConstructDiagnosticItemDto {
            severity,
            category: ConstructDiagnosticCategory::SurfaceAndDisulfide,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: Some([first_cys, first_cys]),
            code: "EXPOSED_FREE_CYSTEINE_3D".to_owned(),
            message: format!(
                "{total_free} unpaired solvent-exposed free-thiol cysteine(s) detected in 3D structure{preview_clause} (HSE-up <= 12; {} disulfide pair(s){metal_clause}, {} buried free Cys).",
                surf.disulfide_pairs.len(),
                surf.buried_free_cysteines_count
            ),
            remediation: Some(remediation.to_owned()),
            action_kind: None,
            action_payload: None,
        });
    }
    let has_fes = chain
        .cofactor_hints
        .iter()
        .any(|cf| is_o2_labile_fes_hint(cf));
    let disulfide_cytosolic_warn = !surf.disulfide_pairs.is_empty()
        && intent == ConstructCompartmentIntent::Cytosolic
        && !has_fes;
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
    cys_diag || disulfide_cytosolic_warn
}

fn format_sap_patch_message(surf: &ChainSurfaceAuditDto) -> String {
    let shown = surf.surface_aggregation_patches.len().min(4);
    let total_sap_u16 = surf
        .surface_aggregation_patch_total_count
        .max(u16::try_from(surf.surface_aggregation_patches.len()).unwrap_or(u16::MAX));
    let total_sap = usize::from(total_sap_u16);
    let pct_clause = if surf.folded_surface_residues_count > 0 {
        let pct = f32::from(total_sap_u16) * 100.0 / f32::from(surf.folded_surface_residues_count);
        format!(" ({pct:.1}% of folded surface)")
    } else {
        String::new()
    };
    let preview = surf
        .surface_aggregation_patches
        .iter()
        .take(shown)
        .map(|p| format!("{}{}", p.residue, p.residue_1based))
        .collect::<Vec<_>>()
        .join(", ");
    let preview_clause = if total_sap > shown {
        format!(" [{preview} (+{} more)]", total_sap - shown)
    } else if !preview.is_empty() {
        format!(" [{preview}]")
    } else {
        String::new()
    };
    format!(
        "{total_sap} solvent-exposed hydrophobic patch residue(s){pct_clause} with SAP-8Å >= 0.85 (max SAP-8Å = {:.2}){preview_clause}.",
        surf.max_sap_8a
    )
}

fn append_chain_3d_surface_diagnostics(
    chain: &ChainViabilityDto,
    surf: &ChainSurfaceAuditDto,
    intent: ConstructCompartmentIntent,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let any_cys_or_ss_diag =
        append_chain_3d_cys_and_disulfide_diagnostics(chain, surf, intent, out);
    let sap_diag = !surf.surface_aggregation_patches.is_empty();
    if sap_diag {
        let first_patch = surf.surface_aggregation_patches[0].residue_1based;
        let pross_payload = format_pross_rescue_payload(chain.construct_rescue.as_ref());
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Info,
            category: ConstructDiagnosticCategory::SurfaceAndDisulfide,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: Some([first_patch, first_patch]),
            code: "SURFACE_HYDROPHOBIC_PATCH_SAP".to_owned(),
            message: format_sap_patch_message(surf),
            remediation: Some(if let Some(ref muts) = pross_payload {
                format!("Optional formulation / PROSS surface solubilizing mutation(s) if high-concentration aggregation occurs: {muts}.")
            } else {
                "Include mild non-ionic detergent/glycerol if high-concentration self-association occurs, or opt in to PROSS rescue (--include-rescue).".to_owned()
            }),
            action_kind: pross_payload
                .as_ref()
                .map(|_| DiagnosticActionKind::ApplyPross.into()),
            action_payload: pross_payload,
        });
    }
    let any_elec_diag = append_chain_3d_electrostatic_diagnostics(chain, surf, out);
    if !any_cys_or_ss_diag && !sap_diag && !any_elec_diag {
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
                "3D surface, dipole ({:.1} D), and cysteine redox check passed (max SAP-8Å = {:.2} < 0.85, 0 exposed free Cys, {} disulfide pair(s){metal_note}).",
                surf.dipole_moment_debye,
                surf.max_sap_8a,
                surf.disulfide_pairs.len()
            ),
        ));
    }
}

fn format_electrostatic_preview(surf: &ChainSurfaceAuditDto, total_ep: usize) -> String {
    let shown = surf.electrostatic_patches.len().min(4);
    let preview = surf
        .electrostatic_patches
        .iter()
        .take(shown)
        .map(|p| format!("{}{}", p.residue, p.residue_1based))
        .collect::<Vec<_>>()
        .join(", ");
    if total_ep > shown {
        format!(" [{preview} (+{} more)]", total_ep - shown)
    } else if !preview.is_empty() {
        format!(" [{preview}]")
    } else {
        String::new()
    }
}

fn append_chain_3d_electrostatic_diagnostics(
    chain: &ChainViabilityDto,
    surf: &ChainSurfaceAuditDto,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) -> bool {
    let total_ep =
        usize::from(surf.electrostatic_patch_total_count).max(surf.electrostatic_patches.len());
    if surf.high_viscosity_dipole_risk {
        let first_ep = surf
            .electrostatic_patches
            .first()
            .map(|p| [p.residue_1based, p.residue_1based]);
        let preview_clause = format_electrostatic_preview(surf, total_ep);
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Info,
            category: ConstructDiagnosticCategory::SurfaceAndDisulfide,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: first_ep,
            code: "ELECTROSTATIC_DIPOLE_VISCOSITY_RISK".to_owned(),
            message: format!(
                "Elevated 3D electrostatic dipole moment ({:.1} D, {:.1} D/100 aa) with opposite-polarity surface patches ({total_ep} patch residue(s){preview_clause}) may increase viscosity at high protein concentration.",
                surf.dipole_moment_debye,
                surf.dipole_per_100aa,
            ),
            remediation: Some(
                "Maintain >= 150-300 mM NaCl ionic strength during purification and concentration to screen electrostatic self-association."
                    .to_owned(),
            ),
            action_kind: None,
            action_payload: None,
        });
        return true;
    }
    if let Some(first_ep) = surf.electrostatic_patches.first() {
        let preview_clause = format_electrostatic_preview(surf, total_ep);
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Info,
            category: ConstructDiagnosticCategory::SurfaceAndDisulfide,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: Some([first_ep.residue_1based, first_ep.residue_1based]),
            code: "ELECTROSTATIC_SURFACE_PATCH".to_owned(),
            message: format!(
                "{total_ep} concentrated solvent-exposed electrostatic patch residue(s) detected{preview_clause} (|Phi| >= {:.2}; top: {}{} Phi = {:+.2}, dipole = {:.1} D).",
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
        return true;
    }
    false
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

fn format_top_violation_detail(top_v: &ConstructColumnViolationDto, total_count: usize) -> String {
    let cofactor_tag = if top_v.in_cofactor_contact {
        ", cofactor contact"
    } else {
        ""
    };
    let lead = match top_v.defect_kind {
        ConstructDefectKind::Substituted => {
            let q_tok = match (&top_v.actual_residue, top_v.query_pos_1based) {
                (Some(aa), Some(pos)) => format!("Query {aa}{pos}"),
                (_, Some(pos)) => format!("Query aa {pos}"),
                _ => "Query".to_owned(),
            };
            format!(
                "{q_tok} != consensus '{}' (MSA col {}, H = {:.2} bits{cofactor_tag})",
                top_v.conserved_residue, top_v.centroid_col_1based, top_v.shannon_entropy_bits
            )
        }
        ConstructDefectKind::Deleted => {
            let q_loc = top_v.query_pos_1based.map_or_else(
                || "internal gap".to_owned(),
                |pos| format!("near Query aa {pos}"),
            );
            format!(
                "Deleted consensus '{}' {q_loc} (MSA col {}, H = {:.2} bits{cofactor_tag})",
                top_v.conserved_residue, top_v.centroid_col_1based, top_v.shannon_entropy_bits
            )
        }
    };
    if total_count > 1 {
        format!("{lead} (+{} more)", total_count - 1)
    } else {
        lead
    }
}

pub(super) fn append_chain_evolutionary_diagnostics(
    chain: &ChainViabilityDto,
    include_rescue: bool,
    fitness_abstained_pct_id: Option<f32>,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let cat = ConstructDiagnosticCategory::EvolutionaryEpistasis;
    if let Some(min_tier) = chain.violations.iter().map(|v| v.severity_tier).min() {
        let top_v = chain
            .violations
            .iter()
            .find(|v| v.severity_tier == min_tier)
            .unwrap_or(&chain.violations[0]);
        let span_1based = top_v
            .query_pos_1based
            .or_else(|| (chain.seq_len > 0).then_some(1))
            .map(|pos| [pos, pos]);
        let (sev, code, noun, rem) = match min_tier {
            ViolationSeverityTier::UltraconservedError => (
                ConstructDiagnosticSeverity::Error,
                "ULTRACONSERVED_VIOLATION",
                "conserved clade column violation(s)",
                "Restore wild-type clade consensus residue(s) at ultraconserved / active-site / cofactor-contact positions or repair internal conserved domain deletion.",
            ),
            ViolationSeverityTier::ConservativeWarning => (
                ConstructDiagnosticSeverity::Warning,
                "CONSERVED_COLUMN_VIOLATION",
                "conserved clade column substitution(s)",
                "Inspect conservative or moderate-entropy clade substitutions against the reference parent if consensus stability is required.",
            ),
            ViolationSeverityTier::CladeDivergenceInfo => (
                ConstructDiagnosticSeverity::Info,
                "CONSERVED_CLADE_DIVERGENCE_INFO",
                "clade-divergent conserved column position(s)",
                "Natural ortholog divergence relative to auto-matched homolog cluster consensus; pass an explicit reference cluster if auditing engineered point mutants.",
            ),
        };
        let detail = format_top_violation_detail(top_v, chain.violations.len());
        out.push(ConstructDiagnosticItemDto {
            severity: sev,
            category: cat,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based,
            code: code.to_owned(),
            message: format!("{} {noun} detected ({detail}).", chain.violations.len()),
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
            format!(
                "0 conserved clade or cofactor-contact column violations across {} homologs (Neff = {:.1}{delta_str}).",
                chain.homolog_count, chain.neff
            ),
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
    if let Some(pct_id) = fitness_abstained_pct_id {
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Skipped,
            category: cat,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: None,
            code: "EPISTASIS_FITNESS_SKIPPED".to_owned(),
            message: format!(
                "Mutational ΔE fitness scoring abstained: aligned identity to cluster centroid is {pct_id:.1}% (< 90.0% parent-reference threshold; natural ortholog divergence is not scored as engineered point mutations)."
            ),
            remediation: None,
            action_kind: None,
            action_payload: None,
        });
    }
    append_pross_rescue_skipped_diagnostic(chain, include_rescue, out);
    append_backup_ortholog_diagnostic(chain, out);
}

fn append_pross_rescue_skipped_diagnostic(
    chain: &ChainViabilityDto,
    include_rescue: bool,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let msg = if !include_rescue {
        Some(
            "Mutagenic 3D PROSS/SERp rescue variants not requested (opt-in via include_rescue=true / --include-rescue)."
                .to_owned(),
        )
    } else if chain.surface_audit.is_none() {
        Some(
            "No linked .p3d 3D structure resolved for this chain; 3D PROSS surface solubilization and SERp patch rescue skipped."
                .to_owned(),
        )
    } else {
        None
    };
    if let Some(message) = msg {
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Skipped,
            category: ConstructDiagnosticCategory::EvolutionaryEpistasis,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: None,
            code: "PROSS_RESCUE_SKIPPED".to_owned(),
            message,
            remediation: None,
            action_kind: None,
            action_payload: None,
        });
    }
}

fn append_backup_ortholog_diagnostic(
    chain: &ChainViabilityDto,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    if let Some(top_orth) = chain.backup_orthologs.first() {
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Info,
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

pub(in crate::service::audit) fn append_novelty_diagnostics(
    novelty_status: ConstructNoveltyStatus,
    novelty_note: &str,
    shared_pdb_assemblies: &[SharedPdbAssemblyDto],
    diagnostics: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let top_pdb = shared_pdb_assemblies.first().map(|a| a.pdb_id.clone());
    match novelty_status {
        ConstructNoveltyStatus::AlreadySolved => {
            diagnostics.push(ConstructDiagnosticItemDto {
                severity: ConstructDiagnosticSeverity::Info,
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
                severity: ConstructDiagnosticSeverity::Info,
                category: ConstructDiagnosticCategory::StructuralNovelty,
                chain_index: None,
                chain_header: None,
                span_1based: None,
                code: "PDB_HOMOLOG_TEMPLATE_AVAILABLE".to_owned(),
                message: novelty_note.to_owned(),
                remediation: top_pdb.as_ref().map(|id| {
                    format!("Use homologous experimental PDB template {id} to guide domain boundaries and interface geometry.")
                }),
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
