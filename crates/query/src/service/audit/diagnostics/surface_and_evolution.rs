//! 3D Surface/Cysteine/Electrostatic, Evolutionary Conservation, & PDB Novelty Diagnostic Builders
//! (`pvault_query::service::audit::diagnostics::surface_and_evolution`).

use super::super::super::ConstructRescueReportDto;
use super::super::dto::{
    ChainSurfaceAuditDto, ChainViabilityDto, ConstructDiagnosticItemDto, ConstructNoveltyStatus,
    DiagnosticActionKind, SharedPdbAssemblyDto,
};
use super::make_chain_pass_diagnostic;
use crate::reader::ViolationSeverityTier;
use pvault_core::biophysics::{
    ConstructCompartmentIntent, ConstructDiagnosticCategory, ConstructDiagnosticSeverity,
};

pub(super) fn append_chain_surface_and_cys_diagnostics(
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

pub(super) fn append_chain_evolutionary_diagnostics(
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
            "3D PROSS surface solubilization and SERp entropy-patch rescue disabled by query option (--no-rescue)."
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
