//! 3D Surface/Cysteine/Electrostatic, Evolutionary Conservation, & PDB Novelty Diagnostic Builders
//! (`pvault_query::service::audit::diagnostics::surface_and_evolution`).

use super::make_chain_pass_diagnostic;
use crate::dto::{
    ChainSurfaceAuditDto, ChainViabilityDto, ConstructColumnViolationDto, ConstructDefectKind,
    ConstructDiagnosticItemDto, ConstructNoveltyStatus, DiagnosticActionKind, SharedPdbAssemblyDto,
};
use crate::multimer_novelty::is_o2_labile_fes_hint;
use pvault_core::biophysics::{
    ConstructCompartmentIntent, ConstructDiagnosticCategory, ConstructDiagnosticSeverity,
};
use pvault_core::types::{ConstructPos1, ConstructSpan1};
use pvault_query::reader::ViolationSeverityTier;
use pvault_query::service::ConstructRescueReportDto;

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
    out.push(ConstructDiagnosticItemDto::for_chain(
        chain,
        ConstructDiagnosticSeverity::Skipped,
        ConstructDiagnosticCategory::SurfaceAndDisulfide,
        None,
        "SURFACE_3D_SKIPPED",
        "No linked .p3d 3D structure with sufficient coverage (>= 50% and >= 30 aa) resolved for this chain; 3D SAP-8Å hydrophobic patch, PROPKA-lite 3D pI, Debye dipole, and 3D disulfide geometry checks skipped.".to_owned(),
    ));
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
        out.push(
            ConstructDiagnosticItemDto::for_chain(
                chain,
                ConstructDiagnosticSeverity::Info,
                ConstructDiagnosticCategory::SurfaceAndDisulfide,
                None,
                "CYSTEINE_REDOX_RISK",
                message,
            )
            .with_remediation(remediation),
        );
    } else if post_sp_cys_count % 2 == 1 && intent == ConstructCompartmentIntent::Secreted {
        out.push(
            ConstructDiagnosticItemDto::for_chain(
                chain,
                ConstructDiagnosticSeverity::Warning,
                ConstructDiagnosticCategory::SurfaceAndDisulfide,
                None,
                "ODD_CYSTEINE_COUNT_SECRETED",
                format!(
                    "Odd mature cysteine count ({post_sp_cys_count} Cys) under oxidizing Secreted intent leaves at least 1 unpaired thiol."
                ),
            )
            .with_remediation(
                "Identify and mutate the unpaired free cysteine to Ser/Ala to prevent intermolecular dimerization.",
            ),
        );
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
        let total_ss =
            usize::from(surf.disulfide_pairs_total_count).max(surf.disulfide_pairs.len());
        out.push(
            ConstructDiagnosticItemDto::for_chain(
                chain,
                severity,
                ConstructDiagnosticCategory::SurfaceAndDisulfide,
                ConstructSpan1::try_new(first_cys, first_cys),
                "EXPOSED_FREE_CYSTEINE_3D",
                format!(
                    "{total_free} unpaired solvent-exposed free-thiol cysteine(s) detected in 3D structure{preview_clause} (HSE-up <= 12; {total_ss} disulfide pair(s){metal_clause}, {} buried free Cys).",
                    surf.buried_free_cysteines_count
                ),
            )
            .with_remediation(remediation),
        );
    }
    let has_fes = chain
        .cofactor_hints
        .iter()
        .any(|cf| is_o2_labile_fes_hint(cf));
    let total_ss = usize::from(surf.disulfide_pairs_total_count).max(surf.disulfide_pairs.len());
    let disulfide_cytosolic_warn =
        total_ss > 0 && intent == ConstructCompartmentIntent::Cytosolic && !has_fes;
    if disulfide_cytosolic_warn {
        let span = surf.disulfide_pairs.first().and_then(|first_pair| {
            let pair_lo = first_pair.res_i_1based.min(first_pair.res_j_1based);
            let pair_hi = first_pair.res_i_1based.max(first_pair.res_j_1based);
            ConstructSpan1::try_new(pair_lo, pair_hi)
        });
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
        let extra_clause = if total_ss > surf.disulfide_pairs.len() {
            format!(" (+{} more)", total_ss - surf.disulfide_pairs.len())
        } else {
            String::new()
        };
        out.push(
            ConstructDiagnosticItemDto::for_chain(
                chain,
                ConstructDiagnosticSeverity::Warning,
                ConstructDiagnosticCategory::SurfaceAndDisulfide,
                span,
                "DISULFIDE_IN_CYTOSOLIC",
                format!(
                    "{total_ss} structural disulfide bridge(s) detected in 3D ({pairs_str}{extra_clause}) under reducing Cytosolic intent; native disulfides will not oxidize in standard E. coli cytoplasm (trxB+/gor+)."
                ),
            )
            .with_remediation(
                "Express in an oxidizing cytoplasm strain (SHuffle / Origami trxB-/gor-) or switch compartment intent to Secreted.",
            )
            .with_action(DiagnosticActionKind::SwitchIntent, "secreted"),
        );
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
        let remediation = if let Some(ref muts) = pross_payload {
            format!(
                "Optional formulation / PROSS surface solubilizing mutation(s) if high-concentration aggregation occurs: {muts}."
            )
        } else {
            "Include mild non-ionic detergent/glycerol if high-concentration self-association occurs, or opt in to PROSS rescue (--include-rescue).".to_owned()
        };
        let action_kind = pross_payload
            .as_ref()
            .map(|_| DiagnosticActionKind::ApplyPross.into());
        out.push(
            ConstructDiagnosticItemDto::for_chain(
                chain,
                ConstructDiagnosticSeverity::Info,
                ConstructDiagnosticCategory::SurfaceAndDisulfide,
                ConstructSpan1::try_new(first_patch, first_patch),
                "SURFACE_HYDROPHOBIC_PATCH_SAP",
                format_sap_patch_message(surf),
            )
            .with_remediation(remediation)
            .with_opt_action(action_kind, pross_payload),
        );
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
        let total_ss =
            usize::from(surf.disulfide_pairs_total_count).max(surf.disulfide_pairs.len());
        out.push(make_chain_pass_diagnostic(
            chain,
            ConstructDiagnosticCategory::SurfaceAndDisulfide,
            None,
            "SURFACE_3D_AND_CYS_PASS",
            format!(
                "3D surface, dipole ({:.1} D), and cysteine redox check passed (max SAP-8Å = {:.2} < 0.85, 0 exposed free Cys, {total_ss} disulfide pair(s){metal_note}).",
                surf.dipole_moment_debye,
                surf.max_sap_8a,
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
            .and_then(|p| ConstructSpan1::try_new(p.residue_1based, p.residue_1based));
        let preview_clause = format_electrostatic_preview(surf, total_ep);
        out.push(
            ConstructDiagnosticItemDto::for_chain(
                chain,
                ConstructDiagnosticSeverity::Info,
                ConstructDiagnosticCategory::SurfaceAndDisulfide,
                first_ep,
                "ELECTROSTATIC_DIPOLE_VISCOSITY_RISK",
                format!(
                    "Elevated 3D electrostatic dipole moment ({:.1} D, {:.1} D/100 aa) with opposite-polarity surface patches ({total_ep} patch residue(s){preview_clause}) may increase viscosity at high protein concentration.",
                    surf.dipole_moment_debye,
                    surf.dipole_per_100aa,
                ),
            )
            .with_remediation(
                "Maintain >= 150-300 mM NaCl ionic strength during purification and concentration to screen electrostatic self-association.",
            ),
        );
        return true;
    }
    if let Some(first_ep) = surf.electrostatic_patches.first() {
        let preview_clause = format_electrostatic_preview(surf, total_ep);
        out.push(
            ConstructDiagnosticItemDto::for_chain(
                chain,
                ConstructDiagnosticSeverity::Info,
                ConstructDiagnosticCategory::SurfaceAndDisulfide,
                ConstructSpan1::try_new(first_ep.residue_1based, first_ep.residue_1based),
                "ELECTROSTATIC_SURFACE_PATCH",
                format!(
                    "{total_ep} concentrated solvent-exposed electrostatic patch residue(s) detected{preview_clause} (|Phi| >= {:.2}; top: {}{} Phi = {:+.2}, dipole = {:.1} D).",
                    pvault_3d::ELECTROSTATIC_PATCH_PHI_THRESHOLD,
                    first_ep.residue,
                    first_ep.residue_1based,
                    first_ep.potential_phi,
                    surf.dipole_moment_debye
                ),
            )
            .with_remediation(
                "Include >= 150 mM NaCl in purification/storage buffers to screen concentrated surface charge patches.",
            ),
        );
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
    fitness_abstained_centroid: Option<&str>,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let cat = ConstructDiagnosticCategory::EvolutionaryEpistasis;
    if let Some(min_tier) = chain.violations.iter().map(|v| v.severity_tier).min() {
        let top_v = chain
            .violations
            .iter()
            .find(|v| v.severity_tier == min_tier)
            .unwrap_or(&chain.violations[0]);
        let span = top_v
            .query_pos_1based
            .or_else(|| (chain.seq_len > 0).then(|| ConstructPos1::new(1)).flatten())
            .and_then(|pos| ConstructSpan1::try_new(pos, pos));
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
        out.push(
            ConstructDiagnosticItemDto::for_chain(
                chain,
                sev,
                cat,
                span,
                code,
                format!("{} {noun} detected ({detail}).", chain.violations.len()),
            )
            .with_remediation(rem),
        );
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
        out.push(ConstructDiagnosticItemDto::for_chain(
            chain,
            ConstructDiagnosticSeverity::Skipped,
            cat,
            None,
            "CLADE_CONSERVATION_SKIPPED",
            "No homologous cluster matched in the active vault (Neff = 1.0); clade column conservation and co-evolutionary epistasis checks skipped.".to_owned(),
        ));
    }
    if let Some(pct_id) = fitness_abstained_pct_id {
        let centroid_label = fitness_abstained_centroid
            .filter(|s| !s.is_empty())
            .map_or_else(
                || "cluster centroid".to_owned(),
                |acc| format!("cluster centroid '{acc}'"),
            );
        out.push(ConstructDiagnosticItemDto::for_chain(
            chain,
            ConstructDiagnosticSeverity::Skipped,
            cat,
            None,
            "EPISTASIS_FITNESS_SKIPPED",
            format!(
                "Mutational ΔE fitness scoring abstained: aligned identity to {centroid_label} is {pct_id:.1}% (< 90.0% parent-reference threshold; natural ortholog divergence is not scored as engineered point mutations)."
            ),
        ));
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
        out.push(ConstructDiagnosticItemDto::for_chain(
            chain,
            ConstructDiagnosticSeverity::Skipped,
            ConstructDiagnosticCategory::EvolutionaryEpistasis,
            None,
            "PROSS_RESCUE_SKIPPED",
            message,
        ));
    }
}

fn append_backup_ortholog_diagnostic(
    chain: &ChainViabilityDto,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    if let Some(top_orth) = chain.backup_orthologs.first() {
        out.push(
            ConstructDiagnosticItemDto::for_chain(
                chain,
                ConstructDiagnosticSeverity::Info,
                ConstructDiagnosticCategory::EvolutionaryEpistasis,
                None,
                "SOLUBLE_ORTHOLOG_RESCUE_AVAILABLE",
                format!(
                    "{} soluble 0-TM backup ortholog(s) available in cluster (top: {} [{}], {} aa, GRAVY {:+.2}, {} Cys).",
                    chain.backup_orthologs.len(),
                    top_orth.accession,
                    top_orth.taxon_label,
                    top_orth.seq_len,
                    top_orth.gravy,
                    top_orth.cys_count
                ),
            )
            .with_remediation(format!(
                "Swap construct to soluble ortholog {} if wild-type expression fails.",
                top_orth.accession
            ))
            .with_action(DiagnosticActionKind::SwapOrtholog, top_orth.accession.clone()),
        );
    }
}

pub(crate) fn append_novelty_diagnostics(
    novelty_status: ConstructNoveltyStatus,
    novelty_note: &str,
    shared_pdb_assemblies: &[SharedPdbAssemblyDto],
    diagnostics: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let top_pdb = shared_pdb_assemblies.first().map(|a| a.pdb_id.clone());
    match novelty_status {
        ConstructNoveltyStatus::AlreadySolved => {
            let rem = top_pdb.as_ref().map(|id| {
                format!("Inspect existing experimental PDB structure {id} before de novo folding.")
            });
            let kind = top_pdb
                .as_ref()
                .map(|_| DiagnosticActionKind::OpenPdb.into());
            diagnostics.push(
                ConstructDiagnosticItemDto::for_complex(
                    ConstructDiagnosticSeverity::Info,
                    ConstructDiagnosticCategory::StructuralNovelty,
                    "PDB_ALREADY_SOLVED",
                    novelty_note.to_owned(),
                )
                .with_opt_remediation(rem)
                .with_opt_action(kind, top_pdb),
            );
        }
        ConstructNoveltyStatus::HomologComplexKnown => {
            let rem = top_pdb.as_ref().map(|id| {
                format!(
                    "Use homologous experimental PDB template {id} to guide domain boundaries and interface geometry."
                )
            });
            let kind = top_pdb
                .as_ref()
                .map(|_| DiagnosticActionKind::OpenPdb.into());
            diagnostics.push(
                ConstructDiagnosticItemDto::for_complex(
                    ConstructDiagnosticSeverity::Info,
                    ConstructDiagnosticCategory::StructuralNovelty,
                    "PDB_HOMOLOG_TEMPLATE_AVAILABLE",
                    novelty_note.to_owned(),
                )
                .with_opt_remediation(rem)
                .with_opt_action(kind, top_pdb),
            );
        }
        ConstructNoveltyStatus::NovelMonomer | ConstructNoveltyStatus::NovelComplex => {
            diagnostics.push(ConstructDiagnosticItemDto::for_complex(
                ConstructDiagnosticSeverity::Pass,
                ConstructDiagnosticCategory::StructuralNovelty,
                "PDB_NOVEL_TARGET_PASS",
                novelty_note.to_owned(),
            ));
        }
        ConstructNoveltyStatus::None => {}
    }
}
