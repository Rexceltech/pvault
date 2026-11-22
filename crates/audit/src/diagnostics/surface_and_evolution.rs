//! 3D Surface/Cysteine/Electrostatic, Evolutionary Conservation, & PDB Novelty Diagnostic Builders
//! (`pvault_query::service::audit::diagnostics::surface_and_evolution`).

use super::make_chain_pass_diagnostic;
use crate::chain_eval::ChainAuditExecutionMode;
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

pub(super) fn append_chain_surface_and_cys_diagnostics(
    chain: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    post_sp_cys_count: u16,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    if let Some(ref surf) = chain.surface_audit {
        append_chain_3d_surface_diagnostics(chain, surf, intent, post_sp_cys_count, out);
        return;
    }
    out.push(ConstructDiagnosticItemDto::for_chain(
        chain,
        ConstructDiagnosticSeverity::Skipped,
        ConstructDiagnosticCategory::SurfaceAndDisulfide,
        None,
        "SURFACE_3D_SKIPPED",
        "No linked .p3d 3D structure with sufficient coverage (>= 50% and >= 30 aa) resolved for this chain; 3D cysteine redox and disulfide geometry checks skipped.".to_owned(),
    ));
    if chain.cys_count >= 8 && intent == ConstructCompartmentIntent::Cytosolic {
        let (message, remediation) = if chain.cofactors.is_empty() {
            (
                format!(
                    "High cysteine count ({} Cys) under reducing Cytosolic intent; maintain reducing thiol buffer hygiene.",
                    chain.cys_count
                ),
                "Maintain 1-5 mM TCEP/DTT in purification and storage buffers (use SHuffle/Origami or Secreted pathway only if native structural disulfides are confirmed)."
                    .to_owned(),
            )
        } else {
            let labels: Vec<&str> = chain.cofactors.iter().map(|c| c.label.as_str()).collect();
            (
                format!(
                    "High cysteine count ({} Cys) with cofactor/metal-coordination motif(s) ({}) under reducing Cytosolic intent.",
                    chain.cys_count,
                    labels.join(", ")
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

fn append_disulfide_in_cytosolic_diagnostic(
    chain: &ChainViabilityDto,
    surf: &ChainSurfaceAuditDto,
    total_ss: usize,
    interchain_ss_cys: usize,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let span = surf.disulfide_pairs.first().and_then(|first_pair| {
        let pair_lo = first_pair.res_i_1based.min(first_pair.res_j_1based);
        let pair_hi = first_pair.res_i_1based.max(first_pair.res_j_1based);
        ConstructSpan1::try_new(pair_lo, pair_hi)
    });
    let message = if total_ss > 0 {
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
        let inter_clause = if interchain_ss_cys > 0 {
            format!(" plus {interchain_ss_cys} inter-chain disulfide-bonded Cys")
        } else {
            String::new()
        };
        format!(
            "{total_ss} structural disulfide bridge(s) detected in 3D ({pairs_str}{extra_clause}){inter_clause} under reducing Cytosolic intent; native disulfides will not oxidize in standard E. coli cytoplasm (trxB+/gor+)."
        )
    } else {
        format!(
            "{interchain_ss_cys} inter-chain covalent disulfide-bonded cysteine(s) detected in 3D co-complex under reducing Cytosolic intent; inter-chain disulfides will not oxidize in standard E. coli cytoplasm (trxB+/gor+)."
        )
    };
    out.push(
        ConstructDiagnosticItemDto::for_chain(
            chain,
            ConstructDiagnosticSeverity::Warning,
            ConstructDiagnosticCategory::SurfaceAndDisulfide,
            span,
            "DISULFIDE_IN_CYTOSOLIC",
            message,
        )
        .with_remediation(
            "Express in an oxidizing cytoplasm strain (SHuffle / Origami trxB-/gor-) or switch compartment intent to Secreted.",
        )
        .with_action(DiagnosticActionKind::SwitchIntent, "secreted"),
    );
}

fn append_multidomain_composite_projection_info(
    chain: &ChainViabilityDto,
    surf: &ChainSurfaceAuditDto,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    if surf.projected_domains.len() < 2 {
        return;
    }
    let summary = surf
        .projected_domains
        .iter()
        .map(|d| {
            format!(
                "aa {}..={} -> {} ({}, {}% id)",
                d.query_span.start_1based(),
                d.query_span.end_1based(),
                d.template_accession,
                d.template_source,
                d.identity_pct
            )
        })
        .collect::<Vec<_>>()
        .join("; ");
    out.push(ConstructDiagnosticItemDto::for_chain(
        chain,
        ConstructDiagnosticSeverity::Info,
        ConstructDiagnosticCategory::SurfaceAndDisulfide,
        None,
        "MULTIDOMAIN_COMPOSITE_3D_PROJECTION",
        format!(
            "Composite per-domain 3D projection evaluated {} independent domain templates ({summary}); cross-domain linker orientation and inter-domain 3D contacts are unmodeled.",
            surf.projected_domains.len()
        ),
    ));
}

fn append_unmodeled_odd_cys_secreted_diagnostic(
    chain: &ChainViabilityDto,
    surf: &ChainSurfaceAuditDto,
    intent: ConstructCompartmentIntent,
    post_sp_cys_count: u16,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) -> bool {
    if intent != ConstructCompartmentIntent::Secreted {
        return false;
    }
    let total_ss = usize::from(surf.disulfide_pairs_total_count).max(surf.disulfide_pairs.len());
    let total_exp_free =
        usize::from(surf.exposed_free_cysteines_total_count).max(surf.exposed_free_cysteines.len());
    let interchain_ss_cys = usize::from(surf.interchain_disulfide_cysteines_count);
    let metal_cys = usize::from(surf.metal_coordinated_cysteines_count);
    let buried_free = usize::from(surf.buried_free_cysteines_count);
    // Exact handshake-lemma covalent cysteine parity conservation (`INV-1B-5`):
    // bonded/metal-coordinated cysteines are unavailable for intramolecular disulfide pairing,
    // while modeled free cysteines and unmodeled cysteines share the remaining pairing pool.
    let bonded_3d_cys = total_ss
        .saturating_mul(2)
        .saturating_add(interchain_ss_cys)
        .saturating_add(metal_cys);
    let accounted_3d_cys = bonded_3d_cys
        .saturating_add(total_exp_free)
        .saturating_add(buried_free);
    let post_sp_total = usize::from(post_sp_cys_count);
    let unmodeled_cys = post_sp_total.saturating_sub(accounted_3d_cys);
    let unpaired_or_unmodeled_cys = post_sp_total.saturating_sub(bonded_3d_cys);
    if unmodeled_cys == 0 || unmodeled_cys % 2 == 0 || unpaired_or_unmodeled_cys % 2 == 0 {
        return false;
    }
    out.push(
        ConstructDiagnosticItemDto::for_chain(
            chain,
            ConstructDiagnosticSeverity::Warning,
            ConstructDiagnosticCategory::SurfaceAndDisulfide,
            None,
            "ODD_CYSTEINE_COUNT_SECRETED",
            format!(
                "Odd unmodeled cysteine parity ({post_sp_cys_count} mature Cys total; {accounted_3d_cys} accounted for in 3D, {unmodeled_cys} in unmodeled region(s)) under oxidizing Secreted intent leaves at least 1 unpaired thiol."
            ),
        )
        .with_remediation(
            "Identify and mutate the unpaired free cysteine to Ser/Ala to prevent intermolecular dimerization.",
        ),
    );
    true
}

fn append_chain_3d_cys_and_disulfide_diagnostics(
    chain: &ChainViabilityDto,
    surf: &ChainSurfaceAuditDto,
    intent: ConstructCompartmentIntent,
    post_sp_cys_count: u16,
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
        .cofactors
        .iter()
        .any(|cf| is_o2_labile_fes_hint(&cf.label));
    let total_ss = usize::from(surf.disulfide_pairs_total_count).max(surf.disulfide_pairs.len());
    let interchain_ss_cys = usize::from(surf.interchain_disulfide_cysteines_count);
    let disulfide_cytosolic_warn = (total_ss > 0 || interchain_ss_cys > 0)
        && intent == ConstructCompartmentIntent::Cytosolic
        && !has_fes
        && !has_soft_thiolate_metal_cage(chain, surf);
    if disulfide_cytosolic_warn {
        append_disulfide_in_cytosolic_diagnostic(chain, surf, total_ss, interchain_ss_cys, out);
    }
    let unmodeled_odd_cys_warn =
        append_unmodeled_odd_cys_secreted_diagnostic(chain, surf, intent, post_sp_cys_count, out);
    append_multidomain_composite_projection_info(chain, surf, out);
    cys_diag || disulfide_cytosolic_warn || unmodeled_odd_cys_warn
}

/// Exempts soft $d^{10}$ `Zn`/`Cd`/`Cu` and mononuclear `Fe`-thiolate cages from oxidizing
/// `SHuffle`/`Origami` recommendations (`INV-D2-DISULFIDE-METAL-PRECEDENCE-1`).
fn has_soft_thiolate_metal_cage(chain: &ChainViabilityDto, surf: &ChainSurfaceAuditDto) -> bool {
    if surf.metal_coordinated_cysteines_count >= 3 {
        return true;
    }
    surf.metal_coordinated_cysteines_count >= 2
        && chain.cofactors.iter().any(|cf| {
            if cf.cofactor_class != pvault_core::types::CofactorClass::ProstheticMetalOrRedox {
                return false;
            }
            let trimmed = cf.label.trim();
            if matches!(trimmed, "ZN" | "CD" | "CU" | "CU1" | "CUA" | "FE" | "FE2") {
                return true;
            }
            let lower = trimmed.to_ascii_lowercase();
            matches!(
                lower.as_str(),
                "zn" | "cd" | "cu" | "cu1" | "cua" | "fe" | "fe2"
            ) || lower.contains("zn2+")
                || lower.contains("zn(2+)")
                || lower.contains("zinc")
                || lower.contains("cd2+")
                || lower.contains("cadmium")
                || lower.contains("cu2+")
                || lower.contains("cu+")
                || lower.contains("copper")
                || lower.contains("fe2+")
                || lower.contains("fe3+")
                || lower.contains("fe(2+)")
                || lower.contains("rubredoxin")
        })
}

fn append_chain_3d_surface_diagnostics(
    chain: &ChainViabilityDto,
    surf: &ChainSurfaceAuditDto,
    intent: ConstructCompartmentIntent,
    post_sp_cys_count: u16,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let any_cys_or_ss_diag =
        append_chain_3d_cys_and_disulfide_diagnostics(chain, surf, intent, post_sp_cys_count, out);
    if !any_cys_or_ss_diag {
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
                "3D cysteine redox and disulfide geometry check passed (0 exposed free Cys, {total_ss} disulfide pair(s){metal_note}, {} buried free Cys).",
                surf.buried_free_cysteines_count,
            ),
        ));
    }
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

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum OrthologComplexContext {
    MonomerOrHomomer,
    Heteromer { top_in_paired_species: bool },
}

pub(super) struct EvolutionaryDiagnosticsCtx<'a> {
    pub(super) vault_name: Option<&'a str>,
    pub(super) execution_mode: ChainAuditExecutionMode,
    pub(super) include_rescue: bool,
    pub(super) ortholog_ctx: OrthologComplexContext,
    pub(super) clade_conservation_status: crate::chain_eval::CladeConservationStatus,
    pub(super) pross_abstention: Option<crate::surface_and_rescue::ProssRescueAbstention>,
    pub(super) serp_abstention: Option<crate::surface_and_rescue::SerpRescueAbstention>,
    pub(super) fitness_abstained_pct_id: Option<f32>,
    pub(super) fitness_abstained_centroid: Option<&'a str>,
    pub(super) fitness_abstained_shallow_neff: Option<f32>,
}

pub(super) fn append_chain_evolutionary_diagnostics(
    chain: &ChainViabilityDto,
    ctx: &EvolutionaryDiagnosticsCtx<'_>,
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
    } else if ctx.execution_mode == ChainAuditExecutionMode::ShortPeptide1dOnly
        && chain.homolog_count == 0
    {
        out.push(ConstructDiagnosticItemDto::for_chain(
            chain,
            ConstructDiagnosticSeverity::Skipped,
            cat,
            None,
            "SHORT_PEPTIDE_HOMOLOGY_SKIPPED",
            format!(
                "Chain is shorter than the {}-aa syncmer seed threshold ({} aa) on a large unfiltered vault; homology, 3D template, and clade epistasis checks skipped (1D biophysics, cleavage, buffer, and N-degron audits preserved).",
                pvault_core::search::SYNCMER_BYPASS_QUERY_LEN,
                chain.seq_len
            ),
        ));
    } else {
        append_clade_conservation_status_diagnostic(
            chain,
            ctx.clade_conservation_status,
            ctx.vault_name,
            out,
        );
    }
    append_epistasis_fitness_abstained_diagnostic(chain, ctx, out);
    append_pross_rescue_skipped_diagnostic(chain, ctx, out);
    append_serp_rescue_skipped_diagnostic(chain, ctx.include_rescue, ctx.serp_abstention, out);
    append_rescue_none_needed_diagnostic(
        chain,
        ctx.include_rescue,
        ctx.pross_abstention,
        ctx.serp_abstention,
        out,
    );
    append_backup_ortholog_diagnostic(chain, ctx.ortholog_ctx, out);
}

/// Returns `true` when `vault_name` already targets `uniref30_2601` (ignoring whitespace,
/// directory prefixes, case, and `.pvault` extension; `INV-W3B-VAULT-AWARE-HINT-4`).
#[inline]
fn is_uniref30_vault(vault_name: Option<&str>) -> bool {
    let Some(raw) = vault_name.map(str::trim).filter(|s| !s.is_empty()) else {
        return false;
    };
    let base = raw.rsplit(['/', '\\']).next().unwrap_or(raw);
    let stem = base
        .strip_suffix(".pvault")
        .or_else(|| base.strip_suffix(".PVAULT"))
        .unwrap_or(base);
    stem.eq_ignore_ascii_case("uniref30_2601")
}

fn append_clade_conservation_status_diagnostic(
    chain: &ChainViabilityDto,
    status: crate::chain_eval::CladeConservationStatus,
    vault_name: Option<&str>,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    use crate::chain_eval::CladeConservationStatus;
    let cat = ConstructDiagnosticCategory::EvolutionaryEpistasis;
    match status {
        CladeConservationStatus::Evaluated { .. } => {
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
        }
        CladeConservationStatus::UnalignedMismatch {
            aligned_pct_id,
            aligned_cols,
        } => {
            out.push(ConstructDiagnosticItemDto::for_chain(
                chain,
                ConstructDiagnosticSeverity::Skipped,
                cat,
                None,
                "CLADE_CONSERVATION_SKIPPED",
                format!(
                    "Construct did not align to target/forced cluster centroid ({aligned_cols} aligned columns, {aligned_pct_id:.1}% identity < {:.1}% threshold); clade column conservation check skipped.",
                    CladeConservationStatus::MIN_ALIGNED_IDENTITY_PCT
                ),
            ));
        }
        CladeConservationStatus::SingletonOrShallow {
            homolog_count,
            neff,
        } => {
            let retry_suffix = if is_uniref30_vault(vault_name) {
                ""
            } else {
                " (retry against a deeper vault such as 'uniref30_2601')"
            };
            out.push(ConstructDiagnosticItemDto::for_chain(
                chain,
                ConstructDiagnosticSeverity::Skipped,
                cat,
                None,
                "CLADE_CONSERVATION_SKIPPED",
                format!(
                    "Matched cluster is a singleton or shallow clade ({homolog_count} homolog(s), Neff = {neff:.1} <= 1.5); clade column conservation check skipped{retry_suffix}."
                ),
            ));
        }
        CladeConservationStatus::EmptyWhereFilter => {
            out.push(
                ConstructDiagnosticItemDto::for_chain(
                    chain,
                    ConstructDiagnosticSeverity::Warning,
                    cat,
                    None,
                    "WHERE_FILTER_EMPTY",
                    "Supplied WHERE / candidate_seqs filter matched 0 sequences in the active vault; homology search, clade conservation, and epistasis checks were evaluated against an empty candidate set (Neff = 1.0).".to_owned(),
                )
                .with_remediation(
                    "Broaden or remove the WHERE filter predicate so homologous sequences are included in clade conservation and epistasis evaluation.",
                ),
            );
        }
        CladeConservationStatus::NoCluster => {
            out.push(ConstructDiagnosticItemDto::for_chain(
                chain,
                ConstructDiagnosticSeverity::Skipped,
                cat,
                None,
                "CLADE_CONSERVATION_SKIPPED",
                "No homologous cluster matched in the active vault (Neff = 1.0); clade column conservation and co-evolutionary epistasis checks skipped.".to_owned(),
            ));
        }
    }
}

fn append_epistasis_fitness_abstained_diagnostic(
    chain: &ChainViabilityDto,
    ctx: &EvolutionaryDiagnosticsCtx<'_>,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let cat = ConstructDiagnosticCategory::EvolutionaryEpistasis;
    if let Some(shallow_neff) = ctx.fitness_abstained_shallow_neff {
        out.push(ConstructDiagnosticItemDto::for_chain(
            chain,
            ConstructDiagnosticSeverity::Skipped,
            cat,
            None,
            "EPISTASIS_FITNESS_SKIPPED",
            format!(
                "Mutational ΔE fitness scoring abstained: effective MSA depth Neff = {shallow_neff:.1} (<= 1.5 singleton clade threshold; evolutionary epistasis requires homologous sequence depth)."
            ),
        ));
    } else if let Some(pct_id) = ctx.fitness_abstained_pct_id {
        let centroid_label = ctx
            .fitness_abstained_centroid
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
}

fn append_pross_rescue_skipped_diagnostic(
    chain: &ChainViabilityDto,
    ctx: &EvolutionaryDiagnosticsCtx<'_>,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    use crate::surface_and_rescue::{PROSS_MIN_NEFF, ProssRescueAbstention};

    let serp_suffix = if ctx.serp_abstention.is_some() {
        ""
    } else {
        " (3D SERp patch screening preserved)"
    };
    let retry_clause = if is_uniref30_vault(ctx.vault_name) {
        ""
    } else {
        "; retry against a deeper vault such as 'uniref30_2601'"
    };
    let msg = if !ctx.include_rescue {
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
        match ctx.pross_abstention {
            Some(ProssRescueAbstention::ShallowClade {
                clade_neff,
                sampled_rows,
            }) => Some(format!(
                "3D PROSS surface solubilization skipped: primary clade evolutionary depth is too shallow (Neff = {clade_neff:.1} < {PROSS_MIN_NEFF:.1}, {sampled_rows} sampled row(s)){retry_clause}{serp_suffix}."
            )),
            Some(ProssRescueAbstention::OrphanNoCluster) => Some(format!(
                "3D PROSS surface solubilization skipped: orphan construct has no homologous cluster (Neff = 1.0 < {PROSS_MIN_NEFF:.1}){retry_clause}{serp_suffix}."
            )),
            Some(ProssRescueAbstention::ColloidalChargeBlocked) => Some(format!(
                "3D PROSS surface solubilization skipped: all candidate mutations moved the construct deeper into the Bjellqvist pH 7.40 isoelectric precipitation zone (|7.40 - pI| <= 0.50 or |Z| < 1.50){serp_suffix}."
            )),
            None => None,
        }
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

fn append_serp_rescue_skipped_diagnostic(
    chain: &ChainViabilityDto,
    include_rescue: bool,
    serp_abstention: Option<crate::surface_and_rescue::SerpRescueAbstention>,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    use crate::surface_and_rescue::SerpRescueAbstention;

    if !include_rescue || chain.surface_audit.is_none() {
        return;
    }
    let Some(reason) = serp_abstention else {
        return;
    };
    let message = match reason {
        SerpRescueAbstention::NonGlobularFold => {
            "3D SERp crystallization patch screening skipped: 3D fold authority classified this chain as non-globular / intrinsically disordered (Goldschmidt et al., 2007 applicability domain requires a compact globular fold with patch pLDDT >= 70).".to_owned()
        }
        SerpRescueAbstention::MembraneIntent => {
            "3D SERp crystallization patch screening skipped under Membrane expression intent (Derewenda SERp targets soluble globular crystal-contact loops).".to_owned()
        }
    };
    out.push(ConstructDiagnosticItemDto::for_chain(
        chain,
        ConstructDiagnosticSeverity::Skipped,
        ConstructDiagnosticCategory::EvolutionaryEpistasis,
        None,
        "SERP_RESCUE_SKIPPED",
        message,
    ));
}

fn append_rescue_none_needed_diagnostic(
    chain: &ChainViabilityDto,
    include_rescue: bool,
    pross_abstention: Option<crate::surface_and_rescue::ProssRescueAbstention>,
    serp_abstention: Option<crate::surface_and_rescue::SerpRescueAbstention>,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    if !include_rescue
        || chain.surface_audit.is_none()
        || pross_abstention.is_some()
        || serp_abstention.is_some()
    {
        return;
    }
    let is_empty_rescue = chain
        .construct_rescue
        .as_ref()
        .is_some_and(|r| r.pross_rescue_mutations.is_empty() && r.serp_patches.is_empty());
    if !is_empty_rescue {
        return;
    }
    out.push(make_chain_pass_diagnostic(
        chain,
        ConstructDiagnosticCategory::EvolutionaryEpistasis,
        None,
        "PROSS_SERP_RESCUE_NONE_NEEDED",
        "3D PROSS surface solubilization and SERp crystallization-entropy screening completed with 0 qualifying mutations (solvent-exposed surface is already hydrophilic, evolutionarily conserved, or protected by interface/cofactor masks).".to_owned(),
    ));
}

fn append_backup_ortholog_diagnostic(
    chain: &ChainViabilityDto,
    ortholog_ctx: OrthologComplexContext,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    if chain
        .domains
        .iter()
        .any(|d| crate::linkers_orthologs::is_ig_pfam_family_name(&d.label))
    {
        return;
    }
    let Some(top_orth) = chain.backup_orthologs.first() else {
        return;
    };
    let id_clause = top_orth
        .pct_id_to_query
        .map_or_else(String::new, |qid| format!(", {qid}% query id"));
    let count = chain.backup_orthologs.len();
    // INV-D2-OUTER-MEMBRANE-BETA-BARREL-10: suppress misleading "soluble 0-TM" phrasing for
    // outer-membrane beta-barrel proteins (e.g., E. coli OmpA) whose 0 alpha-TM helices reflect
    // transmembrane beta-barrel architecture rather than cytosolic solubility.
    let is_outer_membrane = chain.compartment_hints.iter().any(|h| {
        h.eq_ignore_ascii_case("outer_membrane") || h.eq_ignore_ascii_case("cell_outer_membrane")
    });
    let (message, remediation) = if is_outer_membrane {
        (
            format!(
                "{count} 0-TM-helix backup ortholog(s) available in outer-membrane β-barrel cluster (top: {} [{}], {} aa{id_clause}, GRAVY {:+.2}, {} Cys); outer-membrane β-barrels require detergent/refolding rather than soluble cytosolic expression.",
                top_orth.accession,
                top_orth.taxon_label,
                top_orth.seq_len,
                top_orth.gravy,
                top_orth.cys_count,
            ),
            format!(
                "Screen outer-membrane β-barrel ortholog {} in detergent/liposome refolding or native outer-membrane expression if wild-type yield is low.",
                top_orth.accession
            ),
        )
    } else {
        match ortholog_ctx {
            OrthologComplexContext::MonomerOrHomomer => (
                format!(
                    "{count} soluble 0-TM backup ortholog(s) available in cluster (top: {} [{}], {} aa{id_clause}, GRAVY {:+.2}, {} Cys).",
                    top_orth.accession,
                    top_orth.taxon_label,
                    top_orth.seq_len,
                    top_orth.gravy,
                    top_orth.cys_count,
                ),
                format!(
                    "Swap construct to soluble ortholog {} if wild-type expression fails.",
                    top_orth.accession
                ),
            ),
            OrthologComplexContext::Heteromer {
                top_in_paired_species: true,
            } => (
                format!(
                    "{count} soluble 0-TM backup ortholog(s) available in cluster (top: {} [{}], co-evolving paired-species taxon, {} aa{id_clause}, GRAVY {:+.2}, {} Cys); verify heteromer interface compatibility before single-subunit swap.",
                    top_orth.accession,
                    top_orth.taxon_label,
                    top_orth.seq_len,
                    top_orth.gravy,
                    top_orth.cys_count,
                ),
                format!(
                    "Ortholog {} shares a co-evolving paired-species taxon with this complex, but swapping a single heteromer subunit can still disrupt binding interfaces unless partner subunits are co-swapped or conserved interface residues are verified.",
                    top_orth.accession
                ),
            ),
            OrthologComplexContext::Heteromer {
                top_in_paired_species: false,
            } => (
                format!(
                    "{count} soluble 0-TM backup ortholog(s) available in cluster (top: {} [{}], {} aa{id_clause}, GRAVY {:+.2}, {} Cys); heteromer subunit swap carries interface-compatibility risk.",
                    top_orth.accession,
                    top_orth.taxon_label,
                    top_orth.seq_len,
                    top_orth.gravy,
                    top_orth.cys_count,
                ),
                format!(
                    "Exercise heteromer interface caution before swapping a single subunit to {}: cross-species substitution can disrupt heteromer binding interfaces unless partner subunits are co-swapped or conserved interface residues are verified.",
                    top_orth.accession
                ),
            ),
        }
    };
    out.push(
        ConstructDiagnosticItemDto::for_chain(
            chain,
            ConstructDiagnosticSeverity::Info,
            ConstructDiagnosticCategory::EvolutionaryEpistasis,
            None,
            "SOLUBLE_ORTHOLOG_RESCUE_AVAILABLE",
            message,
        )
        .with_remediation(remediation)
        .with_action(
            DiagnosticActionKind::SwapOrtholog,
            top_orth.accession.clone(),
        ),
    );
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
