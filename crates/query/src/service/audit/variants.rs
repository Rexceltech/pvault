//! `RM-116` Synthesized Construct Variant Panel Compiler
//! (`pvault_query::service::audit::variants`).

use super::super::ConstructRescueReportDto;
#[cfg(test)]
use super::dto::ChainViabilityDto;
use super::dto::{ChainSurfaceAuditDto, SynthesizedConstructVariantDto};
use crate::reader::CladeConservationProfile;
use pvault_core::biophysics::{BiophysicsSummaryDto, SolubleCoreCropDto};
use pvault_core::types::{CentroidPos, Residue};

#[cfg(test)]
pub(super) fn synthesize_chain_variant_panel(
    raw_residues: &[Residue],
    chain: &ChainViabilityDto,
) -> Vec<SynthesizedConstructVariantDto> {
    synthesize_variant_panel_from_components(
        &chain.header,
        raw_residues,
        &chain.soluble_core_crop,
        chain.surface_audit.as_ref(),
        chain.construct_rescue.as_ref(),
    )
}

/// Shared borrowed context for conservation-, metal-, and interface-gated construct variant
/// synthesis (`INV-WAVE3-MUTABILITY-GATE-2`).
pub struct VariantSynthesisContext<'a> {
    pub header: &'a str,
    pub raw_residues: &'a [Residue],
    pub soluble_core_crop: &'a SolubleCoreCropDto,
    pub surface_audit: Option<&'a ChainSurfaceAuditDto>,
    pub construct_rescue: Option<&'a ConstructRescueReportDto>,
    pub clade_profile: Option<&'a CladeConservationProfile>,
    pub aligned_query_cols: Option<&'a [Option<CentroidPos>]>,
    pub quaternary_interface_mask: &'a [bool],
    /// When `false` (`ConstructAuditQuery.include_rescue == false`), only the non-mutating
    /// `wt_cropped_core` variant is emitted (`INV-WAVE5-OPTION-A-RESCUE-OPTIN-6`).
    pub include_mutagenic_rescue: bool,
}

fn collect_gated_cys_scrub_candidates(
    ctx: &VariantSynthesisContext<'_>,
    surf: &ChainSurfaceAuditDto,
) -> Vec<u16> {
    let mut ranked: Vec<(u8, f32, u16)> = Vec::new();
    for cys in &surf.exposed_free_cysteines {
        if cys.hse_up > 6 {
            continue;
        }
        let idx0 = usize::from(cys.residue_1based.saturating_sub(1));
        if idx0 >= ctx.raw_residues.len() || ctx.raw_residues[idx0] != Residue::C {
            continue;
        }
        if ctx
            .quaternary_interface_mask
            .get(idx0)
            .copied()
            .unwrap_or(false)
            || surf
                .metal_coordinated_residues
                .binary_search(&cys.residue_1based)
                .is_ok()
        {
            continue;
        }
        let mut wt_cys_freq = 0.0f32;
        if let (Some(prof), Some(cols)) = (ctx.clade_profile, ctx.aligned_query_cols)
            && let Some(Some(c_pos)) = cols.get(idx0)
            && let Some(col_stat) = prof.columns.get(usize::from(c_pos.0))
            && col_stat.non_gap_count >= 2
        {
            wt_cys_freq = col_stat.aa_frequencies[Residue::C.as_usize()];
            if wt_cys_freq >= 0.50 || col_stat.shannon_entropy_bits <= 1.20 {
                continue;
            }
        }
        ranked.push((cys.hse_up, wt_cys_freq, cys.residue_1based));
    }
    ranked.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.total_cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    ranked.truncate(4);
    let mut positions: Vec<u16> = ranked.into_iter().map(|(_, _, pos)| pos).collect();
    positions.sort_unstable();
    positions
}

/// Synthesizes up to 5 actionable construct variants (`wt_cropped_core`, `cys_scrubbed`,
/// `pross_conservative`, `pross_aggressive`, `serp_crystallography`) from 1D/3D/evolutionary audit outputs (`RM-116`).
#[must_use]
pub fn synthesize_variant_panel_from_components(
    header: &str,
    raw_residues: &[Residue],
    soluble_core_crop: &SolubleCoreCropDto,
    surface_audit: Option<&ChainSurfaceAuditDto>,
    construct_rescue: Option<&ConstructRescueReportDto>,
) -> Vec<SynthesizedConstructVariantDto> {
    synthesize_variant_panel_with_context(&VariantSynthesisContext {
        header,
        raw_residues,
        soluble_core_crop,
        surface_audit,
        construct_rescue,
        clade_profile: None,
        aligned_query_cols: None,
        quaternary_interface_mask: &[],
        include_mutagenic_rescue: true,
    })
}

/// Synthesizes up to 5 actionable construct variants (`wt_cropped_core`, `cys_scrubbed`,
/// `pross_conservative`, `pross_aggressive`, `serp_crystallography`) enforcing clade conservation,
/// 3D metal coordination, and quaternary interface mutability gates (`INV-WAVE3-MUTABILITY-GATE-2`).
#[must_use]
pub fn synthesize_variant_panel_with_context(
    ctx: &VariantSynthesisContext<'_>,
) -> Vec<SynthesizedConstructVariantDto> {
    let raw_residues = ctx.raw_residues;
    if raw_residues.is_empty() {
        return Vec::new();
    }
    let wt_gravy = BiophysicsSummaryDto::from_residues(raw_residues).gravy;
    let full_end = u16::try_from(raw_residues.len()).unwrap_or(u16::MAX).max(1);
    let full_span = [1u16, full_end];
    let wt_exposed_cys = ctx
        .surface_audit
        .map_or(0usize, |s| s.exposed_free_cysteines.len());
    let mut panel = Vec::with_capacity(5);

    append_cropped_core_variant(ctx, wt_gravy, &mut panel);
    if !ctx.include_mutagenic_rescue {
        return panel;
    }
    append_cys_scrubbed_variant(ctx, wt_gravy, full_span, &mut panel);

    if let Some(rescue) = ctx.construct_rescue {
        append_pross_and_serp_variants(
            &ProssSerpVariantCtx {
                header: ctx.header,
                raw_residues,
                wt_gravy,
                soluble_core_crop: ctx.soluble_core_crop,
                full_span,
                wt_exposed_cys,
            },
            rescue,
            &mut panel,
        );
    }

    panel
}

fn append_cropped_core_variant(
    ctx: &VariantSynthesisContext<'_>,
    wt_gravy: f32,
    panel: &mut Vec<SynthesizedConstructVariantDto>,
) {
    let soluble_core_crop = ctx.soluble_core_crop;
    let raw_residues = ctx.raw_residues;
    if !soluble_core_crop.crop_applied
        || soluble_core_crop.contains_transmembrane_helix()
        || (soluble_core_crop.recommended_start_pos <= 1
            && usize::from(soluble_core_crop.recommended_end_pos) >= raw_residues.len())
    {
        return;
    }
    let start0 = usize::from(soluble_core_crop.recommended_start_pos.saturating_sub(1))
        .min(raw_residues.len());
    let end0 = usize::from(soluble_core_crop.recommended_end_pos)
        .min(raw_residues.len())
        .max(start0);
    if end0 <= start0 {
        return;
    }
    let cropped = &raw_residues[start0..end0];
    let rem_cys = ctx.surface_audit.map_or(0usize, |s| {
        s.exposed_free_cysteines
            .iter()
            .filter(|c| {
                c.residue_1based >= soluble_core_crop.recommended_start_pos
                    && c.residue_1based <= soluble_core_crop.recommended_end_pos
            })
            .count()
    });
    panel.push(build_synthesized_variant_entry(VariantEntrySpec {
        header: ctx.header,
        wt_gravy,
        variant_id: "wt_cropped_core",
        label: "Soluble Core Crop",
        rationale: format!(
            "Truncates terminal signal/TM/disordered overhangs to soluble core {}..={}.",
            soluble_core_crop.recommended_start_pos, soluble_core_crop.recommended_end_pos
        ),
        crop_span_1based: [
            soluble_core_crop.recommended_start_pos,
            soluble_core_crop.recommended_end_pos,
        ],
        mutations_applied: Vec::new(),
        predicted_delta_sap_8a: 0.0,
        remaining_exposed_free_cys: rem_cys,
        variant_residues: cropped,
    }));
}

fn append_cys_scrubbed_variant(
    ctx: &VariantSynthesisContext<'_>,
    wt_gravy: f32,
    full_span: [u16; 2],
    panel: &mut Vec<SynthesizedConstructVariantDto>,
) {
    let Some(surf) = ctx.surface_audit else {
        return;
    };
    if surf.exposed_free_cysteines.is_empty() {
        return;
    }
    let chosen_positions = collect_gated_cys_scrub_candidates(ctx, surf);
    if chosen_positions.is_empty() {
        return;
    }
    let mut mutated = ctx.raw_residues.to_vec();
    let mut mut_labels = Vec::with_capacity(chosen_positions.len());
    for pos_1based in chosen_positions {
        let idx0 = usize::from(pos_1based.saturating_sub(1));
        if idx0 < mutated.len() && mutated[idx0] == Residue::C {
            mutated[idx0] = Residue::S;
            mut_labels.push(format!("C{pos_1based}S"));
        }
    }
    if mut_labels.is_empty() {
        return;
    }
    let rem_exposed = surf
        .exposed_free_cysteines
        .len()
        .saturating_sub(mut_labels.len());
    panel.push(build_synthesized_variant_entry(VariantEntrySpec {
        header: ctx.header,
        wt_gravy,
        variant_id: "cys_scrubbed",
        label: "Free-Cys Scrubbed",
        rationale: format!(
            "Replaces {} hyper-exposed unconserved unpaired Cys (HSE-up <= 6, Cys freq < 50%, cap 4) with isosteric Ser while preserving conserved/interface/metal/disulfide Cys.",
            mut_labels.len()
        ),
        crop_span_1based: full_span,
        mutations_applied: mut_labels,
        predicted_delta_sap_8a: 0.0,
        remaining_exposed_free_cys: rem_exposed,
        variant_residues: &mutated,
    }));
}

struct ProssSerpVariantCtx<'a> {
    header: &'a str,
    raw_residues: &'a [Residue],
    wt_gravy: f32,
    soluble_core_crop: &'a SolubleCoreCropDto,
    full_span: [u16; 2],
    wt_exposed_cys: usize,
}

fn append_pross_and_serp_variants(
    ctx: &ProssSerpVariantCtx<'_>,
    rescue: &ConstructRescueReportDto,
    panel: &mut Vec<SynthesizedConstructVariantDto>,
) {
    if !rescue.pross_rescue_mutations.is_empty() {
        let cons_slice =
            &rescue.pross_rescue_mutations[..rescue.pross_rescue_mutations.len().min(3)];
        let (cons_seq, cons_muts, cons_dsap) =
            apply_pross_mutations_to_slice(ctx.raw_residues, cons_slice);
        if !cons_muts.is_empty() {
            panel.push(build_synthesized_variant_entry(VariantEntrySpec {
                header: ctx.header,
                wt_gravy: ctx.wt_gravy,
                variant_id: "pross_conservative",
                label: "PROSS Conservative (Top 3)",
                rationale:
                    "Applies up to 3 highest-confidence surface solubilizing mutations reducing SAP-8Å."
                        .to_owned(),
                crop_span_1based: ctx.full_span,
                mutations_applied: cons_muts,
                predicted_delta_sap_8a: cons_dsap,
                remaining_exposed_free_cys: ctx.wt_exposed_cys,
                variant_residues: &cons_seq,
            }));
        }

        if rescue.pross_rescue_mutations.len() >= 4 {
            let agg_slice =
                &rescue.pross_rescue_mutations[..rescue.pross_rescue_mutations.len().min(8)];
            let (mut agg_seq, agg_muts, agg_dsap) =
                apply_pross_mutations_to_slice(ctx.raw_residues, agg_slice);
            let mut span = ctx.full_span;
            let crop = ctx.soluble_core_crop;
            if crop.crop_applied {
                let s0 =
                    usize::from(crop.recommended_start_pos.saturating_sub(1)).min(agg_seq.len());
                let e0 = usize::from(crop.recommended_end_pos)
                    .min(agg_seq.len())
                    .max(s0);
                if e0 > s0 {
                    agg_seq = agg_seq[s0..e0].to_vec();
                    span = [crop.recommended_start_pos, crop.recommended_end_pos];
                }
            }
            if !agg_muts.is_empty() {
                panel.push(build_synthesized_variant_entry(VariantEntrySpec {
                    header: ctx.header,
                    wt_gravy: ctx.wt_gravy,
                    variant_id: "pross_aggressive",
                    label: "PROSS Aggressive Solubilized",
                    rationale:
                        "Applies up to 8 evolutionarily tolerated surface solubilizing mutations combined with soluble core boundaries."
                            .to_owned(),
                    crop_span_1based: span,
                    mutations_applied: agg_muts,
                    predicted_delta_sap_8a: agg_dsap,
                    remaining_exposed_free_cys: ctx.wt_exposed_cys,
                    variant_residues: &agg_seq,
                }));
            }
        }
    }

    if let Some(patch) = rescue.serp_patches.first() {
        let mut serp_seq = ctx.raw_residues.to_vec();
        let mut serp_muts = Vec::new();
        for token in &patch.suggested_substitutions {
            let tok = token.trim();
            if tok.len() >= 3
                && let (Some(wt_b), Some(tgt_b)) = (tok.bytes().next(), tok.bytes().last())
                && let Ok(pos1) = tok[1..tok.len() - 1].parse::<u16>()
                && let Some(tgt_res) = Residue::from_ascii(tgt_b)
            {
                let idx0 = usize::from(pos1.saturating_sub(1));
                if idx0 < serp_seq.len() {
                    serp_seq[idx0] = tgt_res;
                    serp_muts.push(format!(
                        "{}{}{}",
                        char::from(wt_b.to_ascii_uppercase()),
                        pos1,
                        char::from(tgt_b.to_ascii_uppercase())
                    ));
                }
            }
        }
        if !serp_muts.is_empty() {
            panel.push(build_synthesized_variant_entry(VariantEntrySpec {
                header: ctx.header,
                wt_gravy: ctx.wt_gravy,
                variant_id: "serp_crystallography",
                label: "SERp Crystallography Patch",
                rationale: format!(
                    "Reduces surface conformational entropy across loop {}..={} ({}) to promote crystal lattice contacts.",
                    patch.start_1based, patch.end_1based, patch.motif
                ),
                crop_span_1based: ctx.full_span,
                mutations_applied: serp_muts,
                predicted_delta_sap_8a: 0.0,
                remaining_exposed_free_cys: ctx.wt_exposed_cys,
                variant_residues: &serp_seq,
            }));
        }
    }
}

fn apply_pross_mutations_to_slice(
    raw_residues: &[Residue],
    muts: &[pvault_3d::ProssRescueMutationDto],
) -> (Vec<Residue>, Vec<String>, f32) {
    let mut seq = raw_residues.to_vec();
    let mut applied = Vec::with_capacity(muts.len());
    let mut delta_sap = 0.0f32;
    for m in muts {
        let idx0 = usize::from(m.position_1based.saturating_sub(1));
        if idx0 < seq.len()
            && let Some(tgt) = Residue::from_ascii(m.target_aa as u8)
        {
            seq[idx0] = tgt;
            applied.push(format!("{}{}{}", m.wt_aa, m.position_1based, m.target_aa));
            delta_sap += m.predicted_delta_sap_8a;
        }
    }
    (seq, applied, (delta_sap * 100.0).round() / 100.0)
}

struct VariantEntrySpec<'a> {
    header: &'a str,
    wt_gravy: f32,
    variant_id: &'a str,
    label: &'a str,
    rationale: String,
    crop_span_1based: [u16; 2],
    mutations_applied: Vec<String>,
    predicted_delta_sap_8a: f32,
    remaining_exposed_free_cys: usize,
    variant_residues: &'a [Residue],
}

fn build_synthesized_variant_entry(spec: VariantEntrySpec<'_>) -> SynthesizedConstructVariantDto {
    let bio = BiophysicsSummaryDto::from_residues(spec.variant_residues);
    let sequence: String = spec
        .variant_residues
        .iter()
        .map(|r| char::from(r.to_ascii_upper()))
        .collect();
    let mutation_count = u16::try_from(spec.mutations_applied.len()).unwrap_or(u16::MAX);
    let delta_gravy = ((bio.gravy - spec.wt_gravy) * 1000.0).round() / 1000.0;
    let fasta_snippet = format!(
        ">{}_{} span={}..={} muts={}\n{}",
        spec.header,
        spec.variant_id,
        spec.crop_span_1based[0],
        spec.crop_span_1based[1],
        if spec.mutations_applied.is_empty() {
            "none".to_owned()
        } else {
            spec.mutations_applied.join(",")
        },
        sequence
    );
    SynthesizedConstructVariantDto {
        variant_id: spec.variant_id.to_owned(),
        label: spec.label.to_owned(),
        rationale: spec.rationale,
        crop_span_1based: spec.crop_span_1based,
        mutations_applied: spec.mutations_applied,
        mutation_count,
        predicted_delta_sap_8a: spec.predicted_delta_sap_8a,
        mw_da: bio.mw_da,
        isoelectric_point: bio.pi,
        net_charge_ph74: bio.net_charge_ph74,
        gravy: bio.gravy,
        delta_gravy,
        remaining_exposed_free_cys: u8::try_from(spec.remaining_exposed_free_cys)
            .unwrap_or(u8::MAX),
        sequence,
        fasta_snippet,
    }
}
