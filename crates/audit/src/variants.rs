//! `RM-116` Synthesized Construct Variant Panel Compiler
//! (`pvault_query::service::audit::variants`).

#[cfg(test)]
use super::dto::ChainViabilityDto;
use super::dto::{ChainSurfaceAuditDto, SynthesizedConstructVariantDto};
use pvault_core::biophysics::{AaComposition, BiophysicsSummaryDto, SolubleCoreCropDto};
use pvault_core::types::{CentroidCol0, ConstructPos1, ConstructSpan1, Residue};
use pvault_query::reader::CladeConservationProfile;
use pvault_query::service::ConstructRescueReportDto;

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
    pub raw_termini: pvault_core::types::SequenceTermini,
    pub soluble_core_crop: &'a SolubleCoreCropDto,
    pub surface_audit: Option<&'a ChainSurfaceAuditDto>,
    pub construct_rescue: Option<&'a ConstructRescueReportDto>,
    pub clade_profile: Option<&'a CladeConservationProfile>,
    pub aligned_query_cols: Option<&'a [Option<CentroidCol0>]>,
    pub quaternary_interface_mask: &'a [bool],
    /// Non-metal biological cofactor pocket residues (`PV3DCOF1` / `pdb100`-propagated) protected
    /// from mutagenic rescue (`PROSS`/`cys_scrubbed`) without inflating monomeric
    /// `protected_interface_residues_count`.
    pub cofactor_pocket_mask: &'a [bool],
    /// When `false` (`ConstructAuditQuery.include_rescue == false`), only the non-mutating
    /// `wt_cropped_core` variant is emitted (`INV-WAVE5-OPTION-A-RESCUE-OPTIN-6`).
    pub include_mutagenic_rescue: bool,
    /// Number of non-titratable disulfide/metal-coordinated cysteines masked in the full-length
    /// construct (`INV-4`).
    pub raw_non_titratable_cys_masked: u16,
    /// Number of non-titratable disulfide/metal-coordinated cysteines masked strictly inside
    /// `soluble_core_crop.recommended_span` (`INV-4`).
    pub cropped_non_titratable_cys_masked: u16,
}

fn collect_gated_cys_scrub_candidates(
    ctx: &VariantSynthesisContext<'_>,
    surf: &ChainSurfaceAuditDto,
) -> Vec<ConstructPos1> {
    let mut ranked: Vec<(u8, f32, ConstructPos1)> = Vec::new();
    for cys in &surf.exposed_free_cysteines {
        if cys.hse_up > 6 {
            continue;
        }
        let idx0 = cys.residue_1based.to_0based().as_usize();
        if idx0 >= ctx.raw_residues.len() || ctx.raw_residues[idx0] != Residue::C {
            continue;
        }
        if ctx
            .quaternary_interface_mask
            .get(idx0)
            .copied()
            .unwrap_or(false)
            || ctx.cofactor_pocket_mask.get(idx0).copied().unwrap_or(false)
            || surf
                .metal_coordinated_residues
                .binary_search(&cys.residue_1based)
                .is_ok()
        {
            continue;
        }
        let (Some(prof), Some(cols)) = (ctx.clade_profile, ctx.aligned_query_cols) else {
            continue;
        };
        let Some(Some(c_pos)) = cols.get(idx0) else {
            continue;
        };
        let Some(col_stat) = prof.columns.get(c_pos.as_usize()) else {
            continue;
        };
        if col_stat.non_gap_count < 2 {
            continue;
        }
        let wt_cys_freq = col_stat.aa_frequencies[Residue::C.as_usize()];
        if wt_cys_freq >= 0.50 || col_stat.shannon_entropy_bits <= 1.20 {
            continue;
        }
        ranked.push((cys.hse_up, wt_cys_freq, cys.residue_1based));
    }
    ranked.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.total_cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    ranked.truncate(4);
    let mut positions: Vec<ConstructPos1> = ranked.into_iter().map(|(_, _, pos)| pos).collect();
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
        raw_termini: pvault_core::types::SequenceTermini::BOTH_INTACT,
        soluble_core_crop,
        surface_audit,
        construct_rescue,
        clade_profile: None,
        aligned_query_cols: None,
        quaternary_interface_mask: &[],
        cofactor_pocket_mask: &[],
        include_mutagenic_rescue: true,
        raw_non_titratable_cys_masked: 0,
        cropped_non_titratable_cys_masked: 0,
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
    let full_poly =
        pvault_core::types::PolypeptideSlice::with_termini(raw_residues, ctx.raw_termini);
    let wt_gravy = BiophysicsSummaryDto::from_polypeptide(full_poly).gravy;
    let full_end = u16::try_from(raw_residues.len()).unwrap_or(u16::MAX).max(1);
    let Some(full_span) = ConstructSpan1::from_raw_1based(1, full_end) else {
        return Vec::new();
    };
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
                raw_termini: ctx.raw_termini,
                wt_gravy,
                soluble_core_crop: ctx.soluble_core_crop,
                surface_audit: ctx.surface_audit,
                full_span,
                wt_exposed_cys,
                raw_non_titratable_cys_masked: ctx.raw_non_titratable_cys_masked,
                cropped_non_titratable_cys_masked: ctx.cropped_non_titratable_cys_masked,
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
    let Some(crop_span) = soluble_core_crop.recommended_span else {
        return;
    };
    if !soluble_core_crop.crop_applied
        || soluble_core_crop.contains_transmembrane_helix()
        || (crop_span.start_1based() == 1
            && usize::from(crop_span.end_1based()) >= raw_residues.len())
    {
        return;
    }
    let start0 = usize::from(crop_span.start_1based() - 1).min(raw_residues.len());
    let end0 = usize::from(crop_span.end_1based())
        .min(raw_residues.len())
        .max(start0);
    if end0 <= start0 {
        return;
    }
    let Some(variant_slice) =
        pvault_core::types::PolypeptideSlice::with_termini(raw_residues, ctx.raw_termini)
            .subslice(start0..end0)
    else {
        return;
    };
    let rem_cys = ctx.surface_audit.map_or(0usize, |s| {
        s.exposed_free_cysteines
            .iter()
            .filter(|c| crop_span.contains(c.residue_1based))
            .count()
    });
    panel.push(build_synthesized_variant_entry(VariantEntrySpec {
        header: ctx.header,
        wt_gravy,
        variant_id: "wt_cropped_core",
        label: "Soluble Core Crop",
        rationale: format!(
            "Truncates terminal signal/TM/disordered overhangs to soluble core {}..={}.",
            crop_span.start_1based(),
            crop_span.end_1based()
        ),
        crop_span,
        mutations_applied: Vec::new(),
        predicted_delta_sap_8a: 0.0,
        remaining_exposed_free_cys: rem_cys,
        non_titratable_cys_masked: ctx.cropped_non_titratable_cys_masked,
        variant_slice,
    }));
}

fn append_cys_scrubbed_variant(
    ctx: &VariantSynthesisContext<'_>,
    wt_gravy: f32,
    full_span: ConstructSpan1,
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
    for pos in chosen_positions {
        let idx0 = pos.to_0based().as_usize();
        if idx0 < mutated.len() && mutated[idx0] == Residue::C {
            mutated[idx0] = Residue::S;
            mut_labels.push(format!("C{}S", pos.get()));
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
        crop_span: full_span,
        mutations_applied: mut_labels,
        predicted_delta_sap_8a: 0.0,
        remaining_exposed_free_cys: rem_exposed,
        non_titratable_cys_masked: ctx.raw_non_titratable_cys_masked,
        variant_slice: pvault_core::types::PolypeptideSlice::with_termini(
            &mutated,
            ctx.raw_termini,
        ),
    }));
}

struct ProssSerpVariantCtx<'a> {
    header: &'a str,
    raw_residues: &'a [Residue],
    raw_termini: pvault_core::types::SequenceTermini,
    wt_gravy: f32,
    soluble_core_crop: &'a SolubleCoreCropDto,
    surface_audit: Option<&'a ChainSurfaceAuditDto>,
    full_span: ConstructSpan1,
    wt_exposed_cys: usize,
    raw_non_titratable_cys_masked: u16,
    cropped_non_titratable_cys_masked: u16,
}

fn count_remaining_exposed_cys_in_span(
    surface_audit: Option<&ChainSurfaceAuditDto>,
    span: ConstructSpan1,
    variant_seq: &[Residue],
) -> usize {
    let s1 = span.start_1based();
    surface_audit.map_or(0usize, |s| {
        s.exposed_free_cysteines
            .iter()
            .filter(|c| {
                span.contains(c.residue_1based)
                    && variant_seq
                        .get(usize::from(c.residue_1based.get() - s1))
                        .is_some_and(|&r| r == Residue::C)
            })
            .count()
    })
}

fn append_pross_and_serp_variants(
    ctx: &ProssSerpVariantCtx<'_>,
    rescue: &ConstructRescueReportDto,
    panel: &mut Vec<SynthesizedConstructVariantDto>,
) {
    if !rescue.pross_rescue_mutations.is_empty() {
        append_pross_variants(ctx, &rescue.pross_rescue_mutations, panel);
    }
    if let Some(patch) = rescue.serp_patches.first() {
        append_serp_variant(ctx, patch, panel);
    }
}

fn append_pross_variants(
    ctx: &ProssSerpVariantCtx<'_>,
    pross_mutations: &[pvault_3d::ProssRescueMutationDto],
    panel: &mut Vec<SynthesizedConstructVariantDto>,
) {
    let cons_slice = &pross_mutations[..pross_mutations.len().min(3)];
    let (cons_seq, cons_muts, cons_dsap) =
        apply_pross_mutations_in_span(ctx.raw_residues, cons_slice, ctx.full_span);
    if !cons_muts.is_empty() {
        panel.push(build_synthesized_variant_entry(VariantEntrySpec {
            header: ctx.header,
            wt_gravy: ctx.wt_gravy,
            variant_id: "pross_conservative",
            label: "PROSS Conservative (Top 3)",
            rationale:
                "Applies up to 3 highest-confidence surface solubilizing mutations reducing SAP-8Å."
                    .to_owned(),
            crop_span: ctx.full_span,
            mutations_applied: cons_muts,
            predicted_delta_sap_8a: cons_dsap,
            remaining_exposed_free_cys: count_remaining_exposed_cys_in_span(
                ctx.surface_audit,
                ctx.full_span,
                &cons_seq,
            ),
            non_titratable_cys_masked: ctx.raw_non_titratable_cys_masked,
            variant_slice: pvault_core::types::PolypeptideSlice::with_termini(
                &cons_seq,
                ctx.raw_termini,
            ),
        }));
    }

    if pross_mutations.len() >= 4 {
        let mut span = ctx.full_span;
        let mut agg_termini = ctx.raw_termini;
        let mut used_crop_span = false;
        let crop = ctx.soluble_core_crop;
        if crop.crop_applied
            && let Some(rec_span) = crop.recommended_span
        {
            let s0 = usize::from(rec_span.start_1based() - 1).min(ctx.raw_residues.len());
            let e0 = usize::from(rec_span.end_1based())
                .min(ctx.raw_residues.len())
                .max(s0);
            if e0 > s0 {
                span = rec_span;
                used_crop_span = true;
                agg_termini = pvault_core::types::PolypeptideSlice::with_termini(
                    ctx.raw_residues,
                    ctx.raw_termini,
                )
                .subslice(s0..e0)
                .map_or(agg_termini, |s| s.termini());
            }
        }
        // INV-D2-PROSS-COLLOIDAL-GUARD-6: when `pross_aggressive` uses a cropped span, re-verify
        // cumulative Bjellqvist colloidal charge/pI safety directly on the cropped wild-type slice
        // with `cropped_non_titratable_cys_masked` so removing a charged tail never introduces a
        // cropped-slice precipitation regression.
        let filtered_cropped_agg;
        let agg_slice: &[pvault_3d::ProssRescueMutationDto] = if used_crop_span {
            let s0 = usize::from(span.start_1based() - 1).min(ctx.raw_residues.len());
            let e0 = usize::from(span.end_1based())
                .min(ctx.raw_residues.len())
                .max(s0);
            let in_span: Vec<pvault_3d::ProssRescueMutationDto> = pross_mutations
                .iter()
                .filter(|m| span.contains(m.position_1based))
                .copied()
                .collect();
            filtered_cropped_agg = crate::surface_and_rescue::filter_pross_proposals_colloidal_safe(
                &ctx.raw_residues[s0..e0],
                ctx.cropped_non_titratable_cys_masked,
                &in_span,
                8,
            );
            &filtered_cropped_agg
        } else {
            &pross_mutations[..pross_mutations.len().min(8)]
        };
        let (agg_seq, agg_muts, agg_dsap) =
            apply_pross_mutations_in_span(ctx.raw_residues, agg_slice, span);
        if !agg_muts.is_empty() {
            let rem_cys = count_remaining_exposed_cys_in_span(ctx.surface_audit, span, &agg_seq);
            panel.push(build_synthesized_variant_entry(VariantEntrySpec {
                header: ctx.header,
                wt_gravy: ctx.wt_gravy,
                variant_id: "pross_aggressive",
                label: "PROSS Aggressive Solubilized",
                rationale:
                    "Applies up to 8 evolutionarily tolerated surface solubilizing mutations combined with soluble core boundaries."
                        .to_owned(),
                crop_span: span,
                mutations_applied: agg_muts,
                predicted_delta_sap_8a: agg_dsap,
                remaining_exposed_free_cys: rem_cys,
                non_titratable_cys_masked: if used_crop_span {
                    ctx.cropped_non_titratable_cys_masked
                } else {
                    ctx.raw_non_titratable_cys_masked
                },
                variant_slice: pvault_core::types::PolypeptideSlice::with_termini(
                    &agg_seq,
                    agg_termini,
                ),
            }));
        }
    }
}

fn append_serp_variant(
    ctx: &ProssSerpVariantCtx<'_>,
    patch: &pvault_3d::SerpPatchDto,
    panel: &mut Vec<SynthesizedConstructVariantDto>,
) {
    let mut serp_seq = ctx.raw_residues.to_vec();
    let mut serp_muts = Vec::new();
    for token in &patch.suggested_substitutions {
        let tok = token.trim();
        if tok.len() >= 3
            && let (Some(wt_b), Some(tgt_b)) = (tok.bytes().next(), tok.bytes().last())
            && let Ok(pos1) = tok[1..tok.len() - 1].parse::<u16>()
            && let Some(idx0) = pos1.checked_sub(1).map(usize::from)
            && let (Some(wt_res), Some(tgt_res)) =
                (Residue::from_ascii(wt_b), Residue::from_ascii(tgt_b))
            && idx0 < serp_seq.len()
            && serp_seq[idx0] == wt_res
            && tgt_res != wt_res
        {
            serp_seq[idx0] = tgt_res;
            serp_muts.push(format!("{}{pos1}{}", wt_res.to_char(), tgt_res.to_char()));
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
                patch.span.start_1based(),
                patch.span.end_1based(),
                patch.motif
            ),
            crop_span: ctx.full_span,
            mutations_applied: serp_muts,
            predicted_delta_sap_8a: 0.0,
            remaining_exposed_free_cys: if ctx.surface_audit.is_some() {
                count_remaining_exposed_cys_in_span(ctx.surface_audit, ctx.full_span, &serp_seq)
            } else {
                ctx.wt_exposed_cys
            },
            non_titratable_cys_masked: ctx.raw_non_titratable_cys_masked,
            variant_slice: pvault_core::types::PolypeptideSlice::with_termini(
                &serp_seq,
                ctx.raw_termini,
            ),
        }));
    }
}

fn apply_pross_mutations_in_span(
    raw_residues: &[Residue],
    muts: &[pvault_3d::ProssRescueMutationDto],
    span: ConstructSpan1,
) -> (Vec<Residue>, Vec<String>, f32) {
    if raw_residues.is_empty() {
        return (Vec::new(), Vec::new(), 0.0);
    }
    let s1 = span.start_1based();
    let e1 = span.end_1based();
    let s0 = usize::from(s1 - 1).min(raw_residues.len());
    let e0 = usize::from(e1).min(raw_residues.len()).max(s0);
    let mut seq = raw_residues[s0..e0].to_vec();
    let mut applied = Vec::with_capacity(muts.len());
    let mut delta_sap = 0.0f32;
    for m in muts {
        if !span.contains(m.position_1based) {
            continue;
        }
        let local_pos1 = m.position_1based.get() - s1 + 1;
        let local_idx0 = usize::from(local_pos1 - 1);
        let (Ok(wt_b), Ok(tgt_b)) = (u8::try_from(m.wt_aa), u8::try_from(m.target_aa)) else {
            continue;
        };
        if local_idx0 < seq.len()
            && let (Some(wt_res), Some(tgt_res)) =
                (Residue::from_ascii(wt_b), Residue::from_ascii(tgt_b))
            && seq[local_idx0] == wt_res
            && tgt_res != wt_res
        {
            seq[local_idx0] = tgt_res;
            applied.push(format!(
                "{}{local_pos1}{}",
                wt_res.to_char(),
                tgt_res.to_char()
            ));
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
    crop_span: ConstructSpan1,
    mutations_applied: Vec<String>,
    predicted_delta_sap_8a: f32,
    remaining_exposed_free_cys: usize,
    non_titratable_cys_masked: u16,
    variant_slice: pvault_core::types::PolypeptideSlice<'a>,
}

fn build_synthesized_variant_entry(spec: VariantEntrySpec<'_>) -> SynthesizedConstructVariantDto {
    let bio = BiophysicsSummaryDto::from_polypeptide(spec.variant_slice);
    let (masked_comp, _) = AaComposition::from_residues(spec.variant_slice.residues())
        .without_titratable_cys(spec.non_titratable_cys_masked);
    let isoelectric_point = (masked_comp.isoelectric_point() * 100.0).round() / 100.0;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "net charge at pH 7.40 bounded by |Z| <= MAX_AUDIT_RESIDUES fits in f32 with exact 2dp display rounding"
    )]
    let net_charge_ph74 = ((masked_comp.net_charge_at_ph_f64(7.40) as f32) * 100.0).round() / 100.0;
    let sequence: String = spec
        .variant_slice
        .residues()
        .iter()
        .map(|r| char::from(r.to_ascii_upper()))
        .collect();
    let mutation_count = u16::try_from(spec.mutations_applied.len()).unwrap_or(u16::MAX);
    let delta_gravy = ((bio.gravy - spec.wt_gravy) * 1000.0).round() / 1000.0;
    let fasta_snippet = format!(
        ">{}_{} span={}..={} muts={}\n{}",
        spec.header,
        spec.variant_id,
        spec.crop_span.start_1based(),
        spec.crop_span.end_1based(),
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
        crop_span: spec.crop_span,
        mutations_applied: spec.mutations_applied,
        mutation_count,
        predicted_delta_sap_8a: spec.predicted_delta_sap_8a,
        mw_da: bio.mw_da,
        isoelectric_point,
        net_charge_ph74,
        gravy: bio.gravy,
        delta_gravy,
        remaining_exposed_free_cys: u8::try_from(spec.remaining_exposed_free_cys)
            .unwrap_or(u8::MAX),
        sequence,
        fasta_snippet,
    }
}
