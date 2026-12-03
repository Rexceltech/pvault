//! `RM-116` Synthesized Construct Variant Panel Compiler
//! (`pvault_query::service::audit::variants`).

use super::chain_eval::{CropDecision, IgBiologyClass};
use super::crop_3d::{crop_decision_variant_span, resolve_intent_crop_decision};
#[cfg(test)]
use super::dto::ChainViabilityDto;
use super::dto::{
    ChainSurfaceAuditDto, SynthesizedConstructVariantDto, SynthesizedVariantKind,
    VariantMutationDto,
};
use super::surface_and_rescue::PutativeConservedDisulfidePair;
use pvault_core::biophysics::{
    AaComposition, BiophysicsSummaryDto, BufferZoneVerdict, ConstructCompartmentIntent,
    SolubleCoreCropDto, classify_buffer_zone_ph74,
};
use pvault_core::types::{
    CentroidCol0, Construct, ConstructPos0, ConstructPos1, ConstructSpan1, CroppedPos0,
    FrameMaskRef, Residue, SequenceTermini,
};
use pvault_query::reader::CladeConservationProfile;
use pvault_query::service::ConstructRescueReportDto;

#[cfg(test)]
pub(super) fn synthesize_chain_variant_panel(
    raw_residues: &[Residue],
    chain: &ChainViabilityDto,
) -> Vec<SynthesizedConstructVariantDto> {
    let Some(crop) = chain.soluble_core_crop.as_ref() else {
        return Vec::new();
    };
    synthesize_variant_panel_from_components(
        &chain.header,
        raw_residues,
        crop,
        chain.surface_audit.as_ref(),
        chain.construct_rescue.as_ref(),
    )
}

/// Shared borrowed context for conservation-, metal-, and interface-gated construct variant
/// synthesis (`INV-WAVE3-MUTABILITY-GATE-2`, `INV-SEAM-6`).
pub struct VariantSynthesisContext<'a> {
    pub header: &'a str,
    pub raw_residues: &'a [Residue],
    pub raw_termini: SequenceTermini,
    pub intent: ConstructCompartmentIntent,
    pub soluble_core_crop: &'a SolubleCoreCropDto,
    /// Single-source pre-resolved [`CropDecision`] shared with diagnostics (`INV-SEAM-6`).
    pub crop_decision: &'a CropDecision,
    pub surface_audit: Option<&'a ChainSurfaceAuditDto>,
    pub construct_rescue: Option<&'a ConstructRescueReportDto>,
    pub clade_profile: Option<&'a CladeConservationProfile>,
    pub aligned_query_cols: Option<&'a [Option<CentroidCol0>]>,
    pub quaternary_interface_mask: FrameMaskRef<'a, Construct>,
    /// Non-metal biological cofactor pocket residues (`PV3DCOF1` / `pdb100`-propagated) protected
    /// from mutagenic rescue (`PROSS`/`cys_scrubbed`) without inflating monomeric
    /// `protected_interface_residues_count`.
    pub cofactor_pocket_mask: FrameMaskRef<'a, Construct>,
    /// When `false` (`ConstructAuditQuery.include_rescue == false`), only the non-mutating
    /// `wt_cropped_core` variant is emitted (`INV-WAVE5-OPTION-A-RESCUE-OPTIN-6`).
    pub include_mutagenic_rescue: bool,
    /// Number of non-titratable disulfide/metal-coordinated cysteines masked in the full-length
    /// construct (`INV-4`).
    pub raw_non_titratable_cys_masked: u16,
    /// Number of non-titratable disulfide/metal-coordinated cysteines masked strictly inside
    /// `soluble_core_crop.recommended_span` (`INV-4`).
    pub cropped_non_titratable_cys_masked: u16,
    /// Authoritative uncropped chain baseline buffer verdict (`cropped_buffer_audit.or(buffer_audit)`)
    /// keeping `coherence.rs` Rule 5 in exact lockstep whenever `wt_cropped_core` is omitted.
    pub authoritative_baseline_verdict: Option<BufferZoneVerdict>,
    /// Post-cleavage mature span when N- or C-terminal proteolytic/signal-peptide cleavage
    /// occurred, enabling lockstep precursor + mature colloidal protection on uncropped chains.
    pub cleaved_mature_span: Option<ConstructSpan1>,
}

/// Resolved variant composition frame derived once from [`crate::chain_eval::CropDecision`]
/// (`INV-W4B-VARIANT-COMPOSE-2`, `INV-SEAM-6`).
///
/// - `span` is the cloneable variant sequence span (`1..=rec_end` when `preserves_native_sp` is
///   `true`, otherwise `rec_span` or `full_span`).
/// - `mature_biophys_span` is the mature biological core span strictly excluding any retained
///   native N-terminal signal peptide (`1..=sp_end`), governing candidate mutation filtering and
///   cropped-core Bjellqvist colloidal stability re-verification.
#[derive(Copy, Clone, Debug)]
struct VariantBaseSpan {
    span: ConstructSpan1,
    mature_biophys_span: ConstructSpan1,
    is_cropped: bool,
    preserves_native_sp: bool,
    termini: SequenceTermini,
    non_titratable_cys_masked: u16,
}

impl VariantBaseSpan {
    fn resolve(
        ctx: &VariantSynthesisContext<'_>,
        full_span: ConstructSpan1,
        full_poly: pvault_core::types::PolypeptideSlice<'_>,
    ) -> Self {
        let decision = ctx.crop_decision;
        let raw_len = ctx.raw_residues.len();
        if let Some(variant_span) = crop_decision_variant_span(decision)
            && let CropDecision::Recommended {
                span: mature_span,
                preserve_native_sp_in_variant,
                ..
            } = *decision
        {
            let is_trimmed =
                variant_span.start_1based() > 1 || usize::from(variant_span.end_1based()) < raw_len;
            let s0 = usize::from(variant_span.start_1based() - 1).min(raw_len);
            let e0 = usize::from(variant_span.end_1based()).min(raw_len).max(s0);
            if is_trimmed
                && e0 > s0
                && let Some(sub) = full_poly.subslice(s0..e0)
            {
                let mature_biophys_span = ctx
                    .cleaved_mature_span
                    .and_then(|ms| intersect_construct_spans(mature_span, ms))
                    .unwrap_or(mature_span);
                return Self {
                    span: variant_span,
                    mature_biophys_span,
                    is_cropped: true,
                    preserves_native_sp: preserve_native_sp_in_variant,
                    termini: sub.termini(),
                    non_titratable_cys_masked: ctx.cropped_non_titratable_cys_masked,
                };
            }
        }
        let mature_biophys_span = ctx
            .cleaved_mature_span
            .and_then(|ms| intersect_construct_spans(full_span, ms))
            .unwrap_or(full_span);
        Self {
            span: full_span,
            mature_biophys_span,
            is_cropped: false,
            preserves_native_sp: false,
            termini: ctx.raw_termini,
            non_titratable_cys_masked: ctx.raw_non_titratable_cys_masked,
        }
    }

    #[inline]
    fn slice_range_0based(span: ConstructSpan1, raw_len: usize) -> (usize, usize) {
        let s0 = usize::from(span.start_1based() - 1).min(raw_len);
        let e0 = usize::from(span.end_1based()).min(raw_len).max(s0);
        (s0, e0)
    }

    /// Converts an expressed-construct 1-based position inside `span` into a typed 0-based
    /// [`CroppedPos0`] index into the cropped variant sequence slice (`INV-SEAM-6`).
    #[inline]
    fn to_cropped_pos0(span: ConstructSpan1, expressed_pos: ConstructPos1) -> Option<CroppedPos0> {
        let rel0 = expressed_pos.get().checked_sub(span.start_1based())?;
        CroppedPos0::try_from_usize(usize::from(rel0))
    }
}

#[inline]
fn intersect_construct_spans(a: ConstructSpan1, b: ConstructSpan1) -> Option<ConstructSpan1> {
    a.intersect(b)
}

#[inline]
fn masked_pi_and_net_charge_ph74(
    residues: &[Residue],
    non_titratable_cys_masked: u16,
) -> (f32, f32) {
    AaComposition::from_residues(residues).masked_ph74_pi_and_charge(non_titratable_cys_masked)
}

#[inline]
fn classify_masked_slice_buffer_zone(
    residues: &[Residue],
    non_titratable_cys_masked: u16,
) -> BufferZoneVerdict {
    let (pi, _) = masked_pi_and_net_charge_ph74(residues, non_titratable_cys_masked);
    classify_buffer_zone_ph74(pi)
}

/// Unified post-synthesis Rule 5 + mature-frame `BufferZoneVerdict::IsoelectricCrash` gate.
#[derive(Copy, Clone, Debug)]
struct VariantColloidalGate {
    base: VariantBaseSpan,
    enforce_mature_non_crash: bool,
}

impl VariantColloidalGate {
    fn resolve(ctx: &VariantSynthesisContext<'_>, base: VariantBaseSpan) -> Self {
        let (mat_s0, mat_e0) =
            VariantBaseSpan::slice_range_0based(base.mature_biophys_span, ctx.raw_residues.len());
        let mature_verdict = classify_masked_slice_buffer_zone(
            &ctx.raw_residues[mat_s0..mat_e0],
            base.non_titratable_cys_masked,
        );
        let enforce_mature_non_crash = if base.is_cropped {
            mature_verdict != BufferZoneVerdict::IsoelectricCrash
        } else {
            mature_verdict != BufferZoneVerdict::IsoelectricCrash
                || ctx
                    .authoritative_baseline_verdict
                    .is_some_and(|v| v != BufferZoneVerdict::IsoelectricCrash)
        };
        Self {
            base,
            enforce_mature_non_crash,
        }
    }

    /// Returns `true` iff `isoelectric_point` does not induce a pH 7.40
    /// `BufferZoneVerdict::IsoelectricCrash` on the mature biological core frame
    /// (`base.mature_biophys_span`, matching `coherence.rs` Rule 5 and Oracle #20 lockstep).
    #[inline]
    fn accepts_isoelectric_point(&self, isoelectric_point: f32) -> bool {
        !(self.enforce_mature_non_crash
            && classify_buffer_zone_ph74(isoelectric_point) == BufferZoneVerdict::IsoelectricCrash)
    }
}

/// Internal biological cysteine-protection context excluding native `FullIgHeavy` core-hinge
/// `C-x(2)-C` disulfides (`INV-HINGE-CYS-SCRUB-EXCLUSION-3`), `RW-1` universal monomeric secreted
/// protected cysteines (low-pLDDT `< 70` loop, `PF07654`/`C1-set` Ig-constant + tail, `CPPCP`
/// hinge), and putative conserved disulfides on lower-resolution/homolog templates
/// (`INV-3D-PUTATIVE-CONSERVED-DISULFIDE-LOWRES-2`) from mutagenic `cys_scrubbed` variants.
#[derive(Copy, Clone, Debug, Default)]
pub(crate) struct VariantProtectedCys<'a> {
    pub(crate) ig_class: IgBiologyClass,
    pub(crate) putative_lowres_conserved_disulfides: &'a [PutativeConservedDisulfidePair],
    /// Sorted 1-based expressed positions protected under the universal secreted-monomer Cys
    /// invariant (`RW-1`: monomeric low-pLDDT `< 70` loop, Ig-constant `PF07654` + tail, or `IgG`
    /// hinge `CPPCP`, across both `SingleCopy` and `MultiCopy`).
    pub(crate) monomeric_secreted_protected_cys: &'a [ConstructPos1],
}

fn collect_gated_cys_scrub_candidates(
    ctx: &VariantSynthesisContext<'_>,
    surf: &ChainSurfaceAuditDto,
    allowed_span: ConstructSpan1,
    protected_cys: VariantProtectedCys<'_>,
) -> Vec<ConstructPos1> {
    let mut ranked: Vec<(u8, f32, ConstructPos1)> = Vec::new();
    for cys in &surf.exposed_free_cysteines {
        if cys.hse_up > 6 || !allowed_span.contains(cys.residue_1based) {
            continue;
        }
        let pos0: ConstructPos0 = cys.residue_1based.to_0based();
        let idx0 = pos0.as_usize();
        if idx0 >= ctx.raw_residues.len() || ctx.raw_residues[idx0] != Residue::C {
            continue;
        }
        if ctx.quaternary_interface_mask.get(pos0)
            || ctx.cofactor_pocket_mask.get(pos0)
            || surf
                .metal_coordinated_residues
                .binary_search(&cys.residue_1based)
                .is_ok()
            || (protected_cys.ig_class.is_full_ig_heavy()
                && crate::linkers_orthologs::is_igg_core_hinge_cys(
                    ctx.raw_residues,
                    cys.residue_1based,
                ))
            || protected_cys
                .monomeric_secreted_protected_cys
                .binary_search(&cys.residue_1based)
                .is_ok()
            || protected_cys
                .putative_lowres_conserved_disulfides
                .iter()
                .any(|pair| pair.contains(cys.residue_1based))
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
    let decision = resolve_intent_crop_decision(
        soluble_core_crop,
        ConstructCompartmentIntent::Cytosolic,
        None,
        None,
    );
    synthesize_variant_panel_with_context(&VariantSynthesisContext {
        header,
        raw_residues,
        raw_termini: SequenceTermini::BOTH_INTACT,
        intent: ConstructCompartmentIntent::Cytosolic,
        soluble_core_crop,
        crop_decision: &decision,
        surface_audit,
        construct_rescue,
        clade_profile: None,
        aligned_query_cols: None,
        quaternary_interface_mask: FrameMaskRef::empty(),
        cofactor_pocket_mask: FrameMaskRef::empty(),
        include_mutagenic_rescue: true,
        raw_non_titratable_cys_masked: 0,
        cropped_non_titratable_cys_masked: 0,
        authoritative_baseline_verdict: None,
        cleaved_mature_span: None,
    })
}

/// Synthesizes up to 5 actionable construct variants (`wt_cropped_core`, `cys_scrubbed`,
/// `pross_conservative`, `pross_aggressive`, `serp_crystallography`) enforcing clade conservation,
/// 3D metal coordination, quaternary interface mutability gates (`INV-WAVE3-MUTABILITY-GATE-2`),
/// intent-safe [`crate::chain_eval::CropDecision`] boundaries, and cropped-core rescue composition
/// (`INV-W4B-VARIANT-COMPOSE-2`).
#[must_use]
pub fn synthesize_variant_panel_with_context(
    ctx: &VariantSynthesisContext<'_>,
) -> Vec<SynthesizedConstructVariantDto> {
    synthesize_variant_panel_with_protected_cys(ctx, VariantProtectedCys::default())
}

/// Internal entry point honoring [`VariantProtectedCys`] (native `IgG` core-hinge cysteines and
/// low-resolution putative conserved disulfide pairs; `INV-HINGE-CYS-SCRUB-EXCLUSION-3`,
/// `INV-3D-PUTATIVE-CONSERVED-DISULFIDE-LOWRES-2`).
#[must_use]
pub(crate) fn synthesize_variant_panel_with_protected_cys(
    ctx: &VariantSynthesisContext<'_>,
    protected_cys: VariantProtectedCys<'_>,
) -> Vec<SynthesizedConstructVariantDto> {
    let raw_residues = ctx.raw_residues;
    if raw_residues.is_empty() {
        return Vec::new();
    }
    let full_poly =
        pvault_core::types::PolypeptideSlice::with_termini(raw_residues, ctx.raw_termini);
    let full_end = u16::try_from(raw_residues.len()).unwrap_or(u16::MAX).max(1);
    let Some(full_span) = ConstructSpan1::from_raw_1based(1, full_end) else {
        return Vec::new();
    };
    let wt_mature_span = ctx
        .cleaved_mature_span
        .and_then(|ms| intersect_construct_spans(full_span, ms))
        .unwrap_or(full_span);
    let (wt_s0, wt_e0) = VariantBaseSpan::slice_range_0based(wt_mature_span, raw_residues.len());
    let wt_mature_poly = (wt_e0 > wt_s0)
        .then(|| full_poly.subslice(wt_s0..wt_e0))
        .flatten()
        .unwrap_or(full_poly);
    let wt_gravy = BiophysicsSummaryDto::from_polypeptide(wt_mature_poly).gravy;
    let wt_avg_mass_da =
        pvault_core::biophysics::ElementalFormula::from_residues(wt_mature_poly.residues())
            .map(pvault_core::biophysics::ElementalFormula::average_mass_da);
    let wt_baseline = WtBaselineMetrics {
        gravy: wt_gravy,
        avg_mass_da: wt_avg_mass_da,
    };
    let base = VariantBaseSpan::resolve(ctx, full_span, full_poly);
    let colloidal_gate = VariantColloidalGate::resolve(ctx, base);
    let mut panel = Vec::with_capacity(5);

    append_cropped_core_variant(ctx, base, wt_baseline, &mut panel);
    if !ctx.include_mutagenic_rescue {
        return panel;
    }
    append_cys_scrubbed_variant(ctx, colloidal_gate, wt_baseline, protected_cys, &mut panel);

    if let Some(rescue) = ctx.construct_rescue {
        append_pross_and_serp_variants(
            &ProssSerpVariantCtx {
                raw_residues,
                wt_baseline,
                surface_audit: ctx.surface_audit,
                base,
                colloidal_gate,
            },
            rescue,
            &mut panel,
        );
    }

    panel
}

fn append_cropped_core_variant(
    ctx: &VariantSynthesisContext<'_>,
    base: VariantBaseSpan,
    wt_baseline: WtBaselineMetrics,
    panel: &mut Vec<SynthesizedConstructVariantDto>,
) {
    if !base.is_cropped {
        return;
    }
    let raw_residues = ctx.raw_residues;
    let (start0, end0) = VariantBaseSpan::slice_range_0based(base.span, raw_residues.len());
    if end0 <= start0 {
        return;
    }
    let variant_slice = pvault_core::types::PolypeptideSlice::with_termini(
        &raw_residues[start0..end0],
        base.termini,
    );
    let rem_cys = ctx.surface_audit.map_or(0usize, |s| {
        s.exposed_free_cysteines
            .iter()
            .filter(|c| base.mature_biophys_span.contains(c.residue_1based))
            .count()
    });
    let retains_membrane_tm = ctx.intent == ConstructCompartmentIntent::Membrane
        && ctx.soluble_core_crop.contains_transmembrane_helix();
    let rationale = if retains_membrane_tm && base.preserves_native_sp {
        let sp_end = ctx
            .soluble_core_crop
            .signal_peptide_cleavage_pos
            .map_or(0, ConstructPos1::get);
        format!(
            "Retains native N-terminal signal peptide (1..={sp_end}) and transmembrane helix/helices while truncating disordered terminal tail(s) to cloneable membrane core {}..={} (mature core {}..={}).",
            base.span.start_1based(),
            base.span.end_1based(),
            base.mature_biophys_span.start_1based(),
            base.mature_biophys_span.end_1based(),
        )
    } else if retains_membrane_tm {
        format!(
            "Truncates disordered terminal tail(s) to structured membrane core {}..={} while keeping transmembrane helices intact.",
            base.span.start_1based(),
            base.span.end_1based()
        )
    } else if base.preserves_native_sp {
        let sp_end = ctx
            .soluble_core_crop
            .signal_peptide_cleavage_pos
            .map_or(0, ConstructPos1::get);
        format!(
            "Retains native N-terminal signal peptide (1..={sp_end}) for translocation while truncating C-terminal TM/disordered overhang to cloneable span {}..={} (mature core {}..={}).",
            base.span.start_1based(),
            base.span.end_1based(),
            base.mature_biophys_span.start_1based(),
            base.mature_biophys_span.end_1based(),
        )
    } else {
        format!(
            "Truncates terminal signal/TM/disordered overhangs to soluble core {}..={}.",
            base.span.start_1based(),
            base.span.end_1based()
        )
    };
    if let Some(entry) = try_build_synthesized_variant_entry(VariantEntrySpec {
        wt_baseline,
        variant_id: SynthesizedVariantKind::WtCroppedCore,
        label: if retains_membrane_tm {
            "Membrane Core Crop"
        } else {
            "Soluble Core Crop"
        },
        rationale,
        crop_span: base.span,
        mature_biophys_span: base.mature_biophys_span,
        mutations_applied: Vec::new(),
        predicted_delta_sap_8a: 0.0,
        remaining_exposed_free_cys: rem_cys,
        non_titratable_cys_masked: base.non_titratable_cys_masked,
        variant_slice,
        colloidal_gate: None,
    }) {
        panel.push(entry);
    }
}

fn append_cys_scrubbed_variant(
    ctx: &VariantSynthesisContext<'_>,
    colloidal_gate: VariantColloidalGate,
    wt_baseline: WtBaselineMetrics,
    protected_cys: VariantProtectedCys<'_>,
    panel: &mut Vec<SynthesizedConstructVariantDto>,
) {
    // AUDIT-KI-01: Never emit automated free-Cys scrubbing mutations under Membrane intent
    // (matching `RescueEligibility::AbstainedMembraneIntent` and protecting native extracellular
    // disulfides on reduced/mutant integral membrane templates).
    if ctx.intent == ConstructCompartmentIntent::Membrane {
        return;
    }
    let base = colloidal_gate.base;
    let Some(surf) = ctx.surface_audit else {
        return;
    };
    if surf.exposed_free_cysteines.is_empty() {
        return;
    }
    let chosen_positions =
        collect_gated_cys_scrub_candidates(ctx, surf, base.mature_biophys_span, protected_cys);
    if chosen_positions.is_empty() {
        return;
    }
    let (s0, e0) = VariantBaseSpan::slice_range_0based(base.span, ctx.raw_residues.len());
    let mut mutated = ctx.raw_residues[s0..e0].to_vec();
    let mut muts = Vec::with_capacity(chosen_positions.len());
    for expressed_pos in chosen_positions {
        let Some(cropped_pos0) = VariantBaseSpan::to_cropped_pos0(base.span, expressed_pos) else {
            continue;
        };
        let local_idx0 = cropped_pos0.as_usize();
        if local_idx0 < mutated.len() && mutated[local_idx0] == Residue::C {
            mutated[local_idx0] = Residue::S;
            muts.push(VariantMutationDto {
                expressed_pos,
                wt: Residue::C,
                alt: Residue::S,
            });
        }
    }
    if muts.is_empty() {
        return;
    }
    let rem_exposed = count_remaining_exposed_cys_in_span(
        ctx.surface_audit,
        base.span,
        base.mature_biophys_span,
        &mutated,
    );
    let span_suffix = if base.is_cropped {
        format!(
            " Composed onto recommended core boundaries {}..={}.",
            base.span.start_1based(),
            base.span.end_1based()
        )
    } else {
        String::new()
    };
    if let Some(entry) = try_build_synthesized_variant_entry(VariantEntrySpec {
        wt_baseline,
        variant_id: SynthesizedVariantKind::CysScrubbed,
        label: "Free-Cys Scrubbed",
        rationale: format!(
            "Replaces {} hyper-exposed unconserved unpaired Cys (HSE-up <= 6, Cys freq < 50%, cap 4) with isosteric Ser while preserving conserved/interface/metal/disulfide Cys.{span_suffix}",
            muts.len()
        ),
        crop_span: base.span,
        mature_biophys_span: base.mature_biophys_span,
        mutations_applied: muts,
        predicted_delta_sap_8a: 0.0,
        remaining_exposed_free_cys: rem_exposed,
        non_titratable_cys_masked: base.non_titratable_cys_masked,
        variant_slice: pvault_core::types::PolypeptideSlice::with_termini(&mutated, base.termini),
        colloidal_gate: Some(colloidal_gate),
    }) {
        panel.push(entry);
    }
}

struct ProssSerpVariantCtx<'a> {
    raw_residues: &'a [Residue],
    wt_baseline: WtBaselineMetrics,
    surface_audit: Option<&'a ChainSurfaceAuditDto>,
    base: VariantBaseSpan,
    colloidal_gate: VariantColloidalGate,
}

fn count_remaining_exposed_cys_in_span(
    surface_audit: Option<&ChainSurfaceAuditDto>,
    variant_span: ConstructSpan1,
    mature_span: ConstructSpan1,
    variant_seq: &[Residue],
) -> usize {
    let s1 = variant_span.start_1based();
    surface_audit.map_or(0usize, |s| {
        s.exposed_free_cysteines
            .iter()
            .filter(|c| {
                mature_span.contains(c.residue_1based)
                    && variant_span.contains(c.residue_1based)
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
    if !rescue.serp_patches.is_empty() {
        append_serp_variant(ctx, &rescue.serp_patches, panel);
    }
}

fn build_gated_pross_variant(
    ctx: &ProssSerpVariantCtx<'_>,
    filtered_muts: &[pvault_3d::ProssRescueMutationDto],
    variant_id: SynthesizedVariantKind,
    label: &'static str,
    rationale: &str,
    skip_if_same_as: Option<&[VariantMutationDto]>,
) -> Option<(SynthesizedConstructVariantDto, Vec<VariantMutationDto>)> {
    let base = ctx.base;
    let (seq, muts, dsap) =
        apply_pross_mutations_in_span(ctx.raw_residues, filtered_muts, base.span);
    if muts.is_empty() || skip_if_same_as.is_some_and(|prev| prev == muts.as_slice()) {
        return None;
    }
    let entry = try_build_synthesized_variant_entry(VariantEntrySpec {
        wt_baseline: ctx.wt_baseline,
        variant_id,
        label,
        rationale: rationale.to_owned(),
        crop_span: base.span,
        mature_biophys_span: base.mature_biophys_span,
        mutations_applied: muts.clone(),
        predicted_delta_sap_8a: dsap,
        remaining_exposed_free_cys: count_remaining_exposed_cys_in_span(
            ctx.surface_audit,
            base.span,
            base.mature_biophys_span,
            &seq,
        ),
        non_titratable_cys_masked: base.non_titratable_cys_masked,
        variant_slice: pvault_core::types::PolypeptideSlice::with_termini(&seq, base.termini),
        colloidal_gate: Some(ctx.colloidal_gate),
    })?;
    Some((entry, muts))
}

fn append_pross_variants(
    ctx: &ProssSerpVariantCtx<'_>,
    pross_mutations: &[pvault_3d::ProssRescueMutationDto],
    panel: &mut Vec<SynthesizedConstructVariantDto>,
) {
    let base = ctx.base;
    let in_core: Vec<pvault_3d::ProssRescueMutationDto> = pross_mutations
        .iter()
        .filter(|m| base.mature_biophys_span.contains(m.position_1based))
        .copied()
        .collect();
    if in_core.is_empty() {
        return;
    }
    let (mat_s0, mat_e0) =
        VariantBaseSpan::slice_range_0based(base.mature_biophys_span, ctx.raw_residues.len());
    let mature_frame = crate::rescue::ColloidalSliceFrame::at(
        &ctx.raw_residues[mat_s0..mat_e0],
        base.mature_biophys_span.start_1based(),
    );
    // Greedy prefix-monotonic colloidal filter runs ONCE (cap 8 when >= 4 in-core candidates);
    // conservative slices the exact first `..min(3)` prefix (`INV-LANE2-5`).
    let filter_cap = if in_core.len() >= 4 { 8 } else { 3 };
    let filtered = crate::rescue::filter_pross_proposals_colloidal_safe_in_frame(
        mature_frame,
        base.non_titratable_cys_masked,
        &in_core,
        filter_cap,
    );
    let cons_filtered = &filtered[..filtered.len().min(3)];
    let cons_rationale = if base.is_cropped {
        "Applies up to 3 highest-confidence surface solubilizing mutations reducing SAP-8Å combined with recommended core boundaries."
    } else {
        "Applies up to 3 highest-confidence surface solubilizing mutations reducing SAP-8Å."
    };
    let emitted_cons_muts = build_gated_pross_variant(
        ctx,
        cons_filtered,
        SynthesizedVariantKind::ProssConservative,
        "PROSS Conservative (Top 3)",
        cons_rationale,
        None,
    )
    .map(|(entry, muts)| {
        panel.push(entry);
        muts
    });

    if in_core.len() >= 4 {
        // INV-W4B-VARIANT-COMPOSE-2 / INV-5.1: omit `pross_aggressive` if post-crop /
        // colloidal-guard filtering collapses it to the exact same mutation set as
        // `pross_conservative`.
        if let Some((entry, _)) = build_gated_pross_variant(
            ctx,
            &filtered,
            SynthesizedVariantKind::ProssAggressive,
            "PROSS Aggressive Solubilized",
            "Applies up to 8 evolutionarily tolerated surface solubilizing mutations combined with soluble core boundaries.",
            emitted_cons_muts.as_deref(),
        ) {
            panel.push(entry);
        }
    }
}

/// Validates two-regime Trevino–Derewenda (2007) compliance (`INV-S3A-TREVINO-3`, lockstep with
/// `coherence.rs` Rule 12 `SerpVariantIgnoresTrevinoGuard`) against already-parsed substitutions:
/// - Fails closed on empty substitutions, non-finite `mean_sap_8a`, or hydrophobic windows
///   (`mean_sap_8a >= 0.65`) lacking `trevino_solubility_guarded == true`.
/// - Under the guarded regime (`mean_sap_8a >= 0.65 || trevino_solubility_guarded`), forbids any
///   `E -> *` mutation or `K/Q -> A` substitution (permitting polar `K -> S` / `Q -> T`).
/// - Under the hydrophilic unguarded regime (`mean_sap_8a < 0.65 && !trevino_solubility_guarded`),
///   permits canonical Derewenda `K/E/Q -> A` substitutions.
fn is_parsed_serp_patch_trevino_compliant(
    patch: &pvault_3d::SerpPatchDto,
    parsed_subs: &[(Residue, ConstructPos1, Residue)],
) -> bool {
    if parsed_subs.is_empty() || !patch.mean_sap_8a.is_finite() {
        return false;
    }
    let window_hydrophobic = patch.mean_sap_8a >= pvault_3d::SERP_TREVINO_GUARD_MEAN_SAP_THRESHOLD;
    if window_hydrophobic && !patch.trevino_solubility_guarded {
        return false;
    }
    let guarded_regime = window_hydrophobic || patch.trevino_solubility_guarded;
    !guarded_regime
        || parsed_subs
            .iter()
            .all(|&(wt, _, alt)| !pvault_3d::is_trevino_forbidden_mutation(wt, alt))
}

#[cfg(test)]
fn is_serp_patch_trevino_compliant(patch: &pvault_3d::SerpPatchDto) -> bool {
    let Some(parsed) = patch
        .parse_substitutions()
        .collect::<Option<Vec<(Residue, ConstructPos1, Residue)>>>()
    else {
        return false;
    };
    is_parsed_serp_patch_trevino_compliant(patch, &parsed)
}

struct ParsedSerpCandidate<'a> {
    patch: &'a pvault_3d::SerpPatchDto,
    subs: Vec<(Residue, ConstructPos1, Residue)>,
}

fn append_serp_variant(
    ctx: &ProssSerpVariantCtx<'_>,
    patches: &[pvault_3d::SerpPatchDto],
    panel: &mut Vec<SynthesizedConstructVariantDto>,
) {
    let base = ctx.base;
    // Parse each patch's substitutions ONCE and reuse across span, Trevino, colloidal, and apply passes.
    let mut parsed_candidates: Vec<ParsedSerpCandidate<'_>> = Vec::with_capacity(patches.len());
    for patch in patches {
        let Some(subs) = patch
            .parse_substitutions()
            .collect::<Option<Vec<(Residue, ConstructPos1, Residue)>>>()
        else {
            continue;
        };
        if subs.is_empty()
            || !subs
                .iter()
                .all(|&(_, pos, _)| base.mature_biophys_span.contains(pos))
            || !is_parsed_serp_patch_trevino_compliant(patch, &subs)
        {
            continue;
        }
        parsed_candidates.push(ParsedSerpCandidate { patch, subs });
    }
    if parsed_candidates.is_empty() {
        return;
    }
    let (s0, e0) = VariantBaseSpan::slice_range_0based(base.span, ctx.raw_residues.len());
    let (mat_s0, mat_e0) =
        VariantBaseSpan::slice_range_0based(base.mature_biophys_span, ctx.raw_residues.len());
    let mature_frame = crate::rescue::ColloidalSliceFrame::at(
        &ctx.raw_residues[mat_s0..mat_e0],
        base.mature_biophys_span.start_1based(),
    );
    let candidate_slices: Vec<&[(Residue, ConstructPos1, Residue)]> = parsed_candidates
        .iter()
        .map(|cand| cand.subs.as_slice())
        .collect();
    let Some(chosen_idx) = crate::rescue::select_first_colloidal_safe_preparsed_serp_patch(
        mature_frame,
        base.non_titratable_cys_masked,
        &candidate_slices,
    ) else {
        return;
    };
    let chosen = &parsed_candidates[chosen_idx];
    let chosen_patch = chosen.patch;
    let chosen_subs = &chosen.subs;

    let mut serp_seq = ctx.raw_residues[s0..e0].to_vec();
    let mut serp_muts = Vec::with_capacity(chosen_subs.len());
    for &(wt_res, expressed_pos, tgt_res) in chosen_subs {
        let Some(cropped_pos0) = VariantBaseSpan::to_cropped_pos0(base.span, expressed_pos) else {
            continue;
        };
        let local_idx0 = cropped_pos0.as_usize();
        if local_idx0 < serp_seq.len() && serp_seq[local_idx0] == wt_res {
            serp_seq[local_idx0] = tgt_res;
            serp_muts.push(VariantMutationDto {
                expressed_pos,
                wt: wt_res,
                alt: tgt_res,
            });
        }
    }
    if !serp_muts.is_empty()
        && let Some(entry) = try_build_synthesized_variant_entry(VariantEntrySpec {
            wt_baseline: ctx.wt_baseline,
            variant_id: SynthesizedVariantKind::SerpCrystallography,
            label: "SERp Crystallography Patch",
            rationale: format!(
                "Reduces surface conformational entropy across loop {}..={} ({}) to promote crystal lattice contacts.",
                chosen_patch.span.start_1based(),
                chosen_patch.span.end_1based(),
                chosen_patch.motif
            ),
            crop_span: base.span,
            mature_biophys_span: base.mature_biophys_span,
            mutations_applied: serp_muts,
            predicted_delta_sap_8a: 0.0,
            remaining_exposed_free_cys: count_remaining_exposed_cys_in_span(
                ctx.surface_audit,
                base.span,
                base.mature_biophys_span,
                &serp_seq,
            ),
            non_titratable_cys_masked: base.non_titratable_cys_masked,
            variant_slice: pvault_core::types::PolypeptideSlice::with_termini(
                &serp_seq,
                base.termini,
            ),
            colloidal_gate: Some(ctx.colloidal_gate),
        })
    {
        panel.push(entry);
    }
}

fn apply_pross_mutations_in_span(
    raw_residues: &[Residue],
    muts: &[pvault_3d::ProssRescueMutationDto],
    span: ConstructSpan1,
) -> (Vec<Residue>, Vec<VariantMutationDto>, f32) {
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
        let Some(cropped_pos0) = VariantBaseSpan::to_cropped_pos0(span, m.position_1based) else {
            continue;
        };
        let local_idx0 = cropped_pos0.as_usize();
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
            applied.push(VariantMutationDto {
                expressed_pos: m.position_1based,
                wt: wt_res,
                alt: tgt_res,
            });
            delta_sap += m.predicted_delta_sap_8a;
        }
    }
    (seq, applied, (delta_sap * 100.0).round() / 100.0)
}

struct VariantEntrySpec<'a> {
    wt_baseline: WtBaselineMetrics,
    variant_id: SynthesizedVariantKind,
    label: &'a str,
    rationale: String,
    crop_span: ConstructSpan1,
    mature_biophys_span: ConstructSpan1,
    mutations_applied: Vec<VariantMutationDto>,
    predicted_delta_sap_8a: f32,
    remaining_exposed_free_cys: usize,
    non_titratable_cys_masked: u16,
    variant_slice: pvault_core::types::PolypeptideSlice<'a>,
    colloidal_gate: Option<VariantColloidalGate>,
}

#[derive(Copy, Clone, Debug)]
struct WtBaselineMetrics {
    gravy: f32,
    avg_mass_da: Option<f64>,
}

fn try_build_synthesized_variant_entry(
    spec: VariantEntrySpec<'_>,
) -> Option<SynthesizedConstructVariantDto> {
    let rel_s0 = usize::from(
        spec.mature_biophys_span
            .start_1based()
            .saturating_sub(spec.crop_span.start_1based()),
    )
    .min(spec.variant_slice.len());
    let rel_e0 = usize::from(
        spec.mature_biophys_span
            .end_1based()
            .saturating_sub(spec.crop_span.start_1based())
            .saturating_add(1),
    )
    .min(spec.variant_slice.len())
    .max(rel_s0);
    let mature_poly = (rel_e0 > rel_s0)
        .then(|| spec.variant_slice.subslice(rel_s0..rel_e0))
        .flatten()
        .unwrap_or(spec.variant_slice);
    // Cheap pH 7.40 Bjellqvist colloidal verdict runs BEFORE full `BiophysicsSummaryDto`,
    // `ElementalFormula`, and sequence `String` construction.
    let (isoelectric_point, net_charge_ph74) =
        masked_pi_and_net_charge_ph74(mature_poly.residues(), spec.non_titratable_cys_masked);
    if spec
        .colloidal_gate
        .is_some_and(|gate| !gate.accepts_isoelectric_point(isoelectric_point))
    {
        return None;
    }
    let bio = BiophysicsSummaryDto::from_polypeptide(mature_poly);
    let variant_formula =
        pvault_core::biophysics::ElementalFormula::from_residues(mature_poly.residues());
    let monoisotopic_mw_da = variant_formula
        .map(|f| pvault_core::biophysics::round_mass_da_4dp(f.monoisotopic_mass_da()));
    let delta_mw_da = variant_formula
        .zip(spec.wt_baseline.avg_mass_da)
        .map(|(f, wt_avg)| {
            pvault_core::biophysics::round_mass_da_4dp(f.average_mass_da() - wt_avg)
        });
    let sequence: String = spec
        .variant_slice
        .residues()
        .iter()
        .map(|r| char::from(r.to_ascii_upper()))
        .collect();
    let mutation_count = u16::try_from(spec.mutations_applied.len()).unwrap_or(u16::MAX);
    let delta_gravy = ((bio.gravy - spec.wt_baseline.gravy) * 1000.0).round() / 1000.0;
    let mature_span =
        (spec.mature_biophys_span != spec.crop_span).then_some(spec.mature_biophys_span);
    Some(SynthesizedConstructVariantDto {
        variant_id: spec.variant_id,
        label: spec.label.to_owned(),
        rationale: spec.rationale,
        crop_span: spec.crop_span,
        mature_span,
        mutations_applied: spec.mutations_applied,
        mutation_count,
        predicted_delta_sap_8a: spec.predicted_delta_sap_8a,
        mw_da: bio.mw_da,
        monoisotopic_mw_da,
        delta_mw_da,
        isoelectric_point,
        net_charge_ph74,
        gravy: bio.gravy,
        delta_gravy,
        remaining_exposed_free_cys: u8::try_from(spec.remaining_exposed_free_cys)
            .unwrap_or(u8::MAX),
        sequence: Some(sequence),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn serp_patch(
        mean_sap_8a: f32,
        trevino_solubility_guarded: bool,
        subs: &[&str],
    ) -> pvault_3d::SerpPatchDto {
        pvault_3d::SerpPatchDto {
            span: ConstructSpan1::from_raw_1based(10, 12).expect("span"),
            motif: "KQE".to_owned(),
            mean_hse_up: 4.0,
            mean_sap_8a,
            mean_shannon_entropy_bits: 2.0,
            trevino_solubility_guarded,
            suggested_substitutions: subs.iter().map(|s| (*s).to_owned()).collect(),
        }
    }

    #[test]
    fn two_regime_trevino_derewenda_compliance_matrix() {
        // Hydrophilic unguarded patch permits canonical Derewenda K/E/Q -> A
        assert!(is_serp_patch_trevino_compliant(&serp_patch(
            0.35,
            false,
            &["K10A", "Q11A", "E12A"],
        )));
        // Guarded hydrophobic patch permits K->S / Q->T
        assert!(is_serp_patch_trevino_compliant(&serp_patch(
            0.78,
            true,
            &["K10S", "Q11T"],
        )));
        // Guarded patch rejecting E->A or K->A
        assert!(!is_serp_patch_trevino_compliant(&serp_patch(
            0.78,
            true,
            &["K10S", "E12A"],
        )));
        assert!(!is_serp_patch_trevino_compliant(&serp_patch(
            0.40,
            true,
            &["K10A", "Q11T"],
        )));
        // Hydrophobic patch missing trevino_solubility_guarded flag fails closed
        assert!(!is_serp_patch_trevino_compliant(&serp_patch(
            0.65,
            false,
            &["K10S", "Q11T"],
        )));
        // Non-finite mean_sap_8a fails closed
        assert!(!is_serp_patch_trevino_compliant(&serp_patch(
            f32::NAN,
            false,
            &["K10A", "Q11A"],
        )));
    }

    #[test]
    fn test_lane2_pross_prefix_monotonic_and_pre_biophysics_colloidal_gate() {
        let wt: Vec<Residue> = b"MDDDDDDDDAAAAAAAAVVVVVVVVEEEEEEEELLLLLLLLDDDDAAAA"
            .iter()
            .map(|&b| Residue::from_ascii(b).expect("res"))
            .collect();
        let ranked: Vec<pvault_3d::ProssRescueMutationDto> = [18u16, 19, 20, 21, 22, 23]
            .into_iter()
            .map(|p| pvault_3d::ProssRescueMutationDto {
                position_1based: ConstructPos1::new(p).expect("pos"),
                wt_aa: 'V',
                target_aa: 'D',
                wt_sap_8a: 1.25,
                predicted_delta_sap_8a: -0.45,
                pssm_log2_odds: Some(1.5),
                homolog_freq_pct: Some(35),
                shannon_entropy_bits: Some(2.0),
                mpnn_ddg_log_odds: None,
            })
            .collect();
        let frame = crate::rescue::ColloidalSliceFrame::full(&wt);
        let cap3 =
            crate::rescue::filter_pross_proposals_colloidal_safe_in_frame(frame, 0, &ranked, 3);
        let cap8 =
            crate::rescue::filter_pross_proposals_colloidal_safe_in_frame(frame, 0, &ranked, 8);
        assert_eq!(cap3.as_slice(), &cap8[..cap8.len().min(3)]);

        // Pre-biophysics colloidal gate rejects a mutagenic variant landing in pH 7.40 pI crash.
        // 9 K + 9 E + 3 H with N-term Ala (pKa 7.59) lands at Bjellqvist pI ~ 7.08 in [6.90, 7.90].
        let crash_seq: Vec<Residue> = b"AAKAAEEEAAKAAEEEAAKAAEEEAAKAAKAAKAAKAAKAAKAAHHHAA"
            .iter()
            .map(|&b| Residue::from_ascii(b).expect("res"))
            .collect();
        assert_eq!(
            classify_masked_slice_buffer_zone(&crash_seq, 0),
            BufferZoneVerdict::IsoelectricCrash
        );
        let crash_span =
            ConstructSpan1::from_raw_1based(1, u16::try_from(crash_seq.len()).expect("len"))
                .expect("span");
        let gate = VariantColloidalGate {
            base: VariantBaseSpan {
                span: crash_span,
                mature_biophys_span: crash_span,
                termini: pvault_core::types::SequenceTermini::BOTH_INTACT,
                is_cropped: false,
                preserves_native_sp: false,
                non_titratable_cys_masked: 0,
            },
            enforce_mature_non_crash: true,
        };
        let rejected = try_build_synthesized_variant_entry(VariantEntrySpec {
            wt_baseline: WtBaselineMetrics {
                gravy: 0.0,
                avg_mass_da: None,
            },
            variant_id: SynthesizedVariantKind::ProssConservative,
            label: "PROSS",
            rationale: String::new(),
            crop_span: crash_span,
            mature_biophys_span: crash_span,
            mutations_applied: Vec::new(),
            predicted_delta_sap_8a: 0.0,
            remaining_exposed_free_cys: 0,
            non_titratable_cys_masked: 0,
            variant_slice: pvault_core::types::PolypeptideSlice::full_length(&crash_seq),
            colloidal_gate: Some(gate),
        });
        assert!(
            rejected.is_none(),
            "Colloidal gate must short-circuit IsoelectricCrash variants before DTO assembly"
        );
    }
}
