//! Chain Buffer Audits, 3D Surface/Rescue Finalization, and Cropped-Core Diagnostic Views.

use super::motifs::{
    PartitionedChainMotifs, StructuredLiabilityMotif, resolve_mature_post_sp_slice_bounds,
};
use super::{
    ChainAuditExecutionMode, ChainEvolutionaryAnd3dExtras, ChainViabilityBuildParts,
    CladeConservationStatus, PrecomputedChainSpine,
};
use crate::diagnostics::{
    ChainDiagnosticsInput, ChainTwoSliceDiagnostics, CytoplasmicNTermAlignment,
    OrthologComplexContext, build_single_chain_diagnostics,
};
use crate::dto::{
    ChainSurfaceAuditDto, ChainViabilityDto, ConstructAuditQuery, ConstructDiagnosticItemDto,
};
use crate::linkers_orthologs::ChainDomainsAndLinkers;
use crate::surface_and_rescue::{
    Chain3dSurfaceAndContacts, ProssRescueAbstention, RescueEval3dContext, SerpRescueAbstention,
    evaluate_standalone_3d_rescue_without_cluster_with_abstention,
};
use crate::variants::{VariantSynthesisContext, synthesize_variant_panel_with_context};
use pvault_core::biophysics::{
    AaComposition, BiophysicsSummaryDto, BuiltInFusionTagHit, CleavageEvalOptions,
    CleavageMatureProfileDto, ConstructCompartmentIntent, ConstructDiagnosticSeverity,
    ConstructPreFlightStatus, ExtremeCTagPolicy, FusionTagTerminus, IsoelectricBufferAuditDto,
    MIN_MATURE_CORE_LEN, MembraneNTermTopology, PROTEIN_SOL_MIN_RESIDUES, SignalPeptideProvenance,
    SolubleCoreCropDto, TerminalBoundaryCapAuditDto, TopologySpanDto, TopologySpanKind,
    evaluate_cleavage_and_mature_profile_with_options,
    evaluate_isoelectric_buffer_audit_with_masked_cys, evaluate_n_degron_audit,
    evaluate_target_core_boundary_caps_with_reference_and_sp, protein_sol_scaled_solubility,
};
use pvault_core::epistasis::HoistedClusterEpistasisTable;
use pvault_core::types::{CentroidCol0, ConstructPos1, ConstructSpan1, PolypeptideSlice, Residue};
use pvault_query::reader::CladeConservationProfile;
use pvault_storage::backend::VaultStorage;
use std::borrow::Cow;

/// Unconditionally extracted expressed-frame signal peptide bounds for an N-terminally shifted
/// fusion construct (`cargo_offset0 > 0`), preserving cassette-masked leaders (`sp_start > 1`).
#[derive(Clone, Debug, Default)]
pub(super) struct ExpressedSpContext {
    pub(super) has_signal_peptide: bool,
    pub(super) provenance: Option<SignalPeptideProvenance>,
    pub(super) cleavage_pos: Option<ConstructPos1>,
    pub(super) topology_span: Option<TopologySpanDto>,
}

/// Total cargo-to-expressed 1-based coordinate-frame translator and per-residue mask expander
/// (`INV-W2A-THREE-PHASE-BIFURCATION-2`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) struct CargoToExpressedFrame {
    offset0: u16,
    expressed_len: usize,
    is_bifurcated: bool,
}

impl CargoToExpressedFrame {
    #[inline]
    pub(super) fn from_fusion(
        builtin_fusion: Option<BuiltInFusionTagHit>,
        expressed_len: usize,
    ) -> Self {
        match builtin_fusion {
            Some(hit) => Self {
                offset0: hit.cargo_span_1based.start_1based().saturating_sub(1),
                expressed_len,
                is_bifurcated: true,
            },
            None => Self {
                offset0: 0,
                expressed_len,
                is_bifurcated: false,
            },
        }
    }

    #[inline]
    pub(super) const fn is_shifted(self) -> bool {
        self.offset0 > 0
    }

    #[inline]
    pub(super) const fn is_bifurcated(self) -> bool {
        self.is_bifurcated
    }

    #[inline]
    fn shift_pos(self, pos: ConstructPos1) -> ConstructPos1 {
        if self.offset0 == 0 {
            return pos;
        }
        pos.get()
            .checked_add(self.offset0)
            .and_then(ConstructPos1::new)
            .unwrap_or(pos)
    }

    #[inline]
    fn shift_span(self, span: ConstructSpan1) -> ConstructSpan1 {
        if self.offset0 == 0 {
            return span;
        }
        span.checked_shift(self.offset0).unwrap_or(span)
    }

    pub(super) fn expand_bool_mask(self, cargo_mask: &[bool]) -> Cow<'_, [bool]> {
        if !self.is_bifurcated || (self.offset0 == 0 && cargo_mask.len() == self.expressed_len) {
            return Cow::Borrowed(cargo_mask);
        }
        let mut out = vec![false; self.expressed_len];
        let s0 = usize::from(self.offset0);
        for (i, &flag) in cargo_mask.iter().enumerate() {
            if let Some(slot) = out.get_mut(s0.saturating_add(i)) {
                *slot = flag;
            }
        }
        Cow::Owned(out)
    }

    fn expand_aligned_cols(
        self,
        cargo_cols: Vec<Option<CentroidCol0>>,
    ) -> Vec<Option<CentroidCol0>> {
        if !self.is_bifurcated || (self.offset0 == 0 && cargo_cols.len() == self.expressed_len) {
            return cargo_cols;
        }
        let mut out = vec![None; self.expressed_len];
        let s0 = usize::from(self.offset0);
        for (i, col_opt) in cargo_cols.into_iter().enumerate() {
            if let Some(slot) = out.get_mut(s0.saturating_add(i)) {
                *slot = col_opt;
            }
        }
        out
    }

    pub(super) fn rebase_soluble_core_crop(
        self,
        crop: &mut SolubleCoreCropDto,
        expressed_sp: Option<&ExpressedSpContext>,
    ) {
        if self.offset0 > 0 {
            crop.recommended_span = crop.recommended_span.map(|sp| self.shift_span(sp));
            for ts in &mut crop.topology_spans {
                ts.span = self.shift_span(ts.span);
            }
            for motif in &mut crop.removed_functional_motifs {
                motif.span = self.shift_span(motif.span);
            }
            for rat in &mut crop.rationale {
                if let Some(shifted) = shift_text_aa_coords(rat, self.offset0) {
                    *rat = shifted;
                }
            }
            // Cargo SP (if any) is interior to the expressed construct when offset0 > 0; replace
            // cleanly with the unconditionally extracted expressed N-terminal/cassette-masked SP.
            crop.topology_spans
                .retain(|ts| ts.kind != TopologySpanKind::SignalPeptide);
            crop.signal_peptide_cleavage_pos = None;
            if let Some(sp_ctx) = expressed_sp {
                crop.signal_peptide_cleavage_pos = sp_ctx.cleavage_pos;
                if let Some(sp_span) = sp_ctx.topology_span {
                    crop.topology_spans.insert(0, sp_span);
                }
            }
        }
    }

    pub(super) fn rebase_crop_abstention_reason(self, reason: &mut Option<Cow<'static, str>>) {
        if self.offset0 == 0 {
            return;
        }
        if let Some(cow) = reason.as_mut()
            && let Some(shifted) = shift_text_aa_coords(cow.as_ref(), self.offset0)
        {
            *cow = Cow::Owned(shifted);
        }
    }

    pub(super) fn rebase_evo_3d(self, evo_3d: &mut ChainEvolutionaryAnd3dExtras) {
        if !self.is_bifurcated {
            return;
        }
        if self.offset0 > 0 {
            for viol in &mut evo_3d.violations {
                viol.query_pos_1based = viol.query_pos_1based.map(|p| self.shift_pos(p));
            }
            if let Some(surf) = evo_3d.surface_audit.as_mut() {
                self.rebase_surface_audit(surf);
            }
            for cys in &mut evo_3d.raw_tail_exposed_free_cysteines {
                cys.residue_1based = self.shift_pos(cys.residue_1based);
            }
            if let Some(rescue) = evo_3d.construct_rescue.as_mut() {
                self.rebase_construct_rescue(rescue);
            }
        }
        if let Some(cols) = evo_3d.aligned_query_cols.take() {
            evo_3d.aligned_query_cols = Some(self.expand_aligned_cols(cols));
        }
        if let Some(mask) = evo_3d.extra_cofactor_pocket_mask.take() {
            evo_3d.extra_cofactor_pocket_mask = Some(self.expand_bool_mask(&mask).into_owned());
        }
    }

    fn rebase_surface_audit(self, surf: &mut ChainSurfaceAuditDto) {
        for pair in &mut surf.disulfide_pairs {
            pair.res_i_1based = self.shift_pos(pair.res_i_1based);
            pair.res_j_1based = self.shift_pos(pair.res_j_1based);
        }
        for cys in &mut surf.exposed_free_cysteines {
            cys.residue_1based = self.shift_pos(cys.residue_1based);
        }
        for pos in &mut surf.metal_coordinated_residues {
            *pos = self.shift_pos(*pos);
        }
        for dom in &mut surf.projected_domains {
            dom.query_span = self.shift_span(dom.query_span);
        }
    }

    fn rebase_construct_rescue(self, rescue: &mut pvault_query::service::ConstructRescueReportDto) {
        for m in &mut rescue.pross_rescue_mutations {
            m.position_1based = self.shift_pos(m.position_1based);
        }
        for patch in &mut rescue.serp_patches {
            patch.span = self.shift_span(patch.span);
            for tok in &mut patch.suggested_substitutions {
                if let Some(shifted) = shift_substitution_token(tok, self.offset0) {
                    *tok = shifted;
                }
            }
        }
    }

    pub(super) fn rebase_domains_and_linkers(self, dl: &mut ChainDomainsAndLinkers) {
        if self.offset0 == 0 {
            return;
        }
        for dom in &mut dl.domains {
            dom.span = self.shift_span(dom.span);
        }
        for lnk in &mut dl.inter_domain_linkers {
            lnk.span = self.shift_span(lnk.span);
        }
        for m in &mut dl.template_mutations {
            m.pos_1based = self.shift_pos(m.pos_1based);
            m.hgvs_short = format!("{}{}{}", m.ref_residue, m.pos_1based.get(), m.alt_residue);
        }
    }

    pub(super) fn rebase_motifs(self, motifs: &mut PartitionedChainMotifs) {
        if self.offset0 == 0 {
            return;
        }
        for m in &mut motifs.liability_motifs {
            if let Some(old_sp) = m.span {
                let new_sp = self.shift_span(old_sp);
                let old_tok = format!("[{}..={}]", old_sp.start_1based(), old_sp.end_1based());
                let new_tok = format!("[{}..={}]", new_sp.start_1based(), new_sp.end_1based());
                m.display = m.display.replacen(&old_tok, &new_tok, 1);
                m.span = Some(new_sp);
            }
        }
        for sp in &mut motifs.nglyc_spans {
            *sp = self.shift_span(*sp);
        }
    }
}

fn shift_substitution_token(token: &str, offset0: u16) -> Option<String> {
    if offset0 == 0 {
        return None;
    }
    let trimmed = token.trim();
    let bytes = trimmed.as_bytes();
    if bytes.len() < 3
        || !bytes[0].is_ascii_alphabetic()
        || !bytes[bytes.len() - 1].is_ascii_alphabetic()
    {
        return None;
    }
    let pos1 = trimmed[1..bytes.len() - 1].parse::<u16>().ok()?;
    let shifted = pos1.checked_add(offset0)?;
    Some(format!(
        "{}{shifted}{}",
        char::from(bytes[0]),
        char::from(bytes[bytes.len() - 1])
    ))
}

fn parse_u16_prefix(s: &str) -> Option<(u16, usize)> {
    let end = s.bytes().take_while(u8::is_ascii_digit).count();
    if end == 0 {
        return None;
    }
    let val = s[..end].parse::<u16>().ok()?;
    Some((val, end))
}

fn shift_text_aa_coords(text: &str, offset0: u16) -> Option<String> {
    if offset0 == 0 || (!text.contains("aa ") && !text.contains("micro-snap at ")) {
        return None;
    }
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len() + 16);
    let mut i = 0usize;
    let mut changed = false;

    while i < bytes.len() {
        let at_word_boundary = i == 0 || matches!(bytes[i - 1], b'(' | b' ' | b',' | b'[');
        if at_word_boundary
            && text[i..].starts_with("aa ")
            && let Some((start_pos, digits_len)) = parse_u16_prefix(&text[i + 3..])
            && let Some(shifted_start) = start_pos.checked_add(offset0)
        {
            out.push_str("aa ");
            out.push_str(&shifted_start.to_string());
            let mut next = i + 3 + digits_len;
            if let Some(sep) = if text[next..].starts_with("..=") {
                Some("..=")
            } else if text[next..].starts_with("..") {
                Some("..")
            } else {
                None
            } && let Some((end_pos, end_digits)) = parse_u16_prefix(&text[next + sep.len()..])
                && let Some(shifted_end) = end_pos.checked_add(offset0)
            {
                out.push_str(sep);
                out.push_str(&shifted_end.to_string());
                next += sep.len() + end_digits;
            }
            i = next;
            changed = true;
            continue;
        }
        if text[i..].starts_with("micro-snap at ") {
            let prefix_len = "micro-snap at ".len();
            let rest = &text[i + prefix_len..];
            if let Some(first_b) = rest.as_bytes().first().copied()
                && first_b.is_ascii_uppercase()
                && let Some((pos, digits_len)) = parse_u16_prefix(&rest[1..])
                && let Some(shifted) = pos.checked_add(offset0)
            {
                out.push_str("micro-snap at ");
                out.push(char::from(first_b));
                out.push_str(&shifted.to_string());
                i += prefix_len + 1 + digits_len;
                changed = true;
                continue;
            }
        }
        let ch = text[i..].chars().next()?;
        out.push(ch);
        i += ch.len_utf8();
    }
    changed.then_some(out)
}

#[inline]
fn round_2dp(v: f32) -> f32 {
    (v * 100.0).round() / 100.0
}

#[inline]
fn compute_molar_extinction_280(comp: &AaComposition, intent: ConstructCompartmentIntent) -> u32 {
    if intent == ConstructCompartmentIntent::Cytosolic {
        comp.extinction_coeff_280_reduced()
    } else {
        comp.extinction_coeff_280_oxidized()
    }
}

/// Recovers N-terminal cleavage bounds when a short-cargo C-terminal fusion (`cargo_end <= 64`)
/// caused `pvault-core`'s N-terminal cassette scan (`0..64`) to claim the C-junction protease.
fn recover_upstream_n_cleavage_for_short_c_fusion(
    cp: &mut CleavageMatureProfileDto,
    slice_poly: PolypeptideSlice<'_>,
    intent: ConstructCompartmentIntent,
    cleavage_opts: CleavageEvalOptions,
    cargo_end0: usize,
) -> (usize, usize) {
    let seq_len = slice_poly.len().min(usize::from(u16::MAX));
    let mut mature_start0 = cp
        .mature_span
        .map_or(0, |s| usize::from(s.start_1based() - 1))
        .min(seq_len);
    let mut core_start0 = cp
        .target_core_span
        .map_or(mature_start0, |s| usize::from(s.start_1based() - 1))
        .max(mature_start0)
        .min(seq_len);
    let collided = cp
        .cleavage_pos
        .is_some_and(|p| usize::from(p.get()) > cargo_end0)
        || mature_start0 >= cargo_end0;
    if !collided {
        return (mature_start0, core_start0);
    }
    let Some(prefix_poly) = slice_poly.subslice(0..cargo_end0.min(seq_len)) else {
        cp.cleavage_pos = None;
        cp.protease_site = None;
        return (0, 0);
    };
    let prefix_cp = evaluate_cleavage_and_mature_profile_with_options(
        prefix_poly,
        intent,
        CleavageEvalOptions {
            sp_override: cleavage_opts.sp_override,
            non_titratable_cys_masked: 0,
            c_tag_policy: ExtremeCTagPolicy::SuppressExactWildType,
            large_n_fusion_tag: None,
        },
    );
    cp.cleavage_pos = prefix_cp.cleavage_pos;
    cp.protease_site = prefix_cp.cleavage_pos.and_then(|_| {
        prefix_cp
            .protease_site
            .as_deref()
            .map(|s| s.split_once(" + C-term ").map_or(s, |(n, _)| n).to_owned())
    });
    for tag in prefix_cp.detected_tags {
        if (tag.starts_with("Signal peptide") || tag.starts_with("N-term "))
            && !cp.detected_tags.iter().any(|existing| existing == &tag)
        {
            let insert_idx = cp
                .detected_tags
                .iter()
                .take_while(|t| t.starts_with("Signal peptide") || t.starts_with("N-term "))
                .count();
            cp.detected_tags.insert(insert_idx, tag);
        }
    }
    mature_start0 = prefix_cp
        .mature_span
        .map_or(0, |s| usize::from(s.start_1based() - 1))
        .min(seq_len);
    core_start0 = prefix_cp
        .target_core_span
        .map_or(mature_start0, |s| usize::from(s.start_1based() - 1))
        .max(mature_start0)
        .min(seq_len);
    (mature_start0, core_start0)
}

/// Applies a verified C-terminal built-in solubility/purification fusion tag (`FusionTagTerminus::CTerm`)
/// onto `cp` **strictly before** `evaluate_isoelectric_buffer_audit_with_masked_cys` and
/// `evaluate_target_core_boundary_caps_with_reference_and_sp` execute (`INV-W2A-THREE-PHASE-BIFURCATION-2`,
/// `INV-PI-BINARY-CYS-MASK-1`).
#[expect(
    clippy::cast_possible_truncation,
    reason = "seq_len and mature indices are clamped to <= u16::MAX and bounded polypeptide charge fits IEEE-754 f32"
)]
fn apply_builtin_c_term_fusion_to_cleavage_profile(
    cp: &mut CleavageMatureProfileDto,
    slice_poly: PolypeptideSlice<'_>,
    intent: ConstructCompartmentIntent,
    cleavage_opts: CleavageEvalOptions,
    hit: BuiltInFusionTagHit,
) {
    if hit.terminus != FusionTagTerminus::CTerm {
        return;
    }
    let expressed_residues = slice_poly.residues();
    let seq_len = expressed_residues.len().min(usize::from(u16::MAX));
    let cargo_end0 = usize::from(hit.cargo_span_1based.end_1based()).min(seq_len);
    let (mature_start0, raw_core_start0) = recover_upstream_n_cleavage_for_short_c_fusion(
        cp,
        slice_poly,
        intent,
        cleavage_opts,
        cargo_end0,
    );
    let mature_end0 = hit.scissile_cut_0based.min(seq_len);
    if mature_end0 < mature_start0.saturating_add(MIN_MATURE_CORE_LEN) {
        return;
    }
    if !cp.detected_tags.iter().any(|t| t == hit.tag_label) {
        cp.detected_tags.push(hit.tag_label.to_owned());
    }
    cp.protease_site = if cp.cleavage_pos.is_some() {
        let n_prefix = cp
            .protease_site
            .as_deref()
            .map(|s| s.split_once(" + C-term ").map_or(s, |(n, _)| n));
        match n_prefix {
            Some(n) if !n.is_empty() => Some(format!("{n} + C-term {}", hit.protease_label)),
            _ => Some(format!("C-term {}", hit.protease_label)),
        }
    } else {
        Some(format!("C-term {}", hit.protease_label))
    };
    cp.c_cleavage_pos = ConstructPos1::new(mature_end0 as u16);
    cp.mature_span =
        ConstructSpan1::from_raw_1based((mature_start0 + 1) as u16, mature_end0 as u16);

    let core_start0 = raw_core_start0.max(mature_start0).min(mature_end0);
    let raw_core_end0 = cargo_end0.min(mature_end0);
    let (core_s0, core_e0) = if raw_core_end0 >= core_start0.saturating_add(MIN_MATURE_CORE_LEN) {
        (core_start0, raw_core_end0)
    } else {
        (mature_start0, mature_end0)
    };
    cp.target_core_span = ConstructSpan1::from_raw_1based((core_s0 + 1) as u16, core_e0 as u16);

    let mature_slice = &expressed_residues[mature_start0..mature_end0];
    let mature_comp = AaComposition::from_residues(mature_slice);
    let (mature_titratable, _) =
        mature_comp.without_titratable_cys(cleavage_opts.non_titratable_cys_masked);
    cp.mature_len = mature_slice.len() as u16;
    cp.mature_mw_da = round_2dp(mature_comp.molecular_weight_da());
    cp.mature_pi = round_2dp(mature_titratable.isoelectric_point());
    cp.mature_charge_ph74 = round_2dp(mature_titratable.net_charge_at_ph_f64(7.40) as f32);
    cp.mature_a280_molar = compute_molar_extinction_280(&mature_comp, intent);
    cp.neo_n_terminus = mature_slice.first().map_or('-', |r| r.to_char());
    cp.nt_pyroglutamate_risk = cp.cleavage_pos.is_some() && matches!(cp.neo_n_terminus, 'Q' | 'E');
    cp.mature_n_degron = evaluate_n_degron_audit(mature_slice);
}

struct ChainEvoFinalizeMeta<'a> {
    execution_mode: ChainAuditExecutionMode,
    cleavage_opts: CleavageEvalOptions,
    cofactor_pocket_mask: &'a [bool],
    is_multimer: bool,
    ortholog_ctx: OrthologComplexContext,
    crop_abstention_reason: Option<&'a str>,
    centroid_residues: Option<&'a [Residue]>,
    clade_profile: Option<&'a CladeConservationProfile>,
    aligned_query_cols: Option<&'a [Option<CentroidCol0>]>,
    clade_conservation_status: CladeConservationStatus,
    pross_abstention: Option<ProssRescueAbstention>,
    serp_abstention: Option<SerpRescueAbstention>,
    fitness_abstained_pct_id: Option<f32>,
    fitness_abstained_centroid: Option<&'a str>,
    fitness_abstained_shallow_neff: Option<f32>,
    raw_non_titratable_cys_masked: u16,
    cropped_non_titratable_cys_masked: u16,
    raw_tail_exposed_free_cysteines: &'a [pvault_3d::ExposedFreeCysDto],
    raw_tail_buried_free_cysteines_count: u16,
    liability_motifs: &'a [StructuredLiabilityMotif],
    cytoplasmic_nterm_alignment: CytoplasmicNTermAlignment,
}

/// Computes the Hebditch et al. (2017) `Protein-Sol` cytosolic *E. coli* solubility score
/// (`0.0..=1.0`, rounded to 3 decimal places) strictly under `ConstructCompartmentIntent::Cytosolic`
/// when the mature polypeptide slice has `>= PROTEIN_SOL_MIN_RESIDUES` (`20`) residues (`INV-6`).
#[inline]
fn compute_cytosolic_protein_sol_for_mature_slice(
    residues: &[Residue],
    mature_span: Option<ConstructSpan1>,
    mature_len: u16,
    intent: ConstructCompartmentIntent,
) -> Option<f32> {
    if intent != ConstructCompartmentIntent::Cytosolic {
        return None;
    }
    let slice = match mature_span {
        None => &[][..],
        Some(_) if mature_len == 0 => &[][..],
        Some(ms) => {
            let s0 = usize::from(ms.start_1based() - 1).min(residues.len());
            let e0 = usize::from(ms.end_1based()).min(residues.len()).max(s0);
            residues.get(s0..e0).unwrap_or(&[])
        }
    };
    if slice.len() < PROTEIN_SOL_MIN_RESIDUES {
        return None;
    }
    let raw = protein_sol_scaled_solubility(slice);
    Some((raw * 1000.0).round() / 1000.0)
}

pub(super) fn assemble_and_finalize_chain_viability(
    parts: ChainViabilityBuildParts<'_>,
    nglyc_spans: &[ConstructSpan1],
    raw_membrane_n_term_topology: MembraneNTermTopology,
) -> (ChainViabilityDto, ChainTwoSliceDiagnostics) {
    let input = parts.input;
    let chain = input.expressed_chain;
    let bio = parts.bio;
    let annotations = parts.annotations;
    let evo_3d = parts.evo_3d;
    let liability_motifs_structured = parts.liability_motifs;
    let liability_motif_strings = liability_motifs_structured
        .iter()
        .map(|m| m.display.clone())
        .collect();
    let protein_sol_score = compute_cytosolic_protein_sol_for_mature_slice(
        &chain.residues,
        parts.cleavage_profile.mature_span,
        parts.cleavage_profile.mature_len,
        input.query.intent,
    );
    let mut dto = ChainViabilityDto {
        chain_id: u32::try_from(input.idx + 1).unwrap_or(1),
        identical_to_chain_id: None,
        header: chain.header.clone(),
        seq_len: chain.residues.len(),
        matched_accession: annotations.matched_accession,
        matched_seq_id: annotations.matched_seq_id,
        cluster_id: annotations.cluster_id,
        family_name: annotations.family_name,
        neff: parts.neff,
        homolog_count: parts.homolog_count,
        has_signal_peptide: bio.has_signal_peptide,
        signal_peptide_provenance: bio.signal_peptide_provenance,
        signal_peptide_cleavage_pos: parts.soluble_core_crop.signal_peptide_cleavage_pos,
        tm_helices: bio.tm_helices,
        coiled_coils: bio.coiled_coils,
        longest_idr: bio.longest_idr,
        max_hydro_19: bio.max_hydro_19,
        gravy: bio.gravy,
        cys_count: bio.cys_count,
        aliphatic_index: bio.aliphatic_index,
        net_charge_ph74: parts.cleavage_profile.expressed_charge_ph74,
        protein_sol_score,
        status: ConstructPreFlightStatus::Pass,
        liability_motifs: liability_motif_strings,
        compartment_hints: annotations.compartment_hints,
        cofactors: parts.cofactors,
        backup_orthologs: parts.backup_orthologs,
        cleavage_profile: parts.cleavage_profile,
        buffer_audit: parts.buffer_audit,
        cropped_buffer_audit: parts.cropped_buffer_audit,
        boundary_cap_audit: parts.boundary_cap_audit,
        soluble_core_crop: parts.soluble_core_crop,
        domains: parts.domains,
        template_mutations: parts.template_mutations,
        putative_nglyc_positions: nglyc_spans.iter().map(|s| s.start()).collect(),
        inter_domain_linkers: parts.inter_domain_linkers,
        recommended_variants: Vec::new(),
        violations: evo_3d.violations,
        construct_fitness: evo_3d.construct_fitness,
        surface_audit: evo_3d.surface_audit,
        construct_rescue: evo_3d.construct_rescue,
        epistasis_gating_mode: parts.epistasis_gating_mode,
        epistasis: parts.epistasis,
    };
    let cofactor_pocket_mask = evo_3d
        .extra_cofactor_pocket_mask
        .as_deref()
        .unwrap_or(parts.cofactor_pocket_mask.as_ref());
    let diags = attach_variants_and_finalize_diagnostics(
        &mut dto,
        chain.as_polypeptide_slice(),
        input.query,
        &ChainEvoFinalizeMeta {
            execution_mode: input.execution_mode,
            cleavage_opts: parts.cleavage_opts,
            cofactor_pocket_mask,
            is_multimer: input.stoichiometry.is_multimer(),
            ortholog_ctx: parts.ortholog_ctx,
            crop_abstention_reason: parts.crop_abstention_reason.as_deref(),
            centroid_residues: parts.centroid_residues,
            clade_profile: evo_3d.clade_profile.as_ref(),
            aligned_query_cols: evo_3d.aligned_query_cols.as_deref(),
            clade_conservation_status: evo_3d.clade_conservation_status,
            pross_abstention: evo_3d.pross_abstention,
            serp_abstention: evo_3d.serp_abstention,
            fitness_abstained_pct_id: evo_3d.fitness_abstained_pct_id,
            fitness_abstained_centroid: evo_3d.fitness_abstained_centroid.as_deref(),
            fitness_abstained_shallow_neff: evo_3d.fitness_abstained_shallow_neff,
            raw_non_titratable_cys_masked: evo_3d.raw_non_titratable_cys_masked,
            cropped_non_titratable_cys_masked: evo_3d.cropped_non_titratable_cys_masked,
            raw_tail_exposed_free_cysteines: &evo_3d.raw_tail_exposed_free_cysteines,
            raw_tail_buried_free_cysteines_count: evo_3d.raw_tail_buried_free_cysteines_count,
            liability_motifs: &liability_motifs_structured,
            cytoplasmic_nterm_alignment: parts.cytoplasmic_nterm_alignment,
        },
        (
            nglyc_spans,
            parts.quaternary_interface_mask.as_ref(),
            raw_membrane_n_term_topology,
        ),
    );
    (dto, diags)
}

#[cfg(test)]
pub(crate) fn evaluate_mature_buffer_and_boundary_caps_with_crop(
    construct_slice: PolypeptideSlice<'_>,
    intent: ConstructCompartmentIntent,
    non_titratable_cys_masked: u16,
    soluble_core_crop: &SolubleCoreCropDto,
    reference_residues: Option<&[Residue]>,
) -> (
    CleavageMatureProfileDto,
    IsoelectricBufferAuditDto,
    TerminalBoundaryCapAuditDto,
) {
    evaluate_mature_buffer_and_boundary_caps_with_crop_and_options(
        construct_slice,
        intent,
        CleavageEvalOptions {
            sp_override: pvault_core::biophysics::SignalPeptideOverride::Predicted,
            non_titratable_cys_masked,
            ..CleavageEvalOptions::default()
        },
        soluble_core_crop,
        reference_residues,
    )
}

#[cfg(test)]
pub(crate) fn evaluate_mature_buffer_and_boundary_caps_with_crop_and_options(
    construct_slice: PolypeptideSlice<'_>,
    intent: ConstructCompartmentIntent,
    cleavage_opts: CleavageEvalOptions,
    _soluble_core_crop: &SolubleCoreCropDto,
    reference_residues: Option<&[Residue]>,
) -> (
    CleavageMatureProfileDto,
    IsoelectricBufferAuditDto,
    TerminalBoundaryCapAuditDto,
) {
    evaluate_mature_buffer_and_boundary_caps_with_fusion(
        construct_slice,
        intent,
        cleavage_opts,
        None,
        reference_residues,
    )
}

fn evaluate_mature_buffer_and_boundary_caps_with_fusion(
    construct_slice: PolypeptideSlice<'_>,
    intent: ConstructCompartmentIntent,
    cleavage_opts: CleavageEvalOptions,
    builtin_fusion: Option<BuiltInFusionTagHit>,
    reference_residues: Option<&[Residue]>,
) -> (
    CleavageMatureProfileDto,
    IsoelectricBufferAuditDto,
    TerminalBoundaryCapAuditDto,
) {
    let (cleavage_profile, buffer_audit) = evaluate_slice_post_cleavage_buffer_audit_with_fusion(
        construct_slice,
        intent,
        cleavage_opts,
        builtin_fusion,
    );
    let boundary_cap_audit = evaluate_target_core_boundary_caps_with_reference_and_sp(
        construct_slice,
        &cleavage_profile,
        reference_residues,
        cleavage_opts.sp_override,
    );
    (cleavage_profile, buffer_audit, boundary_cap_audit)
}

fn evaluate_slice_post_cleavage_buffer_audit_with_fusion(
    slice_poly: pvault_core::types::PolypeptideSlice<'_>,
    intent: ConstructCompartmentIntent,
    cleavage_opts: CleavageEvalOptions,
    builtin_fusion: Option<BuiltInFusionTagHit>,
) -> (CleavageMatureProfileDto, IsoelectricBufferAuditDto) {
    let slice_residues = slice_poly.residues();
    let mut cleavage_profile =
        evaluate_cleavage_and_mature_profile_with_options(slice_poly, intent, cleavage_opts);
    if let Some(hit) = builtin_fusion
        && hit.terminus == FusionTagTerminus::CTerm
    {
        apply_builtin_c_term_fusion_to_cleavage_profile(
            &mut cleavage_profile,
            slice_poly,
            intent,
            cleavage_opts,
            hit,
        );
    }
    let mature_slice = match cleavage_profile.mature_span {
        None => &[][..],
        Some(_) if cleavage_profile.mature_len == 0 => &[][..],
        Some(m_span) => {
            let mature_start_idx = usize::from(m_span.start_1based() - 1).min(slice_residues.len());
            let mature_end_idx = usize::from(m_span.end_1based())
                .min(slice_residues.len())
                .max(mature_start_idx);
            slice_residues
                .get(mature_start_idx..mature_end_idx)
                .filter(|s| !s.is_empty())
                .unwrap_or(slice_residues)
        }
    };
    let buffer_audit = evaluate_isoelectric_buffer_audit_with_masked_cys(
        mature_slice,
        cleavage_opts.non_titratable_cys_masked,
    );
    (cleavage_profile, buffer_audit)
}

pub(super) fn evaluate_chain_mature_and_cropped_buffers(
    construct_slice: PolypeptideSlice<'_>,
    intent: ConstructCompartmentIntent,
    cleavage_opts: CleavageEvalOptions,
    builtin_fusion: Option<BuiltInFusionTagHit>,
    evo_3d: &ChainEvolutionaryAnd3dExtras,
    soluble_core_crop: &SolubleCoreCropDto,
    centroid_residues: Option<&[Residue]>,
) -> (
    CleavageMatureProfileDto,
    IsoelectricBufferAuditDto,
    TerminalBoundaryCapAuditDto,
    Option<IsoelectricBufferAuditDto>,
) {
    let raw_opts = CleavageEvalOptions {
        non_titratable_cys_masked: evo_3d.raw_non_titratable_cys_masked,
        ..cleavage_opts
    };
    let (cleavage_profile, buffer_audit, boundary_cap_audit) =
        evaluate_mature_buffer_and_boundary_caps_with_fusion(
            construct_slice,
            intent,
            raw_opts,
            builtin_fusion,
            centroid_residues,
        );
    let cropped_buffer_audit = evaluate_cropped_core_buffer_audit(
        construct_slice,
        intent,
        cleavage_opts,
        soluble_core_crop,
        evo_3d.cropped_non_titratable_cys_masked,
    );
    (
        cleavage_profile,
        buffer_audit,
        boundary_cap_audit,
        cropped_buffer_audit,
    )
}

fn evaluate_cropped_core_buffer_audit(
    construct_slice: PolypeptideSlice<'_>,
    intent: ConstructCompartmentIntent,
    cleavage_opts: CleavageEvalOptions,
    soluble_core_crop: &SolubleCoreCropDto,
    cropped_non_titratable_cys_masked: u16,
) -> Option<IsoelectricBufferAuditDto> {
    if !soluble_core_crop.crop_applied {
        return None;
    }
    let rec_span = soluble_core_crop.recommended_span?;
    let residues = construct_slice.residues();
    let s0 = usize::from(rec_span.start_1based() - 1).min(residues.len());
    let e0 = usize::from(rec_span.end_1based())
        .min(residues.len())
        .max(s0);
    let cropped_opts =
        cleavage_opts.for_cropped_slice(s0, e0, residues.len(), cropped_non_titratable_cys_masked);
    let (_, buf) = evaluate_slice_post_cleavage_buffer_audit_with_fusion(
        construct_slice.subslice(s0..e0)?,
        intent,
        cropped_opts,
        None,
    );
    Some(buf)
}

pub(super) fn finalize_chain_evo_3d_surface_and_rescue<S: VaultStorage>(
    evo_3d: &mut ChainEvolutionaryAnd3dExtras,
    surf_ctx: Chain3dSurfaceAndContacts,
    fold_authority: Option<crate::crop_3d::GlobularFoldAuthority>,
    hoisted_opt: Option<&HoistedClusterEpistasisTable>,
    construct_slice: PolypeptideSlice<'_>,
    query: &ConstructAuditQuery<'_>,
    spine: &PrecomputedChainSpine,
) {
    let residues = construct_slice.residues();
    let effective_3d = surf_ctx
        .surface_audit
        .is_some()
        .then_some(spine.pre_resolved_3d.as_deref())
        .flatten();
    let quaternary_interface_mask = &spine.quaternary_interface_mask;
    let cofactor_pocket_mask = &spine.cofactor_pocket_mask;
    let (construct_rescue, pross_abstention, serp_abstention) = if query.include_rescue {
        let (rep, pross_abs, serp_abs) = if let (Some(clade_profile), Some(hoisted)) =
            (evo_3d.clade_profile.as_ref(), hoisted_opt)
        {
            crate::AuditSvc::<S>::evaluate_construct_rescue_report_with_3d_and_abstention(
                construct_slice,
                clade_profile,
                hoisted,
                &RescueEval3dContext {
                    precomputed_3d: effective_3d,
                    cached_active_hse: surf_ctx.cached_active_hse.as_deref(),
                    projection: surf_ctx.projection.as_ref(),
                    quaternary_interface_mask: Some(quaternary_interface_mask),
                    cofactor_pocket_mask: Some(cofactor_pocket_mask),
                    construct_topology_exclude_mask: Some(&surf_ctx.construct_topo_mask),
                    atom_topology_exclude_mask: Some(&surf_ctx.atom_topo_mask),
                    metal_coordinated_construct_positions: surf_ctx
                        .surface_audit
                        .as_ref()
                        .map(|s| s.metal_coordinated_residues.as_slice()),
                    intent: query.intent,
                    fold_authority,
                    raw_non_titratable_cys_masked: surf_ctx.raw_non_titratable_cys_masked,
                },
                (8, 4),
            )
        } else {
            evaluate_standalone_3d_rescue_without_cluster_with_abstention(
                residues,
                query.intent,
                fold_authority,
                effective_3d,
                &surf_ctx,
                quaternary_interface_mask,
                cofactor_pocket_mask,
            )
        };
        (Some(rep), pross_abs, serp_abs)
    } else {
        (None, None, None)
    };
    evo_3d.construct_rescue = construct_rescue;
    evo_3d.pross_abstention = pross_abstention;
    evo_3d.serp_abstention = serp_abstention;
    evo_3d.surface_audit = surf_ctx.surface_audit;
    evo_3d.raw_non_titratable_cys_masked = surf_ctx.raw_non_titratable_cys_masked;
    evo_3d.cropped_non_titratable_cys_masked = surf_ctx.cropped_non_titratable_cys_masked;
    evo_3d.raw_tail_exposed_free_cysteines = surf_ctx.raw_tail_exposed_free_cysteines;
    evo_3d.raw_tail_buried_free_cysteines_count = surf_ctx.raw_tail_buried_free_cysteines_count;
}

/// Permanently merges raw-tail free cysteines onto `surface_audit` so `ChainViabilityDto::surface_audit`
/// aligns with `MatureRaw` (`INV-SURFACE-RAW-SLICE-PARITY-1`), returning the unmerged cropped-core
/// snapshot for cropped-slice diagnostic evaluation when tail cysteines were merged.
fn merge_raw_tail_cysteines_and_snapshot_core(
    surface_audit: &mut Option<ChainSurfaceAuditDto>,
    raw_tail_exposed_free_cysteines: &[pvault_3d::ExposedFreeCysDto],
    raw_tail_buried_free_cysteines_count: u16,
) -> Option<ChainSurfaceAuditDto> {
    if raw_tail_exposed_free_cysteines.is_empty() && raw_tail_buried_free_cysteines_count == 0 {
        return None;
    }
    let core_surf = surface_audit.as_ref()?;
    let cropped_core_snapshot = core_surf.clone();
    let mut merged_surf = core_surf.clone();
    merged_surf
        .exposed_free_cysteines
        .extend_from_slice(raw_tail_exposed_free_cysteines);
    merged_surf
        .exposed_free_cysteines
        .sort_unstable_by_key(|c| c.residue_1based);
    let tail_exp_u16 = u16::try_from(raw_tail_exposed_free_cysteines.len()).unwrap_or(u16::MAX);
    merged_surf.exposed_free_cysteines_total_count = merged_surf
        .exposed_free_cysteines_total_count
        .max(u16::try_from(core_surf.exposed_free_cysteines.len()).unwrap_or(u16::MAX))
        .saturating_add(tail_exp_u16);
    merged_surf.exposed_free_cysteines.truncate(16);
    merged_surf.buried_free_cysteines_count = merged_surf
        .buried_free_cysteines_count
        .saturating_add(raw_tail_buried_free_cysteines_count);
    *surface_audit = Some(merged_surf);
    Some(cropped_core_snapshot)
}

fn attach_variants_and_finalize_diagnostics(
    chain_dto: &mut ChainViabilityDto,
    raw_slice: PolypeptideSlice<'_>,
    query: &ConstructAuditQuery<'_>,
    evo_meta: &ChainEvoFinalizeMeta<'_>,
    (nglyc_spans, quaternary_interface_mask, raw_membrane_n_term_topology): (
        &[ConstructSpan1],
        &[bool],
        MembraneNTermTopology,
    ),
) -> ChainTwoSliceDiagnostics {
    let raw_residues = raw_slice.residues();
    let cropped_core_surface = merge_raw_tail_cysteines_and_snapshot_core(
        &mut chain_dto.surface_audit,
        evo_meta.raw_tail_exposed_free_cysteines,
        evo_meta.raw_tail_buried_free_cysteines_count,
    );
    chain_dto.recommended_variants =
        synthesize_variant_panel_with_context(&VariantSynthesisContext {
            header: &chain_dto.header,
            raw_residues,
            raw_termini: raw_slice.termini(),
            soluble_core_crop: &chain_dto.soluble_core_crop,
            surface_audit: chain_dto.surface_audit.as_ref(),
            construct_rescue: chain_dto.construct_rescue.as_ref(),
            clade_profile: evo_meta.clade_profile,
            aligned_query_cols: evo_meta.aligned_query_cols,
            quaternary_interface_mask,
            cofactor_pocket_mask: evo_meta.cofactor_pocket_mask,
            include_mutagenic_rescue: query.include_rescue,
            raw_non_titratable_cys_masked: evo_meta.raw_non_titratable_cys_masked,
            cropped_non_titratable_cys_masked: evo_meta.cropped_non_titratable_cys_masked,
        });

    let raw_diags = build_mature_raw_chain_diagnostics(
        chain_dto,
        raw_residues,
        query,
        evo_meta,
        nglyc_spans,
        quaternary_interface_mask,
        raw_membrane_n_term_topology,
    );
    let full_post_crop = build_cropped_core_chain_diagnostics(
        chain_dto,
        cropped_core_surface.as_ref(),
        raw_slice,
        query,
        evo_meta,
        nglyc_spans,
        raw_membrane_n_term_topology,
    )
    .unwrap_or_default();

    let c_err = raw_diags
        .iter()
        .filter(|d| d.severity == ConstructDiagnosticSeverity::Error)
        .count();
    let c_warn = raw_diags
        .iter()
        .filter(|d| d.severity == ConstructDiagnosticSeverity::Warning)
        .count();
    chain_dto.status = ConstructPreFlightStatus::from_counts(c_err, c_warn);
    ChainTwoSliceDiagnostics {
        raw: raw_diags,
        full_post_crop,
    }
}

fn collect_selenocysteine_positions(residues: &[Residue], offset: u16) -> Vec<ConstructPos1> {
    residues
        .iter()
        .enumerate()
        .filter_map(|(i, &r)| {
            if r != Residue::U {
                return None;
            }
            let pos = u16::try_from(i + 1).ok()?.saturating_add(offset);
            ConstructPos1::new(pos)
        })
        .collect()
}

fn build_mature_raw_chain_diagnostics(
    chain_dto: &ChainViabilityDto,
    raw_residues: &[Residue],
    query: &ConstructAuditQuery<'_>,
    evo_meta: &ChainEvoFinalizeMeta<'_>,
    nglyc_spans: &[ConstructSpan1],
    quaternary_interface_mask: &[bool],
    raw_membrane_n_term_topology: MembraneNTermTopology,
) -> Vec<ConstructDiagnosticItemDto> {
    let (mature_s0, mature_e0) = resolve_mature_post_sp_slice_bounds(
        raw_residues.len(),
        chain_dto.signal_peptide_cleavage_pos,
        chain_dto.cleavage_profile.mature_span,
    );
    let post_sp_cys_count = u16::try_from(
        raw_residues[mature_s0..mature_e0]
            .iter()
            .filter(|&&r| r == Residue::C)
            .count(),
    )
    .unwrap_or(u16::MAX);
    let selenocysteine_positions = collect_selenocysteine_positions(raw_residues, 0);
    let clade_conservation_status = if query
        .candidate_seqs
        .is_some_and(roaring::RoaringBitmap::is_empty)
    {
        CladeConservationStatus::EmptyWhereFilter
    } else {
        evo_meta.clade_conservation_status
    };

    build_single_chain_diagnostics(&ChainDiagnosticsInput {
        chain: chain_dto,
        execution_mode: evo_meta.execution_mode,
        intent: query.intent,
        is_multimer: evo_meta.is_multimer,
        include_rescue: query.include_rescue,
        ortholog_ctx: evo_meta.ortholog_ctx,
        liability_motifs: evo_meta.liability_motifs,
        nglyc_spans,
        selenocysteine_positions: &selenocysteine_positions,
        raw_membrane_n_term_topology,
        cytoplasmic_nterm_alignment: evo_meta.cytoplasmic_nterm_alignment,
        quaternary_interface_mask,
        post_sp_cys_count,
        clade_conservation_status,
        pross_abstention: evo_meta.pross_abstention,
        serp_abstention: evo_meta.serp_abstention,
        fitness_abstained_pct_id: evo_meta.fitness_abstained_pct_id,
        fitness_abstained_centroid: evo_meta.fitness_abstained_centroid,
        fitness_abstained_shallow_neff: evo_meta.fitness_abstained_shallow_neff,
        crop_abstention_reason: evo_meta.crop_abstention_reason,
        is_cropped_slice: false,
    })
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "crop_s0 <= raw_residues.len() <= MAX_AUDIT_RESIDUES (16,384 <= u16::MAX)"
)]
fn build_cropped_core_chain_diagnostics(
    chain_dto: &ChainViabilityDto,
    cropped_core_surface: Option<&ChainSurfaceAuditDto>,
    raw_slice: PolypeptideSlice<'_>,
    query: &ConstructAuditQuery<'_>,
    evo_meta: &ChainEvoFinalizeMeta<'_>,
    nglyc_spans: &[ConstructSpan1],
    raw_membrane_n_term_topology: MembraneNTermTopology,
) -> Option<Vec<ConstructDiagnosticItemDto>> {
    let raw_residues = raw_slice.residues();
    let crop = &chain_dto.soluble_core_crop;
    let cropped_buf = chain_dto.cropped_buffer_audit?;
    if !crop.crop_applied {
        return None;
    }
    let rec_span = crop.recommended_span?;
    let crop_s0 = usize::from(rec_span.start_1based() - 1).min(raw_residues.len());
    let crop_e0 = usize::from(rec_span.end_1based())
        .min(raw_residues.len())
        .max(crop_s0);
    if crop_e0 <= crop_s0 {
        return None;
    }
    let cropped_poly = raw_slice.subslice(crop_s0..crop_e0)?;
    let cropped_slice = cropped_poly.residues();
    let crop_offset = crop_s0 as u16;
    let cropped_bio = BiophysicsSummaryDto::from_polypeptide_with_sp_override(
        cropped_poly,
        evo_meta.cleavage_opts.sp_override,
    );
    let cropped_opts = evo_meta.cleavage_opts.for_cropped_slice(
        crop_s0,
        crop_e0,
        raw_residues.len(),
        cropped_buf.non_titratable_cys_masked,
    );
    let mut cropped_cp =
        evaluate_cleavage_and_mature_profile_with_options(cropped_poly, query.intent, cropped_opts);
    let mut cropped_cap = evaluate_target_core_boundary_caps_with_reference_and_sp(
        cropped_poly,
        &cropped_cp,
        evo_meta.centroid_residues,
        evo_meta.cleavage_opts.sp_override,
    );
    rebase_cropped_cleavage_and_cap(&mut cropped_cp, &mut cropped_cap, crop_offset);

    let cropped_core_bounds = cropped_cp.target_core_span;
    let cropped_nglyc: Vec<ConstructSpan1> = nglyc_spans
        .iter()
        .copied()
        .filter(|sp| {
            cropped_cp.mature_span.is_some_and(|ms| {
                sp.start_1based() >= ms.start_1based() && sp.end_1based() <= ms.end_1based()
            })
        })
        .collect();
    let cropped_motifs =
        filter_liability_motifs_to_bounds(evo_meta.liability_motifs, cropped_core_bounds);
    let cropped_protein_sol = compute_cytosolic_protein_sol_for_mature_slice(
        raw_residues,
        cropped_cp.mature_span,
        cropped_cp.mature_len,
        query.intent,
    );
    let cropped_view = build_cropped_chain_viability_view(
        chain_dto,
        CroppedChainViewArgs {
            len: cropped_slice.len(),
            bio: &cropped_bio,
            protein_sol_score: cropped_protein_sol,
            cleavage: cropped_cp,
            buffer: cropped_buf,
            boundary_cap: cropped_cap,
            motifs: &cropped_motifs,
            surface_audit: cropped_core_surface,
        },
    );
    let post_sp_cys = count_cropped_post_sp_cysteines(raw_residues, &cropped_view);
    let cropped_sec_positions = collect_selenocysteine_positions(cropped_slice, crop_offset);
    let clade_conservation_status = if query
        .candidate_seqs
        .is_some_and(roaring::RoaringBitmap::is_empty)
    {
        CladeConservationStatus::EmptyWhereFilter
    } else {
        evo_meta.clade_conservation_status
    };

    Some(build_single_chain_diagnostics(&ChainDiagnosticsInput {
        chain: &cropped_view,
        execution_mode: evo_meta.execution_mode,
        intent: query.intent,
        is_multimer: evo_meta.is_multimer,
        include_rescue: query.include_rescue,
        ortholog_ctx: evo_meta.ortholog_ctx,
        liability_motifs: &cropped_motifs,
        nglyc_spans: &cropped_nglyc,
        selenocysteine_positions: &cropped_sec_positions,
        raw_membrane_n_term_topology,
        cytoplasmic_nterm_alignment: evo_meta.cytoplasmic_nterm_alignment,
        quaternary_interface_mask: &[],
        post_sp_cys_count: post_sp_cys,
        clade_conservation_status,
        pross_abstention: evo_meta.pross_abstention,
        serp_abstention: evo_meta.serp_abstention,
        fitness_abstained_pct_id: evo_meta.fitness_abstained_pct_id,
        fitness_abstained_centroid: evo_meta.fitness_abstained_centroid,
        fitness_abstained_shallow_neff: evo_meta.fitness_abstained_shallow_neff,
        crop_abstention_reason: None,
        is_cropped_slice: true,
    }))
}

fn rebase_cropped_cleavage_and_cap(
    cp: &mut CleavageMatureProfileDto,
    cap: &mut TerminalBoundaryCapAuditDto,
    offset: u16,
) {
    if offset == 0 {
        return;
    }
    let shift_span = |opt: Option<ConstructSpan1>| -> Option<ConstructSpan1> {
        opt.and_then(|s| {
            ConstructSpan1::from_raw_1based(
                s.start_1based().saturating_add(offset),
                s.end_1based().saturating_add(offset),
            )
        })
    };
    let shift_pos = |opt: Option<ConstructPos1>| -> Option<ConstructPos1> {
        opt.and_then(|p| ConstructPos1::new(p.get().saturating_add(offset)))
    };
    cp.cleavage_pos = shift_pos(cp.cleavage_pos);
    cp.c_cleavage_pos = shift_pos(cp.c_cleavage_pos);
    cp.mature_span = shift_span(cp.mature_span);
    cp.target_core_span = shift_span(cp.target_core_span);
    cap.rebase_by_offset(offset);
}

pub(crate) fn filter_liability_motifs_to_bounds(
    motifs: &[StructuredLiabilityMotif],
    bounds: Option<ConstructSpan1>,
) -> Vec<StructuredLiabilityMotif> {
    let Some(core) = bounds else {
        return motifs.to_vec();
    };
    let lo = core.start_1based();
    let hi = core.end_1based();
    motifs
        .iter()
        .filter(|m| {
            m.span
                .is_none_or(|sp| sp.start_1based() >= lo && sp.end_1based() <= hi)
        })
        .cloned()
        .collect()
}

struct CroppedChainViewArgs<'a> {
    len: usize,
    bio: &'a BiophysicsSummaryDto,
    protein_sol_score: Option<f32>,
    cleavage: CleavageMatureProfileDto,
    buffer: IsoelectricBufferAuditDto,
    boundary_cap: TerminalBoundaryCapAuditDto,
    motifs: &'a [StructuredLiabilityMotif],
    surface_audit: Option<&'a ChainSurfaceAuditDto>,
}

fn build_cropped_chain_viability_view(
    base: &ChainViabilityDto,
    args: CroppedChainViewArgs<'_>,
) -> ChainViabilityDto {
    let CroppedChainViewArgs {
        len: cropped_len,
        bio: cropped_bio,
        protein_sol_score: cropped_protein_sol,
        cleavage: cropped_cp,
        buffer: cropped_buf,
        boundary_cap: cropped_cap,
        motifs: cropped_motifs,
        surface_audit: cropped_surface_audit,
    } = args;
    let crop = &base.soluble_core_crop;
    let rec_span = crop.recommended_span;
    let (cs, ce) = rec_span.map_or((1, u16::MAX), |s| (s.start_1based(), s.end_1based()));
    let cropped_spans: Vec<TopologySpanDto> = crop
        .topology_spans
        .iter()
        .filter_map(|sp| {
            let s = sp.span.start_1based().max(cs);
            let e = sp.span.end_1based().min(ce);
            let clamped = ConstructSpan1::from_raw_1based(s, e)?;
            Some(TopologySpanDto {
                kind: sp.kind,
                span: clamped,
                peak_score: sp.peak_score,
                heptad_stutters: sp.heptad_stutters,
                oligomer_state: sp.oligomer_state,
                provenance: sp.provenance,
            })
        })
        .collect();
    let cropped_sp = base
        .signal_peptide_cleavage_pos
        .filter(|&sp| cs == 1 && sp.get() <= ce);
    let tm_cnt = cropped_spans
        .iter()
        .filter(|sp| sp.kind == TopologySpanKind::TransmembraneHelix && sp.span.len_u16() >= 15)
        .count();
    let cropped_crop_dto = SolubleCoreCropDto {
        recommended_span: rec_span,
        crop_applied: false,
        trimmed_n_term_residues: 0,
        trimmed_c_term_residues: 0,
        signal_peptide_cleavage_pos: cropped_sp,
        topology_spans: cropped_spans,
        rationale: Vec::new(),
        removed_functional_motifs: crop.removed_functional_motifs.clone(),
    };
    let cropped_longest_idr = cropped_crop_dto.max_idr_span_len();
    let mut view = base.clone();
    view.seq_len = cropped_len;
    let keep_unlocalized_curated_sp = cs == 1
        && base.has_signal_peptide
        && base.signal_peptide_provenance == Some(SignalPeptideProvenance::Curated);
    view.has_signal_peptide = cropped_sp.is_some() || keep_unlocalized_curated_sp;
    view.signal_peptide_cleavage_pos = cropped_sp;
    view.tm_helices = u8::try_from(tm_cnt).unwrap_or(u8::MAX);
    view.coiled_coils = cropped_bio.coiled_coils;
    view.longest_idr = cropped_longest_idr;
    view.max_hydro_19 = cropped_bio.max_hydro_19;
    view.gravy = cropped_bio.gravy;
    view.cys_count = cropped_bio.cys_count;
    view.aliphatic_index = cropped_bio.aliphatic_index;
    view.net_charge_ph74 = cropped_cp.expressed_charge_ph74;
    view.protein_sol_score = cropped_protein_sol;
    view.liability_motifs = cropped_motifs.iter().map(|m| m.display.clone()).collect();
    view.cleavage_profile = cropped_cp;
    view.buffer_audit = cropped_buf;
    view.boundary_cap_audit = cropped_cap;
    view.soluble_core_crop = cropped_crop_dto;
    if let Some(surf) = cropped_surface_audit {
        view.surface_audit = Some(surf.clone());
    }
    view.domains = view
        .domains
        .into_iter()
        .filter_map(|mut dom| {
            let s = dom.span.start_1based().max(cs);
            let e = dom.span.end_1based().min(ce);
            dom.span = ConstructSpan1::from_raw_1based(s, e)?;
            Some(dom)
        })
        .collect();
    view.template_mutations
        .retain(|m| m.pos_1based.get() >= cs && m.pos_1based.get() <= ce);
    view.putative_nglyc_positions
        .retain(|&p| p.get() >= cs && p.get() <= ce);
    view.inter_domain_linkers
        .retain(|lnk| lnk.span.start_1based() >= cs && lnk.span.end_1based() <= ce);
    view.violations.retain(|v| {
        v.query_pos_1based
            .is_none_or(|p| p.get() >= cs && p.get() <= ce)
    });
    view
}

fn count_cropped_post_sp_cysteines(
    raw_residues: &[Residue],
    cropped_view: &ChainViabilityDto,
) -> u16 {
    let mat_s0 = cropped_view
        .cleavage_profile
        .mature_span
        .map_or(0, |s| usize::from(s.start_1based() - 1))
        .min(raw_residues.len());
    let mat_e0 = cropped_view
        .cleavage_profile
        .mature_span
        .map_or(0, |s| usize::from(s.end_1based()))
        .min(raw_residues.len())
        .max(mat_s0);
    let sp_end0 = cropped_view
        .signal_peptide_cleavage_pos
        .map_or(0, |p| usize::from(p.get()))
        .min(raw_residues.len());
    let s0 = mat_s0.max(sp_end0).min(mat_e0);
    u16::try_from(
        raw_residues[s0..mat_e0]
            .iter()
            .filter(|&&r| r == Residue::C)
            .count(),
    )
    .unwrap_or(u16::MAX)
}
