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
use pvault_3d::dssp::{DsspAssignment, compute_dssp_secondary_structure_with_gaps};
use pvault_3d::nerf::{BackboneResidueAtoms, PEPTIDE_BREAK_C_N_DIST_SQ_MAX};
use pvault_3d::state3di::{CA_BLOCK_LEN, CaBlockAabb};
use pvault_3d::{PerResidue3dQuality, compute_experimental_bfactor_z_scores};
use pvault_core::biophysics::{
    AaComposition, BiophysicsSummaryDto, BuiltInFusionTagHit, CleavageEvalOptions,
    CleavageMatureProfileDto, ConstructCompartmentIntent, ConstructDiagnosticSeverity,
    ConstructPreFlightStatus, DsspTerminalCutEvidence, DsspTerminusCut, ExtremeCTagPolicy,
    FusionTagTerminus, IsoelectricBufferAuditDto, MIN_MATURE_CORE_LEN, MembraneNTermTopology,
    PROTEIN_SOL_MIN_RESIDUES, SignalPeptideProvenance, SolubleCoreCropDto,
    TerminalBoundaryCapAuditDto, TopologySpanDto, TopologySpanKind,
    evaluate_cleavage_and_mature_profile_with_options,
    evaluate_isoelectric_buffer_audit_with_masked_cys, evaluate_n_degron_audit,
    evaluate_target_core_boundary_caps_with_reference_and_sp, protein_sol_scaled_solubility,
};
use pvault_core::epistasis::HoistedClusterEpistasisTable;
use pvault_core::types::{
    CentroidCol0, ConstructPos1, ConstructSpan1, PolymerGapRun, PolypeptideSlice, Residue,
    SecondaryStructure, canonicalize_polymer_gap_runs, has_gap_run_at_slice, polymer_sep_slice,
};
use pvault_query::reader::CladeConservationProfile;
use pvault_query::service::discovery::PrecomputedCluster3d;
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

/// Minimum aligned residue pairs (`30`) and `>= 40%` 1D identity required before trusting a
/// 3D template for Kabsch-Sander DSSP terminal boundary cut detection (`INV-W3B-DSSP-TERMINAL-CUT-1`).
const MIN_DSSP_CUT_ALIGNED_PAIRS: usize = 30;
/// Post-snap DOMAK $N_{AB}(\text{ref\_snap})$ tertiary $C_\alpha$ contact count cap (`10`),
/// squared distance cutoff (`8.0^2 = 64.0 Å²`), and gap-aware polymer separation (`>= 6`)
/// (`INV-W3B-DSSP-NO-HALF-FOLD-SNAP-2`).
const SEVERED_FOLD_TERTIARY_CONTACT_CAP: usize = 10;
const SEVERED_FOLD_CA_CUTOFF_SQ_A2: f32 = 8.0 * 8.0;
const SEVERED_FOLD_MIN_POLYMER_SEP: usize = 6;
const MAX_DSSP_INWARD_STUB_SNAP_AA: usize = 4;

#[inline]
fn is_finite_xyz(p: [f32; 3]) -> bool {
    p[0].is_finite() && p[1].is_finite() && p[2].is_finite()
}

#[inline]
fn xyz_dist_sq(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

#[inline]
const fn same_structured_dssp_element(
    a: SecondaryStructure,
    b: SecondaryStructure,
) -> Option<SecondaryStructure> {
    match (a, b) {
        (SecondaryStructure::Helix, SecondaryStructure::Helix) => Some(SecondaryStructure::Helix),
        (SecondaryStructure::Sheet, SecondaryStructure::Sheet) => Some(SecondaryStructure::Sheet),
        _ => None,
    }
}

#[inline]
fn has_backbone_peptide_continuity(
    atoms: &[BackboneResidueAtoms],
    canon_gaps: &[PolymerGapRun],
    right_idx: usize,
) -> bool {
    if right_idx == 0 || right_idx >= atoms.len() || has_gap_run_at_slice(canon_gaps, right_idx) {
        return false;
    }
    let prev = &atoms[right_idx - 1];
    let curr = &atoms[right_idx];
    is_finite_xyz(prev.c)
        && is_finite_xyz(curr.n)
        && xyz_dist_sq(prev.c, curr.n) <= PEPTIDE_BREAK_C_N_DIST_SQ_MAX
}

fn resolve_target_core_bounds_0based(
    seq_len: usize,
    cleavage: &CleavageMatureProfileDto,
) -> (usize, usize) {
    let clamped_len = seq_len.min(usize::from(u16::MAX));
    let has_tags = !cleavage.detected_tags.is_empty() || cleavage.protease_site.is_some();
    if !has_tags {
        return (0, clamped_len);
    }
    let full_end = u16::try_from(clamped_len).unwrap_or(u16::MAX);
    let (cs1, ce1) = cleavage
        .target_core_span
        .map_or((1, full_end), |s| (s.start_1based(), s.end_1based()));
    let s0 = usize::from(cs1.saturating_sub(1)).min(clamped_len);
    let e0 = usize::from(ce1).min(clamped_len).max(s0);
    (s0, e0)
}

fn has_post_snap_tertiary_packing(
    atoms: &[BackboneResidueAtoms],
    canon_gaps: &[PolymerGapRun],
    excised_range: core::ops::Range<usize>,
    core_range: core::ops::Range<usize>,
) -> bool {
    let exc_lo = excised_range.start.min(atoms.len());
    let exc_hi = excised_range.end.min(atoms.len());
    let core_lo = core_range.start.min(atoms.len());
    let core_hi = core_range.end.min(atoms.len());
    if exc_lo >= exc_hi || core_lo >= core_hi {
        return false;
    }
    let core_blocks = CaBlockAabb::from_points_with(&atoms[core_lo..core_hi], |a| a.ca);
    let mut contacts = 0usize;
    for (i, atom_i) in atoms.iter().enumerate().take(exc_hi).skip(exc_lo) {
        if !is_finite_xyz(atom_i.ca) {
            continue;
        }
        for (b_idx, block) in core_blocks.iter().enumerate() {
            if block.min_dist_sq_to_point(atom_i.ca) >= SEVERED_FOLD_CA_CUTOFF_SQ_A2 {
                continue;
            }
            let j_lo = core_lo + b_idx * CA_BLOCK_LEN;
            let j_hi = (j_lo + CA_BLOCK_LEN).min(core_hi);
            for (j, atom_j) in atoms.iter().enumerate().take(j_hi).skip(j_lo) {
                if !is_finite_xyz(atom_j.ca) {
                    continue;
                }
                if polymer_sep_slice(canon_gaps, i, j) >= SEVERED_FOLD_MIN_POLYMER_SEP
                    && xyz_dist_sq(atom_i.ca, atom_j.ca) < SEVERED_FOLD_CA_CUTOFF_SQ_A2
                {
                    contacts += 1;
                    if contacts >= SEVERED_FOLD_TERTIARY_CONTACT_CAP {
                        return true;
                    }
                }
            }
        }
    }
    false
}

/// Hoisted per-chain 3D Kabsch-Sander DSSP terminal boundary cut context shared across raw and
/// `CroppedCore` slices (`INV-W3B-DSSP-TERMINAL-CUT-1`, `INV-W3B-DSSP-NO-HALF-FOLD-SNAP-2`).
pub(crate) struct DsspChainBoundaryCtx<'a> {
    p3d: &'a PrecomputedCluster3d,
    proj: &'a crate::projection::AtomConstructProjection,
    cargo_offset0: usize,
    cargo_len: usize,
    is_exact_member: bool,
    raw_core_s0: usize,
    raw_core_e0: usize,
    canon_gaps: Cow<'a, [PolymerGapRun]>,
    quality: PerResidue3dQuality<'a>,
    exp_z: Option<Vec<f32>>,
    dssp_cache: Option<DsspAssignment>,
}

struct DsspSliceBoundarySpec<'a> {
    raw_slice: PolypeptideSlice<'a>,
    slice_offset0: usize,
    slice_len: usize,
    slice_cleavage: &'a CleavageMatureProfileDto,
}

#[derive(Copy, Clone)]
enum SingleTerminusSnapCandidate {
    NTerminus {
        core_n_cargo0: usize,
        core_c_cargo0: usize,
        ref_n0: usize,
        local_eval_s1: u16,
        core_len: usize,
    },
    CTerminus {
        core_n_cargo0: usize,
        core_c_cargo0: usize,
        ref_c0: usize,
        local_eval_e1: u16,
        core_len: usize,
    },
}

impl<'a> DsspChainBoundaryCtx<'a> {
    fn try_build(
        input: &'a super::SingleChainAuditInput<'a>,
        raw_core_bounds: (usize, usize),
    ) -> Option<Self> {
        let p3d = input.spine.pre_resolved_3d.as_deref()?;
        let proj = input.spine.core.projection.as_ref()?;
        let atoms0 = &p3d.atoms0;
        let active_res = p3d.active_3d_residues();
        if atoms0.len() < MIN_MATURE_CORE_LEN || active_res.len() != atoms0.len() {
            return None;
        }
        let cargo_residues = &input.chain.residues;
        let cov = proj.projected_identity_and_coverage(active_res, cargo_residues, 0);
        if cov.aligned_pairs < MIN_DSSP_CUT_ALIGNED_PAIRS
            || cov.exact_matches.saturating_mul(5) < cov.aligned_pairs.saturating_mul(2)
        {
            return None;
        }
        let cargo_offset0 = input.builtin_fusion.map_or(0, |h| {
            usize::from(h.cargo_span_1based.start_1based().saturating_sub(1))
        });
        let canon_gaps =
            canonicalize_polymer_gap_runs(&p3d.resolved_3d.ensemble.state0.gap_runs, atoms0.len());
        let quality = p3d.quality_track();
        let exp_z = match quality {
            PerResidue3dQuality::ExperimentalHalfBFactor(qs) => {
                Some(compute_experimental_bfactor_z_scores(qs, atoms0.len()))
            }
            PerResidue3dQuality::Unannotated | PerResidue3dQuality::PredictedPlddt(_) => None,
        };
        Some(Self {
            p3d,
            proj,
            cargo_offset0,
            cargo_len: cargo_residues.len(),
            is_exact_member: input.exact_member_anchor.is_some(),
            raw_core_s0: raw_core_bounds.0,
            raw_core_e0: raw_core_bounds.1,
            canon_gaps,
            quality,
            exp_z,
            dssp_cache: None,
        })
    }

    fn candidate_n_cut_atom(&self, core_n_cargo0: usize) -> Option<usize> {
        let ref_n0 = self
            .proj
            .construct_to_atom
            .get(core_n_cargo0)
            .copied()
            .flatten()?;
        if ref_n0 == 0 || ref_n0 >= self.p3d.atoms0.len() {
            return None;
        }
        let next_mapped = self
            .proj
            .construct_to_atom
            .get(core_n_cargo0.checked_add(1)?)
            .copied()
            .flatten()?;
        if next_mapped != ref_n0 + 1 {
            return None;
        }
        if !has_backbone_peptide_continuity(&self.p3d.atoms0, self.canon_gaps.as_ref(), ref_n0) {
            return None;
        }
        let ez = self.exp_z.as_deref();
        (self.quality.is_globular_structured_at(ez, ref_n0 - 1)
            && self.quality.is_globular_structured_at(ez, ref_n0))
        .then_some(ref_n0)
    }

    fn candidate_c_cut_atom(&self, core_c_cargo0: usize) -> Option<usize> {
        let ref_c0 = self
            .proj
            .construct_to_atom
            .get(core_c_cargo0)
            .copied()
            .flatten()?;
        if ref_c0 + 1 >= self.p3d.atoms0.len() {
            return None;
        }
        let prev_mapped = self
            .proj
            .construct_to_atom
            .get(core_c_cargo0.checked_sub(1)?)
            .copied()
            .flatten()?;
        if prev_mapped + 1 != ref_c0 {
            return None;
        }
        if !has_backbone_peptide_continuity(&self.p3d.atoms0, self.canon_gaps.as_ref(), ref_c0 + 1)
        {
            return None;
        }
        let ez = self.exp_z.as_deref();
        (self.quality.is_globular_structured_at(ez, ref_c0)
            && self.quality.is_globular_structured_at(ez, ref_c0 + 1))
        .then_some(ref_c0)
    }

    fn mapped_core_atom_extrema(
        &self,
        core_n_cargo0: usize,
        core_c_cargo0: usize,
    ) -> Option<(usize, usize)> {
        let mut min_a = usize::MAX;
        let mut max_a = 0usize;
        let mut found = false;
        for q_idx in core_n_cargo0..=core_c_cargo0 {
            if let Some(a_idx) = self.proj.construct_to_atom.get(q_idx).copied().flatten()
                && a_idx < self.p3d.atoms0.len()
            {
                min_a = min_a.min(a_idx);
                max_a = max_a.max(a_idx);
                found = true;
            }
        }
        found.then_some((min_a, max_a))
    }

    fn find_single_terminus_inward_snap(
        &self,
        dssp: &DsspAssignment,
        cand: SingleTerminusSnapCandidate,
    ) -> Option<u16> {
        let atoms = &self.p3d.atoms0;
        let gaps = self.canon_gaps.as_ref();
        match cand {
            SingleTerminusSnapCandidate::NTerminus {
                core_n_cargo0,
                core_c_cargo0,
                ref_n0,
                local_eval_s1,
                core_len,
            } => {
                let (_, max_mapped) =
                    self.mapped_core_atom_extrema(core_n_cargo0, core_c_cargo0)?;
                for delta in 1..=MAX_DSSP_INWARD_STUB_SNAP_AA {
                    if core_len.saturating_sub(delta) < MIN_MATURE_CORE_LEN {
                        break;
                    }
                    let q_next = core_n_cargo0.checked_add(delta)?;
                    let a_next = ref_n0.checked_add(delta)?;
                    if self.proj.construct_to_atom.get(q_next).copied().flatten() != Some(a_next)
                        || !has_backbone_peptide_continuity(atoms, gaps, a_next)
                    {
                        break;
                    }
                    if matches!(
                        dssp.states.get(a_next),
                        Some(SecondaryStructure::Turn | SecondaryStructure::Loop)
                    ) {
                        if a_next > max_mapped {
                            return None;
                        }
                        let packed = has_post_snap_tertiary_packing(
                            atoms,
                            gaps,
                            0..a_next,
                            a_next..(max_mapped + 1),
                        );
                        return (!packed).then(|| {
                            local_eval_s1.saturating_add(u16::try_from(delta).unwrap_or(0))
                        });
                    }
                }
                None
            }
            SingleTerminusSnapCandidate::CTerminus {
                core_n_cargo0,
                core_c_cargo0,
                ref_c0,
                local_eval_e1,
                core_len,
            } => {
                let (min_mapped, _) =
                    self.mapped_core_atom_extrema(core_n_cargo0, core_c_cargo0)?;
                for delta in 1..=MAX_DSSP_INWARD_STUB_SNAP_AA {
                    if core_len.saturating_sub(delta) < MIN_MATURE_CORE_LEN {
                        break;
                    }
                    let q_prev = core_c_cargo0.checked_sub(delta)?;
                    let a_prev = ref_c0.checked_sub(delta)?;
                    if self.proj.construct_to_atom.get(q_prev).copied().flatten() != Some(a_prev)
                        || !has_backbone_peptide_continuity(atoms, gaps, a_prev + 1)
                    {
                        break;
                    }
                    if matches!(
                        dssp.states.get(a_prev),
                        Some(SecondaryStructure::Turn | SecondaryStructure::Loop)
                    ) {
                        if a_prev < min_mapped {
                            return None;
                        }
                        let packed = has_post_snap_tertiary_packing(
                            atoms,
                            gaps,
                            (a_prev + 1)..atoms.len(),
                            min_mapped..(a_prev + 1),
                        );
                        return (!packed).then(|| {
                            local_eval_e1.saturating_sub(u16::try_from(delta).unwrap_or(0))
                        });
                    }
                }
                None
            }
        }
    }

    fn resolve_slice_single_terminus_snaps(
        &self,
        dssp: &DsspAssignment,
        n_elem: Option<(usize, SecondaryStructure)>,
        c_elem: Option<(usize, SecondaryStructure)>,
        cargo_bounds: (Option<usize>, Option<usize>),
        local_bounds: (u16, u16, usize),
    ) -> (Option<u16>, Option<u16>) {
        let (local_eval_s1, local_eval_e1, core_len) = local_bounds;
        match (n_elem, c_elem, cargo_bounds.0, cargo_bounds.1) {
            (Some((ref_n0, _)), None, Some(cn0), Some(cc0)) if cn0 <= cc0 => (
                self.find_single_terminus_inward_snap(
                    dssp,
                    SingleTerminusSnapCandidate::NTerminus {
                        core_n_cargo0: cn0,
                        core_c_cargo0: cc0,
                        ref_n0,
                        local_eval_s1,
                        core_len,
                    },
                ),
                None,
            ),
            (None, Some((ref_c0, _)), Some(cn0), Some(cc0)) if cn0 <= cc0 => (
                None,
                self.find_single_terminus_inward_snap(
                    dssp,
                    SingleTerminusSnapCandidate::CTerminus {
                        core_n_cargo0: cn0,
                        core_c_cargo0: cc0,
                        ref_c0,
                        local_eval_e1,
                        core_len,
                    },
                ),
            ),
            _ => (None, None),
        }
    }

    fn evaluate_slice_cuts(&mut self, spec: &DsspSliceBoundarySpec<'_>) -> DsspTerminalCutEvidence {
        let (local_core_s0, local_core_e0) =
            resolve_target_core_bounds_0based(spec.slice_len, spec.slice_cleavage);
        let core_len = local_core_e0.saturating_sub(local_core_s0);
        if core_len < MIN_MATURE_CORE_LEN {
            return DsspTerminalCutEvidence::default();
        }
        let eval_core_s0 = spec.slice_offset0.saturating_add(local_core_s0);
        let eval_core_e0 = spec.slice_offset0.saturating_add(local_core_e0);
        let bio_n_uncropped =
            spec.raw_slice.termini().has_intact_n_term() && eval_core_s0 <= self.raw_core_s0;
        let bio_c_uncropped =
            spec.raw_slice.termini().has_intact_c_term() && eval_core_e0 >= self.raw_core_e0;
        let is_native_met1_initiator =
            bio_n_uncropped && spec.raw_slice.residues().get(eval_core_s0) == Some(&Residue::M);
        let n_exempt = is_native_met1_initiator || (self.is_exact_member && bio_n_uncropped);
        let c_exempt = self.is_exact_member && bio_c_uncropped;

        let core_n_cargo0 = eval_core_s0
            .checked_sub(self.cargo_offset0)
            .filter(|&i| i < self.cargo_len);
        let core_c_cargo0 = eval_core_e0
            .checked_sub(1)
            .and_then(|e| e.checked_sub(self.cargo_offset0))
            .filter(|&i| i < self.cargo_len);
        let n_cand = (!n_exempt)
            .then(|| core_n_cargo0.and_then(|n0| self.candidate_n_cut_atom(n0)))
            .flatten();
        let c_cand = (!c_exempt)
            .then(|| core_c_cargo0.and_then(|c0| self.candidate_c_cut_atom(c0)))
            .flatten();
        if n_cand.is_none() && c_cand.is_none() {
            return DsspTerminalCutEvidence::default();
        }

        if self.dssp_cache.is_none() {
            let active_res = self.p3d.active_3d_residues();
            self.dssp_cache = Some(compute_dssp_secondary_structure_with_gaps(
                &self.p3d.atoms0,
                Some(active_res),
                self.canon_gaps.as_ref(),
            ));
        }
        let Some(dssp) = self.dssp_cache.as_ref() else {
            return DsspTerminalCutEvidence::default();
        };
        let n_elem = n_cand.and_then(|ref_n0| {
            let prev = dssp.states.get(ref_n0 - 1).copied()?;
            let curr = dssp.states.get(ref_n0).copied()?;
            same_structured_dssp_element(prev, curr).map(|el| (ref_n0, el))
        });
        let c_elem = c_cand.and_then(|ref_c0| {
            let curr = dssp.states.get(ref_c0).copied()?;
            let next = dssp.states.get(ref_c0 + 1).copied()?;
            same_structured_dssp_element(curr, next).map(|el| (ref_c0, el))
        });
        if n_elem.is_none() && c_elem.is_none() {
            return DsspTerminalCutEvidence::default();
        }

        let local_eval_s1 = u16::try_from(local_core_s0.saturating_add(1)).unwrap_or(u16::MAX);
        let local_eval_e1 = u16::try_from(local_core_e0).unwrap_or(u16::MAX);
        let (n_snap, c_snap) = self.resolve_slice_single_terminus_snaps(
            dssp,
            n_elem,
            c_elem,
            (core_n_cargo0, core_c_cargo0),
            (local_eval_s1, local_eval_e1, core_len),
        );
        DsspTerminalCutEvidence {
            n_cut: n_elem.map(|(_, element)| DsspTerminusCut {
                element,
                construct_pos_1based: local_eval_s1,
                inward_loop_snap_1based: n_snap,
            }),
            c_cut: c_elem.map(|(_, element)| DsspTerminusCut {
                element,
                construct_pos_1based: local_eval_e1,
                inward_loop_snap_1based: c_snap,
            }),
            eval_start_1based: local_eval_s1,
            eval_end_1based: local_eval_e1,
            full_seq_len: u16::try_from(spec.slice_len).unwrap_or(u16::MAX),
        }
    }
}

fn build_dssp_ctx_and_upgrade_raw_boundary_caps<'a>(
    input: &'a super::SingleChainAuditInput<'a>,
    raw_slice: PolypeptideSlice<'_>,
    cleavage_profile: &CleavageMatureProfileDto,
    boundary_cap_audit: &mut TerminalBoundaryCapAuditDto,
) -> Option<DsspChainBoundaryCtx<'a>> {
    let raw_core_bounds = resolve_target_core_bounds_0based(raw_slice.len(), cleavage_profile);
    let mut ctx = DsspChainBoundaryCtx::try_build(input, raw_core_bounds)?;
    let evidence = ctx.evaluate_slice_cuts(&DsspSliceBoundarySpec {
        raw_slice,
        slice_offset0: 0,
        slice_len: raw_slice.len(),
        slice_cleavage: cleavage_profile,
    });
    boundary_cap_audit.apply_dssp_3d_terminal_cuts(evidence);
    Some(ctx)
}

fn build_initial_chain_viability_dto(
    parts: &mut ChainViabilityBuildParts<'_>,
    boundary_cap_audit: TerminalBoundaryCapAuditDto,
    protein_sol_score: Option<f32>,
    liability_motif_strings: Vec<String>,
    nglyc_spans: &[ConstructSpan1],
) -> ChainViabilityDto {
    let input = parts.input;
    let chain = input.expressed_chain;
    let bio = &parts.bio;
    ChainViabilityDto {
        chain_id: u32::try_from(input.idx + 1).unwrap_or(1),
        identical_to_chain_id: None,
        header: chain.header.clone(),
        seq_len: chain.residues.len(),
        matched_accession: parts.annotations.matched_accession.take(),
        matched_seq_id: parts.annotations.matched_seq_id,
        cluster_id: parts.annotations.cluster_id,
        family_name: parts.annotations.family_name.take(),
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
        compartment_hints: std::mem::take(&mut parts.annotations.compartment_hints),
        cofactors: std::mem::take(&mut parts.cofactors),
        backup_orthologs: std::mem::take(&mut parts.backup_orthologs),
        cleavage_profile: std::mem::take(&mut parts.cleavage_profile),
        buffer_audit: std::mem::take(&mut parts.buffer_audit),
        cropped_buffer_audit: parts.cropped_buffer_audit.take(),
        boundary_cap_audit,
        soluble_core_crop: parts.soluble_core_crop.clone(),
        domains: std::mem::take(&mut parts.domains),
        template_mutations: std::mem::take(&mut parts.template_mutations),
        putative_nglyc_positions: nglyc_spans.iter().map(|s| s.start()).collect(),
        inter_domain_linkers: std::mem::take(&mut parts.inter_domain_linkers),
        recommended_variants: Vec::new(),
        violations: std::mem::take(&mut parts.evo_3d.violations),
        construct_fitness: parts.evo_3d.construct_fitness.take(),
        surface_audit: parts.evo_3d.surface_audit.take(),
        construct_rescue: parts.evo_3d.construct_rescue.take(),
        epistasis_gating_mode: parts.epistasis_gating_mode,
        epistasis: parts.epistasis.take(),
    }
}

pub(super) fn assemble_and_finalize_chain_viability(
    mut parts: ChainViabilityBuildParts<'_>,
    nglyc_spans: &[ConstructSpan1],
    raw_membrane_n_term_topology: MembraneNTermTopology,
) -> (ChainViabilityDto, ChainTwoSliceDiagnostics) {
    let input = parts.input;
    let chain = input.expressed_chain;
    let liability_motif_strings = parts
        .liability_motifs
        .iter()
        .map(|m| m.display.clone())
        .collect();
    let raw_slice = chain.as_polypeptide_slice();
    let mut boundary_cap_audit = std::mem::take(&mut parts.boundary_cap_audit);
    let mut dssp_boundary_ctx = build_dssp_ctx_and_upgrade_raw_boundary_caps(
        input,
        raw_slice,
        &parts.cleavage_profile,
        &mut boundary_cap_audit,
    );
    let protein_sol_score = compute_cytosolic_protein_sol_for_mature_slice(
        &chain.residues,
        parts.cleavage_profile.mature_span,
        parts.cleavage_profile.mature_len,
        input.query.intent,
    );
    let mut dto = build_initial_chain_viability_dto(
        &mut parts,
        boundary_cap_audit,
        protein_sol_score,
        liability_motif_strings,
        nglyc_spans,
    );
    let evo_3d = &parts.evo_3d;
    let cofactor_pocket_mask = evo_3d
        .extra_cofactor_pocket_mask
        .as_deref()
        .unwrap_or(parts.cofactor_pocket_mask.as_ref());
    let finalize_meta = ChainEvoFinalizeMeta {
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
        liability_motifs: &parts.liability_motifs,
        cytoplasmic_nterm_alignment: parts.cytoplasmic_nterm_alignment,
    };
    let diags = attach_variants_and_finalize_diagnostics(
        &mut dto,
        raw_slice,
        input.query,
        &finalize_meta,
        dssp_boundary_ctx.as_mut(),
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
    dssp_boundary_ctx: Option<&mut DsspChainBoundaryCtx<'_>>,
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
        dssp_boundary_ctx,
        (nglyc_spans, raw_membrane_n_term_topology),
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
        vault_name: query.vault_name,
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

fn evaluate_cropped_cleavage_and_dssp_cap(
    raw_slice: PolypeptideSlice<'_>,
    cropped_poly: PolypeptideSlice<'_>,
    crop_bounds: (usize, usize),
    intent: ConstructCompartmentIntent,
    evo_meta: &ChainEvoFinalizeMeta<'_>,
    non_titratable_cys_masked: u16,
    dssp_boundary_ctx: Option<&mut DsspChainBoundaryCtx<'_>>,
) -> (CleavageMatureProfileDto, TerminalBoundaryCapAuditDto) {
    let (crop_s0, crop_e0) = crop_bounds;
    let cropped_opts = evo_meta.cleavage_opts.for_cropped_slice(
        crop_s0,
        crop_e0,
        raw_slice.len(),
        non_titratable_cys_masked,
    );
    let mut cropped_cp =
        evaluate_cleavage_and_mature_profile_with_options(cropped_poly, intent, cropped_opts);
    let mut cropped_cap = evaluate_target_core_boundary_caps_with_reference_and_sp(
        cropped_poly,
        &cropped_cp,
        evo_meta.centroid_residues,
        evo_meta.cleavage_opts.sp_override,
    );
    if let Some(dssp_ctx) = dssp_boundary_ctx {
        let evidence = dssp_ctx.evaluate_slice_cuts(&DsspSliceBoundarySpec {
            raw_slice,
            slice_offset0: crop_s0,
            slice_len: cropped_poly.len(),
            slice_cleavage: &cropped_cp,
        });
        cropped_cap.apply_dssp_3d_terminal_cuts(evidence);
    }
    let crop_offset = u16::try_from(crop_s0).unwrap_or(u16::MAX);
    rebase_cropped_cleavage_and_cap(&mut cropped_cp, &mut cropped_cap, crop_offset);
    (cropped_cp, cropped_cap)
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
    dssp_boundary_ctx: Option<&mut DsspChainBoundaryCtx<'_>>,
    (nglyc_spans, raw_membrane_n_term_topology): (&[ConstructSpan1], MembraneNTermTopology),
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
    let (cropped_cp, cropped_cap) = evaluate_cropped_cleavage_and_dssp_cap(
        raw_slice,
        cropped_poly,
        (crop_s0, crop_e0),
        query.intent,
        evo_meta,
        cropped_buf.non_titratable_cys_masked,
        dssp_boundary_ctx,
    );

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
        vault_name: query.vault_name,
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

#[cfg(test)]
mod wave3b_dssp_boundary_tests {
    use super::*;
    use crate::chain_eval::PrecomputedChainSpine;
    use crate::projection::AtomConstructProjection;
    use crate::surface_and_rescue::PrecomputedChainSpineCore;
    use pvault_core::biophysics::{BuiltInFusionTagHit, BuiltInFusionTagKind, FusionTagTerminus};
    use pvault_core::types::{CanonicalSpan0, P3dChainId, PolymerGapRun, SequenceTermini};
    use pvault_query::colabfold::ParsedFastaChain;
    use std::f32::consts::PI;
    use std::sync::Arc;

    fn parse_res(s: &str) -> Vec<Residue> {
        s.bytes().filter_map(Residue::from_ascii).collect()
    }

    fn make_polar_helix_backbone(len: usize) -> (Vec<Residue>, Vec<BackboneResidueAtoms>) {
        // Non-periodic polar/turn sequence defeats 1D `is_structured_helix_or_sheet_former` while
        // keeping Kabsch-Sander H-bond donors (no Prolines) and guaranteeing unique SW alignment.
        const ALPHABET: &[u8] = b"STDNKERQ";
        let mut state: u32 = 0x5EED_CAFE;
        let seq: Vec<Residue> = (0..len)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let idx = ((state >> 24) as usize) % ALPHABET.len();
                Residue::from_ascii(ALPHABET[idx]).expect("valid aa")
            })
            .collect();
        let deg = PI / 180.0;
        let angles = vec![(-57.0 * deg, -47.0 * deg, PI); len];
        let atoms = pvault_3d::nerf::synthesize_ideal_backbone(&seq, &angles);
        (seq, atoms)
    }

    fn make_p3d_with_quality_and_gaps(
        seq: &[Residue],
        atoms: Vec<BackboneResidueAtoms>,
        plddt: Vec<u8>,
        gap_runs: Vec<PolymerGapRun>,
    ) -> PrecomputedCluster3d {
        let mut frame0 = pvault_3d::nerf::AnchoredTorsionFrame::from_cartesian(seq, &atoms, None)
            .expect("cartesian frame");
        frame0.quality_q = plddt;
        frame0.gap_runs = gap_runs;
        PrecomputedCluster3d {
            rep_residues: seq.to_vec(),
            resolved_3d: pvault_storage::p3d::ResolvedSequenceEnsemble3D {
                source: pvault_storage::p3d::EnsembleResolutionSource::LinkedStructureVault {
                    chain_id: P3dChainId::new(0).expect("cid"),
                },
                structure_source: Some(pvault_core::types::StructureSource::AlphaFold3),
                license: None,
                chain_residues: seq.to_vec(),
                ensemble: pvault_storage::p3d::StoredEnsemble3D {
                    state0: frame0,
                    variant_deltas: Vec::new(),
                },
                states_3di: None,
                span: CanonicalSpan0::from_raw(0, u16::try_from(seq.len()).unwrap_or(u16::MAX)),
                full_chain_len: u16::try_from(seq.len()).ok(),
                seqres_n_lead: 0,
                seqres_c_tail: 0,
                mean_plddt: Some(90),
                mean_b_factor: None,
                resolution_angstroms: None,
                primary_accession: Some("AF-SYNTH-F1".to_owned()),
                secondary_accession: None,
                bound_cofactors: Vec::new(),
                cofactor_contact_positions: Vec::new(),
            },
            atoms0: atoms,
        }
    }

    fn make_parsed_chain(residues: Vec<Residue>) -> ParsedFastaChain {
        ParsedFastaChain {
            chain_id: 1,
            header: "TEST".to_owned(),
            raw_header: "TEST".to_owned(),
            residues,
            termini: SequenceTermini::BOTH_INTACT,
        }
    }

    fn make_spine_with_p3d(
        p3d: PrecomputedCluster3d,
        cargo_residues: &[Residue],
    ) -> PrecomputedChainSpine {
        let proj = AtomConstructProjection::build(&p3d, cargo_residues);
        let mut spine = PrecomputedChainSpine::empty_short_circuit(cargo_residues.len());
        spine.pre_resolved_3d = Some(Arc::new(p3d));
        spine.core = PrecomputedChainSpineCore {
            projection: Some(proj),
            ..PrecomputedChainSpineCore::empty_short_circuit()
        };
        spine
    }

    fn build_two_helix_domains_with_coil_linker() -> (Vec<Residue>, Vec<BackboneResidueAtoms>) {
        // Domain 1: 0..32 (polar α-helix), Coil linker: 32..40 (extended), Domain 2: 40..72 (polar α-helix).
        let (mut seq, _) = make_polar_helix_backbone(72);
        let deg = PI / 180.0;
        let mut angles = vec![(-57.0 * deg, -47.0 * deg, PI); 72];
        for a in &mut angles[32..40] {
            *a = (-140.0 * deg, 145.0 * deg, PI);
        }
        seq[32] = Residue::G;
        seq[33] = Residue::S;
        seq[34] = Residue::G;
        seq[35] = Residue::S;
        seq[36] = Residue::G;
        seq[37] = Residue::S;
        seq[38] = Residue::G;
        seq[39] = Residue::S;
        let atoms = pvault_3d::nerf::synthesize_ideal_backbone(&seq, &angles);
        (seq, atoms)
    }

    fn make_monomer_audit_input<'a>(
        expressed_chain: &'a ParsedFastaChain,
        chain: &'a ParsedFastaChain,
        query: &'a ConstructAuditQuery<'a>,
        spine: &'a PrecomputedChainSpine,
    ) -> super::super::SingleChainAuditInput<'a> {
        super::super::SingleChainAuditInput {
            idx: 0,
            execution_mode: ChainAuditExecutionMode::FullProtein,
            stoichiometry: super::super::ComplexStoichiometryKind::Monomer,
            paired_tax_ids: &[],
            expressed_chain,
            chain,
            builtin_fusion: None,
            cluster_hits: &[],
            exact_member_anchor: None,
            bundle_opt: None,
            query,
            forced_cid: None,
            seeded_unique_member_sid: None,
            spine,
        }
    }

    #[test]
    fn wave3b_dssp_detects_polar_both_termini_cut_where_1d_heuristic_misses() {
        let (tpl_seq, tpl_atoms) = make_polar_helix_backbone(60);
        let p3d = make_p3d_with_quality_and_gaps(&tpl_seq, tpl_atoms, vec![92u8; 60], Vec::new());
        let trunc_seq = tpl_seq[10..50].to_vec();
        let trunc_chain = make_parsed_chain(trunc_seq.clone());
        let spine = make_spine_with_p3d(p3d, &trunc_seq);
        let q = ConstructAuditQuery::new("");
        let input = make_monomer_audit_input(&trunc_chain, &trunc_chain, &q, &spine);
        let cp = evaluate_cleavage_and_mature_profile_with_options(
            trunc_chain.as_polypeptide_slice(),
            ConstructCompartmentIntent::Cytosolic,
            CleavageEvalOptions::default(),
        );
        let mut cap = evaluate_target_core_boundary_caps_with_reference_and_sp(
            trunc_chain.as_polypeptide_slice(),
            &cp,
            Some(&tpl_seq),
            pvault_core::biophysics::SignalPeptideOverride::Predicted,
        );
        assert!(
            !cap.cuts_structured_element,
            "1D propensity heuristic misses polar helix cut"
        );
        let mut ctx = DsspChainBoundaryCtx::try_build(&input, (0, trunc_seq.len()))
            .expect("valid DSSP boundary ctx");
        let ev = ctx.evaluate_slice_cuts(&DsspSliceBoundarySpec {
            raw_slice: trunc_chain.as_polypeptide_slice(),
            slice_offset0: 0,
            slice_len: trunc_seq.len(),
            slice_cleavage: &cp,
        });
        assert!(ev.n_cut.is_some() && ev.c_cut.is_some());
        assert_eq!(ev.n_cut.expect("n_cut").element, SecondaryStructure::Helix);
        assert_eq!(ev.n_cut.expect("n_cut").inward_loop_snap_1based, None);
        assert_eq!(ev.c_cut.expect("c_cut").inward_loop_snap_1based, None);
        cap.apply_dssp_3d_terminal_cuts(ev);
        assert!(cap.cuts_structured_element);
        assert!(!cap.has_actionable_snap(1, 40));
    }

    #[test]
    fn wave3b_dssp_abstains_on_low_plddt_polymer_gaps_partial_bijection_and_remote_template() {
        let (tpl_seq, tpl_atoms) = make_polar_helix_backbone(60);
        let trunc_seq = tpl_seq[10..50].to_vec();
        let trunc_chain = make_parsed_chain(trunc_seq.clone());
        let q = ConstructAuditQuery::new("");
        let cp = evaluate_cleavage_and_mature_profile_with_options(
            trunc_chain.as_polypeptide_slice(),
            ConstructCompartmentIntent::Cytosolic,
            CleavageEvalOptions::default(),
        );

        let p3d_low =
            make_p3d_with_quality_and_gaps(&tpl_seq, tpl_atoms.clone(), vec![55u8; 60], Vec::new());
        let spine_low = make_spine_with_p3d(p3d_low, &trunc_seq);
        let input_low = make_monomer_audit_input(&trunc_chain, &trunc_chain, &q, &spine_low);
        let mut ctx_low =
            DsspChainBoundaryCtx::try_build(&input_low, (0, trunc_seq.len())).expect("ctx");
        let ev_low = ctx_low.evaluate_slice_cuts(&DsspSliceBoundarySpec {
            raw_slice: trunc_chain.as_polypeptide_slice(),
            slice_offset0: 0,
            slice_len: trunc_seq.len(),
            slice_cleavage: &cp,
        });
        assert!(ev_low.n_cut.is_none() && ev_low.c_cut.is_none());

        let p3d_gap = make_p3d_with_quality_and_gaps(
            &tpl_seq,
            tpl_atoms.clone(),
            vec![92u8; 60],
            vec![PolymerGapRun::new(10, 2), PolymerGapRun::new(50, 2)],
        );
        let spine_gap = make_spine_with_p3d(p3d_gap, &trunc_seq);
        let input_gap = make_monomer_audit_input(&trunc_chain, &trunc_chain, &q, &spine_gap);
        let mut ctx_gap =
            DsspChainBoundaryCtx::try_build(&input_gap, (0, trunc_seq.len())).expect("ctx");
        let ev_gap = ctx_gap.evaluate_slice_cuts(&DsspSliceBoundarySpec {
            raw_slice: trunc_chain.as_polypeptide_slice(),
            slice_offset0: 0,
            slice_len: trunc_seq.len(),
            slice_cleavage: &cp,
        });
        assert!(ev_gap.n_cut.is_none() && ev_gap.c_cut.is_none());

        let mut p3d_mismatch =
            make_p3d_with_quality_and_gaps(&tpl_seq, tpl_atoms.clone(), vec![92u8; 60], Vec::new());
        p3d_mismatch.resolved_3d.chain_residues.clear();
        p3d_mismatch.rep_residues.extend_from_slice(&tpl_seq[..15]);
        let spine_mm = make_spine_with_p3d(p3d_mismatch, &trunc_seq);
        let input_mm = make_monomer_audit_input(&trunc_chain, &trunc_chain, &q, &spine_mm);
        assert!(
            DsspChainBoundaryCtx::try_build(&input_mm, (0, trunc_seq.len())).is_none(),
            "active_3d_residues.len() != atoms0.len() must fail closed"
        );

        let unrelated_chain = make_parsed_chain(vec![Residue::A; 40]);
        let p3d_rel =
            make_p3d_with_quality_and_gaps(&tpl_seq, tpl_atoms, vec![92u8; 60], Vec::new());
        let spine_rel = make_spine_with_p3d(p3d_rel, &unrelated_chain.residues);
        let input_rel =
            make_monomer_audit_input(&unrelated_chain, &unrelated_chain, &q, &spine_rel);
        assert!(
            DsspChainBoundaryCtx::try_build(&input_rel, (0, 40)).is_none(),
            "< 40% identity template must abstain cleanly"
        );
    }

    #[test]
    fn wave3b_dssp_coil_crop_and_mbp_tev_wt_cropped_core_tag_invariance() {
        let (tpl_seq, tpl_atoms) = build_two_helix_domains_with_coil_linker();
        let p3d = make_p3d_with_quality_and_gaps(
            &tpl_seq,
            tpl_atoms.clone(),
            vec![92u8; tpl_seq.len()],
            Vec::new(),
        );
        let dom1_crop = tpl_seq[..36].to_vec();
        let dom1_chain = make_parsed_chain(dom1_crop.clone());
        let spine = make_spine_with_p3d(p3d, &dom1_crop);
        let q = ConstructAuditQuery::new("");
        let input = make_monomer_audit_input(&dom1_chain, &dom1_chain, &q, &spine);
        let cp = evaluate_cleavage_and_mature_profile_with_options(
            dom1_chain.as_polypeptide_slice(),
            ConstructCompartmentIntent::Cytosolic,
            CleavageEvalOptions::default(),
        );
        let mut ctx = DsspChainBoundaryCtx::try_build(&input, (0, dom1_crop.len())).expect("ctx");
        let ev = ctx.evaluate_slice_cuts(&DsspSliceBoundarySpec {
            raw_slice: dom1_chain.as_polypeptide_slice(),
            slice_offset0: 0,
            slice_len: dom1_crop.len(),
            slice_cleavage: &cp,
        });
        assert!(ev.n_cut.is_none() && ev.c_cut.is_none());

        let mut wt_tpl_seq = tpl_seq;
        wt_tpl_seq[10] = Residue::M;
        let p3d_wt = make_p3d_with_quality_and_gaps(
            &wt_tpl_seq,
            tpl_atoms,
            vec![92u8; wt_tpl_seq.len()],
            Vec::new(),
        );
        let mut cargo_wt = wt_tpl_seq[10..50].to_vec();
        cargo_wt.extend_from_slice(&parse_res("GGGGGGGGGG"));
        let mut expressed_wt = parse_res("MGSSHHHHHHSSGENLYFQG");
        expressed_wt.extend_from_slice(&cargo_wt);
        let exp_chain = make_parsed_chain(expressed_wt.clone());
        let cargo_chain = make_parsed_chain(cargo_wt.clone());
        let spine_wt = make_spine_with_p3d(p3d_wt, &cargo_wt);
        let mut input_wt = make_monomer_audit_input(&exp_chain, &cargo_chain, &q, &spine_wt);
        input_wt.builtin_fusion = Some(BuiltInFusionTagHit {
            kind: BuiltInFusionTagKind::Mbp,
            tag_label: "N-term MBP fusion",
            protease_label: "TEV",
            terminus: FusionTagTerminus::NTerm,
            tag_span_1based: ConstructSpan1::from_raw_1based(1, 20).expect("tag span"),
            scissile_cut_0based: 20,
            motif_recognition_end_0based: 20,
            cargo_span_1based: ConstructSpan1::from_raw_1based(
                21,
                u16::try_from(expressed_wt.len()).expect("len"),
            )
            .expect("span"),
            identity_pct: 100,
        });
        input_wt.exact_member_anchor = Some(crate::ExactMemberAnchor {
            seq_id: pvault_core::types::SeqId::new(1).expect("sid"),
            match_frame: crate::ExactMemberMatchFrame::NTermCassetteShifted,
        });
        let mut ctx_wt =
            DsspChainBoundaryCtx::try_build(&input_wt, (20, expressed_wt.len())).expect("wt ctx");
        let cropped_cp = CleavageMatureProfileDto {
            target_core_span: ConstructSpan1::from_raw_1based(1, 40),
            ..CleavageMatureProfileDto::default()
        };
        let ev_cropped = ctx_wt.evaluate_slice_cuts(&DsspSliceBoundarySpec {
            raw_slice: exp_chain.as_polypeptide_slice(),
            slice_offset0: 20,
            slice_len: 40,
            slice_cleavage: &cropped_cp,
        });
        assert!(ev_cropped.n_cut.is_none());
        assert!(ev_cropped.c_cut.is_some());
    }

    #[test]
    fn wave3b_dssp_wt_tev_mbp_c_fusion_cropped_core_keeps_untrimmed_c_term_exempt() {
        let (mut wt_tpl_seq, tpl_atoms) = build_two_helix_domains_with_coil_linker();
        wt_tpl_seq[10] = Residue::M;
        let mut c_fused_exp = wt_tpl_seq[10..50].to_vec();
        c_fused_exp.extend_from_slice(&parse_res("ENLYFQGGGGGGGGGG"));
        let c_exp_chain = make_parsed_chain(c_fused_exp);
        let c_cargo_chain = make_parsed_chain(wt_tpl_seq[10..50].to_vec());
        let p3d_cf = make_p3d_with_quality_and_gaps(
            &wt_tpl_seq,
            tpl_atoms,
            vec![92u8; wt_tpl_seq.len()],
            Vec::new(),
        );
        let spine_cf = make_spine_with_p3d(p3d_cf, &c_cargo_chain.residues);
        let q = ConstructAuditQuery::new("");
        let mut input_cf = make_monomer_audit_input(&c_exp_chain, &c_cargo_chain, &q, &spine_cf);
        input_cf.builtin_fusion = Some(BuiltInFusionTagHit {
            kind: BuiltInFusionTagKind::Mbp,
            tag_label: "C-term MBP fusion",
            protease_label: "TEV",
            terminus: FusionTagTerminus::CTerm,
            tag_span_1based: ConstructSpan1::from_raw_1based(41, 56).expect("tag span"),
            scissile_cut_0based: 40,
            motif_recognition_end_0based: 46,
            cargo_span_1based: ConstructSpan1::from_raw_1based(1, 40).expect("span"),
            identity_pct: 100,
        });
        input_cf.exact_member_anchor = Some(crate::ExactMemberAnchor {
            seq_id: pvault_core::types::SeqId::new(1).expect("sid"),
            match_frame: crate::ExactMemberMatchFrame::CTermCassetteStripped,
        });
        let mut ctx_cf = DsspChainBoundaryCtx::try_build(&input_cf, (0, 40)).expect("cf ctx");
        let cropped_cf_cp = CleavageMatureProfileDto {
            target_core_span: ConstructSpan1::from_raw_1based(1, 35),
            ..CleavageMatureProfileDto::default()
        };
        let ev_cf = ctx_cf.evaluate_slice_cuts(&DsspSliceBoundarySpec {
            raw_slice: c_exp_chain.as_polypeptide_slice(),
            slice_offset0: 5,
            slice_len: 35,
            slice_cleavage: &cropped_cf_cp,
        });
        assert!(ev_cf.c_cut.is_none());
        assert!(ev_cf.n_cut.is_some());
    }

    #[test]
    fn wave3b_post_snap_domak_partition_allows_adjacent_stub_and_blocks_packed_partial_crystal() {
        let (tpl_seq, mut tpl_atoms) = build_two_helix_domains_with_coil_linker();
        let dssp = compute_dssp_secondary_structure_with_gaps(&tpl_atoms, Some(&tpl_seq), &[]);
        let dom2_h_start = (32..68)
            .find(|&i| {
                dssp.states[i] == SecondaryStructure::Helix
                    && dssp.states[i + 1] == SecondaryStructure::Helix
            })
            .expect("domain 2 helix start");
        assert!(!has_post_snap_tertiary_packing(
            &tpl_atoms,
            &[],
            dom2_h_start..tpl_atoms.len(),
            0..dom2_h_start,
        ));
        let stub_seq = tpl_seq[..(dom2_h_start + 3)].to_vec();
        let p3d_stub = make_p3d_with_quality_and_gaps(
            &tpl_seq,
            tpl_atoms.clone(),
            vec![92u8; tpl_seq.len()],
            Vec::new(),
        );
        let stub_chain = make_parsed_chain(stub_seq.clone());
        let spine_stub = make_spine_with_p3d(p3d_stub, &stub_seq);
        let q = ConstructAuditQuery::new("");
        let input_stub = make_monomer_audit_input(&stub_chain, &stub_chain, &q, &spine_stub);
        let cp_stub = evaluate_cleavage_and_mature_profile_with_options(
            stub_chain.as_polypeptide_slice(),
            ConstructCompartmentIntent::Cytosolic,
            CleavageEvalOptions::default(),
        );
        let mut ctx_stub =
            DsspChainBoundaryCtx::try_build(&input_stub, (0, stub_seq.len())).expect("stub ctx");
        let ev_stub = ctx_stub.evaluate_slice_cuts(&DsspSliceBoundarySpec {
            raw_slice: stub_chain.as_polypeptide_slice(),
            slice_offset0: 0,
            slice_len: stub_seq.len(),
            slice_cleavage: &cp_stub,
        });
        assert_eq!(
            ev_stub.c_cut.expect("stub C-cut").inward_loop_snap_1based,
            Some(u16::try_from(dom2_h_start).expect("pos"))
        );

        for k in 0..16 {
            let src = tpl_atoms[4 + k].ca;
            let dst_idx = dom2_h_start + 5 + k;
            if dst_idx < tpl_atoms.len() {
                let shift = [
                    src[0] + 5.0 - tpl_atoms[dst_idx].ca[0],
                    src[1] - tpl_atoms[dst_idx].ca[1],
                    src[2] - tpl_atoms[dst_idx].ca[2],
                ];
                let a = &mut tpl_atoms[dst_idx];
                for pt in [&mut a.n, &mut a.ca, &mut a.c, &mut a.o, &mut a.cb] {
                    pt[0] += shift[0];
                    pt[1] += shift[1];
                    pt[2] += shift[2];
                }
            }
        }
        assert!(has_post_snap_tertiary_packing(
            &tpl_atoms,
            &[],
            dom2_h_start..tpl_atoms.len(),
            0..dom2_h_start,
        ));
        let mut partial_seq = parse_res("GGG");
        partial_seq.extend_from_slice(&stub_seq);
        let p3d_packed = make_p3d_with_quality_and_gaps(
            &tpl_seq,
            tpl_atoms,
            vec![92u8; tpl_seq.len()],
            Vec::new(),
        );
        let partial_chain = make_parsed_chain(partial_seq.clone());
        let spine_packed = make_spine_with_p3d(p3d_packed, &partial_seq);
        let input_packed =
            make_monomer_audit_input(&partial_chain, &partial_chain, &q, &spine_packed);
        let cp_packed = evaluate_cleavage_and_mature_profile_with_options(
            partial_chain.as_polypeptide_slice(),
            ConstructCompartmentIntent::Cytosolic,
            CleavageEvalOptions::default(),
        );
        let mut ctx_packed =
            DsspChainBoundaryCtx::try_build(&input_packed, (0, partial_seq.len())).expect("ctx");
        let ev_packed = ctx_packed.evaluate_slice_cuts(&DsspSliceBoundarySpec {
            raw_slice: partial_chain.as_polypeptide_slice(),
            slice_offset0: 0,
            slice_len: partial_seq.len(),
            slice_cleavage: &cp_packed,
        });
        assert_eq!(
            ev_packed
                .c_cut
                .expect("packed C-cut")
                .inward_loop_snap_1based,
            None
        );
    }
}
