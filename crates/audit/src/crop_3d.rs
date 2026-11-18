//! 4-Layer 3D/MSA Deterministic Soluble Core Auto-Cropper (`RM-116` Wave 6).
//!
//! Replaces blind 1D `LowComplexityIdr` tail cutting with a conservative 4-layer gate:
//! 1. **Abstention Gate**: Requires `.p3d` per-residue confidence/B-factor coverage over candidate
//!    terminal overhangs (`< 10` unmodeled overhang residues and `>= 70%` low-confidence/mobile
//!    excised overhang), distinguishing modeled floating spaghetti from partial crystal templates.
//! 2. **Conservative Anchor Mask (`is_anchored[0..L]`)**: Union of `>= 4`-residue globular
//!    structured runs, long-range 3D tertiary contacts ($d_{C_\alpha} < 8.0\text{ \AA}$,
//!    $|i - j| \ge 12$), corroborated 3D metal/disulfide/cofactor shells, `CoiledCoil` spans,
//!    non-exempt `quaternary_interface_mask`, and `neff >= 30.0` MSA conserved islands.
//! 3. **Minimum Trim & Loop Cushion**: Requires `>= 15 aa` removed per trimmed terminus while
//!    preserving a `6 aa` (`[4..=8]` clamped) unstructured loop cushion outside `[first_anchor..=last_anchor]`.
//! 4. **Micro-Snap (`±3 aa` within loop cushion)**: Minimizes Varshavsky N-degrons, `Pro` at
//!    `P1'`/`P2'`, and hydrophobic/reactive-Cys C-terminal plugs, recording excised terminal
//!    signaling motifs in `SolubleCoreCropDto::removed_functional_motifs`.

use super::chain_eval::PrecomputedChainSpine;
use super::projection::AtomConstructProjection;
use pvault_3d::{
    PerResidue3dQuality, compute_experimental_bfactor_z_scores, compute_long_range_ca_contact_mask,
};
use pvault_core::biophysics::{
    AaComposition, ConstructCompartmentIntent, IsoelectricRiskTier, ProtectedCoreAnchor,
    SolubleCoreCropDto, TopologySpanDto, TopologySpanKind, evaluate_cleavage_and_mature_profile,
};
use pvault_core::types::{CentroidCol0, PolypeptideSlice, Residue};
use pvault_query::reader::CladeConservationProfile;

const MIN_TRIM_PER_TERMINUS_AA: u16 = 15;
const MIN_FOLDED_CORE_AA: usize = 30;
const NOMINAL_LOOP_CUSHION_AA: u16 = 6;
const MIN_LOOP_CUSHION_AA: u16 = 4;
const MAX_LOOP_CUSHION_AA: u16 = 8;
const MICRO_SNAP_RADIUS_AA: u16 = 3;
const MAX_UNMODELED_OVERHANG_AA: usize = 10;
const MIN_MSA_ANCHOR_NEFF: f32 = 30.0;
const MSA_ISLAND_WINDOW: usize = 5;
const MIN_MSA_ISLAND_OCCUPANCY: f32 = 0.70;
const MAX_MSA_ISLAND_ENTROPY_BITS: f32 = 1.20;

pub(super) struct FourLayerCropInput<'a> {
    pub(super) construct_slice: PolypeptideSlice<'a>,
    pub(super) intent: ConstructCompartmentIntent,
    pub(super) base_crop: SolubleCoreCropDto,
    pub(super) spine: &'a PrecomputedChainSpine,
    pub(super) clade_profile: Option<&'a CladeConservationProfile>,
    pub(super) aligned_query_cols: Option<&'a [Option<CentroidCol0>]>,
}

struct BioTargetWindow {
    bio_s: u16,
    bio_e: u16,
    bio_s0: usize,
    bio_e0: usize,
    has_1d_terminal_idr: bool,
}

fn subtract_spine_3d_structured_idrs(
    input: &FourLayerCropInput<'_>,
    crop: &mut SolubleCoreCropDto,
) {
    let Some(p3d_ctx) = input.spine.pre_resolved_3d.as_ref() else {
        return;
    };
    let residues = input.construct_slice.residues();
    let fallback_proj;
    let proj = if let Some(ref p) = input.spine.core.projection {
        p
    } else {
        fallback_proj = AtomConstructProjection::build(p3d_ctx, residues);
        &fallback_proj
    };
    subtract_3d_modeled_structured_from_idr_spans(
        crop,
        residues.len(),
        p3d_ctx,
        proj,
        &input.spine.core.anchors,
        Some(&input.spine.interchain_3d_mask),
    );
}

pub(super) fn resolve_4layer_3d_soluble_core_crop(
    input: &FourLayerCropInput<'_>,
) -> (SolubleCoreCropDto, Option<&'static str>) {
    let mut crop = input.base_crop.clone();
    let full_poly = input.construct_slice;
    let residues = full_poly.residues();
    subtract_spine_3d_structured_idrs(input, &mut crop);
    crop.populate_removed_functional_motifs(full_poly);
    if input.intent == ConstructCompartmentIntent::Membrane
        || crop.contains_transmembrane_helix()
        || residues.len() < 45
    {
        return (crop, None);
    }
    let Some(win) = resolve_bio_target_window(full_poly, input.intent, &crop) else {
        return (crop, None);
    };
    let Some(p3d_ctx) = input.spine.pre_resolved_3d.as_ref() else {
        let reason = (!crop.crop_applied && win.has_1d_terminal_idr).then_some(
            "No linked .p3d 3D structure resolved; terminal IDR auto-cropping abstained to avoid excising unmodeled folded accessory domains.",
        );
        return (crop, reason);
    };
    let quality = p3d_ctx.quality_track();
    if matches!(quality, PerResidue3dQuality::Unannotated) {
        let reason = (!crop.crop_applied && win.has_1d_terminal_idr).then_some(
            "Linked .p3d structure lacks per-residue pLDDT/B-factor mobility annotations; terminal IDR auto-cropping abstained.",
        );
        return (crop, reason);
    }

    let fallback_proj;
    let proj = if let Some(ref p) = input.spine.core.projection {
        p
    } else {
        fallback_proj = AtomConstructProjection::build(p3d_ctx, residues);
        &fallback_proj
    };
    let exp_z = match quality {
        PerResidue3dQuality::ExperimentalHalfBFactor(qs) => Some(
            compute_experimental_bfactor_z_scores(qs, p3d_ctx.atoms0.len()),
        ),
        PerResidue3dQuality::Unannotated | PerResidue3dQuality::PredictedPlddt(_) => None,
    };

    let is_anchored = build_4layer_anchor_mask(
        input,
        &crop,
        (p3d_ctx, proj),
        (quality, exp_z.as_deref()),
        &win,
    );
    let Some((first_anchor0, last_anchor0)) =
        find_anchored_core_bounds(&is_anchored, win.bio_s0, win.bio_e0)
    else {
        let reason = (!crop.crop_applied && win.has_1d_terminal_idr).then_some(
            "3D model lacks a >= 30 aa structured folded core; terminal IDR auto-cropping abstained.",
        );
        return (crop, reason);
    };

    if has_unmodeled_candidate_overhang(proj, &win, first_anchor0, last_anchor0) {
        let reason = (!crop.crop_applied).then_some(
            "Candidate terminal overhang contains >= 10 unmodeled residues in the 3D template; auto-cropping abstained to avoid excising unmodeled folded accessory domains.",
        );
        return (crop, reason);
    }

    let n_trim = select_nterm_3d_crop_pos(
        residues,
        proj,
        quality,
        exp_z.as_deref(),
        &win,
        first_anchor0,
    );
    let c_trim = select_cterm_3d_crop_pos(
        residues,
        proj,
        quality,
        exp_z.as_deref(),
        &win,
        last_anchor0,
    );

    if n_trim.is_none() && c_trim.is_none() {
        let reason = (!crop.crop_applied && win.has_1d_terminal_idr).then_some(
            "Candidate 1D terminal IDR segment retains structured 3D confidence or < 15 aa net trim; auto-cropping abstained.",
        );
        return (crop, reason);
    }

    apply_validated_3d_trims(full_poly, &mut crop, &win, n_trim, c_trim);
    (crop, None)
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "Construct sequence length is validated <= MAX_AUDIT_RESIDUES (16,384 <= u16::MAX)"
)]
fn resolve_bio_target_window(
    construct_slice: PolypeptideSlice<'_>,
    intent: ConstructCompartmentIntent,
    crop: &SolubleCoreCropDto,
) -> Option<BioTargetWindow> {
    let residues = construct_slice.residues();
    let seq_len_u16 = residues.len() as u16;
    if seq_len_u16 == 0 {
        return None;
    }
    let cleavage = evaluate_cleavage_and_mature_profile(construct_slice, intent);
    let rec_start = crop.recommended_span.map_or(1, |s| s.start_1based());
    let rec_end = crop
        .recommended_span
        .map_or(seq_len_u16, |s| s.end_1based());
    let tc_start = cleavage.target_core_span.map_or(0, |s| s.start_1based());
    let tc_end = cleavage.target_core_span.map_or(0, |s| s.end_1based());
    let bio_s = if rec_start <= 1 && tc_start > 1 {
        tc_start
    } else {
        rec_start.max(1)
    };
    let bio_e = if rec_end >= seq_len_u16 && tc_end > 0 && tc_end < seq_len_u16 {
        tc_end
    } else {
        rec_end.min(seq_len_u16)
    };
    if bio_e < bio_s {
        return None;
    }
    let bio_s0 = usize::from(bio_s - 1).min(residues.len());
    let bio_e0 = usize::from(bio_e).min(residues.len());
    if bio_e0.saturating_sub(bio_s0) < MIN_FOLDED_CORE_AA + usize::from(MIN_TRIM_PER_TERMINUS_AA) {
        return None;
    }
    let has_1d_terminal_idr = has_terminal_1d_idr_candidate(&crop.topology_spans, bio_s, bio_e);
    Some(BioTargetWindow {
        bio_s,
        bio_e,
        bio_s0,
        bio_e0,
        has_1d_terminal_idr,
    })
}

fn has_terminal_1d_idr_candidate(spans: &[TopologySpanDto], bio_s: u16, bio_e: u16) -> bool {
    spans.iter().any(|sp| {
        if sp.kind != TopologySpanKind::LowComplexityIdr {
            return false;
        }
        let s = sp.span.start_1based().max(bio_s);
        let e = sp.span.end_1based().min(bio_e);
        if e < s || e - s + 1 < MIN_TRIM_PER_TERMINUS_AA {
            return false;
        }
        s <= bio_s.saturating_add(8) || e.saturating_add(8) >= bio_e
    })
}

fn build_4layer_anchor_mask(
    input: &FourLayerCropInput<'_>,
    crop: &SolubleCoreCropDto,
    (p3d_ctx, proj): (
        &pvault_query::service::discovery::PrecomputedCluster3d,
        &AtomConstructProjection,
    ),
    (quality, exp_z): (PerResidue3dQuality<'_>, Option<&[f32]>),
    win: &BioTargetWindow,
) -> Vec<bool> {
    let seq_len = input.construct_slice.len();
    let mut is_anchored = vec![false; seq_len];
    let atoms0 = &p3d_ctx.atoms0;
    let gap_runs = p3d_ctx.resolved_3d.ensemble.state0.gap_runs.as_slice();

    mark_globular_structured_atom_runs(atoms0.len(), quality, exp_z, proj, &mut is_anchored);
    let lr_atom_mask = compute_long_range_ca_contact_mask(atoms0, gap_runs, quality, 12, 8.0);
    proj.project_atom_mask_to_construct(&lr_atom_mask, &mut is_anchored);

    mark_cofactor_topology_and_interface_anchors(input, crop, p3d_ctx, proj, &mut is_anchored);
    if let (Some(clade), Some(cols)) = (input.clade_profile, input.aligned_query_cols)
        && clade.neff >= MIN_MSA_ANCHOR_NEFF
    {
        mark_msa_conserved_islands(clade, cols, win, &mut is_anchored);
    }
    is_anchored
}

fn mark_globular_structured_atom_runs(
    atoms_len: usize,
    quality: PerResidue3dQuality<'_>,
    exp_z: Option<&[f32]>,
    proj: &AtomConstructProjection,
    is_anchored: &mut [bool],
) {
    let mut atom_runs = vec![false; atoms_len];
    let mut run_start = 0usize;
    while run_start < atoms_len {
        if !quality.is_globular_structured_at(exp_z, run_start) {
            run_start += 1;
            continue;
        }
        let mut run_end = run_start + 1;
        while run_end < atoms_len && quality.is_globular_structured_at(exp_z, run_end) {
            run_end += 1;
        }
        if run_end - run_start >= 4 {
            atom_runs[run_start..run_end].fill(true);
        }
        run_start = run_end;
    }
    proj.project_atom_mask_to_construct(&atom_runs, is_anchored);
}

fn mark_cofactor_topology_and_interface_anchors(
    input: &FourLayerCropInput<'_>,
    crop: &SolubleCoreCropDto,
    p3d_ctx: &pvault_query::service::discovery::PrecomputedCluster3d,
    proj: &AtomConstructProjection,
    is_anchored: &mut [bool],
) {
    let seq_len = is_anchored.len();
    for anchor in &input.spine.core.anchors {
        let s0 = usize::from(anchor.core_start_pos().saturating_sub(1)).min(seq_len);
        let e0 = usize::from(anchor.core_end_pos()).min(seq_len);
        if e0 > s0 {
            is_anchored[s0..e0].fill(true);
        }
    }
    for &raw_atom_pos in &p3d_ctx.resolved_3d.cofactor_contact_positions {
        let a_idx = usize::from(raw_atom_pos);
        if let Some(Some(q_idx)) = proj.atom_to_construct.get(a_idx) {
            let lo = q_idx.saturating_sub(2);
            let hi = (q_idx + 3).min(seq_len);
            if hi > lo {
                is_anchored[lo..hi].fill(true);
            }
        }
    }
    for span in &crop.topology_spans {
        if span.kind == TopologySpanKind::CoiledCoil {
            let s0 = usize::from(span.span.start_1based() - 1).min(seq_len);
            let e0 = usize::from(span.span.end_1based()).min(seq_len);
            if e0 > s0 {
                is_anchored[s0..e0].fill(true);
            }
        }
    }
    for (q_idx, &in_iface) in input.spine.quaternary_interface_mask.iter().enumerate() {
        if !in_iface || q_idx >= seq_len {
            continue;
        }
        let pos_1b = u16::try_from(q_idx + 1).unwrap_or(u16::MAX);
        if !crop.is_soluble_tm_or_leader_exempt(pos_1b, input.intent) {
            is_anchored[q_idx] = true;
        }
    }
}

#[expect(
    clippy::cast_precision_loss,
    reason = "MSA_ISLAND_WINDOW == 5 is exact in IEEE-754 f32"
)]
fn mark_msa_conserved_islands(
    clade: &CladeConservationProfile,
    aligned_cols: &[Option<CentroidCol0>],
    win: &BioTargetWindow,
    is_anchored: &mut [bool],
) {
    let limit = win.bio_e0.min(aligned_cols.len()).min(is_anchored.len());
    if limit.saturating_sub(win.bio_s0) < MSA_ISLAND_WINDOW {
        return;
    }
    let inv_w = 1.0_f32 / (MSA_ISLAND_WINDOW as f32);
    for q in win.bio_s0..=(limit - MSA_ISLAND_WINDOW) {
        let mut sum_occ = 0.0_f32;
        let mut sum_ent = 0.0_f32;
        let mut all_mapped = true;
        for off in 0..MSA_ISLAND_WINDOW {
            let Some(col) = aligned_cols[q + off] else {
                all_mapped = false;
                break;
            };
            let Some(st) = clade.columns.get(col.as_usize()) else {
                all_mapped = false;
                break;
            };
            sum_occ += st.occupancy;
            sum_ent += st.shannon_entropy_bits;
        }
        if all_mapped
            && sum_occ * inv_w >= MIN_MSA_ISLAND_OCCUPANCY
            && sum_ent * inv_w <= MAX_MSA_ISLAND_ENTROPY_BITS
        {
            is_anchored[q..(q + MSA_ISLAND_WINDOW)].fill(true);
        }
    }
}

fn find_anchored_core_bounds(
    is_anchored: &[bool],
    bio_s0: usize,
    bio_e0: usize,
) -> Option<(usize, usize)> {
    let slice = is_anchored.get(bio_s0..bio_e0)?;
    let first_rel = slice.iter().position(|&b| b)?;
    let last_rel = slice.iter().rposition(|&b| b)?;
    let first0 = bio_s0 + first_rel;
    let last0 = bio_s0 + last_rel;
    (last0 + 1 - first0 >= MIN_FOLDED_CORE_AA).then_some((first0, last0))
}

fn has_unmodeled_candidate_overhang(
    proj: &AtomConstructProjection,
    win: &BioTargetWindow,
    first_anchor0: usize,
    last_anchor0: usize,
) -> bool {
    let min_trim = usize::from(MIN_TRIM_PER_TERMINUS_AA);
    if first_anchor0.saturating_sub(win.bio_s0) >= min_trim {
        let unmodeled_n = proj.construct_to_atom[win.bio_s0..first_anchor0]
            .iter()
            .filter(|a| a.is_none())
            .count();
        if unmodeled_n >= MAX_UNMODELED_OVERHANG_AA {
            return true;
        }
    }
    if win.bio_e0.saturating_sub(last_anchor0 + 1) >= min_trim {
        let unmodeled_c = proj.construct_to_atom[(last_anchor0 + 1)..win.bio_e0]
            .iter()
            .filter(|a| a.is_none())
            .count();
        if unmodeled_c >= MAX_UNMODELED_OVERHANG_AA {
            return true;
        }
    }
    false
}

fn is_overhang_predominantly_mobile(
    proj: &AtomConstructProjection,
    quality: PerResidue3dQuality<'_>,
    exp_z: Option<&[f32]>,
    s0: usize,
    e0: usize,
) -> bool {
    if e0 <= s0 {
        return false;
    }
    let mut modeled = 0usize;
    let mut mobile = 0usize;
    for q in s0..e0 {
        if let Some(Some(a)) = proj.construct_to_atom.get(q) {
            modeled += 1;
            if quality.is_mobile_or_disordered_at(exp_z, *a) {
                mobile += 1;
            }
        }
    }
    modeled > 0 && mobile * 10 >= modeled * 7
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "first_anchor0 < residues.len() <= u16::MAX"
)]
fn select_nterm_3d_crop_pos(
    residues: &[Residue],
    proj: &AtomConstructProjection,
    quality: PerResidue3dQuality<'_>,
    exp_z: Option<&[f32]>,
    win: &BioTargetWindow,
    first_anchor0: usize,
) -> Option<u16> {
    let first_anchor_1b = (first_anchor0 + 1) as u16;
    let min_cand = win.bio_s.saturating_add(MIN_TRIM_PER_TERMINUS_AA);
    let max_cand_by_cushion = first_anchor_1b.saturating_sub(MIN_LOOP_CUSHION_AA);
    if min_cand > max_cand_by_cushion {
        return None;
    }
    let nominal = first_anchor_1b.saturating_sub(NOMINAL_LOOP_CUSHION_AA);
    let overhang_check_e0 = usize::from(nominal.max(min_cand) - 1);
    if !is_overhang_predominantly_mobile(proj, quality, exp_z, win.bio_s0, overhang_check_e0) {
        return None;
    }

    let lo = first_anchor_1b
        .saturating_sub(MAX_LOOP_CUSHION_AA)
        .max(nominal.saturating_sub(MICRO_SNAP_RADIUS_AA))
        .max(min_cand);
    let hi = max_cand_by_cushion.min(nominal.saturating_add(MICRO_SNAP_RADIUS_AA));
    (lo..=hi).min_by_key(|&cand_1b| {
        (
            score_nterm_cut_candidate(residues, cand_1b, nominal),
            cand_1b,
        )
    })
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "last_anchor0 < residues.len() <= u16::MAX"
)]
fn select_cterm_3d_crop_pos(
    residues: &[Residue],
    proj: &AtomConstructProjection,
    quality: PerResidue3dQuality<'_>,
    exp_z: Option<&[f32]>,
    win: &BioTargetWindow,
    last_anchor0: usize,
) -> Option<u16> {
    let last_anchor_1b = (last_anchor0 + 1) as u16;
    let max_cand = win.bio_e.checked_sub(MIN_TRIM_PER_TERMINUS_AA)?;
    let min_cand_by_cushion = last_anchor_1b.saturating_add(MIN_LOOP_CUSHION_AA);
    if min_cand_by_cushion > max_cand {
        return None;
    }
    let nominal = last_anchor_1b.saturating_add(NOMINAL_LOOP_CUSHION_AA);
    let overhang_check_s0 = usize::from(nominal.min(max_cand)).min(win.bio_e0);
    if !is_overhang_predominantly_mobile(proj, quality, exp_z, overhang_check_s0, win.bio_e0) {
        return None;
    }

    let lo = min_cand_by_cushion.max(nominal.saturating_sub(MICRO_SNAP_RADIUS_AA));
    let hi = last_anchor_1b
        .saturating_add(MAX_LOOP_CUSHION_AA)
        .min(nominal.saturating_add(MICRO_SNAP_RADIUS_AA))
        .min(max_cand);
    (lo..=hi).min_by_key(|&cand_1b| {
        (
            score_cterm_cut_candidate(residues, cand_1b, nominal),
            core::cmp::Reverse(cand_1b),
        )
    })
}

fn score_nterm_cut_candidate(residues: &[Residue], cand_1b: u16, nominal_1b: u16) -> u32 {
    let s0 = usize::from(cand_1b.saturating_sub(1));
    let Some(&r1) = residues.get(s0) else {
        return u32::MAX / 2;
    };
    let r2 = residues.get(s0 + 1).copied();
    let mut penalty = match r1 {
        Residue::Y
        | Residue::F
        | Residue::W
        | Residue::I
        | Residue::L
        | Residue::K
        | Residue::R
        | Residue::C => 100u32,
        Residue::P => 90,
        Residue::N | Residue::Q | Residue::D | Residue::E => 60,
        Residue::B | Residue::Z | Residue::J | Residue::U | Residue::O | Residue::X => 40,
        Residue::V | Residue::M => 15,
        Residue::A | Residue::G | Residue::H | Residue::S | Residue::T => 0,
    };
    if r2 == Some(Residue::P) {
        penalty += 80;
    }
    penalty + 2 * u32::from(cand_1b.abs_diff(nominal_1b))
}

fn score_cterm_cut_candidate(residues: &[Residue], cand_1b: u16, nominal_1b: u16) -> u32 {
    let e0 = usize::from(cand_1b.saturating_sub(1));
    let Some(&rc) = residues.get(e0) else {
        return u32::MAX / 2;
    };
    let rc_prev = e0.checked_sub(1).and_then(|p| residues.get(p).copied());
    let mut penalty = match rc {
        Residue::F
        | Residue::I
        | Residue::L
        | Residue::V
        | Residue::W
        | Residue::Y
        | Residue::C => 80u32,
        Residue::P
        | Residue::B
        | Residue::Z
        | Residue::J
        | Residue::U
        | Residue::O
        | Residue::X => 30,
        Residue::M => 25,
        Residue::A
        | Residue::D
        | Residue::E
        | Residue::G
        | Residue::H
        | Residue::K
        | Residue::N
        | Residue::Q
        | Residue::R
        | Residue::S
        | Residue::T => 0,
    };
    if matches!(
        rc_prev,
        Some(Residue::F | Residue::I | Residue::L | Residue::V | Residue::W | Residue::Y)
    ) {
        penalty += 20;
    }
    penalty + 2 * u32::from(cand_1b.abs_diff(nominal_1b))
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "Construct sequence length <= MAX_AUDIT_RESIDUES (16,384 <= u16::MAX)"
)]
fn apply_validated_3d_trims(
    construct_slice: PolypeptideSlice<'_>,
    crop: &mut SolubleCoreCropDto,
    win: &BioTargetWindow,
    n_trim: Option<u16>,
    c_trim: Option<u16>,
) {
    let residues = construct_slice.residues();
    let seq_len_u16 = residues.len() as u16;
    if seq_len_u16 == 0 {
        return;
    }
    let rec_start = crop.recommended_span.map_or(1, |s| s.start_1based());
    let rec_end = crop
        .recommended_span
        .map_or(seq_len_u16, |s| s.end_1based());
    let new_start = n_trim.unwrap_or(rec_start);
    let new_end = c_trim.unwrap_or(rec_end);
    if new_end < new_start || usize::from(new_end - new_start) + 1 < MIN_FOLDED_CORE_AA {
        return;
    }
    let Some(new_span) = pvault_core::types::ConstructSpan1::from_raw_1based(new_start, new_end)
    else {
        return;
    };
    if let Some(ns) = n_trim {
        crop.rationale.push(format!(
            "Trimmed 3D-disordered N-terminal overhang (aa {}..{}) with loop-cushioned micro-snap at {}{}",
            win.bio_s,
            ns.saturating_sub(1),
            residues[usize::from(ns - 1)].to_char(),
            ns,
        ));
    }
    if let Some(ce) = c_trim {
        crop.rationale.push(format!(
            "Trimmed 3D-disordered C-terminal overhang (aa {}..{}) with loop-cushioned micro-snap at {}{}",
            ce.saturating_add(1),
            win.bio_e,
            residues[usize::from(ce - 1)].to_char(),
            ce,
        ));
    }
    crop.recommended_span = Some(new_span);
    crop.trimmed_n_term_residues = new_start.saturating_sub(1);
    crop.trimmed_c_term_residues = seq_len_u16.saturating_sub(new_end);
    crop.crop_applied = new_start > 1 || new_end < seq_len_u16;

    let s0 = usize::from(new_start - 1).min(residues.len());
    let e0 = usize::from(new_end).min(residues.len()).max(s0);
    if e0 > s0 {
        let cropped_pi = AaComposition::from_residues(&residues[s0..e0]).isoelectric_point();
        crop.isoelectric_risk = IsoelectricRiskTier::from_pi(cropped_pi);
        crop.rationale
            .retain(|r| !r.starts_with("Isoelectric point pI="));
        if crop.isoelectric_risk == IsoelectricRiskTier::CytosolicDeadZone {
            crop.rationale.push(format!(
                "Isoelectric point pI={cropped_pi:.2} falls inside cytosolic pH 7.4 dead-zone [6.90, 7.90]; consider solubility tag or buffer pH shift"
            ));
        }
    }
    crop.populate_removed_functional_motifs(construct_slice);
}

/// Subtracts purely 3D-modeled structured positions from 1D `SEG-20` `LowComplexityIdr` spans
/// (`INV-SCI-IDR-3D-REFUTE-1` & `INV-AUDIT-PARITY-3`).
///
/// Marks `is_3d_structured[q] = true` strictly where `proj.construct_to_atom[q].is_some()` AND `q`
/// belongs to a `>= 4`-residue globular structured run (when per-residue pLDDT / $B'$-factor quality
/// is annotated), a long-range $C_\alpha$ tertiary contact ($d_{C_\alpha} < 8.0\text{ \AA}$,
/// $|i - j| \ge 12$), or a 3D-corroborated metal/disulfide/cofactor/interchain atom contact —
/// **excluding** 1D MSA conserved islands and unmodeled 1D coiled-coils so `pLDDT < 50` disordered
/// `SLiMs` remain reported as `LowComplexityIdr`. Retains only contiguous unrefuted sub-spans `>= 20 aa`.
pub(super) fn subtract_3d_modeled_structured_from_idr_spans(
    crop: &mut SolubleCoreCropDto,
    seq_len: usize,
    p3d_ctx: &pvault_query::service::discovery::PrecomputedCluster3d,
    proj: &AtomConstructProjection,
    corroborated_3d_anchors: &[ProtectedCoreAnchor],
    interchain_3d_mask: Option<&[bool]>,
) {
    if seq_len == 0
        || !crop
            .topology_spans
            .iter()
            .any(|s| s.kind == TopologySpanKind::LowComplexityIdr)
    {
        return;
    }
    let atoms0 = &p3d_ctx.atoms0;
    if atoms0.is_empty() {
        return;
    }
    let gap_runs = p3d_ctx.resolved_3d.ensemble.state0.gap_runs.as_slice();
    let quality = p3d_ctx.quality_track();
    let mut is_3d_structured = vec![false; seq_len];

    if !matches!(quality, PerResidue3dQuality::Unannotated) {
        let exp_z = match quality {
            PerResidue3dQuality::ExperimentalHalfBFactor(qs) => {
                Some(compute_experimental_bfactor_z_scores(qs, atoms0.len()))
            }
            PerResidue3dQuality::Unannotated | PerResidue3dQuality::PredictedPlddt(_) => None,
        };
        mark_globular_structured_atom_runs(
            atoms0.len(),
            quality,
            exp_z.as_deref(),
            proj,
            &mut is_3d_structured,
        );
    }

    let lr_atom_mask = compute_long_range_ca_contact_mask(atoms0, gap_runs, quality, 12, 8.0);
    proj.project_atom_mask_to_construct(&lr_atom_mask, &mut is_3d_structured);

    for anchor in corroborated_3d_anchors {
        let s0 = usize::from(anchor.core_start_pos().saturating_sub(1)).min(seq_len);
        let e0 = usize::from(anchor.core_end_pos()).min(seq_len);
        for (q_idx, slot) in is_3d_structured.iter_mut().enumerate().take(e0).skip(s0) {
            if proj
                .construct_to_atom
                .get(q_idx)
                .copied()
                .flatten()
                .is_some()
            {
                *slot = true;
            }
        }
    }
    for &raw_atom_pos in &p3d_ctx.resolved_3d.cofactor_contact_positions {
        let a_idx = usize::from(raw_atom_pos);
        if let Some(Some(q_idx)) = proj.atom_to_construct.get(a_idx) {
            let lo = q_idx.saturating_sub(2);
            let hi = (q_idx + 3).min(seq_len);
            for (k, slot) in is_3d_structured.iter_mut().enumerate().take(hi).skip(lo) {
                if proj.construct_to_atom.get(k).copied().flatten().is_some() {
                    *slot = true;
                }
            }
        }
    }
    if let Some(ic_mask) = interchain_3d_mask {
        for (q_idx, &in_ic) in ic_mask.iter().enumerate().take(seq_len) {
            if in_ic
                && proj
                    .construct_to_atom
                    .get(q_idx)
                    .copied()
                    .flatten()
                    .is_some()
            {
                is_3d_structured[q_idx] = true;
            }
        }
    }

    if !is_3d_structured.iter().any(|&b| b) {
        return;
    }
    retain_unrefuted_idr_subspans(&mut crop.topology_spans, &is_3d_structured, seq_len);
}

fn retain_unrefuted_idr_subspans(
    spans: &mut Vec<TopologySpanDto>,
    is_3d_structured: &[bool],
    seq_len: usize,
) {
    let mut updated = Vec::with_capacity(spans.len());
    for span in spans.iter() {
        if span.kind != TopologySpanKind::LowComplexityIdr {
            updated.push(*span);
            continue;
        }
        let s0 = usize::from(span.span.start_1based() - 1).min(seq_len);
        let e0 = usize::from(span.span.end_1based()).min(seq_len);
        let mut run_s0 = s0;
        while run_s0 < e0 {
            if is_3d_structured[run_s0] {
                run_s0 += 1;
                continue;
            }
            let mut run_e0 = run_s0 + 1;
            while run_e0 < e0 && !is_3d_structured[run_e0] {
                run_e0 += 1;
            }
            if run_e0 - run_s0 >= 20
                && let Some(sub_span) = pvault_core::types::ConstructSpan1::from_raw_1based(
                    u16::try_from(run_s0 + 1).unwrap_or(u16::MAX),
                    u16::try_from(run_e0).unwrap_or(u16::MAX),
                )
            {
                updated.push(TopologySpanDto {
                    span: sub_span,
                    ..*span
                });
            }
            run_s0 = run_e0;
        }
    }
    *spans = updated;
}
