//! `SAP-8Å` Spatial Aggregation Propensity (Chennamsetty et al., 2009) for 3D ribbon coloring and
//! opt-in `PROSS` / `SERp` surface rescue, read-only Debye-Hückel `phi_15a` oracle kernel, and
//! Quaternary 3D Interface Masking (`INV-3D-COMPARTMENT-AND-DOMAIN-DIPOLE-1`).

use super::dto::{
    CysRedoxState, HseSapInput, PerResidue3dQuality, SURFACE_LIABILITY_HSE_UP_MAX,
    compute_experimental_bfactor_z_scores,
};
use super::exposure::ResidueHseFrame;
use super::is_mask_set;
use crate::nerf::{BackboneResidueAtoms, dot, sub};
use crate::state3di::{CA_BLOCK_LEN, CA_BLOCK_MIN_CHAIN_LEN, CaBlockAabb, resolve_residue_cb};
use pvault_core::BLACK_MOULD_SHIFTED_HYDROPHOBICITY;
use pvault_core::types::Residue;

pub(super) struct SapSurfaceOutcome {
    pub(super) sap_scores: Vec<f32>,
    pub(super) folded_surface_residues_count: u16,
    pub(super) protected_interface_residues_count: u16,
}

#[inline]
const fn formal_charge_ph74(res: Residue) -> f32 {
    match res {
        Residue::K | Residue::R => 1.0,
        Residue::H => 0.10,
        Residue::D | Residue::E => -1.0,
        _ => 0.0,
    }
}

#[inline]
pub(super) fn exposed_hydro_for_residue(aa_idx: usize, hse_up: u8) -> f32 {
    if aa_idx >= 20 {
        return 0.0;
    }
    let exposure = (1.0 - f32::from(hse_up) / 14.0).max(0.0);
    exposure * BLACK_MOULD_SHIFTED_HYDROPHOBICITY[aa_idx]
}

fn clear_masked_sap_scores(
    sap: &mut [f32],
    frames: &[ResidueHseFrame],
    sap_globular_flags: &[bool],
    cys_states: &[Option<CysRedoxState>],
    has_metal_cys: bool,
) {
    for (i, s) in sap.iter_mut().enumerate() {
        if !sap_globular_flags.get(i).copied().unwrap_or(false)
            || frames[i].up >= 14
            || (has_metal_cys && cys_states[i] == Some(CysRedoxState::MetalCoordinated))
        {
            *s = 0.0;
        }
    }
}

/// Fast SAP-8Å-only hot-path kernel invoked by `compute_spatial_conservation_hse_sap_in`
/// (zero Debye-Hückel `exp()`, zero DOMAK dipole, zero `PROPKA-lite` titration).
pub(super) fn compute_sap_surface_only(
    input: &HseSapInput<'_>,
    frames: &[ResidueHseFrame],
    cys_states: &[Option<CysRedoxState>],
    has_metal_cys: bool,
) -> SapSurfaceOutcome {
    let n = frames.len();
    let protected_interface_residues_count = input.quaternary_interface_mask.map_or(0u16, |m| {
        u16::try_from(m.iter().take(n).filter(|&&b| b).count()).unwrap_or(u16::MAX)
    });
    let Some(seq) = input.residues.filter(|s| !s.is_empty() && n > 0) else {
        return SapSurfaceOutcome {
            sap_scores: vec![0.0f32; n],
            folded_surface_residues_count: 0,
            protected_interface_residues_count,
        };
    };
    let len = n.min(seq.len());
    let mut sap = vec![0.0f32; n];
    let mut exposed_hydro = vec![0.0f32; len];
    let mut sap_globular_flags = vec![false; len];
    let mut folded_surface_residues_count = 0u16;
    let exp_z_scores = match input.quality_track {
        PerResidue3dQuality::ExperimentalHalfBFactor(qs) => {
            Some(compute_experimental_bfactor_z_scores(qs, len))
        }
        PerResidue3dQuality::Unannotated | PerResidue3dQuality::PredictedPlddt(_) => None,
    };

    for i in 0..len {
        let is_topo_excluded = is_mask_set(input.topology_exclude_mask, i);
        let is_interface = is_mask_set(input.quaternary_interface_mask, i);
        let is_metal_cys = has_metal_cys && cys_states[i] == Some(CysRedoxState::MetalCoordinated);
        let is_dipole_excluded = is_topo_excluded || is_mask_set(input.dipole_exclude_mask, i);
        let sap_globular = !is_dipole_excluded
            && !is_interface
            && frames[i].up.saturating_add(frames[i].down) >= 10
            && input
                .quality_track
                .is_globular_structured_at(exp_z_scores.as_deref(), i);
        sap_globular_flags[i] = sap_globular;
        if sap_globular {
            if frames[i].up <= SURFACE_LIABILITY_HSE_UP_MAX {
                folded_surface_residues_count = folded_surface_residues_count.saturating_add(1);
            }
            if !is_metal_cys {
                exposed_hydro[i] = exposed_hydro_for_residue(seq[i].as_usize(), frames[i].up);
            }
        }
        sap[i] = exposed_hydro[i];
    }

    accumulate_sap_only_pairs(&frames[..len], &exposed_hydro, &mut sap[..len]);
    clear_masked_sap_scores(
        &mut sap[..len],
        &frames[..len],
        &sap_globular_flags,
        cys_states,
        has_metal_cys,
    );
    SapSurfaceOutcome {
        sap_scores: sap,
        folded_surface_residues_count,
        protected_interface_residues_count,
    }
}

#[inline]
fn eval_sap_only_span(
    i: usize,
    j_range: core::ops::Range<usize>,
    frames: &[ResidueHseFrame],
    exposed_hydro: &[f32],
    sap: &mut [f32],
) {
    let ca_i = frames[i].ca;
    let eh_i = exposed_hydro[i];
    for j in j_range {
        let eh_j = exposed_hydro[j];
        if eh_i != 0.0 || eh_j != 0.0 {
            let d_ca = sub(frames[j].ca, ca_i);
            if dot(d_ca, d_ca) <= 64.0 {
                sap[i] += eh_j;
                sap[j] += eh_i;
            }
        }
    }
}

#[inline]
fn accumulate_sap_only_pairs(frames: &[ResidueHseFrame], exposed_hydro: &[f32], sap: &mut [f32]) {
    let len = exposed_hydro.len();
    if len < CA_BLOCK_MIN_CHAIN_LEN {
        for i in 0..len {
            eval_sap_only_span(i, (i + 1)..len, frames, exposed_hydro, sap);
        }
    } else {
        let ca_blocks = CaBlockAabb::from_points_with(frames, |f| f.ca);
        for i in 0..len {
            let ca_i = frames[i].ca;
            let start_blk = (i + 1) / CA_BLOCK_LEN;
            for (b, blk) in ca_blocks.iter().enumerate().skip(start_blk) {
                if blk.min_dist_sq_to_point(ca_i) > 64.0 {
                    continue;
                }
                let j_start = (b * CA_BLOCK_LEN).max(i + 1);
                let j_end = ((b + 1) * CA_BLOCK_LEN).min(len);
                eval_sap_only_span(i, j_start..j_end, frames, exposed_hydro, sap);
            }
        }
    }
}

struct PerResidueSapState {
    sap: Vec<f32>,
    exposed_hydro: Vec<f32>,
    charges: Vec<f32>,
    phi: Vec<f32>,
    salt_bridges: Vec<u8>,
    structured_flags: Vec<bool>,
    sap_globular_flags: Vec<bool>,
    resolved_cbs: Vec<[f32; 3]>,
}

fn init_per_residue_sap_state(
    input: &HseSapInput<'_>,
    seq: &[Residue],
    frames: &[ResidueHseFrame],
    cys_states: &[Option<CysRedoxState>],
    has_metal_cys: bool,
    n: usize,
) -> PerResidueSapState {
    let len = n.min(seq.len());
    let mut sap = vec![0.0f32; n];
    let mut exposed_hydro = vec![0.0f32; len];
    let mut charges = vec![0.0f32; len];
    let mut phi = vec![0.0f32; len];
    let mut structured_flags = vec![false; len];
    let mut sap_globular_flags = vec![false; len];
    let mut resolved_cbs = Vec::with_capacity(len);
    let exp_z_scores = match input.quality_track {
        PerResidue3dQuality::ExperimentalHalfBFactor(qs) => {
            Some(compute_experimental_bfactor_z_scores(qs, len))
        }
        PerResidue3dQuality::Unannotated | PerResidue3dQuality::PredictedPlddt(_) => None,
    };

    for i in 0..len {
        let is_topo_excluded = is_mask_set(input.topology_exclude_mask, i);
        let is_interface = is_mask_set(input.quaternary_interface_mask, i);
        let is_metal_cys = has_metal_cys && cys_states[i] == Some(CysRedoxState::MetalCoordinated);
        let is_dipole_excluded = is_topo_excluded || is_mask_set(input.dipole_exclude_mask, i);
        structured_flags[i] = !is_dipole_excluded
            && input
                .quality_track
                .is_structured_at(exp_z_scores.as_deref(), i);
        let sap_globular = !is_dipole_excluded
            && !is_interface
            && frames[i].up.saturating_add(frames[i].down) >= 10
            && input
                .quality_track
                .is_globular_structured_at(exp_z_scores.as_deref(), i);
        sap_globular_flags[i] = sap_globular;
        if sap_globular && !is_metal_cys {
            exposed_hydro[i] = exposed_hydro_for_residue(seq[i].as_usize(), frames[i].up);
        }
        sap[i] = exposed_hydro[i];
        if !is_topo_excluded {
            let q = formal_charge_ph74(seq[i]);
            charges[i] = q;
            phi[i] = 0.60 * q;
        }
        resolved_cbs.push(resolve_residue_cb(&input.atoms[i]));
    }
    PerResidueSapState {
        sap,
        exposed_hydro,
        charges,
        phi,
        salt_bridges: vec![0u8; len],
        structured_flags,
        sap_globular_flags,
        resolved_cbs,
    }
}

pub(super) struct SapPhiProfileOutcome {
    pub(super) sap_scores: Vec<f32>,
    pub(super) phi_15a: Vec<f32>,
    pub(super) salt_bridges: Vec<u8>,
    pub(super) structured_flags: Vec<bool>,
    pub(super) sap_globular_flags: Vec<bool>,
}

/// Read-only full `SAP-8Å` + Debye-Hückel `phi_15a` + salt-bridge profile helper retained strictly
/// for `compute_surface_sap_and_phi_profile` (`jain2017` and `pkad` external scientific oracles).
pub(super) fn compute_sap_and_phi_profile(
    input: &HseSapInput<'_>,
    seq: &[Residue],
    frames: &[ResidueHseFrame],
    cys_states: &[Option<CysRedoxState>],
    has_metal_cys: bool,
) -> SapPhiProfileOutcome {
    let n = frames.len();
    let len = n.min(seq.len());
    let mut st = init_per_residue_sap_state(input, seq, frames, cys_states, has_metal_cys, n);
    accumulate_sap_and_debye_pairs(&mut SapDebyePairBuffers {
        frames: &frames[..len],
        resolved_cbs: &st.resolved_cbs,
        structured_flags: &st.structured_flags,
        exposed_hydro: &st.exposed_hydro,
        charges: &st.charges,
        sap: &mut st.sap,
        phi: &mut st.phi,
        salt_bridges: &mut st.salt_bridges,
    });
    clear_masked_sap_scores(
        &mut st.sap[..len],
        &frames[..len],
        &st.sap_globular_flags,
        cys_states,
        has_metal_cys,
    );
    SapPhiProfileOutcome {
        sap_scores: st.sap,
        phi_15a: st.phi,
        salt_bridges: st.salt_bridges,
        structured_flags: st.structured_flags,
        sap_globular_flags: st.sap_globular_flags,
    }
}

struct SapDebyePairBuffers<'a> {
    frames: &'a [ResidueHseFrame],
    resolved_cbs: &'a [[f32; 3]],
    structured_flags: &'a [bool],
    exposed_hydro: &'a [f32],
    charges: &'a [f32],
    sap: &'a mut [f32],
    phi: &'a mut [f32],
    salt_bridges: &'a mut [u8],
}

#[inline]
fn eval_sap_debye_span(
    i: usize,
    j_range: core::ops::Range<usize>,
    check_sap: bool,
    bufs: &mut SapDebyePairBuffers<'_>,
) {
    let ca_i = bufs.frames[i].ca;
    let cb_i = bufs.resolved_cbs[i];
    let eh_i = bufs.exposed_hydro[i];
    let q_i = bufs.charges[i];
    let struct_i = bufs.structured_flags[i];

    for j in j_range {
        if check_sap {
            let eh_j = bufs.exposed_hydro[j];
            if eh_i != 0.0 || eh_j != 0.0 {
                let d_ca = sub(bufs.frames[j].ca, ca_i);
                if dot(d_ca, d_ca) <= 64.0 {
                    bufs.sap[i] += eh_j;
                    bufs.sap[j] += eh_i;
                }
            }
        }
        let q_j = bufs.charges[j];
        if q_i != 0.0 || q_j != 0.0 {
            let d_cb = sub(bufs.resolved_cbs[j], cb_i);
            let d_cb_sq = dot(d_cb, d_cb);
            if d_cb_sq <= 225.0 {
                let dist = d_cb_sq.sqrt();
                let screened = 4.50 * (-dist / 7.80).exp() / dist.max(2.50);
                bufs.phi[i] += q_j * screened;
                bufs.phi[j] += q_i * screened;
                if d_cb_sq <= 36.0 && q_i * q_j < 0.0 && struct_i && bufs.structured_flags[j] {
                    bufs.salt_bridges[i] = bufs.salt_bridges[i].saturating_add(1);
                    bufs.salt_bridges[j] = bufs.salt_bridges[j].saturating_add(1);
                }
            }
        }
    }
}

#[inline]
fn accumulate_sap_and_debye_pairs(bufs: &mut SapDebyePairBuffers<'_>) {
    let len = bufs.exposed_hydro.len();
    if len < CA_BLOCK_MIN_CHAIN_LEN {
        for i in 0..len {
            eval_sap_debye_span(i, (i + 1)..len, true, bufs);
        }
    } else {
        let ca_blocks = CaBlockAabb::from_points_with(bufs.frames, |f| f.ca);
        let cb_blocks = CaBlockAabb::from_points_with(bufs.resolved_cbs, |&cb| cb);
        for i in 0..len {
            let ca_i = bufs.frames[i].ca;
            let cb_i = bufs.resolved_cbs[i];
            let q_i = bufs.charges[i];
            let start_blk = (i + 1) / CA_BLOCK_LEN;
            for b in start_blk..ca_blocks.len() {
                let sap_close = ca_blocks[b].min_dist_sq_to_point(ca_i) <= 64.0;
                let debye_close = cb_blocks[b].min_dist_sq_to_point(cb_i) <= 225.0;
                if !sap_close && !debye_close {
                    continue;
                }
                let j_start = (b * CA_BLOCK_LEN).max(i + 1);
                let j_end = ((b + 1) * CA_BLOCK_LEN).min(len);
                if !sap_close
                    && q_i == 0.0
                    && bufs.charges[j_start..j_end].iter().all(|&q| q == 0.0)
                {
                    continue;
                }
                eval_sap_debye_span(i, j_start..j_end, sap_close, bufs);
            }
        }
    }
}

/// Marks inter-chain 3D quaternary contact residues (`d_Ca <= 10.0 Å` or `d_Cb <= 8.0 Å`)
/// between two chains `atoms_a` and `atoms_b` that share a co-crystallized complex coordinate frame (`RM-116`).
pub fn mark_interchain_3d_interface_pair(
    atoms_a: &[BackboneResidueAtoms],
    mask_a: &mut [bool],
    atoms_b: &[BackboneResidueAtoms],
    mask_b: &mut [bool],
) {
    let len_a = atoms_a.len().min(mask_a.len());
    let len_b = atoms_b.len().min(mask_b.len());
    if len_a == 0 || len_b == 0 {
        return;
    }

    let mut min_a = [f32::INFINITY; 3];
    let mut max_a = [f32::NEG_INFINITY; 3];
    for a in &atoms_a[..len_a] {
        for k in 0..3 {
            min_a[k] = min_a[k].min(a.ca[k]);
            max_a[k] = max_a[k].max(a.ca[k]);
        }
    }
    let mut min_b = [f32::INFINITY; 3];
    let mut max_b = [f32::NEG_INFINITY; 3];
    for b in &atoms_b[..len_b] {
        for k in 0..3 {
            min_b[k] = min_b[k].min(b.ca[k]);
            max_b[k] = max_b[k].max(b.ca[k]);
        }
    }
    for k in 0..3 {
        if max_a[k] + 10.0 < min_b[k] || max_b[k] + 10.0 < min_a[k] {
            return;
        }
    }

    for i in 0..len_a {
        let ca_i = atoms_a[i].ca;
        let cb_i = atoms_a[i].cb;
        for j in 0..len_b {
            let d_ca = sub(atoms_b[j].ca, ca_i);
            let ca_sq = dot(d_ca, d_ca);
            if ca_sq <= 100.0 {
                mask_a[i] = true;
                mask_b[j] = true;
                continue;
            }
            let d_cb = sub(atoms_b[j].cb, cb_i);
            if dot(d_cb, d_cb) <= 64.0 {
                mask_a[i] = true;
                mask_b[j] = true;
            }
        }
    }
}
