//! All-Atom Donor-Shell Geometry Splitting & Pruning for Crystallographic Holo Metal & Fe-S Sites
//! (`pvault_3d::hse::holo_metal_sg`, `INV-HOLO-METAL-DONOR-SPLIT-4`).
//!
//! Reconstructs dimensionally homogeneous donor heavy atoms (`Cys SG`, `His ND1/NE2`, `Asp OD1/OD2`,
//! `Glu OE1/OE2`, `Tyr OH`, `Met SD`), splits multi-ion and peripheral-orphan components via Harding (2004) / Beinert
//! (2000) donor–donor chord bounds (`5.20 Å` non-Fe-S heavy, `7.20 Å` Fe-S heavy, plus dimensionally
//! homogeneous `CB`-fallback tiers), and iteratively peels non-coordinating spectator cysteines and
//! orphaned non-Cys donors using permutation-invariant single-core (`k >= 4` pendant preemption)
//! and closest-candidate polynuclear geometry.

use super::cys_metal::effective_cys_metal_sep;
use super::holo_metal::sidechains_mutually_converge;
use crate::math::is_finite_xyz;
use crate::nerf::{AnchoredTorsionFrame, BackboneResidueAtoms, dist_sq, dot, sub};
use crate::sidechain::{
    frame_has_authentic_sidechain_chis, reconstruct_modeled_residue_heavy_atoms,
    try_reconstruct_cys_sg_from_frame, try_reconstruct_his_nd1_ne2_from_frame,
};
use crate::state3di::resolve_residue_cb;
use core::cmp::Reverse;
use pvault_core::types::{PolymerGapRun, Residue};

/// Reconstructed heavy-atom single-linkage split radius (`7.20 Å`) for iron-sulfur cluster
/// components (`IronSulfurCluster`): keeps intra-cubane `[4Fe-4S]` $d(S_\gamma, S_\gamma) \approx 6.45\text{ \AA}$
/// intact while separating adjacent cubanes in `2[4Fe-4S]` ferredoxins ($d \ge 8.0\text{ \AA}$) and
/// non-coordinating peripheral loop contacts (Beinert 2000 *JBIC* 5:2).
const HOLO_FES_DONOR_SPLIT_MAX_A: f32 = 7.20;
const HOLO_FES_DONOR_SPLIT_MAX_SQ: f32 = HOLO_FES_DONOR_SPLIT_MAX_A * HOLO_FES_DONOR_SPLIT_MAX_A;

/// Mixed heavy-donor to unmodeled-`CB` fallback split radius (`9.50 Å`) for `IronSulfurCluster`
/// (`6.45 Å` cubane chord + `~3.05 Å` `CB`-to-donor offset, preserving `[4Fe-4S]` `Cys3{His,Asp,Glu}1`
/// sites with unmodeled non-Cys sidechains).
const HOLO_FES_MIXED_CB_SPLIT_MAX_A: f32 = 9.50;
const HOLO_FES_MIXED_CB_SPLIT_MAX_SQ: f32 =
    HOLO_FES_MIXED_CB_SPLIT_MAX_A * HOLO_FES_MIXED_CB_SPLIT_MAX_A;

/// Unmodeled `CB`-to-`CB` fallback split radius (`10.50 Å`, matching `HOLO_METAL_COMPONENT_MAX_CB_SQ`)
/// for `IronSulfurCluster`.
const HOLO_FES_CB_SPLIT_MAX_A: f32 = 10.50;
const HOLO_FES_CB_SPLIT_MAX_SQ: f32 = HOLO_FES_CB_SPLIT_MAX_A * HOLO_FES_CB_SPLIT_MAX_A;

/// Reconstructed heavy-atom single-linkage split radius (`5.20 Å`) for non-Fe-S transition-metal
/// components (`NonFeSTransitionMetal`): bounds Harding (2004) Table 2 tetrahedral/octahedral
/// mononuclear donor–donor chords ($\text{Zn}^{2+}$ $S\text{–}S = 3.77\text{ \AA}$, $\text{Cd}^{2+}$
/// $S\text{–}S = 4.13\text{ \AA}$, octahedral *trans* $4.40\text{ \AA}$) plus `NeRF` sidechain
/// reconstruction tolerance ($\le 0.60\text{ \AA}$), keeping bridged `Zn2Cys6`/metallothionein
/// cages intact while separating distinct adjacent ions (e.g. `2XWC_A` `ZN A1319` vs. `ZN A1320`).
const HOLO_MONO_DONOR_SPLIT_MAX_A: f32 = 5.20;
const HOLO_MONO_DONOR_SPLIT_MAX_SQ: f32 = HOLO_MONO_DONOR_SPLIT_MAX_A * HOLO_MONO_DONOR_SPLIT_MAX_A;

/// Mixed heavy-donor to unmodeled-`CB` fallback split radius (`7.50 Å`) for `NonFeSTransitionMetal`
/// (`3.70 Å` tetrahedral chord + `3.80 Å` max `Glu` `CB`-to-donor offset).
const HOLO_MONO_MIXED_CB_SPLIT_MAX_A: f32 = 7.50;
const HOLO_MONO_MIXED_CB_SPLIT_MAX_SQ: f32 =
    HOLO_MONO_MIXED_CB_SPLIT_MAX_A * HOLO_MONO_MIXED_CB_SPLIT_MAX_A;

/// Unmodeled `CB`-to-`CB` fallback split radius (`8.50 Å`, matching `HOLO_MONONUCLEAR_SUBCORE_MAX_CB_SQ`)
/// for `NonFeSTransitionMetal`.
const HOLO_MONO_CB_SPLIT_MAX_A: f32 = 8.50;
const HOLO_MONO_CB_SPLIT_MAX_SQ: f32 = HOLO_MONO_CB_SPLIT_MAX_A * HOLO_MONO_CB_SPLIT_MAX_A;

/// Closed 1-byte metal-cluster geometry regime governing donor-sphere split chords and centroid
/// radius bounds inside `holo_metal_sg` (`INV-HOLO-METAL-DONOR-SPLIT-4`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum HoloMetalGeometryClass {
    IronSulfurCluster = 1,
    NonFeSTransitionMetal = 2,
}

const _: () = assert!(core::mem::size_of::<HoloMetalGeometryClass>() == 1);
const _: () = assert!(core::mem::size_of::<Option<HoloMetalGeometryClass>>() == 1);

impl HoloMetalGeometryClass {
    #[inline]
    const fn from_has_fe_s(has_fe_s: bool) -> Self {
        if has_fe_s {
            Self::IronSulfurCluster
        } else {
            Self::NonFeSTransitionMetal
        }
    }

    #[inline]
    const fn is_fe_s(self) -> bool {
        matches!(self, Self::IronSulfurCluster)
    }

    #[inline]
    const fn single_core_max_len(self) -> usize {
        match self {
            Self::IronSulfurCluster => 5,
            Self::NonFeSTransitionMetal => 4,
        }
    }

    #[inline]
    const fn single_core_max_radius_a(self) -> f32 {
        match self {
            Self::IronSulfurCluster => HOLO_FES_MAX_SG_CENTROID_RADIUS_A,
            Self::NonFeSTransitionMetal => HOLO_MONO_METAL_MAX_SG_CENTROID_RADIUS_A,
        }
    }

    #[inline]
    const fn donor_split_max_sq(self, a_heavy: bool, b_heavy: bool) -> f32 {
        match (self, a_heavy, b_heavy) {
            (Self::IronSulfurCluster, true, true) => HOLO_FES_DONOR_SPLIT_MAX_SQ,
            (Self::IronSulfurCluster, false, false) => HOLO_FES_CB_SPLIT_MAX_SQ,
            (Self::IronSulfurCluster, _, _) => HOLO_FES_MIXED_CB_SPLIT_MAX_SQ,
            (Self::NonFeSTransitionMetal, true, true) => HOLO_MONO_DONOR_SPLIT_MAX_SQ,
            (Self::NonFeSTransitionMetal, false, false) => HOLO_MONO_CB_SPLIT_MAX_SQ,
            (Self::NonFeSTransitionMetal, _, _) => HOLO_MONO_MIXED_CB_SPLIT_MAX_SQ,
        }
    }

    #[inline]
    const fn polynuclear_cys_chord_max_sq(self, nbr_heavy: bool) -> f32 {
        match (self, nbr_heavy) {
            (Self::IronSulfurCluster, true) => HOLO_FES_DONOR_SPLIT_MAX_SQ,
            (Self::IronSulfurCluster, false) => HOLO_FES_MIXED_CB_SPLIT_MAX_SQ,
            (Self::NonFeSTransitionMetal, true) => HOLO_POLYNUCLEAR_CHORD_MAX_SQ,
            (Self::NonFeSTransitionMetal, false) => HOLO_MONO_MIXED_CB_SPLIT_MAX_SQ,
        }
    }
}

/// Maximum $S_\gamma$-to-full-component-centroid radius (`4.80 Å`) for single-core (`k <= 5`)
/// Fe-S clusters (`[2Fe-2S]` $R \approx 3.3\text{ \AA}$, `[4Fe-4S]` $R \approx 3.95\text{ \AA}$,
/// `[3Fe-4S]` $R \approx 3.72\text{ \AA}$; Beinert 2000).
const HOLO_FES_MAX_SG_CENTROID_RADIUS_A: f32 = 4.80;

/// Maximum $S_\gamma$-to-full-component-centroid radius (`3.60 Å`) for dimensionally homogeneous
/// mononuclear (`!has_fe_s && k <= 4`) transition-metal shells (Harding 2004 *Acta Crystallogr. D* 60:849).
const HOLO_MONO_METAL_MAX_SG_CENTROID_RADIUS_A: f32 = 3.60;

/// Maximum local tetrahedral $S_\gamma\text{–}S_\gamma$ / $S_\gamma\text{–}N$ chord (`4.60 Å`, ideal
/// `Zn` chord $3.84\text{ \AA}$) for polynuclear non-Fe-S cages (`Zn2Cys6`, metallothionein `Cd3S9`/`Zn4S11`).
const HOLO_POLYNUCLEAR_CHORD_MAX_A: f32 = 4.60;
const HOLO_POLYNUCLEAR_CHORD_MAX_SQ: f32 =
    HOLO_POLYNUCLEAR_CHORD_MAX_A * HOLO_POLYNUCLEAR_CHORD_MAX_A;

/// Strict inward orientation lower bound $\overrightarrow{C_\beta S_\gamma} \cdot \overrightarrow{C_\beta \bar{\mathbf{c}}_{-i}} > 0$.
const HOLO_METAL_SG_INWARD_COS_MIN: f32 = 0.0;

#[derive(Copy, Clone)]
struct HoloDonorAtoms {
    atom_idx: usize,
    res: Residue,
    cb: [f32; 3],
    candidates: [[f32; 3]; 4],
    cand_len: u8,
    is_heavy: bool,
}

impl HoloDonorAtoms {
    #[inline]
    fn candidate_slice(&self) -> &[[f32; 3]] {
        &self.candidates[..usize::from(self.cand_len)]
    }

    #[inline]
    #[expect(
        clippy::cast_precision_loss,
        reason = "cand_len is strictly in 1..=4, exact in IEEE-754 f32 mantissa"
    )]
    fn midpoint(&self) -> [f32; 3] {
        let slice = self.candidate_slice();
        let inv = 1.0 / (slice.len().max(1) as f32);
        let mut c = [0.0f32; 3];
        for p in slice {
            c[0] += p[0] * inv;
            c[1] += p[1] * inv;
            c[2] += p[2] * inv;
        }
        c
    }
}

fn build_holo_donor_atoms(
    atoms: &[BackboneResidueAtoms],
    template_residues: &[Residue],
    frame: &AnchoredTorsionFrame,
    idx: usize,
) -> HoloDonorAtoms {
    let res = template_residues[idx];
    let cb = resolve_residue_cb(&atoms[idx]);
    let mut candidates = [cb; 4];
    let mut cand_len = 0u8;

    match res {
        Residue::C => {
            if let Some(sg) =
                try_reconstruct_cys_sg_from_frame(&atoms[idx], frame, atoms.len(), idx)
            {
                candidates[0] = sg;
                cand_len = 1;
            }
        }
        Residue::H => {
            if let Some(h) =
                try_reconstruct_his_nd1_ne2_from_frame(&atoms[idx], frame, atoms.len(), idx)
            {
                candidates = [h.nd1, h.ne2, h.nd1_flip, h.ne2_flip];
                cand_len = 4;
            }
        }
        Residue::D | Residue::E => {
            let (name_a, name_b) = if res == Residue::D {
                ("OD1", "OD2")
            } else {
                ("OE1", "OE2")
            };
            let heavy = reconstruct_modeled_residue_heavy_atoms(
                res,
                0,
                &atoms[idx],
                frame,
                atoms.len(),
                idx,
            );
            for a in heavy.atom_slice() {
                if (a.cif_name == name_a || a.cif_name == name_b)
                    && is_finite_xyz(a.pos)
                    && usize::from(cand_len) < 4
                {
                    candidates[usize::from(cand_len)] = a.pos;
                    cand_len += 1;
                }
            }
        }
        Residue::Y | Residue::M => {
            let donor_name = if res == Residue::Y { "OH" } else { "SD" };
            let heavy = reconstruct_modeled_residue_heavy_atoms(
                res,
                0,
                &atoms[idx],
                frame,
                atoms.len(),
                idx,
            );
            for a in heavy.atom_slice() {
                if a.cif_name == donor_name && is_finite_xyz(a.pos) {
                    candidates[0] = a.pos;
                    cand_len = 1;
                    break;
                }
            }
        }
        _ => {}
    }

    if cand_len > 0 {
        HoloDonorAtoms {
            atom_idx: idx,
            res,
            cb,
            candidates,
            cand_len,
            is_heavy: true,
        }
    } else {
        HoloDonorAtoms {
            atom_idx: idx,
            res,
            cb,
            candidates: [cb; 4],
            cand_len: 1,
            is_heavy: false,
        }
    }
}

#[inline]
fn min_donor_pair_dist_sq(a: &HoloDonorAtoms, b: &HoloDonorAtoms) -> f32 {
    let mut best = f32::INFINITY;
    for &pa in a.candidate_slice() {
        for &pb in b.candidate_slice() {
            let d = dist_sq(pa, pb);
            if d.is_finite() && d < best {
                best = d;
            }
        }
    }
    best
}

#[inline]
fn closest_candidate_to_point(donor: &HoloDonorAtoms, target: [f32; 3]) -> ([f32; 3], f32) {
    let slice = donor.candidate_slice();
    let mut best_pt = slice[0];
    let mut best_sq = f32::INFINITY;
    for &p in slice {
        let d = dist_sq(target, p);
        if d.is_finite() && d < best_sq {
            best_sq = d;
            best_pt = p;
        }
    }
    (best_pt, best_sq)
}

#[inline]
fn donor_split_edge_ok(
    a: &HoloDonorAtoms,
    b: &HoloDonorAtoms,
    geom_class: HoloMetalGeometryClass,
) -> bool {
    min_donor_pair_dist_sq(a, b) <= geom_class.donor_split_max_sq(a.is_heavy, b.is_heavy)
}

fn split_members_by_donor_distance(
    members: &[HoloDonorAtoms],
    geom_class: HoloMetalGeometryClass,
) -> Vec<Vec<HoloDonorAtoms>> {
    let m = members.len();
    let mut visited = vec![false; m];
    let mut out = Vec::new();
    let mut queue = Vec::new();
    for start in 0..m {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        queue.clear();
        queue.push(start);
        let mut comp = Vec::new();
        let mut head = 0usize;
        while head < queue.len() {
            let u = queue[head];
            head += 1;
            comp.push(members[u]);
            for v in 0..m {
                if !visited[v] && donor_split_edge_ok(&members[u], &members[v], geom_class) {
                    visited[v] = true;
                    queue.push(v);
                }
            }
        }
        comp.sort_unstable_by_key(|d| d.atom_idx);
        out.push(comp);
    }
    out
}

#[expect(
    clippy::cast_precision_loss,
    reason = "sub-component size k <= 65_535 (< 2^24) is exact in IEEE-754 f32 mantissa"
)]
fn resolve_donor_shell_points(members: &[HoloDonorAtoms]) -> Vec<[f32; 3]> {
    let k = members.len();
    let mids: Vec<[f32; 3]> = members.iter().map(HoloDonorAtoms::midpoint).collect();
    let mut sum_mid = [0.0f32; 3];
    for p in &mids {
        sum_mid[0] += p[0];
        sum_mid[1] += p[1];
        sum_mid[2] += p[2];
    }
    let inv_other = if k > 1 { 1.0 / ((k - 1) as f32) } else { 1.0 };
    members
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let slice = m.candidate_slice();
            if slice.len() == 1 || k <= 1 {
                return slice[0];
            }
            let other_cent = [
                (sum_mid[0] - mids[i][0]) * inv_other,
                (sum_mid[1] - mids[i][1]) * inv_other,
                (sum_mid[2] - mids[i][2]) * inv_other,
            ];
            let mut best_pt = slice[0];
            let mut best_sq = dist_sq(best_pt, other_cent);
            for &cand in slice.iter().skip(1) {
                let d_sq = dist_sq(cand, other_cent);
                if d_sq.is_finite() && d_sq < best_sq {
                    best_sq = d_sq;
                    best_pt = cand;
                }
            }
            best_pt
        })
        .collect()
}

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "clamped milli-Angstrom distance is explicitly bounded to finite [0.0, 1_000_000.0]"
)]
fn quantize_dist_milli_a(dist_a: f32) -> u32 {
    if dist_a.is_finite() {
        (dist_a * 1000.0).round().clamp(0.0, 1_000_000.0) as u32
    } else {
        1_000_000
    }
}

#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct SingleCoreOutlierKey {
    degree_tier: usize,
    inward_ok: bool,
    radius_ok: bool,
    neg_radius_milli_a: Reverse<u32>,
    atom_idx: usize,
}

#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct PolynuclearOutlierKey {
    nbr_count: usize,
    neg_second_dist_milli_a: Reverse<u32>,
    atom_idx: usize,
}

#[expect(
    clippy::cast_precision_loss,
    reason = "single-core component size k <= 5 is exact in IEEE-754 f32 mantissa"
)]
fn find_worst_single_core_donor_outlier(
    members: &[HoloDonorAtoms],
    pts: &[[f32; 3]],
    geom_class: HoloMetalGeometryClass,
) -> Option<usize> {
    let k = members.len();
    let inv_k = 1.0 / (k as f32);
    let inv_other = 1.0 / ((k - 1) as f32);
    let mut sum = [0.0f32; 3];
    for p in pts {
        sum[0] += p[0];
        sum[1] += p[1];
        sum[2] += p[2];
    }
    let full_cent = [sum[0] * inv_k, sum[1] * inv_k, sum[2] * inv_k];
    let all_non_cys_heavy = members
        .iter()
        .filter(|m| m.res != Residue::C)
        .all(|m| m.is_heavy);
    let max_radius = geom_class.single_core_max_radius_a();
    let radius_check_active = geom_class.is_fe_s() || all_non_cys_heavy;

    let mut worst: Option<(SingleCoreOutlierKey, usize)> = None;
    for (idx, m) in members.iter().enumerate() {
        let nbr_count = members
            .iter()
            .enumerate()
            .filter(|&(o, other)| o != idx && donor_split_edge_ok(m, other, geom_class))
            .count();
        let is_pendant_orphan = nbr_count == 0 || (k >= 4 && nbr_count < 2);
        let pt = pts[idx];
        let radius_a = dist_sq(pt, full_cent).sqrt();
        let inward_ok = if m.res == Residue::C && m.is_heavy {
            let loo_cent = [
                (sum[0] - pt[0]) * inv_other,
                (sum[1] - pt[1]) * inv_other,
                (sum[2] - pt[2]) * inv_other,
            ];
            dot(sub(pt, m.cb), sub(loo_cent, m.cb)) > HOLO_METAL_SG_INWARD_COS_MIN
        } else {
            true
        };
        let radius_ok = if m.is_heavy && radius_check_active {
            radius_a.is_finite() && radius_a <= max_radius
        } else {
            true
        };
        if is_pendant_orphan || !inward_ok || !radius_ok {
            let key = SingleCoreOutlierKey {
                degree_tier: nbr_count.min(2),
                inward_ok,
                radius_ok,
                neg_radius_milli_a: Reverse(quantize_dist_milli_a(radius_a)),
                atom_idx: m.atom_idx,
            };
            if worst.is_none_or(|(prev_key, _)| key < prev_key) {
                worst = Some((key, idx));
            }
        }
    }
    worst.map(|(_, pos)| pos)
}

#[expect(
    clippy::cast_precision_loss,
    reason = "local neighbor count nbr_count <= 65_535 (< 2^24) is exact in IEEE-754 f32 mantissa"
)]
fn eval_polynuclear_member_outlier(
    members: &[HoloDonorAtoms],
    idx: usize,
    geom_class: HoloMetalGeometryClass,
) -> Option<PolynuclearOutlierKey> {
    let m = &members[idx];
    let mut nbr_count = 0usize;
    let mut nbr_sum = [0.0f32; 3];
    let mut d1_sq = f32::INFINITY;
    let mut d2_sq = f32::INFINITY;

    if m.res == Residue::C && m.is_heavy {
        let sg = m.candidates[0];
        for (o, other) in members.iter().enumerate() {
            if o == idx {
                continue;
            }
            let (best_pt_o, d_sq) = closest_candidate_to_point(other, sg);
            if d_sq.is_finite() {
                if d_sq < d1_sq {
                    d2_sq = d1_sq;
                    d1_sq = d_sq;
                } else if d_sq < d2_sq {
                    d2_sq = d_sq;
                }
                if d_sq <= geom_class.polynuclear_cys_chord_max_sq(other.is_heavy) {
                    nbr_count += 1;
                    nbr_sum[0] += best_pt_o[0];
                    nbr_sum[1] += best_pt_o[1];
                    nbr_sum[2] += best_pt_o[2];
                }
            }
        }
        let local_inward_ok = if nbr_count >= 2 {
            let inv = 1.0 / (nbr_count as f32);
            let nbr_cent = [nbr_sum[0] * inv, nbr_sum[1] * inv, nbr_sum[2] * inv];
            dot(sub(sg, m.cb), sub(nbr_cent, m.cb)) > HOLO_METAL_SG_INWARD_COS_MIN
        } else {
            false
        };
        if !local_inward_ok {
            return Some(PolynuclearOutlierKey {
                nbr_count,
                neg_second_dist_milli_a: Reverse(quantize_dist_milli_a(d2_sq.sqrt())),
                atom_idx: m.atom_idx,
            });
        }
        return None;
    }

    for (o, other) in members.iter().enumerate() {
        if o == idx {
            continue;
        }
        let d_sq = min_donor_pair_dist_sq(m, other);
        if d_sq.is_finite() {
            if d_sq < d1_sq {
                d2_sq = d1_sq;
                d1_sq = d_sq;
            } else if d_sq < d2_sq {
                d2_sq = d_sq;
            }
            if d_sq <= geom_class.donor_split_max_sq(m.is_heavy, other.is_heavy) {
                nbr_count += 1;
            }
        }
    }
    (nbr_count < 2).then(|| PolynuclearOutlierKey {
        nbr_count,
        neg_second_dist_milli_a: Reverse(quantize_dist_milli_a(d2_sq.sqrt())),
        atom_idx: m.atom_idx,
    })
}

fn find_worst_polynuclear_donor_outlier(
    members: &[HoloDonorAtoms],
    geom_class: HoloMetalGeometryClass,
) -> Option<usize> {
    let mut worst: Option<(PolynuclearOutlierKey, usize)> = None;
    for idx in 0..members.len() {
        if let Some(key) = eval_polynuclear_member_outlier(members, idx, geom_class)
            && worst.is_none_or(|(prev_key, _)| key < prev_key)
        {
            worst = Some((key, idx));
        }
    }
    worst.map(|(_, pos)| pos)
}

fn peel_holo_metal_worklist(
    atoms: &[BackboneResidueAtoms],
    canon_gaps: &[PolymerGapRun],
    initial_members: &[HoloDonorAtoms],
    geom_class: HoloMetalGeometryClass,
) -> Vec<Vec<usize>> {
    let mut worklist = split_members_by_donor_distance(initial_members, geom_class);
    let mut kept: Vec<Vec<usize>> = Vec::new();
    while let Some(mut sub) = worklist.pop() {
        if sub.len() < 2 {
            continue;
        }
        if sub.len() == 2 {
            let lo = sub[0].atom_idx.min(sub[1].atom_idx);
            let hi = sub[0].atom_idx.max(sub[1].atom_idx);
            if (1..=6).contains(&effective_cys_metal_sep(atoms, canon_gaps, lo, hi))
                && sidechains_mutually_converge(atoms, lo, hi)
            {
                kept.push(vec![lo, hi]);
            }
            continue;
        }
        let worst = if sub.len() <= geom_class.single_core_max_len() {
            let pts = resolve_donor_shell_points(&sub);
            find_worst_single_core_donor_outlier(&sub, &pts, geom_class)
        } else {
            find_worst_polynuclear_donor_outlier(&sub, geom_class)
        };
        if let Some(pos) = worst {
            sub.remove(pos);
            if sub.len() >= 3 {
                worklist.extend(split_members_by_donor_distance(&sub, geom_class));
            } else {
                worklist.push(sub);
            }
        } else {
            kept.push(sub.into_iter().map(|m| m.atom_idx).collect());
        }
    }
    kept.sort_unstable_by_key(|g| g.first().copied().unwrap_or(usize::MAX));
    kept
}

/// Validates, splits, and iteratively peels non-coordinating spectator cysteines and orphaned
/// non-Cys donors from a holo transition-metal or Fe-S contact component using reconstructed donor
/// heavy atoms (`Cys SG`, `His ND1/NE2`, `Asp OD1/OD2`, `Glu OE1/OE2`, `Tyr OH`, `Met SD`), Harding (2004) / Beinert
/// (2000) donor–donor sub-sphere splitting (`5.20 Å` non-Fe-S / `7.20 Å` Fe-S with `CB`-fallback
/// tiers), inward leave-one-out orientation, pendant-degree preemption, and shell/chord radius
/// bounds (`INV-HOLO-METAL-DONOR-SPLIT-4`).
///
/// Shared between [`super::holo_metal::build_holo_cofactor_metal_masks`] and
/// `pvault-audit::chain_eval::holo_propagate` Stage-2 per-site Fe-S validation.
#[must_use]
pub fn prune_holo_metal_component_by_sg_geometry(
    atoms: &[BackboneResidueAtoms],
    template_residues: &[Residue],
    chi_frame: Option<&AnchoredTorsionFrame>,
    canon_gaps: &[PolymerGapRun],
    comp: Vec<usize>,
    has_fe_s: bool,
) -> Vec<Vec<usize>> {
    if comp.len() < 3 {
        return vec![comp];
    }
    let Some(frame) = chi_frame.filter(|f| frame_has_authentic_sidechain_chis(f, atoms.len()))
    else {
        return vec![comp];
    };
    let mut members: Vec<HoloDonorAtoms> = comp
        .iter()
        .copied()
        .filter(|&idx| idx < atoms.len() && idx < template_residues.len())
        .map(|idx| build_holo_donor_atoms(atoms, template_residues, frame, idx))
        .collect();
    if members.len() < 3 {
        return vec![comp];
    }
    members.sort_unstable_by_key(|d| d.atom_idx);
    peel_holo_metal_worklist(
        atoms,
        canon_gaps,
        &members,
        HoloMetalGeometryClass::from_has_fe_s(has_fe_s),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_bb_at(ca: [f32; 3], cb: [f32; 3], n: [f32; 3], c: [f32; 3]) -> BackboneResidueAtoms {
        BackboneResidueAtoms {
            n,
            ca,
            c,
            o: [c[0], c[1] + 1.2, c[2]],
            cb,
        }
    }

    #[test]
    fn d2_m1_tyr_oh_and_met_sd_heavy_donors_keep_centroid_radius_check_active() {
        for (donor_res, donor_chis) in [
            (Residue::Y, [-1.05_f32, 1.57_f32, f32::NAN, f32::NAN]),
            (Residue::M, [-1.05_f32, -1.05_f32, -1.05_f32, f32::NAN]),
        ] {
            // 1. Place donor_res (idx 2) and extract its exact reconstructed OH / SD position.
            let anchor_bb = mk_bb_at(
                [0.0, 0.0, 0.0],
                [0.0, 1.52, 0.0],
                [-1.2, 0.0, 0.0],
                [1.2, 0.0, 0.0],
            );
            let probe_atoms = vec![anchor_bb];
            let probe_frame = AnchoredTorsionFrame::from_cartesian(
                &[donor_res],
                &probe_atoms,
                Some(&[donor_chis]),
            )
            .expect("probe frame");
            let donor = build_holo_donor_atoms(&probe_atoms, &[donor_res], &probe_frame, 0);
            assert!(
                donor.is_heavy,
                "{donor_res:?} with modeled chi1/chi2 must reconstruct heavy donor atom"
            );
            let p_donor = donor.candidates[0];

            // 2. Build a 4-member mononuclear non-Fe-S component {Cys0, Cys1, donor_res(2), spectator Cys3}.
            //    Core {Cys0, Cys1, donor_res} sits in a tight ~2.4 A triangle around p_donor;
            //    spectator Cys3 has its SG inward-facing and within 5.0 A of BOTH Cys0 and Cys1
            //    (so degree >= 2 and inward_ok == true), but > 3.9 A from the 4-atom centroid so
            //    ONLY an active heavy-atom centroid-radius check (`<= 3.60 A`) peels Cys3!
            let mk_cys_with_sg_near = |target_sg: [f32; 3], cb_dir: [f32; 3]| {
                // Place CB offset by -1.80 A along cb_dir so Cys SG lands right at target_sg,
                // then refine backbone offset by the actual reconstructed SG delta.
                let base_cb = [
                    target_sg[0] - 1.80 * cb_dir[0],
                    target_sg[1] - 1.80 * cb_dir[1],
                    target_sg[2] - 1.80 * cb_dir[2],
                ];
                let base_ca = [base_cb[0], base_cb[1] - 1.52, base_cb[2]];
                let bb0 = mk_bb_at(
                    base_ca,
                    base_cb,
                    [base_ca[0] - 1.2, base_ca[1], base_ca[2]],
                    [base_ca[0] + 1.2, base_ca[1], base_ca[2]],
                );
                let tf = AnchoredTorsionFrame::from_cartesian(
                    &[Residue::C],
                    &[bb0],
                    Some(&[[-1.05_f32, f32::NAN, f32::NAN, f32::NAN]]),
                )
                .expect("cys frame");
                let sg_actual = try_reconstruct_cys_sg_from_frame(&bb0, &tf, 1, 0).expect("SG");
                let shift = [
                    target_sg[0] - sg_actual[0],
                    target_sg[1] - sg_actual[1],
                    target_sg[2] - sg_actual[2],
                ];
                let tr = |v: [f32; 3]| [v[0] + shift[0], v[1] + shift[1], v[2] + shift[2]];
                BackboneResidueAtoms {
                    n: tr(bb0.n),
                    ca: tr(bb0.ca),
                    c: tr(bb0.c),
                    o: tr(bb0.o),
                    cb: tr(bb0.cb),
                }
            };

            let sg0_target = [p_donor[0] + 2.4, p_donor[1], p_donor[2]];
            let sg1_target = [p_donor[0] + 1.2, p_donor[1] + 2.1, p_donor[2]];
            // Spectator Cys3 SG sits 4.8 A from sg0 and sg1 along +X (still <= 5.20 A donor split
            // edge to BOTH sg0 and sg1, so nbr_count == 2), ~6.5 A from p_donor, giving a
            // 4-member centroid at p_donor + (2.3, 0.525, 0) and Cys3 radius ~3.95 A > 3.60 A!
            // Choose cb_dir = [-1, 0, 0] so CB lies at +X behind SG -> dot(SG-CB, loo_cent-CB) > 0!
            let sg3_target = [p_donor[0] + 6.2, p_donor[1] + 1.0, p_donor[2]];
            let atoms = vec![
                mk_cys_with_sg_near(sg0_target, [0.0, 1.0, 0.0]),
                mk_cys_with_sg_near(sg1_target, [0.0, -1.0, 0.0]),
                anchor_bb,
                mk_cys_with_sg_near(sg3_target, [-1.0, 0.0, 0.0]),
            ];
            let seq = [Residue::C, Residue::C, donor_res, Residue::C];
            let cys_chi = [-1.05_f32, f32::NAN, f32::NAN, f32::NAN];
            let chis = [cys_chi, cys_chi, donor_chis, cys_chi];
            let frame = AnchoredTorsionFrame::from_cartesian(&seq, &atoms, Some(&chis))
                .expect("full frame");
            let pruned = prune_holo_metal_component_by_sg_geometry(
                &atoms,
                &seq,
                Some(&frame),
                &[],
                vec![0, 1, 2, 3],
                false,
            );
            assert_eq!(
                pruned,
                vec![vec![0, 1, 2]],
                "Mixed {donor_res:?}-ligated non-Fe-S site must retain centroid-radius check and peel outlying spectator Cys3"
            );
        }
    }
}
