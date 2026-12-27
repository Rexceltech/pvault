//! Heavy-donor (`SG`, `ND1`/`NE2`) and $C_\beta$-fallback metal coordination shell solver
//! (`INV-WAVE3-METAL-COORD-3D-1`, `INV-A2-3`).
//!
//! Isolated from `cys_metal.rs` orchestration so every `hse/*.rs` production module stays cleanly
//! modular and well under the 900-line ceiling.

use super::cys_metal::{IndexedCys, effective_cys_metal_sep, evaluate_disulfide_pair_candidate};
use super::dto::{CysRedoxState, DISULFIDE_CA_CUTOFF_A, DISULFIDE_CB_NERF_MAX_A};
use super::{is_mask_set, saturating_1based_u16};
use crate::nerf::{BackboneResidueAtoms, cross, dist_sq, dot, sub};
use crate::sidechain::HisDonorAtoms;
use crate::state3di::resolve_residue_cb;
use pvault_core::types::{ModelAtomSpan1, PolymerGapRun};

/// Canonical mononuclear $\text{Zn}^{2+}$/$\text{Fe}$–$S_\gamma$ distance bounds
/// (Harding 2004/2006: $2.35 \pm 0.35\text{ \AA}$).
const METAL_CYS_SG_TARGET_A: f32 = 2.35;
const METAL_CYS_SG_MIN_A: f32 = 2.00;
const METAL_CYS_SG_MAX_A: f32 = 2.70;
const METAL_CYS_MIN_CB_A: f32 = 2.60;
const METAL_CYS_MIN_CA_A: f32 = 2.85;
/// Allowed $\cos\angle(C_\beta, S_\gamma, M)$ for tetrahedral thiolate ligation
/// ($\angle \in [75^\circ, 145^\circ]$, ideal $\sim 107^\circ$).
const METAL_CYS_CB_SG_M_COS_MIN: f32 = -0.8192;
const METAL_CYS_CB_SG_M_COS_MAX: f32 = 0.2588;

/// Canonical mononuclear $\text{Zn}^{2+}$/$\text{Fe}$–$N_{\delta 1}/N_{\epsilon 2}$ distance bounds
/// (Harding 2004/2006: $2.05 \pm 0.35\text{ \AA}$).
const METAL_HIS_N_TARGET_A: f32 = 2.05;
const METAL_HIS_N_MIN_A: f32 = 1.70;
const METAL_HIS_N_MAX_A: f32 = 2.40;
const METAL_HIS_MIN_CB_A: f32 = 2.80;
const METAL_HIS_MIN_CA_A: f32 = 2.95;
/// Minimum alignment $\hat{\mathbf{l}}_N \cdot \widehat{M - N} \ge \cos(60^\circ) = 0.50$ along the
/// outward $sp^2$ imidazole lone pair.
const METAL_HIS_LONE_PAIR_COS_MIN: f32 = 0.50;

/// Canonical tetrahedral inter-ligand coordination angle bounds (`[80 deg, 140 deg]`, ideal `109.5 deg`).
const METAL_TETRA_ANGLE_COS_MIN: f32 = -0.7660;
const METAL_TETRA_ANGLE_COS_MAX: f32 = 0.1736;

/// Physical heavy-donor tetrahedral chord squared-distance bounds for $O(1)$ CSR prefiltering.
const CHORD_SG_SG_MIN_SQ: f32 = 2.60 * 2.60;
const CHORD_SG_SG_MAX_SQ: f32 = 5.20 * 5.20;
const CHORD_SG_N_MIN_SQ: f32 = 2.30 * 2.30;
const CHORD_SG_N_MAX_SQ: f32 = 4.90 * 4.90;
const CHORD_N_N_MIN_SQ: f32 = 2.10 * 2.10;
const CHORD_N_N_MAX_SQ: f32 = 4.65 * 4.65;

#[derive(Copy, Clone)]
pub(super) enum LigandDonorAtoms {
    CysWithSg {
        sg: [f32; 3],
        sg_to_cb_unit: [f32; 3],
    },
    CysBackboneOnly,
    HisWithImidazole(HisDonorAtoms),
    HisBackboneOnly,
}

impl LigandDonorAtoms {
    #[inline]
    fn translated(self, origin: [f32; 3]) -> Self {
        match self {
            Self::CysWithSg { sg, sg_to_cb_unit } => Self::CysWithSg {
                sg: sub(sg, origin),
                sg_to_cb_unit,
            },
            Self::CysBackboneOnly => Self::CysBackboneOnly,
            Self::HisWithImidazole(h) => Self::HisWithImidazole(HisDonorAtoms {
                nd1: sub(h.nd1, origin),
                ne2: sub(h.ne2, origin),
                nd1_lone_pair: h.nd1_lone_pair,
                ne2_lone_pair: h.ne2_lone_pair,
                nd1_flip: sub(h.nd1_flip, origin),
                ne2_flip: sub(h.ne2_flip, origin),
                nd1_flip_lone_pair: h.nd1_flip_lone_pair,
                ne2_flip_lone_pair: h.ne2_flip_lone_pair,
            }),
            Self::HisBackboneOnly => Self::HisBackboneOnly,
        }
    }

    #[inline]
    pub(super) const fn cys_sg(self) -> Option<[f32; 3]> {
        match self {
            Self::CysWithSg { sg, .. } => Some(sg),
            _ => None,
        }
    }
}

#[derive(Copy, Clone)]
pub(super) struct MetalLigandNode {
    pub(super) seq_idx: usize,
    pub(super) is_cys: bool,
    pub(super) ca: [f32; 3],
    pub(super) cb: [f32; 3],
    pub(super) unit_dir: [f32; 3],
    pub(super) donors: LigandDonorAtoms,
}

#[derive(Copy, Clone, PartialEq, Eq)]
pub(super) enum DonorShell {
    Cys,
    HisNd1,
    HisNe2,
    HisNd1Flip,
    HisNe2Flip,
}

impl DonorShell {
    #[inline]
    const fn target_cb_radius(self) -> f32 {
        match self {
            Self::Cys => 3.40,
            Self::HisNd1 | Self::HisNd1Flip => 3.50,
            Self::HisNe2 | Self::HisNe2Flip => 5.55,
        }
    }

    #[inline]
    const fn is_flipped_his(self) -> bool {
        matches!(self, Self::HisNd1Flip | Self::HisNe2Flip)
    }

    #[inline]
    fn accepts_cb_fallback(self, r_cb: f32, r_ca: f32, cos_u: f32) -> bool {
        match self {
            Self::Cys => (2.80..=4.25).contains(&r_cb) && r_ca >= 2.95 && cos_u >= -0.40,
            Self::HisNd1 | Self::HisNd1Flip => {
                (3.00..=4.10).contains(&r_cb) && r_ca >= 3.10 && cos_u >= -0.35
            }
            Self::HisNe2 | Self::HisNe2Flip => {
                (4.65..=6.15).contains(&r_cb) && r_ca >= 4.50 && (0.05..=0.85).contains(&cos_u)
            }
        }
    }
}

#[derive(Copy, Clone)]
enum DonorValidationMode {
    HeavyCys { sg_to_cb_unit: [f32; 3] },
    HeavyHis { lone_pair: [f32; 3] },
    BackboneCbFallback(DonorShell),
}

#[derive(Copy, Clone)]
pub(super) struct ResolvedDonorSphere {
    center: [f32; 3],
    radius: f32,
    mode: DonorValidationMode,
}

impl ResolvedDonorSphere {
    #[inline]
    const fn is_heavy(self) -> bool {
        !matches!(self.mode, DonorValidationMode::BackboneCbFallback(_))
    }

    #[cfg(test)]
    #[inline]
    pub(super) const fn center(self) -> [f32; 3] {
        self.center
    }
}

#[inline]
pub(super) fn resolve_donor_sphere(
    node: &MetalLigandNode,
    shell: DonorShell,
) -> ResolvedDonorSphere {
    match (shell, node.donors) {
        (DonorShell::Cys, LigandDonorAtoms::CysWithSg { sg, sg_to_cb_unit }) => {
            ResolvedDonorSphere {
                center: sg,
                radius: METAL_CYS_SG_TARGET_A,
                mode: DonorValidationMode::HeavyCys { sg_to_cb_unit },
            }
        }
        (DonorShell::HisNd1, LigandDonorAtoms::HisWithImidazole(h)) => ResolvedDonorSphere {
            center: h.nd1,
            radius: METAL_HIS_N_TARGET_A,
            mode: DonorValidationMode::HeavyHis {
                lone_pair: h.nd1_lone_pair,
            },
        },
        (DonorShell::HisNe2, LigandDonorAtoms::HisWithImidazole(h)) => ResolvedDonorSphere {
            center: h.ne2,
            radius: METAL_HIS_N_TARGET_A,
            mode: DonorValidationMode::HeavyHis {
                lone_pair: h.ne2_lone_pair,
            },
        },
        (DonorShell::HisNd1Flip, LigandDonorAtoms::HisWithImidazole(h)) => ResolvedDonorSphere {
            center: h.nd1_flip,
            radius: METAL_HIS_N_TARGET_A,
            mode: DonorValidationMode::HeavyHis {
                lone_pair: h.nd1_flip_lone_pair,
            },
        },
        (DonorShell::HisNe2Flip, LigandDonorAtoms::HisWithImidazole(h)) => ResolvedDonorSphere {
            center: h.ne2_flip,
            radius: METAL_HIS_N_TARGET_A,
            mode: DonorValidationMode::HeavyHis {
                lone_pair: h.ne2_flip_lone_pair,
            },
        },
        _ => ResolvedDonorSphere {
            center: node.cb,
            radius: shell.target_cb_radius(),
            mode: DonorValidationMode::BackboneCbFallback(shell),
        },
    }
}

#[inline]
fn his_donor_positions(h: HisDonorAtoms) -> [[f32; 3]; 4] {
    [h.nd1, h.ne2, h.nd1_flip, h.ne2_flip]
}

#[inline]
fn passes_heavy_donor_chord_prefilter(a: LigandDonorAtoms, b: LigandDonorAtoms) -> bool {
    match (a, b) {
        (
            LigandDonorAtoms::CysWithSg { sg: sa, .. },
            LigandDonorAtoms::CysWithSg { sg: sb, .. },
        ) => (CHORD_SG_SG_MIN_SQ..=CHORD_SG_SG_MAX_SQ).contains(&dist_sq(sa, sb)),
        (LigandDonorAtoms::CysWithSg { sg, .. }, LigandDonorAtoms::HisWithImidazole(h))
        | (LigandDonorAtoms::HisWithImidazole(h), LigandDonorAtoms::CysWithSg { sg, .. }) => {
            his_donor_positions(h)
                .iter()
                .any(|&n_pos| (CHORD_SG_N_MIN_SQ..=CHORD_SG_N_MAX_SQ).contains(&dist_sq(sg, n_pos)))
        }
        (LigandDonorAtoms::HisWithImidazole(ha), LigandDonorAtoms::HisWithImidazole(hb)) => {
            let pa = his_donor_positions(ha);
            let pb = his_donor_positions(hb);
            pa.iter().any(|&na| {
                pb.iter()
                    .any(|&nb| (CHORD_N_N_MIN_SQ..=CHORD_N_N_MAX_SQ).contains(&dist_sq(na, nb)))
            })
        }
        _ => true,
    }
}

#[inline]
pub(super) fn passes_metal_backbone_prefilter(a: &MetalLigandNode, b: &MetalLigandNode) -> bool {
    let d_ca = sub(b.ca, a.ca);
    if dot(d_ca, d_ca) > 13.80 * 13.80 {
        return false;
    }
    let d_cb = sub(b.cb, a.cb);
    let cb_sq = dot(d_cb, d_cb);
    if cb_sq < 3.00 * 3.00 {
        return false;
    }
    let max_cb = match (a.is_cys, b.is_cys) {
        (true, true) => 8.00,
        (true, false) | (false, true) => 9.80,
        (false, false) => 11.00,
    };
    cb_sq <= max_cb * max_cb && passes_heavy_donor_chord_prefilter(a.donors, b.donors)
}

#[inline]
fn is_non_local_covalent_disulfide(
    atoms: &[BackboneResidueAtoms],
    gap_runs: &[PolymerGapRun],
    a: &MetalLigandNode,
    b: &MetalLigandNode,
) -> bool {
    let (lo, hi) = if a.seq_idx <= b.seq_idx {
        (a, b)
    } else {
        (b, a)
    };
    a.is_cys
        && b.is_cys
        && effective_cys_metal_sep(atoms, gap_runs, lo.seq_idx, hi.seq_idx) >= 7
        && evaluate_disulfide_pair_candidate(
            atoms,
            gap_runs,
            IndexedCys {
                atom_idx: lo.seq_idx,
                sg: lo.donors.cys_sg(),
            },
            IndexedCys {
                atom_idx: hi.seq_idx,
                sg: hi.donors.cys_sg(),
            },
        )
        .is_some()
}

pub(super) fn trilaterate_three_spheres(
    spheres: [ResolvedDonorSphere; 3],
    seeds: &mut [[f32; 3]; 5],
    seed_count: &mut usize,
) {
    let (p0, r0) = (spheres[0].center, spheres[0].radius);
    let (p1, r1) = (spheres[1].center, spheres[1].radius);
    let (p2, r2) = (spheres[2].center, spheres[2].radius);
    let v01 = sub(p1, p0);
    let d_sq = dot(v01, v01);
    if d_sq <= 1e-6 {
        return;
    }
    let d = d_sq.sqrt();
    let ex = [v01[0] / d, v01[1] / d, v01[2] / d];
    let v02 = sub(p2, p0);
    let ix = dot(ex, v02);
    let v_perp = [
        ix.mul_add(-ex[0], v02[0]),
        ix.mul_add(-ex[1], v02[1]),
        ix.mul_add(-ex[2], v02[2]),
    ];
    let jy_sq = dot(v_perp, v_perp);
    if jy_sq <= 1e-6 {
        return;
    }
    let jy = jy_sq.sqrt();
    let ey = [v_perp[0] / jy, v_perp[1] / jy, v_perp[2] / jy];
    let ez = cross(ex, ey);
    let x = (r0 * r0 - r1 * r1 + d_sq) / (2.0 * d);
    let y = (r0 * r0 - r2 * r2 + ix * ix + jy_sq - 2.0 * ix * x) / (2.0 * jy);
    let base = [
        p0[0] + x * ex[0] + y * ey[0],
        p0[1] + x * ex[1] + y * ey[1],
        p0[2] + x * ex[2] + y * ey[2],
    ];
    let z_sq = r0 * r0 - x * x - y * y;
    if z_sq > 1e-6 {
        let z = z_sq.sqrt();
        seeds[*seed_count] = [
            base[0] + z * ez[0],
            base[1] + z * ez[1],
            base[2] + z * ez[2],
        ];
        *seed_count += 1;
        seeds[*seed_count] = [
            base[0] - z * ez[0],
            base[1] - z * ez[1],
            base[2] - z * ez[2],
        ];
        *seed_count += 1;
    } else {
        seeds[*seed_count] = base;
        *seed_count += 1;
    }
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Clique size nodes.len() is 3 or 4 (< 2^24), exact in IEEE-754 f32 mantissa"
)]
pub(super) fn project_onto_donor_shells(
    nodes: &[MetalLigandNode],
    spheres: &[ResolvedDonorSphere],
    mut z: [f32; 3],
) -> [f32; 3] {
    let inv_k = 1.0 / (nodes.len() as f32);
    for _ in 0..12 {
        let mut acc = [0.0f32; 3];
        for (node, sphere) in nodes.iter().zip(spheres.iter()) {
            let dir = sub(z, sphere.center);
            let dir_sq = dot(dir, dir);
            let unit = if dir_sq > 1e-8 {
                let inv = 1.0 / dir_sq.sqrt();
                [dir[0] * inv, dir[1] * inv, dir[2] * inv]
            } else {
                node.unit_dir
            };
            acc[0] += sphere.center[0] + sphere.radius * unit[0];
            acc[1] += sphere.center[1] + sphere.radius * unit[1];
            acc[2] += sphere.center[2] + sphere.radius * unit[2];
        }
        z = [acc[0] * inv_k, acc[1] * inv_k, acc[2] * inv_k];
    }
    z
}

#[inline]
pub(super) fn accepts_single_donor_geometry(
    node: &MetalLigandNode,
    sphere: ResolvedDonorSphere,
    r_donor: f32,
    u_donor_to_m: [f32; 3],
    z: [f32; 3],
) -> bool {
    let v_cb = sub(z, node.cb);
    let r_cb = dot(v_cb, v_cb).sqrt();
    let v_ca = sub(z, node.ca);
    let r_ca = dot(v_ca, v_ca).sqrt();
    match sphere.mode {
        DonorValidationMode::HeavyCys { sg_to_cb_unit } => {
            if !(METAL_CYS_SG_MIN_A..=METAL_CYS_SG_MAX_A).contains(&r_donor)
                || r_cb < METAL_CYS_MIN_CB_A
                || r_ca < METAL_CYS_MIN_CA_A
            {
                return false;
            }
            let cos_cb_sg_m = dot(sg_to_cb_unit, u_donor_to_m);
            (METAL_CYS_CB_SG_M_COS_MIN..=METAL_CYS_CB_SG_M_COS_MAX).contains(&cos_cb_sg_m)
        }
        DonorValidationMode::HeavyHis { lone_pair } => {
            (METAL_HIS_N_MIN_A..=METAL_HIS_N_MAX_A).contains(&r_donor)
                && r_cb >= METAL_HIS_MIN_CB_A
                && r_ca >= METAL_HIS_MIN_CA_A
                && dot(lone_pair, u_donor_to_m) >= METAL_HIS_LONE_PAIR_COS_MIN
        }
        DonorValidationMode::BackboneCbFallback(shell) => {
            let cos_u = dot(node.unit_dir, u_donor_to_m);
            shell.accepts_cb_fallback(r_cb, r_ca, cos_u)
        }
    }
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Clique size k is 3 or 4 (< 2^24), exact in IEEE-754 f32 mantissa"
)]
pub(super) fn validate_metal_center(
    nodes: &[MetalLigandNode],
    spheres: &[ResolvedDonorSphere],
    z: [f32; 3],
) -> Option<f32> {
    if !z[0].is_finite() || !z[1].is_finite() || !z[2].is_finite() {
        return None;
    }
    let k = nodes.len();
    let mut radial_w = [[0.0f32; 3]; 4];
    let mut is_heavy = [false; 4];
    let mut sum_w = [0.0f32; 3];
    let mut err_sq = 0.0f32;
    let mut all_heavy = true;

    for (m, (node, &sphere)) in nodes.iter().zip(spheres.iter()).enumerate() {
        let v_donor = sub(z, sphere.center);
        let r_sq = dot(v_donor, v_donor);
        if !r_sq.is_finite() || r_sq <= 1e-6 {
            return None;
        }
        let r_donor = r_sq.sqrt();
        let inv_r = 1.0 / r_donor;
        let u_donor_to_m = [v_donor[0] * inv_r, v_donor[1] * inv_r, v_donor[2] * inv_r];
        if !accepts_single_donor_geometry(node, sphere, r_donor, u_donor_to_m, z) {
            return None;
        }
        let w = [-u_donor_to_m[0], -u_donor_to_m[1], -u_donor_to_m[2]];
        let heavy_m = sphere.is_heavy();
        all_heavy &= heavy_m;
        for prev_idx in 0..m {
            let cos_ab = dot(radial_w[prev_idx], w);
            if heavy_m && is_heavy[prev_idx] {
                if !(METAL_TETRA_ANGLE_COS_MIN..=METAL_TETRA_ANGLE_COS_MAX).contains(&cos_ab) {
                    return None;
                }
            } else if cos_ab > 0.55 {
                return None;
            }
        }
        radial_w[m] = w;
        is_heavy[m] = heavy_m;
        sum_w[0] += w[0];
        sum_w[1] += w[1];
        sum_w[2] += w[2];
        let dr = r_donor - sphere.radius;
        err_sq += dr * dr;
    }

    let inv_k = 1.0 / (k as f32);
    let mean_w_norm = dot(sum_w, sum_w).sqrt() * inv_k;
    let max_resultant = if k == 4 {
        if all_heavy { 0.45 } else { 0.55 }
    } else {
        0.60
    };
    if !mean_w_norm.is_finite() || mean_w_norm > max_resultant {
        return None;
    }
    let mse = err_sq * inv_k;
    mse.is_finite().then_some(mse)
}

#[inline]
fn clique_passes_chelation_and_disulfide_guards(
    atoms: &[BackboneResidueAtoms],
    gap_runs: &[PolymerGapRun],
    nodes: &[&MetalLigandNode],
) -> bool {
    let k = nodes.len();
    if !nodes.iter().any(|n| n.is_cys) {
        return false;
    }
    let mut has_local_chelation = false;
    for a in 0..k {
        for b in (a + 1)..k {
            let (lo, hi) = if nodes[a].seq_idx <= nodes[b].seq_idx {
                (nodes[a].seq_idx, nodes[b].seq_idx)
            } else {
                (nodes[b].seq_idx, nodes[a].seq_idx)
            };
            let sep = effective_cys_metal_sep(atoms, gap_runs, lo, hi);
            if (1..=6).contains(&sep) {
                has_local_chelation = true;
            }
            if is_non_local_covalent_disulfide(atoms, gap_runs, nodes[a], nodes[b]) {
                return false;
            }
        }
    }
    has_local_chelation
}

#[inline]
pub(super) fn center_clique_nodes_at_origin(nodes: &[&MetalLigandNode]) -> [MetalLigandNode; 4] {
    let origin = nodes[0].cb;
    let mut local = [*nodes[0]; 4];
    for (slot, src) in local.iter_mut().zip(nodes.iter()) {
        *slot = MetalLigandNode {
            seq_idx: src.seq_idx,
            is_cys: src.is_cys,
            ca: sub(src.ca, origin),
            cb: sub(src.cb, origin),
            unit_dir: src.unit_dir,
            donors: src.donors.translated(origin),
        };
    }
    local
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Clique size active_spheres.len() is 3 or 4 (< 2^24), exact in IEEE-754 f32 mantissa"
)]
#[inline]
pub(super) fn sphere_centroid(active_spheres: &[ResolvedDonorSphere]) -> [f32; 3] {
    let inv_k = 1.0 / (active_spheres.len() as f32);
    let mut c = [0.0f32; 3];
    for s in active_spheres {
        c[0] += s.center[0] * inv_k;
        c[1] += s.center[1] * inv_k;
        c[2] += s.center[2] * inv_k;
    }
    c
}

pub(super) fn solve_clique_metal_center(
    atoms: &[BackboneResidueAtoms],
    gap_runs: &[PolymerGapRun],
    nodes: &[&MetalLigandNode],
) -> Option<f32> {
    let k = nodes.len();
    if !clique_passes_chelation_and_disulfide_guards(atoms, gap_runs, nodes) {
        return None;
    }

    let local_buf = center_clique_nodes_at_origin(nodes);
    let local_nodes = &local_buf[..k];
    let mut radices = [1usize; 4];
    let mut combos = 1usize;
    for (slot, node) in radices.iter_mut().zip(local_nodes.iter()) {
        *slot = match node.donors {
            LigandDonorAtoms::HisWithImidazole(_) => 4,
            LigandDonorAtoms::HisBackboneOnly => 2,
            LigandDonorAtoms::CysWithSg { .. } | LigandDonorAtoms::CysBackboneOnly => 1,
        };
        combos *= *slot;
    }

    let mut best_err: Option<f32> = None;
    let mut spheres_buf = [resolve_donor_sphere(&local_nodes[0], DonorShell::Cys); 4];
    let mut seeds = [[0.0f32; 3]; 5];
    for mut combo in 0..combos {
        let mut flip_penalty = 0.0f32;
        for ((slot, node), &radix) in spheres_buf
            .iter_mut()
            .zip(local_nodes.iter())
            .zip(radices.iter())
        {
            let state = combo % radix;
            combo /= radix;
            let shell = if node.is_cys {
                DonorShell::Cys
            } else {
                match state {
                    0 => DonorShell::HisNd1,
                    1 => DonorShell::HisNe2,
                    2 => DonorShell::HisNd1Flip,
                    _ => DonorShell::HisNe2Flip,
                }
            };
            if shell.is_flipped_his() {
                flip_penalty += 0.02;
            }
            *slot = resolve_donor_sphere(node, shell);
        }
        let active_spheres = &spheres_buf[..k];
        seeds[0] = sphere_centroid(active_spheres);
        let mut seed_count = 1usize;
        trilaterate_three_spheres(
            [active_spheres[0], active_spheres[1], active_spheres[2]],
            &mut seeds,
            &mut seed_count,
        );
        if k == 4 {
            trilaterate_three_spheres(
                [active_spheres[0], active_spheres[1], active_spheres[3]],
                &mut seeds,
                &mut seed_count,
            );
        }
        for &seed in &seeds[..seed_count] {
            for z in [
                seed,
                project_onto_donor_shells(local_nodes, active_spheres, seed),
            ] {
                if let Some(raw_err) = validate_metal_center(local_nodes, active_spheres, z) {
                    let err = raw_err + flip_penalty;
                    if best_err.is_none_or(|b| err < b) {
                        best_err = Some(err);
                    }
                }
            }
        }
    }
    best_err
}

pub(super) struct MetalCliqueCommitState<'a> {
    pub(super) nodes: &'a [MetalLigandNode],
    pub(super) assigned: &'a mut [bool],
    pub(super) per_residue_state: &'a mut [Option<CysRedoxState>],
    pub(super) coordinated_atom_indices: &'a mut Vec<usize>,
    pub(super) clique_spans_1based: &'a mut Vec<ModelAtomSpan1>,
    pub(super) metal_cys_count: &'a mut u16,
}

fn commit_disjoint_metal_cliques<const K: usize>(
    mut candidates: Vec<(f32, [usize; K])>,
    state: &mut MetalCliqueCommitState<'_>,
) {
    candidates.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    for (_, group) in candidates {
        if group.iter().all(|&u| {
            !state.assigned[u]
                && (!state.nodes[u].is_cys
                    || state.per_residue_state[state.nodes[u].seq_idx].is_none())
        }) {
            let mut min_pos = u16::MAX;
            let mut max_pos = 0u16;
            for u in group {
                state.assigned[u] = true;
                let idx = state.nodes[u].seq_idx;
                let pos_1based = saturating_1based_u16(idx);
                min_pos = min_pos.min(pos_1based);
                max_pos = max_pos.max(pos_1based);
                state.coordinated_atom_indices.push(idx);
                if state.nodes[u].is_cys {
                    state.per_residue_state[idx] = Some(CysRedoxState::MetalCoordinated);
                    *state.metal_cys_count = state.metal_cys_count.saturating_add(1);
                }
            }
            if let Some(span) = ModelAtomSpan1::from_raw_1based(min_pos, max_pos) {
                state.clique_spans_1based.push(span);
            }
        }
    }
}

pub(super) struct LigandAdjacencyCsr {
    offsets: Vec<usize>,
    data: Vec<usize>,
    edge_mat: Vec<bool>,
}

pub(super) fn build_ligand_adjacency_csr(nodes: &[MetalLigandNode]) -> LigandAdjacencyCsr {
    let m = nodes.len();
    let mut offsets = Vec::with_capacity(m + 1);
    offsets.push(0);
    let mut data = Vec::new();
    let mut edge_mat = vec![false; m * m];
    for u in 0..m {
        for v in (u + 1)..m {
            if passes_metal_backbone_prefilter(&nodes[u], &nodes[v]) {
                data.push(v);
                edge_mat[u * m + v] = true;
                edge_mat[v * m + u] = true;
            }
        }
        offsets.push(data.len());
    }
    LigandAdjacencyCsr {
        offsets,
        data,
        edge_mat,
    }
}

pub(super) fn detect_metal_cliques_4(
    atoms: &[BackboneResidueAtoms],
    gap_runs: &[PolymerGapRun],
    csr: &LigandAdjacencyCsr,
    state: &mut MetalCliqueCommitState<'_>,
) {
    let nodes = state.nodes;
    let m = nodes.len();
    let mut cliques4: Vec<(f32, [usize; 4])> = Vec::new();
    for u0 in 0..m {
        let nbrs = &csr.data[csr.offsets[u0]..csr.offsets[u0 + 1]];
        for (p1, &u1) in nbrs.iter().enumerate() {
            for (p2, &u2) in nbrs.iter().enumerate().skip(p1 + 1) {
                if !csr.edge_mat[u1 * m + u2] {
                    continue;
                }
                for &u3 in nbrs.iter().skip(p2 + 1) {
                    if csr.edge_mat[u1 * m + u3]
                        && csr.edge_mat[u2 * m + u3]
                        && let Some(err) = solve_clique_metal_center(
                            atoms,
                            gap_runs,
                            &[&nodes[u0], &nodes[u1], &nodes[u2], &nodes[u3]],
                        )
                    {
                        cliques4.push((err, [u0, u1, u2, u3]));
                    }
                }
            }
        }
    }
    commit_disjoint_metal_cliques(cliques4, state);
}

pub(super) fn detect_metal_cliques_3(
    atoms: &[BackboneResidueAtoms],
    gap_runs: &[PolymerGapRun],
    csr: &LigandAdjacencyCsr,
    state: &mut MetalCliqueCommitState<'_>,
) {
    let nodes = state.nodes;
    let m = nodes.len();
    let is_avail = |u: usize, st: &MetalCliqueCommitState<'_>| {
        !st.assigned[u] && (!nodes[u].is_cys || st.per_residue_state[nodes[u].seq_idx].is_none())
    };
    let mut cliques3: Vec<(f32, [usize; 3])> = Vec::new();
    for u0 in 0..m {
        if !is_avail(u0, state) {
            continue;
        }
        let nbrs = &csr.data[csr.offsets[u0]..csr.offsets[u0 + 1]];
        for (p1, &u1) in nbrs.iter().enumerate() {
            if !is_avail(u1, state) {
                continue;
            }
            for &u2 in nbrs.iter().skip(p1 + 1) {
                if is_avail(u2, state)
                    && csr.edge_mat[u1 * m + u2]
                    && let Some(err) = solve_clique_metal_center(
                        atoms,
                        gap_runs,
                        &[&nodes[u0], &nodes[u1], &nodes[u2]],
                    )
                {
                    cliques3.push((err, [u0, u1, u2]));
                }
            }
        }
    }
    commit_disjoint_metal_cliques(cliques3, state);
}

/// Returns `true` iff unassigned `Cys` `entry` sits within candidate disulfide backbone geometry
/// of a `disulfide_register_untrusted_mask` `Cys` (such as a template-mutated `A95C` site in
/// `1HNL_A`), requiring Step 4 to abstain cleanly rather than falsely flagging its WT disulfide
/// partner as an `ExposedFreeThiol` / `BuriedFreeThiol` (`INV-CORE-TEMPLATE-MUT-COMP-3`).
pub(super) fn has_adjacent_untrusted_disulfide_partner(
    atoms: &[BackboneResidueAtoms],
    canon_gaps: &[PolymerGapRun],
    entry: IndexedCys,
    cys_entries: &[IndexedCys],
    untrusted_mask: Option<&[bool]>,
) -> bool {
    let Some(mask) = untrusted_mask else {
        return false;
    };
    let i = entry.atom_idx;
    let cb_i = resolve_residue_cb(&atoms[i]);
    let ca_max_sq = DISULFIDE_CA_CUTOFF_A * DISULFIDE_CA_CUTOFF_A;
    let cb_max_sq = DISULFIDE_CB_NERF_MAX_A * DISULFIDE_CB_NERF_MAX_A;
    for &other in cys_entries {
        let j = other.atom_idx;
        if j == i || !is_mask_set(Some(mask), j) {
            continue;
        }
        let (lo, hi) = if i < j { (i, j) } else { (j, i) };
        if effective_cys_metal_sep(atoms, canon_gaps, lo, hi) < 2 {
            continue;
        }
        let ca_sq = dist_sq(atoms[i].ca, atoms[j].ca);
        let cb_sq = dist_sq(cb_i, resolve_residue_cb(&atoms[j]));
        if ca_sq.is_finite() && cb_sq.is_finite() && ca_sq <= ca_max_sq && cb_sq <= cb_max_sq {
            return true;
        }
    }
    false
}

pub(super) struct FreeCysClassification {
    pub(super) exposed_free_cysteines:
        Vec<super::dto::ExposedFreeCysDto<pvault_core::types::ModelAtom>>,
    pub(super) exposed_free_cysteines_total_count: u16,
    pub(super) buried_free_cysteines_count: u16,
    pub(super) buried_free_cysteine_positions: Vec<pvault_core::types::ModelAtomPos1>,
}

pub(super) fn classify_remaining_free_cysteines(
    ctx: &super::cys_metal::FreeCysClassifyInput<'_>,
    per_residue_state: &mut [Option<CysRedoxState>],
) -> FreeCysClassification {
    use super::cys_matching_and_sasa::{
        CYS_EXPOSED_BACKBONE_CB_CONTACTS_55A_MAX, CYS_EXPOSED_SG_SASA_MIN_A2,
        compute_cys_sg_sasa_a2, count_backbone_cb_contacts_55a,
    };
    use super::dto::{ExposedFreeCysDto, SURFACE_LIABILITY_HSE_UP_MAX};
    use crate::state3di::{CA_BLOCK_MIN_CHAIN_LEN, CaBlockAabb};
    use pvault_core::types::canonicalize_polymer_gap_runs;

    let input = ctx.input;
    let len = ctx.frames.len().min(ctx.seq.len());
    let canon_gaps = canonicalize_polymer_gap_runs(input.polymer_gap_runs, input.atoms.len());
    let (mut exposed_free_cysteines, mut buried_free_cysteine_positions) = (Vec::new(), Vec::new());
    let (mut exposed_free_cysteines_total_count, mut buried_free_cysteines_count) = (0u16, 0u16);
    let mut ca_blocks: Option<Vec<CaBlockAabb>> = None;
    for entry in ctx.cys_entries {
        let i = entry.atom_idx;
        if per_residue_state[i].is_some()
            || is_mask_set(ctx.twilight_abstained_mask, i)
            || is_mask_set(input.disulfide_register_untrusted_mask, i)
            || has_adjacent_untrusted_disulfide_partner(
                input.atoms,
                canon_gaps.as_ref(),
                *entry,
                ctx.cys_entries,
                input.disulfide_register_untrusted_mask,
            )
        {
            continue;
        }
        let up = ctx.frames[i].up;
        let is_exposed = !is_mask_set(input.quaternary_interface_mask, i)
            && !is_mask_set(input.membrane_tm_atom_mask, i)
            && up <= SURFACE_LIABILITY_HSE_UP_MAX
            && if let (Some(sg), Some(frame)) = (entry.sg, ctx.chi_frame) {
                if ca_blocks.is_none() && len >= CA_BLOCK_MIN_CHAIN_LEN {
                    ca_blocks = Some(CaBlockAabb::from_points_with(&input.atoms[..len], |a| a.ca));
                }
                compute_cys_sg_sasa_a2(input, ctx.seq, frame, i, sg, ca_blocks.as_deref())
                    >= CYS_EXPOSED_SG_SASA_MIN_A2
            } else {
                count_backbone_cb_contacts_55a(input.atoms, ctx.seq, i, input.excised_atom_mask)
                    <= CYS_EXPOSED_BACKBONE_CB_CONTACTS_55A_MAX
            };
        if is_exposed {
            per_residue_state[i] = Some(CysRedoxState::ExposedFreeThiol);
            exposed_free_cysteines_total_count =
                exposed_free_cysteines_total_count.saturating_add(1);
            if exposed_free_cysteines.len() < ctx.max_reported
                && let Some(residue_1based) = input.atom_pos1_opt(i)
            {
                exposed_free_cysteines.push(ExposedFreeCysDto {
                    residue_1based,
                    hse_up: up,
                    coord_8a: ctx.frames[i].c8,
                });
            }
        } else {
            per_residue_state[i] = Some(CysRedoxState::BuriedFreeThiol);
            buried_free_cysteines_count = buried_free_cysteines_count.saturating_add(1);
            if buried_free_cysteine_positions.len() < ctx.max_reported
                && let Some(pos) = input.atom_pos1_opt(i)
            {
                buried_free_cysteine_positions.push(pos);
            }
        }
    }
    FreeCysClassification {
        exposed_free_cysteines,
        exposed_free_cysteines_total_count,
        buried_free_cysteines_count,
        buried_free_cysteine_positions,
    }
}
