//! 3D Cysteine Disulfide Pairing (`INV-CYS-DISULFIDE-EXPOSED-3D-1`, `INV-3D-DISULFIDE-VECTOR-GEOM-1`)
//! and `{Cys, His}` Donor-Shell Trilateration / Disjoint Metal Coordination Clique Detection
//! (`INV-WAVE3-METAL-COORD-3D-1`, `INV-WAVE4-CORE-ANCHOR-UNION-1`).

use super::dto::{
    CysRedoxState, DISULFIDE_CA_CUTOFF_A, DISULFIDE_CB_CUTOFF_A, DISULFIDE_CB_NERF_MAX_A,
    DISULFIDE_CB_SHORT_SEP_MAX_A, DisulfideCysPairDto, ExposedFreeCysDto, HseSapInput,
    MAX_REPORTED_CYS_AUDIT_ENTRIES, SURFACE_LIABILITY_HSE_UP_MAX,
};
use super::exposure::{
    ResidueHseFrame, compute_outward_sidechain_unit_vector, is_alpha_helical_i_i4_segment,
};
use super::{is_mask_set, saturating_1based_u16};
use crate::nerf::{BackboneResidueAtoms, cross, dot, sub};
use crate::state3di::resolve_residue_cb;
use pvault_core::types::Residue;

pub(super) struct CysAuditOutcome {
    pub(super) per_residue_state: Vec<Option<CysRedoxState>>,
    pub(super) disulfide_pairs: Vec<DisulfideCysPairDto>,
    pub(super) exposed_free_cysteines: Vec<ExposedFreeCysDto>,
    pub(super) exposed_free_cysteines_total_count: u16,
    pub(super) buried_free_cysteines_count: u16,
    pub(super) metal_coordinated_cysteines_count: u16,
    pub(super) metal_coordinated_residues: Vec<u16>,
}

#[derive(Copy, Clone)]
struct MetalLigandNode {
    seq_idx: usize,
    is_cys: bool,
    ca: [f32; 3],
    cb: [f32; 3],
    unit_dir: [f32; 3],
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum DonorShell {
    Cys,
    HisNd1,
    HisNe2,
}

impl DonorShell {
    #[inline]
    const fn target_radius(self) -> f32 {
        match self {
            Self::Cys => 3.40,
            Self::HisNd1 => 3.50,
            Self::HisNe2 => 5.55,
        }
    }

    #[inline]
    fn accepts_geometry(self, r_cb: f32, r_ca: f32, cos_u: f32) -> bool {
        match self {
            Self::Cys => (2.80..=4.25).contains(&r_cb) && r_ca >= 2.95 && cos_u >= -0.40,
            Self::HisNd1 => (3.00..=4.10).contains(&r_cb) && r_ca >= 3.10 && cos_u >= -0.35,
            Self::HisNe2 => {
                (4.65..=6.15).contains(&r_cb) && r_ca >= 4.50 && (0.05..=0.85).contains(&cos_u)
            }
        }
    }
}

#[derive(Copy, Clone)]
struct DonorSphere {
    center: [f32; 3],
    radius: f32,
}

#[inline]
fn passes_metal_backbone_prefilter(a: &MetalLigandNode, b: &MetalLigandNode) -> bool {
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
    cb_sq <= max_cb * max_cb
}

#[inline]
fn is_non_local_covalent_disulfide(a: &MetalLigandNode, b: &MetalLigandNode) -> bool {
    if !a.is_cys || !b.is_cys || a.seq_idx.abs_diff(b.seq_idx) < 7 {
        return false;
    }
    let d_ca = sub(b.ca, a.ca);
    let d_cb = sub(b.cb, a.cb);
    dot(d_ca, d_ca) <= DISULFIDE_CA_CUTOFF_A * DISULFIDE_CA_CUTOFF_A
        && dot(d_cb, d_cb) <= DISULFIDE_CB_CUTOFF_A * DISULFIDE_CB_CUTOFF_A
}

fn trilaterate_three_spheres(spheres: [DonorSphere; 3], seeds: &mut Vec<[f32; 3]>) {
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
        seeds.push([
            base[0] + z * ez[0],
            base[1] + z * ez[1],
            base[2] + z * ez[2],
        ]);
        seeds.push([
            base[0] - z * ez[0],
            base[1] - z * ez[1],
            base[2] - z * ez[2],
        ]);
    } else {
        seeds.push(base);
    }
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Clique size nodes.len() is 3 or 4 (< 2^24), exact in IEEE-754 f32 mantissa"
)]
fn project_onto_donor_shells(
    nodes: &[&MetalLigandNode],
    shells: &[DonorShell],
    mut z: [f32; 3],
) -> [f32; 3] {
    let inv_k = 1.0 / (nodes.len() as f32);
    for _ in 0..12 {
        let mut acc = [0.0f32; 3];
        for (node, shell) in nodes.iter().zip(shells.iter()) {
            let dir = sub(z, node.cb);
            let dir_sq = dot(dir, dir);
            let unit = if dir_sq > 1e-8 {
                let inv = 1.0 / dir_sq.sqrt();
                [dir[0] * inv, dir[1] * inv, dir[2] * inv]
            } else {
                node.unit_dir
            };
            let r = shell.target_radius();
            acc[0] += node.cb[0] + r * unit[0];
            acc[1] += node.cb[1] + r * unit[1];
            acc[2] += node.cb[2] + r * unit[2];
        }
        z = [acc[0] * inv_k, acc[1] * inv_k, acc[2] * inv_k];
    }
    z
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Clique size k is 3 or 4 (< 2^24), exact in IEEE-754 f32 mantissa"
)]
fn validate_metal_center(
    nodes: &[&MetalLigandNode],
    shells: &[DonorShell],
    z: [f32; 3],
) -> Option<f32> {
    let k = nodes.len();
    let mut radial_w = [[0.0f32; 3]; 4];
    let mut sum_w = [0.0f32; 3];
    let mut err_sq = 0.0f32;

    for (m, (&node, &shell)) in nodes.iter().zip(shells.iter()).enumerate() {
        let v_cb = sub(z, node.cb);
        let r_cb_sq = dot(v_cb, v_cb);
        if r_cb_sq <= 1e-6 {
            return None;
        }
        let r_cb = r_cb_sq.sqrt();
        let v_ca = sub(z, node.ca);
        let r_ca = dot(v_ca, v_ca).sqrt();
        let inv_rcb = 1.0 / r_cb;
        let cos_u = dot(node.unit_dir, v_cb) * inv_rcb;
        if !shell.accepts_geometry(r_cb, r_ca, cos_u) {
            return None;
        }
        let w = [-v_cb[0] * inv_rcb, -v_cb[1] * inv_rcb, -v_cb[2] * inv_rcb];
        for prev in radial_w.iter().take(m) {
            if dot(*prev, w) > 0.55 {
                return None;
            }
        }
        radial_w[m] = w;
        sum_w[0] += w[0];
        sum_w[1] += w[1];
        sum_w[2] += w[2];
        let dr = r_cb - shell.target_radius();
        err_sq += dr * dr;
    }

    let inv_k = 1.0 / (k as f32);
    let mean_w_norm = dot(sum_w, sum_w).sqrt() * inv_k;
    let max_resultant = if k == 4 { 0.55 } else { 0.60 };
    if mean_w_norm > max_resultant {
        return None;
    }
    Some(err_sq * inv_k)
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Clique size k is 3 or 4 (< 2^24), exact in IEEE-754 f32 mantissa"
)]
fn solve_clique_metal_center(nodes: &[&MetalLigandNode]) -> Option<f32> {
    let k = nodes.len();
    if !nodes.iter().any(|n| n.is_cys) {
        return None;
    }
    let mut has_local_chelation = false;
    for a in 0..k {
        for b in (a + 1)..k {
            let sep = nodes[a].seq_idx.abs_diff(nodes[b].seq_idx);
            if (1..=6).contains(&sep) {
                has_local_chelation = true;
            }
            if k == 3 && is_non_local_covalent_disulfide(nodes[a], nodes[b]) {
                return None;
            }
        }
    }
    if !has_local_chelation {
        return None;
    }

    let his_count = nodes.iter().filter(|n| !n.is_cys).count();
    let combos = 1usize << his_count;
    let inv_k = 1.0 / (k as f32);
    let centroid = nodes.iter().fold([0.0f32; 3], |acc, n| {
        [
            acc[0] + n.cb[0] * inv_k,
            acc[1] + n.cb[1] * inv_k,
            acc[2] + n.cb[2] * inv_k,
        ]
    });

    let mut best_err: Option<f32> = None;
    let mut shells = [DonorShell::Cys; 4];
    let mut seeds = Vec::with_capacity(10);
    for mask in 0..combos {
        let mut his_bit = 0usize;
        for (slot, node) in shells.iter_mut().zip(nodes.iter()) {
            if node.is_cys {
                *slot = DonorShell::Cys;
            } else {
                *slot = if ((mask >> his_bit) & 1) == 0 {
                    DonorShell::HisNd1
                } else {
                    DonorShell::HisNe2
                };
                his_bit += 1;
            }
        }
        let active_shells = &shells[..k];
        seeds.clear();
        seeds.push(centroid);
        trilaterate_three_spheres(
            [
                DonorSphere {
                    center: nodes[0].cb,
                    radius: active_shells[0].target_radius(),
                },
                DonorSphere {
                    center: nodes[1].cb,
                    radius: active_shells[1].target_radius(),
                },
                DonorSphere {
                    center: nodes[2].cb,
                    radius: active_shells[2].target_radius(),
                },
            ],
            &mut seeds,
        );
        if k == 4 {
            trilaterate_three_spheres(
                [
                    DonorSphere {
                        center: nodes[0].cb,
                        radius: active_shells[0].target_radius(),
                    },
                    DonorSphere {
                        center: nodes[1].cb,
                        radius: active_shells[1].target_radius(),
                    },
                    DonorSphere {
                        center: nodes[3].cb,
                        radius: active_shells[3].target_radius(),
                    },
                ],
                &mut seeds,
            );
        }
        for &seed in &seeds {
            for z in [seed, project_onto_donor_shells(nodes, active_shells, seed)] {
                if let Some(err) = validate_metal_center(nodes, active_shells, z)
                    && best_err.is_none_or(|b| err < b)
                {
                    best_err = Some(err);
                }
            }
        }
    }
    best_err
}

struct MetalCliqueCommitState<'a> {
    nodes: &'a [MetalLigandNode],
    assigned: &'a mut [bool],
    per_residue_state: &'a mut [Option<CysRedoxState>],
    coordinated_1based: &'a mut Vec<u16>,
    clique_spans_1based: &'a mut Vec<[u16; 2]>,
    metal_cys_count: &'a mut u16,
}

fn commit_disjoint_metal_cliques<const K: usize>(
    mut candidates: Vec<(f32, [usize; K])>,
    state: &mut MetalCliqueCommitState<'_>,
) {
    candidates.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    for (_, group) in candidates {
        if group.iter().all(|&u| !state.assigned[u]) {
            let mut min_pos = u16::MAX;
            let mut max_pos = 0u16;
            for u in group {
                state.assigned[u] = true;
                let idx = state.nodes[u].seq_idx;
                let pos_1based = saturating_1based_u16(idx);
                min_pos = min_pos.min(pos_1based);
                max_pos = max_pos.max(pos_1based);
                state.coordinated_1based.push(pos_1based);
                if state.nodes[u].is_cys {
                    state.per_residue_state[idx] = Some(CysRedoxState::MetalCoordinated);
                    *state.metal_cys_count = state.metal_cys_count.saturating_add(1);
                }
            }
            if min_pos <= max_pos {
                state.clique_spans_1based.push([min_pos, max_pos]);
            }
        }
    }
}

fn detect_metal_coordination_cliques(
    atoms: &[BackboneResidueAtoms],
    frames: Option<&[ResidueHseFrame]>,
    seq: &[Residue],
    topology_exclude_mask: Option<&[bool]>,
    per_residue_state: &mut [Option<CysRedoxState>],
    clique_spans_1based: &mut Vec<[u16; 2]>,
) -> (u16, Vec<u16>) {
    let len = atoms
        .len()
        .min(seq.len())
        .min(frames.map_or(usize::MAX, <[ResidueHseFrame]>::len));
    let nodes: Vec<MetalLigandNode> = (0..len)
        .filter(|&i| {
            matches!(seq[i], Residue::C | Residue::H) && !is_mask_set(topology_exclude_mask, i)
        })
        .map(|i| MetalLigandNode {
            seq_idx: i,
            is_cys: seq[i] == Residue::C,
            ca: atoms[i].ca,
            cb: resolve_residue_cb(&atoms[i]),
            unit_dir: frames.map_or_else(
                || compute_outward_sidechain_unit_vector(atoms, i),
                |fs| fs[i].unit_dir,
            ),
        })
        .collect();
    let m = nodes.len();
    if m < 3 {
        return (0, Vec::new());
    }

    // Flat 1D CSR upper-triangle adjacency (`offsets` + `data`) instead of jagged `Vec<Vec<usize>>`
    let mut adj_offsets = Vec::with_capacity(m + 1);
    adj_offsets.push(0);
    let mut adj_data = Vec::new();
    let mut edge_mat = vec![false; m * m];
    for u in 0..m {
        for v in (u + 1)..m {
            if passes_metal_backbone_prefilter(&nodes[u], &nodes[v]) {
                adj_data.push(v);
                edge_mat[u * m + v] = true;
                edge_mat[v * m + u] = true;
            }
        }
        adj_offsets.push(adj_data.len());
    }

    let mut assigned = vec![false; m];
    let mut coordinated_1based = Vec::new();
    let mut metal_cys_count = 0u16;

    // Pass 1: disjoint 4-ligand cliques (`|K| = 4`) prioritized over 3-ligand cliques
    let mut cliques4: Vec<(f32, [usize; 4])> = Vec::new();
    for u0 in 0..m {
        let nbrs = &adj_data[adj_offsets[u0]..adj_offsets[u0 + 1]];
        for (p1, &u1) in nbrs.iter().enumerate() {
            for (p2, &u2) in nbrs.iter().enumerate().skip(p1 + 1) {
                if !edge_mat[u1 * m + u2] {
                    continue;
                }
                for &u3 in nbrs.iter().skip(p2 + 1) {
                    if edge_mat[u1 * m + u3]
                        && edge_mat[u2 * m + u3]
                        && let Some(err) = solve_clique_metal_center(&[
                            &nodes[u0], &nodes[u1], &nodes[u2], &nodes[u3],
                        ])
                    {
                        cliques4.push((err, [u0, u1, u2, u3]));
                    }
                }
            }
        }
    }
    let mut commit_state = MetalCliqueCommitState {
        nodes: &nodes,
        assigned: &mut assigned,
        per_residue_state,
        coordinated_1based: &mut coordinated_1based,
        clique_spans_1based,
        metal_cys_count: &mut metal_cys_count,
    };
    commit_disjoint_metal_cliques(cliques4, &mut commit_state);

    // Pass 2: disjoint 3-ligand cliques (`|K| = 3`) over remaining unassigned `{Cys, His}` ligands
    let mut cliques3: Vec<(f32, [usize; 3])> = Vec::new();
    for u0 in 0..m {
        if commit_state.assigned[u0] {
            continue;
        }
        let nbrs = &adj_data[adj_offsets[u0]..adj_offsets[u0 + 1]];
        for (p1, &u1) in nbrs.iter().enumerate() {
            if commit_state.assigned[u1] {
                continue;
            }
            for &u2 in nbrs.iter().skip(p1 + 1) {
                if !commit_state.assigned[u2]
                    && edge_mat[u1 * m + u2]
                    && let Some(err) =
                        solve_clique_metal_center(&[&nodes[u0], &nodes[u1], &nodes[u2]])
                {
                    cliques3.push((err, [u0, u1, u2]));
                }
            }
        }
    }
    commit_disjoint_metal_cliques(cliques3, &mut commit_state);

    coordinated_1based.sort_unstable();
    coordinated_1based.dedup();
    (metal_cys_count, coordinated_1based)
}

/// Fast $O(|C + H|)$ Stage-2 helper extracting 1-based `(holo_metal_spans, disulfide_bridge_spans)`
/// on `atoms` without running full $O(N^2)$ hemisphere neighbor counts (`INV-WAVE4-CORE-ANCHOR-UNION-1`,
/// `INV-WAVE4-SPINE-DAG-6`).
#[inline]
#[must_use]
pub fn detect_3d_metal_and_disulfide_anchor_spans(
    atoms: &[BackboneResidueAtoms],
    seq: &[Residue],
    motif_metal_ligand_mask: Option<&[bool]>,
) -> (Vec<[u16; 2]>, Vec<[u16; 2]>) {
    detect_3d_metal_and_disulfide_anchor_spans_masked(atoms, seq, motif_metal_ligand_mask, None)
}

/// Construct-crop-aware variant of [`detect_3d_metal_and_disulfide_anchor_spans`] that skips
/// excised/unmapped template atoms where `topology_exclude_mask[i] == true`.
#[must_use]
pub fn detect_3d_metal_and_disulfide_anchor_spans_masked(
    atoms: &[BackboneResidueAtoms],
    seq: &[Residue],
    motif_metal_ligand_mask: Option<&[bool]>,
    topology_exclude_mask: Option<&[bool]>,
) -> (Vec<[u16; 2]>, Vec<[u16; 2]>) {
    let len = atoms.len().min(seq.len());
    if len == 0 {
        return (Vec::new(), Vec::new());
    }
    let cys_positions: Vec<usize> = (0..len)
        .filter(|&i| seq[i] == Residue::C && !is_mask_set(topology_exclude_mask, i))
        .collect();
    if cys_positions.is_empty()
        && !(0..len).any(|i| seq[i] == Residue::H && !is_mask_set(topology_exclude_mask, i))
    {
        return (Vec::new(), Vec::new());
    }
    let mut per_residue_state = vec![None; len];
    let mut holo_metal_spans = Vec::new();
    let _ = detect_metal_coordination_cliques(
        atoms,
        None,
        seq,
        topology_exclude_mask,
        &mut per_residue_state,
        &mut holo_metal_spans,
    );
    if let Some(mask) = motif_metal_ligand_mask {
        for i in 0..len.min(mask.len()) {
            if mask[i] && seq[i] == Residue::C && !is_mask_set(topology_exclude_mask, i) {
                per_residue_state[i] = Some(CysRedoxState::MetalCoordinated);
            }
        }
    }
    let disulfide_spans = pair_remaining_disulfide_cysteines(
        atoms,
        &cys_positions,
        &mut per_residue_state,
        usize::MAX,
    )
    .into_iter()
    .map(|p| [p.res_i_1based, p.res_j_1based])
    .collect();
    (holo_metal_spans, disulfide_spans)
}

#[inline]
fn evaluate_disulfide_pair_candidate(
    atoms: &[BackboneResidueAtoms],
    i: usize,
    j: usize,
) -> Option<(f32, f32)> {
    let sep = j.saturating_sub(i);
    if sep < 2 {
        return None;
    }
    let d_ca = sub(atoms[j].ca, atoms[i].ca);
    let ca_sq = dot(d_ca, d_ca);
    if ca_sq > DISULFIDE_CA_CUTOFF_A * DISULFIDE_CA_CUTOFF_A {
        return None;
    }
    let d_cb = sub(atoms[j].cb, atoms[i].cb);
    let cb_sq = dot(d_cb, d_cb);
    if sep <= 3 {
        if cb_sq <= DISULFIDE_CB_SHORT_SEP_MAX_A * DISULFIDE_CB_SHORT_SEP_MAX_A {
            return Some((cb_sq.sqrt(), ca_sq.sqrt()));
        }
        return None;
    }
    if cb_sq <= DISULFIDE_CB_CUTOFF_A * DISULFIDE_CB_CUTOFF_A {
        return Some((cb_sq.sqrt(), ca_sq.sqrt()));
    }
    if cb_sq <= DISULFIDE_CB_NERF_MAX_A * DISULFIDE_CB_NERF_MAX_A {
        let cb_dist = cb_sq.sqrt();
        let ca_dist = ca_sq.sqrt();
        let cb_vec_i = sub(atoms[i].cb, atoms[i].ca);
        let cb_vec_j = sub(atoms[j].cb, atoms[j].ca);
        if cb_dist < ca_dist + 0.30 && dot(d_ca, cb_vec_i) > 0.0 && dot(d_ca, cb_vec_j) < 0.0 {
            return Some((cb_dist, ca_dist));
        }
    }
    None
}

fn apply_motif_metal_ligand_mask(
    input: &HseSapInput<'_>,
    seq: &[Residue],
    len: usize,
    per_residue_state: &mut [Option<CysRedoxState>],
    metal_cys_count: &mut u16,
    metal_coordinated_residues: &mut Vec<u16>,
) {
    let Some(mask) = input.motif_metal_ligand_mask else {
        return;
    };
    for i in 0..len.min(mask.len()) {
        if !mask[i] || is_mask_set(input.topology_exclude_mask, i) {
            continue;
        }
        if matches!(seq[i], Residue::C | Residue::H) {
            metal_coordinated_residues.push(saturating_1based_u16(i));
            if seq[i] == Residue::C && per_residue_state[i].is_none() {
                per_residue_state[i] = Some(CysRedoxState::MetalCoordinated);
                *metal_cys_count = metal_cys_count.saturating_add(1);
            }
        }
    }
    metal_coordinated_residues.sort_unstable();
    metal_coordinated_residues.dedup();
}

fn pair_remaining_disulfide_cysteines(
    atoms: &[BackboneResidueAtoms],
    cys_positions: &[usize],
    per_residue_state: &mut [Option<CysRedoxState>],
    max_reported: usize,
) -> Vec<DisulfideCysPairDto> {
    let mut candidates: Vec<(f32, f32, usize, usize)> = Vec::new();
    for (idx_a, &i) in cys_positions.iter().enumerate() {
        if per_residue_state[i].is_some() {
            continue;
        }
        for &j in cys_positions.iter().skip(idx_a + 1) {
            if per_residue_state[j].is_none()
                && let Some((cb_dist, ca_dist)) = evaluate_disulfide_pair_candidate(atoms, i, j)
            {
                candidates.push((cb_dist, ca_dist, i, j));
            }
        }
    }

    candidates.sort_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.3.cmp(&b.3))
    });

    let mut disulfide_pairs = Vec::new();
    for (cb_dist, ca_dist, i, j) in candidates {
        if per_residue_state[i].is_none() && per_residue_state[j].is_none() {
            per_residue_state[i] = Some(CysRedoxState::DisulfideBridged);
            per_residue_state[j] = Some(CysRedoxState::DisulfideBridged);
            if disulfide_pairs.len() < max_reported {
                disulfide_pairs.push(DisulfideCysPairDto {
                    res_i_1based: saturating_1based_u16(i),
                    res_j_1based: saturating_1based_u16(j),
                    cb_distance_a: (cb_dist * 100.0).round() / 100.0,
                    ca_distance_a: (ca_dist * 100.0).round() / 100.0,
                });
            }
        }
    }
    disulfide_pairs
}

pub(super) fn audit_3d_cysteines(
    input: &HseSapInput<'_>,
    frames: &[ResidueHseFrame],
) -> CysAuditOutcome {
    let n = frames.len();
    let mut per_residue_state = vec![None; n];
    let Some(seq) = input.residues else {
        return CysAuditOutcome {
            per_residue_state,
            disulfide_pairs: Vec::new(),
            exposed_free_cysteines: Vec::new(),
            exposed_free_cysteines_total_count: 0,
            buried_free_cysteines_count: 0,
            metal_coordinated_cysteines_count: 0,
            metal_coordinated_residues: Vec::new(),
        };
    };
    let len = n.min(seq.len());
    let cys_positions: Vec<usize> = (0..len)
        .filter(|&i| seq[i] == Residue::C && !is_mask_set(input.topology_exclude_mask, i))
        .collect();
    if cys_positions.is_empty() {
        let mut metal_cys_count = 0u16;
        let mut metal_coordinated_residues = Vec::new();
        apply_motif_metal_ligand_mask(
            input,
            seq,
            len,
            &mut per_residue_state,
            &mut metal_cys_count,
            &mut metal_coordinated_residues,
        );
        return CysAuditOutcome {
            per_residue_state,
            disulfide_pairs: Vec::new(),
            exposed_free_cysteines: Vec::new(),
            exposed_free_cysteines_total_count: 0,
            buried_free_cysteines_count: 0,
            metal_coordinated_cysteines_count: metal_cys_count,
            metal_coordinated_residues,
        };
    }

    let mut unused_clique_spans = Vec::new();
    let (mut metal_coordinated_cysteines_count, mut metal_coordinated_residues) =
        detect_metal_coordination_cliques(
            input.atoms,
            Some(frames),
            seq,
            input.topology_exclude_mask,
            &mut per_residue_state,
            &mut unused_clique_spans,
        );
    apply_motif_metal_ligand_mask(
        input,
        seq,
        len,
        &mut per_residue_state,
        &mut metal_coordinated_cysteines_count,
        &mut metal_coordinated_residues,
    );

    let disulfide_pairs = pair_remaining_disulfide_cysteines(
        input.atoms,
        &cys_positions,
        &mut per_residue_state,
        MAX_REPORTED_CYS_AUDIT_ENTRIES,
    );

    let mut exposed_free_cysteines = Vec::new();
    let mut exposed_free_cysteines_total_count = 0u16;
    let mut buried_free_cysteines_count = 0u16;
    for &i in &cys_positions {
        if per_residue_state[i].is_some() {
            continue;
        }
        let is_masked = is_mask_set(input.quaternary_interface_mask, i);
        let up = frames[i].up;
        if !is_masked && up <= SURFACE_LIABILITY_HSE_UP_MAX {
            per_residue_state[i] = Some(CysRedoxState::ExposedFreeThiol);
            exposed_free_cysteines_total_count =
                exposed_free_cysteines_total_count.saturating_add(1);
            if exposed_free_cysteines.len() < MAX_REPORTED_CYS_AUDIT_ENTRIES {
                exposed_free_cysteines.push(ExposedFreeCysDto {
                    residue_1based: saturating_1based_u16(i),
                    hse_up: up,
                    coord_8a: frames[i].c8,
                });
            }
        } else {
            per_residue_state[i] = Some(CysRedoxState::BuriedFreeThiol);
            buried_free_cysteines_count = buried_free_cysteines_count.saturating_add(1);
        }
    }

    CysAuditOutcome {
        per_residue_state,
        disulfide_pairs,
        exposed_free_cysteines,
        exposed_free_cysteines_total_count,
        buried_free_cysteines_count,
        metal_coordinated_cysteines_count,
        metal_coordinated_residues,
    }
}

/// Finds the closest 0-based index of a sequence-distant 3rd divalent metal-coordinating residue
/// (`Cys, His, Asp, Glu`) when `start_idx ..= start_idx + 4` is an $\alpha$-helical `H-x(3)-H` dyad
/// (`INV-WAVE3-METAL-COORD-3D-1`, `INV-WAVE5-HX3H-3D-ONLY-1`).
///
/// Requires:
/// - Sequence separation $\min(|k - i|, |k - (i+4)|) \ge 6$ (rejecting intra-helical $i \pm 3, i \pm 4$ salt bridges),
/// - Steric non-clash $\min(d(C_{\beta,k}, C_{\beta,i}), d(C_{\beta,k}, C_{\beta,i+4})) \ge 3.20\text{ \AA}$, and
/// - Tetrahedral coordination sphere $d(C_{\beta,k}, \mathbf{m}) \le 8.00\text{ \AA}$ around the `H_i..H_{i+4}` $C_\beta$ midpoint $\mathbf{m}$.
#[inline]
#[must_use]
pub fn find_3d_third_metal_ligand_near_hx3h(
    atoms: &[BackboneResidueAtoms],
    residues: &[Residue],
    start_idx: usize,
) -> Option<usize> {
    find_3d_third_metal_ligand_near_hx3h_masked(atoms, residues, start_idx, None)
}

/// Construct-crop-aware variant of [`find_3d_third_metal_ligand_near_hx3h`] that skips
/// excised/unmapped template atoms where `topology_exclude_mask[k] == true`.
#[must_use]
pub fn find_3d_third_metal_ligand_near_hx3h_masked(
    atoms: &[BackboneResidueAtoms],
    residues: &[Residue],
    start_idx: usize,
    topology_exclude_mask: Option<&[bool]>,
) -> Option<usize> {
    let n = atoms.len().min(residues.len());
    if start_idx + 4 >= n
        || is_mask_set(topology_exclude_mask, start_idx)
        || is_mask_set(topology_exclude_mask, start_idx + 4)
        || !is_alpha_helical_i_i4_segment(atoms, start_idx)
    {
        return None;
    }
    let cb0 = resolve_residue_cb(&atoms[start_idx]);
    let cb4 = resolve_residue_cb(&atoms[start_idx + 4]);
    let mid = [
        f32::midpoint(cb0[0], cb4[0]),
        f32::midpoint(cb0[1], cb4[1]),
        f32::midpoint(cb0[2], cb4[2]),
    ];
    let mut best: Option<(usize, f32)> = None;
    for (k, &res) in residues.iter().take(n).enumerate() {
        if is_mask_set(topology_exclude_mask, k)
            || k.abs_diff(start_idx) < 6
            || k.abs_diff(start_idx + 4) < 6
        {
            continue;
        }
        if !matches!(res, Residue::C | Residue::H | Residue::D | Residue::E) {
            continue;
        }
        let cb_k = resolve_residue_cb(&atoms[k]);
        let d0 = sub(cb_k, cb0);
        let d4 = sub(cb_k, cb4);
        if dot(d0, d0).min(dot(d4, d4)) < 3.20 * 3.20 {
            continue;
        }
        let dm = sub(cb_k, mid);
        let dm_sq = dot(dm, dm);
        if dm_sq <= 8.00 * 8.00 && best.is_none_or(|(_, b_sq)| dm_sq < b_sq) {
            best = Some((k, dm_sq));
        }
    }
    best.map(|(k, _)| k)
}

/// Returns `true` if `start_idx ..= start_idx + 4` is an $\alpha$-helical `H-x(3)-H` dyad **and**
/// at least one sequence-distant 3rd divalent metal-coordinating residue (`Cys, His, Asp, Glu`)
/// satisfies [`find_3d_third_metal_ligand_near_hx3h`].
#[inline]
#[must_use]
pub fn has_3d_third_metal_ligand_near_hx3h(
    atoms: &[BackboneResidueAtoms],
    residues: &[Residue],
    start_idx: usize,
) -> bool {
    find_3d_third_metal_ligand_near_hx3h(atoms, residues, start_idx).is_some()
}
