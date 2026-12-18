//! SE(3)-Invariant Canonical Chennamsetty et al. (2009) *PNAS* 106:11937 All-Atom
//! Shrake–Rupley (1973) SASA & Spatial Aggregation Propensity Engine (`INV-WD-SAP-1`, `INV-WD-SAP-2`).
//!
//! Uses Bondi (1964) heavy-atom vdW radii, a $1.40\text{ \AA}$ water probe, a deterministic
//! 92-point Fibonacci sphere quadrature rotated into each residue's own orthonormal $(N, C_\alpha, C)$
//! local frame for exact $SE(3)$ translational and rotational invariance, an $O(M)$ flat 1D CSR
//! open-addressed spatial hash (zero `Vec<Vec<T>>`, span-independent, outlier-safe), and an exact
//! Engh–Huber extended Gly–X–Gly fully-exposed sidechain SAA reference table.

use super::cys_matching_and_sasa::{
    SHRAKE_RUPLEY_POINT_COUNT, WATER_PROBE_RADIUS_A, shrake_rupley_unit_points,
};
use super::is_mask_set;
use crate::math::dist_sq;
use crate::nerf::{
    AnchoredTorsionFrame, BackboneResidueAtoms, cross, dot, normalize, sub,
    synthesize_ideal_backbone,
};
use crate::sidechain::{
    AtomElement, extract_modeled_chi_radians_into, frame_has_authentic_sidechain_chis,
    reconstruct_residue_heavy_atoms,
};
use core::f32::consts::PI;
use pvault_core::BLACK_MOULD_SHIFTED_HYDROPHOBICITY;
use pvault_core::types::Residue;
use std::sync::OnceLock;

/// Closed 1-byte Chennamsetty et al. (2009) *PNAS* 106:11937 Spatial Aggregation Propensity
/// neighborhood radius selector (`size_of == 1`, `size_of::<Option<_>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum SapRadiusMode {
    /// Local single-residue neighborhood radius (`5.0 Å`).
    R5A = 1,
    /// Canonical `pvault` `SAP-8Å` surface patch radius (`8.0 Å`, default).
    #[default]
    R8A = 2,
    /// Broad hydrophobic patch radius (`10.0 Å`, Chennamsetty 2009 Fig. 2).
    R10A = 3,
}

const _: () = assert!(core::mem::size_of::<SapRadiusMode>() == 1);
const _: () = assert!(core::mem::size_of::<Option<SapRadiusMode>>() == 1);

impl SapRadiusMode {
    /// Euclidean neighborhood radius $R$ in Angstroms.
    #[inline]
    #[must_use]
    pub const fn radius_a(self) -> f32 {
        match self {
            Self::R5A => 5.0,
            Self::R8A => 8.0,
            Self::R10A => 10.0,
        }
    }
}

/// Borrowed chain descriptor for multi-chain all-atom Shrake–Rupley SASA and SAP evaluation
/// (e.g., paired VH+VL Fab complexes sharing a single crystallographic coordinate frame).
#[derive(Copy, Clone, Debug)]
pub struct AllAtomChainInput<'a> {
    pub atoms: &'a [BackboneResidueAtoms],
    pub residues: &'a [Residue],
    pub chi_frame: Option<&'a AnchoredTorsionFrame>,
    pub native_residues: Option<&'a [Residue]>,
    /// Physically absent/cleaved residues excluded from both the SASA occlusion grid and SAP sums.
    pub excised_mask: Option<&'a [bool]>,
}

const MAX_SASA_COORD_ABS_A: f32 = 1.0e6;
/// Exact maximum center-to-center occlusion distance (`2 * (r_Se + r_probe) = 6.60 Å`).
const MAX_SASA_OCCLUSION_CELL_A: f32 =
    2.0 * (AtomElement::Selenium.vdw_radius() + WATER_PROBE_RADIUS_A);

#[inline]
fn is_valid_sasa_coord(p: [f32; 3]) -> bool {
    p[0].is_finite()
        && p[1].is_finite()
        && p[2].is_finite()
        && p[0].abs() <= MAX_SASA_COORD_ABS_A
        && p[1].abs() <= MAX_SASA_COORD_ABS_A
        && p[2].abs() <= MAX_SASA_COORD_ABS_A
}

/// Builds a right-handed orthonormal local frame `[e1, e2, e3]` from `(N, CA, C)` so Shrake–Rupley
/// quadrature points co-rotate rigidly with the protein under any $SE(3)$ transformation.
#[inline]
pub(super) fn backbone_local_frame(bb: &BackboneResidueAtoms) -> [[f32; 3]; 3] {
    const IDENTITY: [[f32; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    if !is_valid_sasa_coord(bb.n) || !is_valid_sasa_coord(bb.ca) || !is_valid_sasa_coord(bb.c) {
        return IDENTITY;
    }
    let v_c = sub(bb.c, bb.ca);
    let v_n = sub(bb.n, bb.ca);
    if dot(v_c, v_c) <= 1e-6 || dot(v_n, v_n) <= 1e-6 {
        return IDENTITY;
    }
    let e1 = normalize(v_c);
    let raw_e3 = cross(e1, v_n);
    if dot(raw_e3, raw_e3) <= 1e-6 {
        return IDENTITY;
    }
    let e3 = normalize(raw_e3);
    let e2 = cross(e3, e1);
    [e1, e2, e3]
}

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Coordinates are verified |p[k]| <= 1e6 and cell_size >= 5.0 A, so floor(p*inv_cell) in [-2e5, +2e5] fits in i32"
)]
fn quantize_cell_key(pos: [f32; 3], inv_cell: f32) -> [i32; 3] {
    [
        (pos[0] * inv_cell).floor() as i32,
        (pos[1] * inv_cell).floor() as i32,
        (pos[2] * inv_cell).floor() as i32,
    ]
}

#[inline]
const fn hash_cell_key(key: [i32; 3]) -> usize {
    let x = key[0].cast_unsigned();
    let y = key[1].cast_unsigned();
    let z = key[2].cast_unsigned();
    let h = x.wrapping_mul(0x9E37_79B1) ^ y.wrapping_mul(0x85EB_CA77) ^ z.wrapping_mul(0xC2B2_AE3D);
    (h ^ (h >> 16)) as usize
}

#[derive(Copy, Clone, Default)]
struct SpatialHashSlot {
    key: [i32; 3],
    start: u32,
    end: u32,
}

/// Flat 1D CSR $O(M)$ open-addressed power-of-2 spatial hash keyed by exact `(i32, i32, i32)`
/// cell coordinates (`INV-WD-SAP-1`: zero `Vec<Vec<T>>`, span-independent, outlier-safe).
struct FlatSpatialHash {
    inv_cell: f32,
    mask: usize,
    slots: Vec<SpatialHashSlot>,
    cell_atoms: Vec<u32>,
}

impl FlatSpatialHash {
    fn build(positions: &[[f32; 3]], indices: &[u32], cell_size: f32) -> Self {
        let m = indices.len();
        let inv_cell = 1.0_f32 / cell_size.max(1.0);
        if m == 0 {
            return Self {
                inv_cell,
                mask: 0,
                slots: Vec::new(),
                cell_atoms: Vec::new(),
            };
        }
        let cap = (m.saturating_mul(2)).max(16).next_power_of_two();
        let mask = cap - 1;
        let mut slots = vec![SpatialHashSlot::default(); cap];
        let mut atom_slot = vec![0usize; m];

        for (local_i, &atom_idx) in indices.iter().enumerate() {
            let key = quantize_cell_key(positions[atom_idx as usize], inv_cell);
            let mut idx = hash_cell_key(key) & mask;
            loop {
                if slots[idx].end == 0 {
                    slots[idx].key = key;
                    slots[idx].end = 1;
                    atom_slot[local_i] = idx;
                    break;
                }
                if slots[idx].key == key {
                    slots[idx].end = slots[idx].end.saturating_add(1);
                    atom_slot[local_i] = idx;
                    break;
                }
                idx = (idx + 1) & mask;
            }
        }

        let mut running = 0u32;
        for slot in &mut slots {
            if slot.end > 0 {
                let count = slot.end;
                slot.start = running;
                slot.end = running;
                running = running.saturating_add(count);
            }
        }

        let mut cell_atoms = vec![0u32; m];
        for (local_i, &atom_idx) in indices.iter().enumerate() {
            let slot = &mut slots[atom_slot[local_i]];
            let dst = slot.end as usize;
            if dst < cell_atoms.len() {
                cell_atoms[dst] = atom_idx;
                slot.end = slot.end.saturating_add(1);
            }
        }

        Self {
            inv_cell,
            mask,
            slots,
            cell_atoms,
        }
    }

    #[inline]
    fn cell_slice(&self, key: [i32; 3]) -> &[u32] {
        if self.slots.is_empty() {
            return &[];
        }
        let mut idx = hash_cell_key(key) & self.mask;
        loop {
            let slot = &self.slots[idx];
            if slot.end == 0 {
                return &[];
            }
            if slot.key == key {
                return &self.cell_atoms[(slot.start as usize)..(slot.end as usize)];
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[inline]
    fn for_each_neighbor_atom(&self, pos: [f32; 3], mut f: impl FnMut(usize)) {
        if self.slots.is_empty() {
            return;
        }
        let [cx, cy, cz] = quantize_cell_key(pos, self.inv_cell);
        for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    for &atom_idx in self.cell_slice([cx + dx, cy + dy, cz + dz]) {
                        f(atom_idx as usize);
                    }
                }
            }
        }
    }
}

/// Precomputed occluder spherical cap in the target residue's local orthonormal frame:
/// probe unit vector `u` is occluded iff `dot(u, d_loc) > cap_thresh`.
#[derive(Copy, Clone)]
struct LocalOccluderCap {
    d_loc: [f32; 3],
    cap_thresh: f32,
}

pub(super) struct AllAtomSapArena {
    atom_pos: Vec<[f32; 3]>,
    atom_expanded_r: Vec<f32>,
    atom_res_idx: Vec<u32>,
    atom_is_sidechain: Vec<u8>,
    res_aa_idx: Vec<u8>,
    res_frame: Vec<[[f32; 3]; 3]>,
    res_atom_offsets: Vec<u32>,
    chain_res_offsets: Vec<usize>,
}

impl AllAtomSapArena {
    pub(super) fn from_chains(chains: &[AllAtomChainInput<'_>]) -> Self {
        let total_res: usize = chains
            .iter()
            .map(|c| c.atoms.len().min(c.residues.len()))
            .sum();
        let mut atom_pos = Vec::with_capacity(total_res * 8);
        let mut atom_expanded_r = Vec::with_capacity(total_res * 8);
        let mut atom_res_idx = Vec::with_capacity(total_res * 8);
        let mut atom_is_sidechain = Vec::with_capacity(total_res * 8);
        let mut res_aa_idx = Vec::with_capacity(total_res);
        let mut res_frame = Vec::with_capacity(total_res);
        let mut res_atom_offsets = Vec::with_capacity(total_res + 1);
        let mut chain_res_offsets = Vec::with_capacity(chains.len() + 1);
        let mut chi_buf = [0.0_f32; 4];

        for chain in chains {
            chain_res_offsets.push(res_aa_idx.len());
            let len = chain.atoms.len().min(chain.residues.len());
            let valid_chi = chain
                .chi_frame
                .filter(|f| frame_has_authentic_sidechain_chis(f, chain.atoms.len()));

            for idx in 0..len {
                let global_res = u32::try_from(res_aa_idx.len()).unwrap_or(u32::MAX);
                res_atom_offsets.push(u32::try_from(atom_pos.len()).unwrap_or(u32::MAX));
                let res = chain.residues[idx];
                res_aa_idx.push(res.as_u8());
                res_frame.push(backbone_local_frame(&chain.atoms[idx]));
                if is_mask_set(chain.excised_mask, idx) {
                    continue;
                }
                let is_native = chain
                    .native_residues
                    .is_none_or(|ns| ns.get(idx).copied() == Some(res));
                let chis = if is_native {
                    valid_chi.and_then(|f| extract_modeled_chi_radians_into(f, idx, &mut chi_buf))
                } else {
                    None
                };
                let placed = reconstruct_residue_heavy_atoms(
                    res,
                    u16::try_from(idx).unwrap_or(u16::MAX),
                    &chain.atoms[idx],
                    chis,
                );
                for atom in placed.atom_slice() {
                    if !is_valid_sasa_coord(atom.pos) {
                        continue;
                    }
                    atom_pos.push(atom.pos);
                    atom_expanded_r.push(atom.vdw_radius + WATER_PROBE_RADIUS_A);
                    atom_res_idx.push(global_res);
                    atom_is_sidechain.push(u8::from(!atom.is_main_chain));
                }
            }
        }
        chain_res_offsets.push(res_aa_idx.len());
        res_atom_offsets.push(u32::try_from(atom_pos.len()).unwrap_or(u32::MAX));

        Self {
            atom_pos,
            atom_expanded_r,
            atom_res_idx,
            atom_is_sidechain,
            res_aa_idx,
            res_frame,
            res_atom_offsets,
            chain_res_offsets,
        }
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "exposed_pts <= 92 and SHRAKE_RUPLEY_POINT_COUNT == 92 are exact in IEEE-754 f32 mantissa"
    )]
    pub(super) fn compute_sidechain_sasa_a2(&self, target_only_res: Option<usize>) -> Vec<f32> {
        let m = self.atom_pos.len();
        let mut sasa = vec![0.0_f32; m];
        if m == 0 {
            return sasa;
        }
        let all_indices: Vec<u32> = (0..m)
            .map(|i| u32::try_from(i).unwrap_or(u32::MAX))
            .collect();
        let hash = FlatSpatialHash::build(&self.atom_pos, &all_indices, MAX_SASA_OCCLUSION_CELL_A);
        let unit_pts = shrake_rupley_unit_points();
        let mut occluders: Vec<LocalOccluderCap> = Vec::with_capacity(64);
        let inv_pts = 1.0_f32 / (SHRAKE_RUPLEY_POINT_COUNT as f32);

        for i in 0..m {
            if self.atom_is_sidechain[i] == 0 {
                continue;
            }
            let r_idx = self.atom_res_idx[i] as usize;
            if let Some(only_r) = target_only_res
                && r_idx != only_r
            {
                continue;
            }
            let aa_u8 = self.res_aa_idx[r_idx];
            if aa_u8 >= 20 || aa_u8 == Residue::G.as_u8() {
                continue;
            }

            let pos_i = self.atom_pos[i];
            let r_i = self.atom_expanded_r[i];
            let r_i_sq = r_i * r_i;
            let inv_2ri = 0.5_f32 / r_i;
            let [e1, e2, e3] = self.res_frame[r_idx];
            let mut completely_buried = false;
            occluders.clear();

            hash.for_each_neighbor_atom(pos_i, |j| {
                if j == i || completely_buried {
                    return;
                }
                let r_j = self.atom_expanded_r[j];
                let reach = r_i + r_j;
                let d_world = sub(self.atom_pos[j], pos_i);
                let d_sq = dot(d_world, d_world);
                if d_sq >= reach * reach {
                    return;
                }
                if r_j > r_i {
                    let diff = r_j - r_i;
                    if d_sq <= diff * diff {
                        completely_buried = true;
                        return;
                    }
                }
                let d_loc = [dot(d_world, e1), dot(d_world, e2), dot(d_world, e3)];
                let cap_thresh = (r_i_sq + d_sq - r_j * r_j) * inv_2ri;
                occluders.push(LocalOccluderCap { d_loc, cap_thresh });
            });

            if completely_buried {
                continue;
            }
            if occluders.is_empty() {
                sasa[i] = 4.0 * PI * r_i_sq;
                continue;
            }

            let mut exposed_pts = 0u32;
            let mut last_occ = 0usize;
            for &u in unit_pts {
                let last = occluders[last_occ];
                if dot(u, last.d_loc) > last.cap_thresh {
                    continue;
                }
                let mut buried = false;
                for (occ_idx, occ) in occluders.iter().enumerate() {
                    if occ_idx != last_occ && dot(u, occ.d_loc) > occ.cap_thresh {
                        last_occ = occ_idx;
                        buried = true;
                        break;
                    }
                }
                if !buried {
                    exposed_pts += 1;
                }
            }
            sasa[i] = (4.0 * PI * r_i_sq) * (exposed_pts as f32) * inv_pts;
        }
        sasa
    }

    pub(super) fn compute_sidechain_weights_filtered(
        &self,
        sasa_a2: &[f32],
        residue_allowed: Option<&[bool]>,
    ) -> (Vec<f32>, Vec<u32>, Vec<f32>) {
        let ref_saa = gly_x_gly_sidechain_saa_ref_a2();
        let m = self.atom_pos.len();
        let n_res = self.res_aa_idx.len();
        let mut weights = vec![0.0_f32; m];
        let mut active_sc_indices = Vec::with_capacity(m / 2);
        let mut per_res_1d = vec![0.0_f32; n_res];

        for (r_idx, &aa_u8) in self.res_aa_idx.iter().enumerate() {
            if let Some(allowed) = residue_allowed
                && !allowed.get(r_idx).copied().unwrap_or(false)
            {
                continue;
            }
            if aa_u8 >= 20 || aa_u8 == Residue::G.as_u8() {
                continue;
            }
            let aa = usize::from(aa_u8);
            let saa_ref = ref_saa[aa];
            let h_bm = BLACK_MOULD_SHIFTED_HYDROPHOBICITY[aa];
            if saa_ref <= 0.0 || h_bm == 0.0 {
                continue;
            }
            let a_start = self.res_atom_offsets[r_idx] as usize;
            let a_end = self.res_atom_offsets[r_idx + 1] as usize;
            let mut sc_saa_tot = 0.0_f32;
            for a in a_start..a_end {
                if self.atom_is_sidechain[a] != 0 {
                    sc_saa_tot += sasa_a2[a];
                }
            }
            if sc_saa_tot <= 0.0 {
                continue;
            }
            let clamp_scale = (saa_ref / sc_saa_tot).min(1.0_f32);
            let factor = (clamp_scale / saa_ref) * h_bm;
            per_res_1d[r_idx] = sc_saa_tot * factor;
            for a in a_start..a_end {
                if self.atom_is_sidechain[a] != 0 && sasa_a2[a] > 0.0 {
                    weights[a] = sasa_a2[a] * factor;
                    active_sc_indices.push(u32::try_from(a).unwrap_or(u32::MAX));
                }
            }
        }
        (weights, active_sc_indices, per_res_1d)
    }

    pub(super) fn compute_sidechain_weights(&self, sasa_a2: &[f32]) -> (Vec<f32>, Vec<u32>) {
        let (weights, active_sc_indices, _) =
            self.compute_sidechain_weights_filtered(sasa_a2, None);
        (weights, active_sc_indices)
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "Heavy atoms per residue <= MAX_RESIDUE_HEAVY_ATOMS (14) fits losslessly in f32"
    )]
    pub(super) fn eval_residue_sap_at_radius_into(
        &self,
        sc_weights: &[f32],
        active_sc_indices: &[u32],
        radius: SapRadiusMode,
        out_scores: &mut Vec<f32>,
    ) {
        let r_a = radius.radius_a();
        let r_sq = r_a * r_a;
        let sc_hash = FlatSpatialHash::build(&self.atom_pos, active_sc_indices, r_a);
        let n_res = self.res_aa_idx.len();
        let base = out_scores.len();
        out_scores.resize(base + n_res, 0.0_f32);

        for global_r in 0..n_res {
            let a_start = self.res_atom_offsets[global_r] as usize;
            let a_end = self.res_atom_offsets[global_r + 1] as usize;
            let n_atoms = a_end.saturating_sub(a_start);
            if n_atoms == 0 {
                continue;
            }
            let mut sum_atom_sap = 0.0_f32;
            for i in a_start..a_end {
                let pos_i = self.atom_pos[i];
                let mut atom_sap = 0.0_f32;
                sc_hash.for_each_neighbor_atom(pos_i, |j| {
                    if dist_sq(pos_i, self.atom_pos[j]) <= r_sq {
                        atom_sap += sc_weights[j];
                    }
                });
                sum_atom_sap += atom_sap;
            }
            out_scores[base + global_r] = sum_atom_sap / (n_atoms as f32);
        }
    }
}

/// Flat 1D CSR output of [`compute_all_atom_sap_complex`] storing per-residue canonical
/// Chennamsetty et al. (2009) all-atom SAP across all requested radii and chains (zero `Vec<Vec<T>>`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AllAtomComplexSap {
    scores: Vec<f32>,
    chain_res_offsets: Vec<usize>,
    total_residues: usize,
}

impl AllAtomComplexSap {
    /// Returns the per-residue SAP slice for `radius_idx` and `chain_idx`.
    #[inline]
    #[must_use]
    pub fn chain_scores(&self, radius_idx: usize, chain_idx: usize) -> &[f32] {
        let Some(&lo) = self.chain_res_offsets.get(chain_idx) else {
            return &[];
        };
        let Some(&hi) = self.chain_res_offsets.get(chain_idx + 1) else {
            return &[];
        };
        let base = radius_idx.saturating_mul(self.total_residues);
        self.scores.get((base + lo)..(base + hi)).unwrap_or(&[])
    }
}

/// Exact extended ($\phi = -135^\circ, \psi = +135^\circ, \omega = 180^\circ$) Gly–X–Gly
/// fully-exposed sidechain Shrake–Rupley SAA reference table (in $\text{\AA}^2$) computed under
/// the identical Bondi (1964) radii, $1.40\text{ \AA}$ water probe, Engh & Huber (1991) geometry,
/// Dunbrack (2011) modal rotamers, and 92-point local-frame Fibonacci sphere quadrature (`INV-WD-SAP-2`).
#[must_use]
pub fn gly_x_gly_sidechain_saa_ref_a2() -> &'static [f32; 20] {
    static REF_SAA: OnceLock<[f32; 20]> = OnceLock::new();
    REF_SAA.get_or_init(|| {
        let mut table = [0.0_f32; 20];
        let deg = PI / 180.0;
        let ext_angles = [(-135.0 * deg, 135.0 * deg, 180.0 * deg); 3];
        for (aa_idx, slot) in table.iter_mut().enumerate() {
            let res = Residue::ALL[aa_idx];
            if res == Residue::G {
                *slot = 0.0;
                continue;
            }
            let seq = [Residue::G, res, Residue::G];
            let bb = synthesize_ideal_backbone(&seq, &ext_angles);
            let arena = AllAtomSapArena::from_chains(&[AllAtomChainInput {
                atoms: &bb,
                residues: &seq,
                chi_frame: None,
                native_residues: None,
                excised_mask: None,
            }]);
            let sasa = arena.compute_sidechain_sasa_a2(Some(1));
            let a_start = arena.res_atom_offsets[1] as usize;
            let a_end = arena.res_atom_offsets[2] as usize;
            let mut sc_sum = 0.0_f32;
            for a in a_start..a_end {
                if arena.atom_is_sidechain[a] != 0 {
                    sc_sum += sasa[a];
                }
            }
            *slot = sc_sum;
        }
        table
    })
}

/// Evaluates canonical Chennamsetty et al. (2009) *PNAS* 106:11937 all-atom Shrake–Rupley (1973)
/// per-residue SAP across one or more co-crystallized chains sharing a coordinate frame
/// (e.g., paired VH+VL Fab complexes including CH1/CL constant domains as physical SASA occluders).
#[must_use]
pub fn compute_all_atom_sap_complex(
    chains: &[AllAtomChainInput<'_>],
    radii: &[SapRadiusMode],
) -> AllAtomComplexSap {
    if chains.is_empty() || radii.is_empty() {
        return AllAtomComplexSap::default();
    }
    let arena = AllAtomSapArena::from_chains(chains);
    let total_residues = arena.res_aa_idx.len();
    let sasa_a2 = arena.compute_sidechain_sasa_a2(None);
    let (sc_weights, active_sc_indices) = arena.compute_sidechain_weights(&sasa_a2);
    let mut scores = Vec::with_capacity(total_residues * radii.len());
    for &r in radii {
        arena.eval_residue_sap_at_radius_into(&sc_weights, &active_sc_indices, r, &mut scores);
    }
    AllAtomComplexSap {
        scores,
        chain_res_offsets: arena.chain_res_offsets,
        total_residues,
    }
}
