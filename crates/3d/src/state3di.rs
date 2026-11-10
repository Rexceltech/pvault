//! `State3Di-v2` 18-Feature Chiral 4D VQ-VAE Structural Alphabet Extractor (`pvault_3d::state3di`).
//!
//! Architecture & Invariants:
//! - `INV-3DI-BIJECTION-1`: Residue index `r in [0..L_i)` of sequence `S_i` maps 1-to-1 to index `r`
//!   of its `State3Di` structural string (`S0..=S19` + `Unknown`). Chain termini (`r = 0`, `r = L - 1`)
//!   and isolated unstructured tail residues whose nearest tertiary virtual interaction partner
//!   (`|i - j| >= 2`) exceeds `MAX_VIRTUAL_CONTACT_DIST_SQ` (`225.0 Å²` = `15.0 Å`) are deterministically
//!   assigned `State3Di::Unknown`.
//! - `INV-3DI-TIEBREAK-2`: Symmetric upper-triangle search (`j in (i + 2)..n`) with strict `<` distance
//!   updates preserves exact tie-breaking (lowest partner index `j`).
//! - Computes an 18-dimensional chiral geometric descriptor (`Chiral3DiDescriptor`: 10 Foldseek tertiary
//!   features + 8 exact chiral `sin/cos(phi, psi)` backbone torsion components for `i` and `j`) and
//!   quantizes through a 4D VQ-VAE encoder (`18 -> 16 -> 16 -> 4 -> 20 centroids`).

use crate::nerf::{BackboneResidueAtoms, cross, dot, normalize, sub};
use crate::state3di_weights::{
    AlignedTransposedVqVaeWeights, DEFAULT_3DI_VQVAE_WEIGHTS, DEFAULT_3DI_VQVAE_WEIGHTS_TRANSPOSED,
    NUM_3DI_FEATURES, VQVAE_LATENT_DIM, VQVAE_NUM_CENTROIDS, VqVaeEncoderWeights,
};
use pvault_core::types::State3Di;

/// Maximum squared virtual-center contact distance (`15.0 Å * 15.0 Å = 225.0 Å²`).
/// Residues with no non-sequential virtual interaction partner within `15.0 Å` (e.g., isolated
/// disordered N/C-terminal tails) are assigned [`State3Di::Unknown`].
pub const MAX_VIRTUAL_CONTACT_DIST_SQ: f32 = 225.0;

/// Standardized z-score whitening clamp (`[-10.0, 10.0]`) applied to 18D `Chiral3DiDescriptor` features.
pub const Z_CLAMP: f32 = 10.0;

/// Reconstructs Foldseek's idealized tetrahedral virtual `C_beta` position from a backbone triad `(N_i, C_{alpha,i}, C_i)`:
/// `b = C_alpha - N`, `c = C - C_alpha`, `a = b x c`,
/// `C_beta = -0.58273431 * a + 0.56802827 * b - 0.54067466 * c + C_alpha`.
/// Guards against zero-norm or non-finite vectors by returning `ca`.
#[inline]
#[must_use]
pub fn calc_virtual_cb(n: [f32; 3], ca: [f32; 3], c: [f32; 3]) -> [f32; 3] {
    let b = sub(ca, n);
    let c_vec = sub(c, ca);
    let a = cross(b, c_vec);
    let b_norm_sq = dot(b, b);
    let c_norm_sq = dot(c_vec, c_vec);
    let a_norm_sq = dot(a, a);
    if !b_norm_sq.is_finite()
        || !c_norm_sq.is_finite()
        || !a_norm_sq.is_finite()
        || b_norm_sq < 1e-12
        || c_norm_sq < 1e-12
        || a_norm_sq < 1e-12
    {
        return ca;
    }
    [
        (-0.582_734_3f32).mul_add(
            a[0],
            0.568_028_3f32.mul_add(b[0], (-0.540_674_7f32).mul_add(c_vec[0], ca[0])),
        ),
        (-0.582_734_3f32).mul_add(
            a[1],
            0.568_028_3f32.mul_add(b[1], (-0.540_674_7f32).mul_add(c_vec[1], ca[1])),
        ),
        (-0.582_734_3f32).mul_add(
            a[2],
            0.568_028_3f32.mul_add(b[2], (-0.540_674_7f32).mul_add(c_vec[2], ca[2])),
        ),
    ]
}

/// Resolves the effective `C_beta` coordinate for a residue: returns `atom.cb` when
/// `||C_beta - C_alpha||^2 >= 1e-6` and finite, or reconstructs Foldseek's idealized tetrahedral
/// virtual `C_beta` via [`calc_virtual_cb`] (e.g., for Glycine where `cb == ca`).
#[inline]
#[must_use]
pub fn resolve_residue_cb(atom: &BackboneResidueAtoms) -> [f32; 3] {
    let delta = sub(atom.cb, atom.ca);
    let dist_sq = dot(delta, delta);
    if dist_sq.is_finite() && dist_sq >= 1e-6 {
        atom.cb
    } else {
        calc_virtual_cb(atom.n, atom.ca, atom.c)
    }
}

/// Computes the Foldseek virtual interaction center `V_i = C_{alpha,i} + 1.5 * (C_{beta,i} - C_{alpha,i})`
/// using [`resolve_residue_cb`] so Glycine (`cb == ca`) reconstructs a non-collapsed tetrahedral virtual center.
#[inline]
#[must_use]
pub fn compute_virtual_center(atom: &BackboneResidueAtoms) -> [f32; 3] {
    let cb = resolve_residue_cb(atom);
    let delta = sub(cb, atom.ca);
    [
        1.5f32.mul_add(delta[0], atom.ca[0]),
        1.5f32.mul_add(delta[1], atom.ca[1]),
        1.5f32.mul_add(delta[2], atom.ca[2]),
    ]
}

/// 18-dimensional chiral local + tertiary interaction descriptor for a residue pair `(i, j)`.
///
/// Layout (`[f32; 18]`):
/// - `0..7`: Foldseek pairwise backbone unit-vector cosines
///   `[cos_12, cos_34, cos_15, cos_35, cos_14, cos_23, cos_13]`
/// - `7`: Euclidean distance `||Ca_j - Ca_i||_2` (in Angstroms)
/// - `8`: Signed clamped sequence separation `sign(j - i) * min(|j - i|, 4)`
/// - `9`: Signed log sequence separation `sign(j - i) * ln(|j - i| + 1)`
/// - `10..14`: Chiral Ramachandran torsion components at `i`: `[sin(phi_i), cos(phi_i), sin(psi_i), cos(psi_i)]`
/// - `14..18`: Chiral Ramachandran torsion components at `j`: `[sin(phi_j), cos(phi_j), sin(psi_j), cos(psi_j)]`
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Chiral3DiDescriptor(pub [f32; NUM_3DI_FEATURES]);

/// Nearest tertiary virtual interaction partner (`|i - j| >= 2`) for a residue.
#[derive(Copy, Clone, Debug, PartialEq)]
struct NearestVirtualPartner {
    partner_idx: u32,
    dist_sq: f32,
}

impl NearestVirtualPartner {
    #[inline]
    const fn partner_index_within_cutoff(self) -> Option<usize> {
        if self.partner_idx == u32::MAX || self.dist_sq > MAX_VIRTUAL_CONTACT_DIST_SQ {
            None
        } else {
            Some(self.partner_idx as usize)
        }
    }
}

/// Computes `(sin(chi), cos(chi))` for dihedral `(a, b, c, d)` directly from cross-product plane
/// normals without invoking transcendental `atan2`, `sin`, or `cos`.
#[inline]
fn sincos_dihedral_from_normals(
    b1: [f32; 3],
    b2: [f32; 3],
    b2_len: f32,
    n1: [f32; 3],
    n2: [f32; 3],
) -> (f32, f32) {
    let _ = b2;
    let x_comp = dot(n1, n2);
    let y_comp = b2_len * dot(b1, n2);
    let norm_sq = x_comp.mul_add(x_comp, y_comp * y_comp);
    if norm_sq > 1e-20 && norm_sq.is_finite() {
        let inv_norm = 1.0 / norm_sq.sqrt();
        (
            (y_comp * inv_norm).clamp(-1.0, 1.0),
            (x_comp * inv_norm).clamp(-1.0, 1.0),
        )
    } else {
        (0.0, 1.0)
    }
}

/// Computes `[sin(phi_r), cos(phi_r), sin(psi_r), cos(psi_r)]` for interior residue `r in 1..(n - 1)`,
/// reusing the shared `n_ca_c = (Ca_r - N_r) x (C_r - Ca_r)` plane normal between `phi_r` and `psi_r`.
#[inline]
fn compute_residue_phi_psi_sincos(
    prev_c: [f32; 3],
    curr: &BackboneResidueAtoms,
    next_n: [f32; 3],
) -> [f32; 4] {
    let b_c_prev_n = sub(curr.n, prev_c);
    let b_n_ca = sub(curr.ca, curr.n);
    let b_ca_c = sub(curr.c, curr.ca);
    let b_c_next_n = sub(next_n, curr.c);

    let n_prev_n_ca = cross(b_c_prev_n, b_n_ca);
    let n_n_ca_c = cross(b_n_ca, b_ca_c);
    let n_ca_c_next = cross(b_ca_c, b_c_next_n);

    let len_n_ca = dot(b_n_ca, b_n_ca).sqrt().max(1e-12);
    let len_ca_c = dot(b_ca_c, b_ca_c).sqrt().max(1e-12);

    let (sin_phi, cos_phi) =
        sincos_dihedral_from_normals(b_c_prev_n, b_n_ca, len_n_ca, n_prev_n_ca, n_n_ca_c);
    let (sin_psi, cos_psi) =
        sincos_dihedral_from_normals(b_n_ca, b_ca_c, len_ca_c, n_n_ca_c, n_ca_c_next);

    [sin_phi, cos_phi, sin_psi, cos_psi]
}

#[inline]
fn project_descriptor_latent_4d_transposed(
    desc: &Chiral3DiDescriptor,
    weights: &VqVaeEncoderWeights,
    trans: &AlignedTransposedVqVaeWeights,
) -> [f32; VQVAE_LATENT_DIM] {
    let mut x_norm = [0.0f32; NUM_3DI_FEATURES];
    for (((dst, &raw), &mean), &inv_std) in x_norm
        .iter_mut()
        .zip(desc.0.iter())
        .zip(weights.feature_mean.iter())
        .zip(weights.feature_inv_std.iter())
    {
        let v = (raw - mean) * inv_std;
        *dst = if v.is_finite() {
            v.clamp(-Z_CLAMP, Z_CLAMP)
        } else {
            0.0
        };
    }

    let mut h1 = weights.b1;
    for (&x, col) in x_norm.iter().zip(&trans.w1) {
        for (slot, &w) in h1.iter_mut().zip(col) {
            *slot = w.mul_add(x, *slot);
        }
    }
    for slot in &mut h1 {
        *slot = slot.max(0.0);
    }

    let mut h2 = weights.b2;
    for (&x, col) in h1.iter().zip(&trans.w2) {
        for (slot, &w) in h2.iter_mut().zip(col) {
            *slot = w.mul_add(x, *slot);
        }
    }
    for slot in &mut h2 {
        *slot = slot.max(0.0);
    }

    let mut z = weights.b3;
    for (&x, col) in h2.iter().zip(&trans.w3) {
        for (slot, &w) in z.iter_mut().zip(col) {
            *slot = w.mul_add(x, *slot);
        }
    }
    z
}

#[inline]
fn encode_descriptor_with_transposed_weights(
    desc: &Chiral3DiDescriptor,
    weights: &VqVaeEncoderWeights,
    trans: &AlignedTransposedVqVaeWeights,
) -> State3Di {
    let z = project_descriptor_latent_4d_transposed(desc, weights, trans);
    if !z.iter().all(|v| v.is_finite()) {
        return State3Di::Unknown;
    }
    let mut best_idx = 0usize;
    let mut best_d2 = f32::MAX;
    for (k, c) in weights.centroids.iter().enumerate() {
        let d0 = z[0] - c[0];
        let d1 = z[1] - c[1];
        let d2 = z[2] - c[2];
        let d3 = z[3] - c[3];
        let dist2 = d0.mul_add(d0, d1.mul_add(d1, d2.mul_add(d2, d3 * d3)));
        if dist2 < best_d2 {
            best_d2 = dist2;
            best_idx = k;
        }
    }
    State3Di::ALL[best_idx.min(VQVAE_NUM_CENTROIDS - 1)]
}

/// Quantizes an 18-dimensional [`Chiral3DiDescriptor`] to the nearest of the 20 4D codebook centroids (`S0..=S19`).
#[inline]
#[must_use]
pub fn encode_descriptor_with_weights(
    desc: &Chiral3DiDescriptor,
    weights: &VqVaeEncoderWeights,
) -> State3Di {
    if std::ptr::eq(weights, &DEFAULT_3DI_VQVAE_WEIGHTS) {
        encode_descriptor_with_transposed_weights(
            desc,
            weights,
            &DEFAULT_3DI_VQVAE_WEIGHTS_TRANSPOSED,
        )
    } else {
        let trans = AlignedTransposedVqVaeWeights::from_weights(weights);
        encode_descriptor_with_transposed_weights(desc, weights, &trans)
    }
}

#[inline]
fn build_residue_descriptor(
    i: usize,
    j: usize,
    n: usize,
    atoms: &[BackboneResidueAtoms],
    ca_steps: &[[f32; 3]],
    sincos_torsions: &[[f32; 4]],
) -> Chiral3DiDescriptor {
    let u1 = ca_steps[i];
    let u2 = ca_steps[i + 1];
    let u3 = ca_steps[j.max(1)];
    let u4 = ca_steps[(j + 1).min(n - 1)];

    let ca_ij = sub(atoms[j].ca, atoms[i].ca);
    let ca_dist_sq = dot(ca_ij, ca_ij);
    let ca_dist = ca_dist_sq.sqrt();
    let u5 = if ca_dist > 1e-6 {
        let inv = 1.0 / ca_dist;
        [ca_ij[0] * inv, ca_ij[1] * inv, ca_ij[2] * inv]
    } else {
        [0.0, 0.0, 0.0]
    };

    let cos_12 = dot(u1, u2).clamp(-1.0, 1.0);
    let cos_34 = dot(u3, u4).clamp(-1.0, 1.0);
    let cos_15 = dot(u1, u5).clamp(-1.0, 1.0);
    let cos_35 = dot(u3, u5).clamp(-1.0, 1.0);
    let cos_14 = dot(u1, u4).clamp(-1.0, 1.0);
    let cos_23 = dot(u2, u3).clamp(-1.0, 1.0);
    let cos_13 = dot(u1, u3).clamp(-1.0, 1.0);

    let seq_sep = i.abs_diff(j);
    let seq_sign = if j >= i { 1.0f32 } else { -1.0f32 };
    #[expect(
        clippy::cast_precision_loss,
        reason = "protein chain length seq_sep <= 65535 fits in f32 mantissa"
    )]
    let (clamped_sep, log_sep) = (
        seq_sign * (seq_sep.min(4) as f32),
        seq_sign * ((seq_sep as f32) + 1.0).ln(),
    );

    let ti = sincos_torsions[i];
    let tj = sincos_torsions[j];

    Chiral3DiDescriptor([
        cos_12,
        cos_34,
        cos_15,
        cos_35,
        cos_14,
        cos_23,
        cos_13,
        ca_dist,
        clamped_sep,
        log_sep,
        ti[0],
        ti[1],
        ti[2],
        ti[3],
        tj[0],
        tj[1],
        tj[2],
        tj[3],
    ])
}

pub(crate) const CA_BLOCK_LEN: usize = 16;
pub(crate) const CA_BLOCK_MIN_CHAIN_LEN: usize = 48;
const VC_BLOCK_LEN: usize = CA_BLOCK_LEN;

struct VirtualCenters {
    x: Vec<f32>,
    y: Vec<f32>,
    z: Vec<f32>,
}

impl VirtualCenters {
    #[inline]
    fn from_atoms(atoms: &[BackboneResidueAtoms]) -> Self {
        let num_res = atoms.len();
        let mut x = Vec::with_capacity(num_res);
        let mut y = Vec::with_capacity(num_res);
        let mut z = Vec::with_capacity(num_res);
        for atom in atoms {
            let vc = compute_virtual_center(atom);
            x.push(vc[0]);
            y.push(vc[1]);
            z.push(vc[2]);
        }
        Self { x, y, z }
    }

    #[inline]
    fn dist_sq(&self, i: usize, j: usize) -> f32 {
        let dx = self.x[i] - self.x[j];
        let dy = self.y[i] - self.y[j];
        let dz = self.z[i] - self.z[j];
        dx * dx + dy * dy + dz * dz
    }

    #[inline]
    fn local_upper_bound_d2(&self, k: usize, n: usize) -> f32 {
        let mut ub = f32::MAX;
        if k >= 2 {
            let d2 = self.dist_sq(k - 2, k);
            if d2 < ub {
                ub = d2;
            }
        }
        if k >= 3 {
            let d2 = self.dist_sq(k - 3, k);
            if d2 < ub {
                ub = d2;
            }
        }
        if k + 2 < n {
            let d2 = self.dist_sq(k, k + 2);
            if d2 < ub {
                ub = d2;
            }
        }
        if k + 3 < n {
            let d2 = self.dist_sq(k, k + 3);
            if d2 < ub {
                ub = d2;
            }
        }
        ub
    }
}

/// 16-residue 3D axis-aligned bounding box (`24 B`) for $O(L)$ construction and branchless
/// block-level Euclidean distance pruning across `3Di`, `HSE` / Moran's $I$, and `lDDT`.
#[derive(Copy, Clone, Debug)]
pub(crate) struct CaBlockAabb {
    pub(crate) min_x: f32,
    pub(crate) max_x: f32,
    pub(crate) min_y: f32,
    pub(crate) max_y: f32,
    pub(crate) min_z: f32,
    pub(crate) max_z: f32,
}

impl CaBlockAabb {
    #[inline]
    pub(crate) fn from_points_with<T>(
        items: &[T],
        mut get_xyz: impl FnMut(&T) -> [f32; 3],
    ) -> Vec<Self> {
        let n = items.len();
        let num_blocks = n.div_ceil(CA_BLOCK_LEN);
        let mut blocks = Vec::with_capacity(num_blocks);
        for chunk in items.chunks(CA_BLOCK_LEN) {
            let mut min_x = f32::MAX;
            let mut max_x = f32::MIN;
            let mut min_y = f32::MAX;
            let mut max_y = f32::MIN;
            let mut min_z = f32::MAX;
            let mut max_z = f32::MIN;
            let mut all_finite = true;
            for item in chunk {
                let [vx, vy, vz] = get_xyz(item);
                if !(vx.is_finite() && vy.is_finite() && vz.is_finite()) {
                    all_finite = false;
                    break;
                }
                min_x = min_x.min(vx);
                max_x = max_x.max(vx);
                min_y = min_y.min(vy);
                max_y = max_y.max(vy);
                min_z = min_z.min(vz);
                max_z = max_z.max(vz);
            }
            if !all_finite {
                min_x = f32::NEG_INFINITY;
                max_x = f32::INFINITY;
                min_y = f32::NEG_INFINITY;
                max_y = f32::INFINITY;
                min_z = f32::NEG_INFINITY;
                max_z = f32::INFINITY;
            }
            blocks.push(Self {
                min_x,
                max_x,
                min_y,
                max_y,
                min_z,
                max_z,
            });
        }
        blocks
    }

    #[inline]
    pub(crate) fn from_ca_slice(points: &[[f32; 3]]) -> Vec<Self> {
        Self::from_points_with(points, |&p| p)
    }

    #[inline]
    pub(crate) fn min_dist_sq_to_point(&self, [px, py, pz]: [f32; 3]) -> f32 {
        let dx = (self.min_x - px).max(px - self.max_x).max(0.0);
        let dy = (self.min_y - py).max(py - self.max_y).max(0.0);
        let dz = (self.min_z - pz).max(pz - self.max_z).max(0.0);
        dx * dx + dy * dy + dz * dz
    }
}

#[derive(Copy, Clone, Debug)]
struct VcBlockAabb {
    aabb: CaBlockAabb,
    max_ub_d2: f32,
}

impl VcBlockAabb {
    #[inline]
    fn build_blocks(vc: &VirtualCenters, n: usize) -> Vec<Self> {
        let num_blocks = n.div_ceil(VC_BLOCK_LEN);
        let mut blocks = Vec::with_capacity(num_blocks);
        for b in 0..num_blocks {
            let start = b * VC_BLOCK_LEN;
            let end = ((b + 1) * VC_BLOCK_LEN).min(n);
            let mut min_x = f32::MAX;
            let mut max_x = f32::MIN;
            let mut min_y = f32::MAX;
            let mut max_y = f32::MIN;
            let mut min_z = f32::MAX;
            let mut max_z = f32::MIN;
            let mut max_ub_d2 = 0.0f32;

            for k in start..end {
                let (vx, vy, vz) = (vc.x[k], vc.y[k], vc.z[k]);
                if vx < min_x {
                    min_x = vx;
                }
                if vx > max_x {
                    max_x = vx;
                }
                if vy < min_y {
                    min_y = vy;
                }
                if vy > max_y {
                    max_y = vy;
                }
                if vz < min_z {
                    min_z = vz;
                }
                if vz > max_z {
                    max_z = vz;
                }
                let ub_k = vc.local_upper_bound_d2(k, n);
                if ub_k > max_ub_d2 || !ub_k.is_finite() {
                    max_ub_d2 = if ub_k.is_finite() { ub_k } else { f32::MAX };
                }
            }
            blocks.push(Self {
                aabb: CaBlockAabb {
                    min_x,
                    max_x,
                    min_y,
                    max_y,
                    min_z,
                    max_z,
                },
                max_ub_d2,
            });
        }
        blocks
    }

    #[inline]
    fn min_dist_sq_to_point(&self, px: f32, py: f32, pz: f32) -> f32 {
        self.aabb.min_dist_sq_to_point([px, py, pz])
    }
}

struct PartnerSearchScratch {
    best_dist_sq: Vec<f32>,
    best_partner_idx: Vec<u32>,
}

impl PartnerSearchScratch {
    #[inline]
    fn new(n: usize) -> Self {
        Self {
            best_dist_sq: vec![f32::MAX; n],
            best_partner_idx: vec![u32::MAX; n],
        }
    }

    #[inline]
    fn eval_span(
        &mut self,
        vc: &VirtualCenters,
        i: usize,
        range: core::ops::Range<usize>,
        best_d2_i: &mut f32,
        best_idx_i: &mut u32,
    ) {
        if range.is_empty() {
            return;
        }
        let vix = vc.x[i];
        let viy = vc.y[i];
        let viz = vc.z[i];
        #[expect(
            clippy::cast_possible_truncation,
            reason = "protein chain length n fits well within u32"
        )]
        let i_u32 = i as u32;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "protein chain length n fits well within u32"
        )]
        let start_u32 = range.start as u32;
        let xs = &vc.x[range.clone()];
        let ys = &vc.y[range.clone()];
        let zs = &vc.z[range.clone()];
        let best_d2_slice = &mut self.best_dist_sq[range.clone()];
        let best_idx_slice = &mut self.best_partner_idx[range];

        for (offset, ((((&vx, &vy), &vz), best_d2_j), best_idx_j)) in xs
            .iter()
            .zip(ys)
            .zip(zs)
            .zip(best_d2_slice)
            .zip(best_idx_slice)
            .enumerate()
        {
            let dx = vix - vx;
            let dy = viy - vy;
            let dz = viz - vz;
            let d2 = dx * dx + dy * dy + dz * dz;
            #[expect(
                clippy::cast_possible_truncation,
                reason = "protein chain length n fits well within u32"
            )]
            let j_u32 = start_u32 + (offset as u32);
            if d2 < *best_d2_i {
                *best_d2_i = d2;
                *best_idx_i = j_u32;
            }
            if d2 < *best_d2_j {
                *best_d2_j = d2;
                *best_idx_j = i_u32;
            }
        }
    }

    #[inline]
    fn into_partners(self) -> Vec<NearestVirtualPartner> {
        self.best_partner_idx
            .into_iter()
            .zip(self.best_dist_sq)
            .map(|(partner_idx, dist_sq)| NearestVirtualPartner {
                partner_idx,
                dist_sq,
            })
            .collect()
    }
}

fn precompute_chain_kinematics(
    atoms: &[BackboneResidueAtoms],
) -> (Vec<NearestVirtualPartner>, Vec<[f32; 3]>, Vec<[f32; 4]>) {
    let n = atoms.len();
    let vc = VirtualCenters::from_atoms(atoms);
    let blocks = VcBlockAabb::build_blocks(&vc, n);
    let mut scratch = PartnerSearchScratch::new(n);

    for i in 0..n.saturating_sub(2) {
        let vix = vc.x[i];
        let viy = vc.y[i];
        let viz = vc.z[i];
        let mut best_d2_i = scratch.best_dist_sq[i];
        let mut best_idx_i = scratch.best_partner_idx[i];

        let b_i = i / VC_BLOCK_LEN;
        let near_end = ((b_i + 1) * VC_BLOCK_LEN).max(i + 4).min(n);
        let first_far_block = (b_i + 1).min(blocks.len());

        scratch.eval_span(&vc, i, (i + 2)..near_end, &mut best_d2_i, &mut best_idx_i);

        for (b_j, blk) in blocks.iter().enumerate().skip(first_far_block) {
            let threshold = best_d2_i.max(blk.max_ub_d2);
            if blk.min_dist_sq_to_point(vix, viy, viz) > threshold {
                continue;
            }
            let block_start = (b_j * VC_BLOCK_LEN).max(near_end);
            let block_end = ((b_j + 1) * VC_BLOCK_LEN).min(n);
            scratch.eval_span(
                &vc,
                i,
                block_start..block_end,
                &mut best_d2_i,
                &mut best_idx_i,
            );
        }

        scratch.best_dist_sq[i] = best_d2_i;
        scratch.best_partner_idx[i] = best_idx_i;
    }

    let nearest_partners = scratch.into_partners();

    let mut ca_steps = vec![[0.0f32; 3]; n];
    for r in 1..n {
        ca_steps[r] = normalize(sub(atoms[r].ca, atoms[r - 1].ca));
    }

    let mut sincos_torsions = vec![[0.0f32, 1.0, 0.0, 1.0]; n];
    {
        let b_n_ca_0 = sub(atoms[0].ca, atoms[0].n);
        let b_ca_c_0 = sub(atoms[0].c, atoms[0].ca);
        let b_c_next_n_0 = sub(atoms[1].n, atoms[0].c);
        let n_n_ca_c_0 = cross(b_n_ca_0, b_ca_c_0);
        let n_ca_c_next_0 = cross(b_ca_c_0, b_c_next_n_0);
        let len_ca_c_0 = dot(b_ca_c_0, b_ca_c_0).sqrt().max(1e-12);
        let (sin_psi_0, cos_psi_0) =
            sincos_dihedral_from_normals(b_n_ca_0, b_ca_c_0, len_ca_c_0, n_n_ca_c_0, n_ca_c_next_0);
        sincos_torsions[0] = [0.0, 1.0, sin_psi_0, cos_psi_0];

        let last = n - 1;
        let b_c_prev_n = sub(atoms[last].n, atoms[last - 1].c);
        let b_n_ca = sub(atoms[last].ca, atoms[last].n);
        let b_ca_c = sub(atoms[last].c, atoms[last].ca);
        let n_prev_n_ca = cross(b_c_prev_n, b_n_ca);
        let n_n_ca_c = cross(b_n_ca, b_ca_c);
        let len_n_ca = dot(b_n_ca, b_n_ca).sqrt().max(1e-12);
        let (sin_phi_last, cos_phi_last) =
            sincos_dihedral_from_normals(b_c_prev_n, b_n_ca, len_n_ca, n_prev_n_ca, n_n_ca_c);
        sincos_torsions[last] = [sin_phi_last, cos_phi_last, 0.0, 1.0];
    }
    for r in 1..(n - 1) {
        sincos_torsions[r] =
            compute_residue_phi_psi_sincos(atoms[r - 1].c, &atoms[r], atoms[r + 1].n);
    }

    (nearest_partners, ca_steps, sincos_torsions)
}

/// Extracts per-residue 18D [`Chiral3DiDescriptor`] vectors (`len == atoms.len()`), returning `None`
/// for chain termini (`0` and `n - 1`) and isolated residues with no partner within `15.0 Å`.
#[must_use]
pub fn extract_3di_descriptors(atoms: &[BackboneResidueAtoms]) -> Vec<Option<Chiral3DiDescriptor>> {
    let n = atoms.len();
    if n < 3 {
        return vec![None; n];
    }
    let (nearest_partners, ca_steps, sincos_torsions) = precompute_chain_kinematics(atoms);
    let mut out = Vec::with_capacity(n);
    out.push(None);
    for (i, partner) in nearest_partners.iter().enumerate().take(n - 1).skip(1) {
        let desc = partner
            .partner_index_within_cutoff()
            .map(|j| build_residue_descriptor(i, j, n, atoms, &ca_steps, &sincos_torsions));
        out.push(desc);
    }
    out.push(None);
    out
}

/// Extracts a 1-to-1 `Vec<State3Di>` structural alphabet string (`len == atoms.len()`)
/// from a protein's `BackboneResidueAtoms` using explicit `VqVaeEncoderWeights`.
#[must_use]
pub fn extract_3di_sequence_with_weights(
    atoms: &[BackboneResidueAtoms],
    weights: &VqVaeEncoderWeights,
) -> Vec<State3Di> {
    let n = atoms.len();
    if n < 3 {
        return vec![State3Di::Unknown; n];
    }
    let owned_trans;
    let trans = if std::ptr::eq(weights, &DEFAULT_3DI_VQVAE_WEIGHTS) {
        &DEFAULT_3DI_VQVAE_WEIGHTS_TRANSPOSED
    } else {
        owned_trans = AlignedTransposedVqVaeWeights::from_weights(weights);
        &owned_trans
    };
    let (nearest_partners, ca_steps, sincos_torsions) = precompute_chain_kinematics(atoms);
    let mut out = Vec::with_capacity(n);
    out.push(State3Di::Unknown);
    for (i, partner) in nearest_partners.iter().enumerate().take(n - 1).skip(1) {
        let Some(j) = partner.partner_index_within_cutoff() else {
            out.push(State3Di::Unknown);
            continue;
        };
        let desc = build_residue_descriptor(i, j, n, atoms, &ca_steps, &sincos_torsions);
        out.push(encode_descriptor_with_transposed_weights(
            &desc, weights, trans,
        ));
    }
    out.push(State3Di::Unknown);
    out
}

/// Extracts a 1-to-1 `Vec<State3Di>` structural alphabet string (`len == atoms.len()`)
/// from a protein's `BackboneResidueAtoms` using the compiled `DEFAULT_3DI_VQVAE_WEIGHTS`.
#[must_use]
pub fn extract_3di_sequence(atoms: &[BackboneResidueAtoms]) -> Vec<State3Di> {
    extract_3di_sequence_with_weights(atoms, &DEFAULT_3DI_VQVAE_WEIGHTS)
}

/// Extracts the legacy 3-feature hand-crafted grid (`2 curvature x 5 direction x 2 distance = 20 states`)
/// for a protein's `BackboneResidueAtoms` (used for baseline comparison in `train-3di` / `SCOPe40` benchmarks).
#[must_use]
pub fn extract_legacy_grid_3di_sequence(atoms: &[BackboneResidueAtoms]) -> Vec<State3Di> {
    let n = atoms.len();
    if n < 3 {
        return vec![State3Di::Unknown; n];
    }
    let (nearest_partners, ca_steps, _sincos_torsions) = precompute_chain_kinematics(atoms);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let idx_prev = if i > 0 { i - 1 } else { 1 };
        let idx_next = if i + 1 < n { i + 1 } else { n - 2 };
        let u_prev = ca_steps[idx_prev.max(1)];
        let u_next = ca_steps[idx_next.max(1)];
        let cos_curv = dot(u_prev, u_next).clamp(-1.0, 1.0);
        let curv_bin: usize = usize::from(cos_curv >= 0.45);

        let partner = nearest_partners[i];
        let j = if partner.partner_idx == u32::MAX {
            if i + 2 < n {
                i + 2
            } else {
                i.saturating_sub(2)
            }
        } else {
            partner.partner_idx as usize
        };
        let ca_ij = normalize(sub(atoms[j].ca, atoms[i].ca));
        let dir_cos = dot(u_next, ca_ij).clamp(-1.0, 1.0);
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "dir_cos is clamped to [-1.0, 1.0], so ((dir_cos + 1.0) * 2.5).floor() is in [0.0, 5.0]"
        )]
        let dir_bin = (((dir_cos + 1.0) * 2.5).floor() as usize).min(4);
        let dist_bin: usize = usize::from(partner.dist_sq >= 56.25);
        let state_idx = (curv_bin * 10 + dir_bin * 2 + dist_bin).min(19);
        out.push(State3Di::ALL[state_idx]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_nearest_partners(atoms: &[BackboneResidueAtoms]) -> Vec<NearestVirtualPartner> {
        let n = atoms.len();
        let vc = VirtualCenters::from_atoms(atoms);
        let mut best_partner_idx = vec![u32::MAX; n];
        let mut best_dist_sq = vec![f32::INFINITY; n];
        for i in 0..n.saturating_sub(2) {
            let vix = vc.x[i];
            let viy = vc.y[i];
            let viz = vc.z[i];
            let mut best_d2_i = best_dist_sq[i];
            let mut best_idx_i = best_partner_idx[i];
            for j in (i + 2)..n {
                let dx = vix - vc.x[j];
                let dy = viy - vc.y[j];
                let dz = viz - vc.z[j];
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 < best_d2_i {
                    best_d2_i = d2;
                    best_idx_i = u32::try_from(j).unwrap();
                }
                if d2 < best_dist_sq[j] {
                    best_dist_sq[j] = d2;
                    best_partner_idx[j] = u32::try_from(i).unwrap();
                }
            }
            best_dist_sq[i] = best_d2_i;
            best_partner_idx[i] = best_idx_i;
        }
        best_partner_idx
            .into_iter()
            .zip(best_dist_sq)
            .map(|(partner_idx, dist_sq)| NearestVirtualPartner {
                partner_idx,
                dist_sq,
            })
            .collect()
    }

    fn make_residue_at(ca: [f32; 3]) -> BackboneResidueAtoms {
        BackboneResidueAtoms {
            n: [ca[0] - 1.2, ca[1] + 0.4, ca[2] - 0.3],
            ca,
            c: [ca[0] + 1.3, ca[1] - 0.5, ca[2] + 0.2],
            o: [ca[0] + 2.1, ca[1] - 1.1, ca[2] + 0.5],
            cb: [ca[0] - 0.2, ca[1] - 1.4, ca[2] + 0.6],
        }
    }

    #[test]
    fn test_aabb_pruned_partner_search_matches_naive_on_folded_and_disordered_chain() {
        // 180-residue synthetic chain combining compact globular turns, long-range hairpins,
        // and an extended disordered tail (> 15 Å step spacing).
        let mut atoms = Vec::with_capacity(180);
        for r in 0..140 {
            let t = (r as f32) * 0.29;
            let fold = ((r as f32) * 0.045).sin() * 18.0;
            let ca = [
                t.cos() * 7.5 + fold,
                t.sin() * 7.5 + ((r as f32) * 0.11).cos() * 9.0,
                (r % 35) as f32 * 1.45 - ((r / 35) as f32) * 8.0,
            ];
            atoms.push(make_residue_at(ca));
        }
        for r in 0..40 {
            let ca = [200.0 + (r as f32) * 22.0, -150.0, (r as f32) * 19.0];
            atoms.push(make_residue_at(ca));
        }

        let expected = naive_nearest_partners(&atoms);
        let (actual, _, _) = precompute_chain_kinematics(&atoms);
        assert_eq!(actual.len(), expected.len());
        for (idx, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert_eq!(
                a.partner_idx, e.partner_idx,
                "partner_idx mismatch at residue {idx}"
            );
            assert_eq!(
                a.dist_sq.to_bits(),
                e.dist_sq.to_bits(),
                "dist_sq bit mismatch at residue {idx}"
            );
        }
    }

    #[test]
    fn test_aabb_pruned_partner_search_preserves_exact_distance_tie_breaking() {
        // Place residue 0 at origin and two equidistant candidates in different 16-residue blocks:
        // residue 5 (near span) and residue 40 (far block 2) at exact distance^2 = 64.0.
        let mut atoms: Vec<BackboneResidueAtoms> = (0..55)
            .map(|r| make_residue_at([500.0 + (r as f32) * 30.0, 500.0, 500.0]))
            .collect();
        atoms[0] = make_residue_at([0.0, 0.0, 0.0]);
        atoms[5] = make_residue_at([8.0, 0.0, 0.0]);
        atoms[40] = make_residue_at([8.0, 0.0, 0.0]);

        let expected = naive_nearest_partners(&atoms);
        let (actual, _, _) = precompute_chain_kinematics(&atoms);
        assert_eq!(actual[0].partner_idx, 5);
        for (idx, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert_eq!(
                a.partner_idx, e.partner_idx,
                "tie-break mismatch at residue {idx}"
            );
            assert_eq!(a.dist_sq.to_bits(), e.dist_sq.to_bits());
        }
    }

    #[test]
    fn test_glycine_virtual_cb_and_virtual_center_non_collapsed() {
        use crate::nerf::{dist, synthesize_ideal_backbone};
        use pvault_core::types::Residue;
        use std::f32::consts::PI;

        assert!((Z_CLAMP - 10.0).abs() < 1e-6);

        // Synthesize an ideal glycine residue where BackboneResidueAtoms has cb == ca
        let seq = [Residue::G];
        let angles = [(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI)];
        let gly_atom = synthesize_ideal_backbone(&seq, &angles)[0];
        assert_eq!(gly_atom.cb, gly_atom.ca);

        let virtual_cb = resolve_residue_cb(&gly_atom);
        let bond_len = dist(virtual_cb, gly_atom.ca);
        assert!(
            (bond_len - 1.53).abs() < 0.02,
            "Expected virtual C_beta bond length ~1.53 A from C_alpha, got {bond_len}"
        );

        let vc = compute_virtual_center(&gly_atom);
        let vc_dist = dist(vc, gly_atom.ca);
        assert!(
            vc_dist > 2.20,
            "Expected non-collapsed virtual center V_i != C_alpha (||V_i - C_alpha|| = 1.5 * 1.53 ~ 2.29 A), got {vc_dist}"
        );

        // Degenerate zero-norm triad safely falls back to ca without NaN
        let degen_cb = calc_virtual_cb([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [1.0, 2.0, 3.0]);
        assert_eq!(degen_cb, [1.0, 2.0, 3.0]);
    }
}
