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
            v.clamp(-10.0, 10.0)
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

/// Evaluates the 4D latent embedding `z in R^4` of `desc` using `weights`.
#[inline]
#[must_use]
pub fn project_descriptor_latent_4d(
    desc: &Chiral3DiDescriptor,
    weights: &VqVaeEncoderWeights,
) -> [f32; VQVAE_LATENT_DIM] {
    if std::ptr::eq(weights, &DEFAULT_3DI_VQVAE_WEIGHTS) {
        project_descriptor_latent_4d_transposed(
            desc,
            weights,
            &DEFAULT_3DI_VQVAE_WEIGHTS_TRANSPOSED,
        )
    } else {
        let trans = AlignedTransposedVqVaeWeights::from_weights(weights);
        project_descriptor_latent_4d_transposed(desc, weights, &trans)
    }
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
    let j_int = j.clamp(1, n - 2);
    let u1 = ca_steps[i];
    let u2 = ca_steps[i + 1];
    let u3 = ca_steps[j_int];
    let u4 = ca_steps[j_int + 1];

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
    let tj = sincos_torsions[j_int];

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

fn precompute_chain_kinematics(
    atoms: &[BackboneResidueAtoms],
) -> (Vec<NearestVirtualPartner>, Vec<[f32; 3]>, Vec<[f32; 4]>) {
    let n = atoms.len();
    let mut vc_x = Vec::with_capacity(n);
    let mut vc_y = Vec::with_capacity(n);
    let mut vc_z = Vec::with_capacity(n);
    for a in atoms {
        let d = sub(a.cb, a.ca);
        vc_x.push(1.5f32.mul_add(d[0], a.ca[0]));
        vc_y.push(1.5f32.mul_add(d[1], a.ca[1]));
        vc_z.push(1.5f32.mul_add(d[2], a.ca[2]));
    }

    let mut best_dist_sq = vec![f32::MAX; n];
    let mut best_partner_idx = vec![u32::MAX; n];
    for i in 0..n.saturating_sub(2) {
        let vix = vc_x[i];
        let viy = vc_y[i];
        let viz = vc_z[i];
        let mut best_d2_i = best_dist_sq[i];
        let mut best_idx_i = best_partner_idx[i];
        #[expect(
            clippy::cast_possible_truncation,
            reason = "protein chain length n fits well within u32"
        )]
        let i_u32 = i as u32;
        let start = i + 2;
        for (offset, (((&vx, &vy), &vz), (d2_j, idx_j))) in vc_x[start..]
            .iter()
            .zip(&vc_y[start..])
            .zip(&vc_z[start..])
            .zip(
                best_dist_sq[start..]
                    .iter_mut()
                    .zip(&mut best_partner_idx[start..]),
            )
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
            let j_u32 = (start + offset) as u32;
            if d2 < best_d2_i {
                best_d2_i = d2;
                best_idx_i = j_u32;
            }
            if d2 < *d2_j {
                *d2_j = d2;
                *idx_j = i_u32;
            }
        }
        best_dist_sq[i] = best_d2_i;
        best_partner_idx[i] = best_idx_i;
    }

    let nearest_partners: Vec<NearestVirtualPartner> = best_partner_idx
        .into_iter()
        .zip(best_dist_sq)
        .map(|(partner_idx, dist_sq)| NearestVirtualPartner {
            partner_idx,
            dist_sq,
        })
        .collect();

    let mut ca_steps = vec![[0.0f32; 3]; n];
    for r in 1..n {
        ca_steps[r] = normalize(sub(atoms[r].ca, atoms[r - 1].ca));
    }

    let mut sincos_torsions = vec![[0.0f32, 1.0, 0.0, 1.0]; n];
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
