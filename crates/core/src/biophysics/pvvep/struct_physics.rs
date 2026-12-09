//! Pure-Rust Bounded Gaussian Network Model (GNM) Spectral Mechanics (`INV-V40-GNM-BOUNDED`) and
//! Pure-Physics Side-Chain `ΔΔG` Proxy (`MJ + Wimley-White Solvation + Steric + Backbone Strain`)
//! (`pvault_core::biophysics::pvvep::struct_physics`, `INV-V50-WTFREE-2`).
//!
//! Single source of truth hoisted from `pvault-vep-train::struct_aux` and shared identically
//! across `PVVSHD04` training shard generation and live `PVVEP05` (`Struct3dTowerV3`) inference
//! with `#![forbid(unsafe_code)]` and zero extra crate dependencies.

use super::types::{NUM_AA_CHANNELS, f16_bits_to_f32, f32_to_f16_bits};
use crate::types::Residue;

/// Number of backbone coordinate floats per residue (`N, CA, C, O × 3`).
const BACKBONE_COORD_FLOATS: usize = 12;
/// Number of normalized HSE channels per residue (`[hse_up, hse_down]`).
const NUM_HSE_CHANNELS: usize = 2;

/// Number of bounded GNM spectral dynamics channels per residue (`[gnm_msf, gnm_fast_stiffness, gnm_mean_reff]`).
pub const NUM_GNM_DYNAMICS_CHANNELS: usize = 3;

/// Minimum connected-component size evaluated in bounded pure-Rust GNM (`n_c < 16` masked to `0.0`).
pub const GNM_MIN_COMPONENT_SIZE: usize = 16;
/// Maximum connected-component size solved in bounded pure-Rust GNM (`n_c > 384` abstains cleanly).
pub const GNM_MAX_COMPONENT_SIZE: usize = 384;
const GNM_CONTACT_CUTOFF_A: f64 = 12.0;
const GNM_SIGMA_SQ: f64 = 49.0;
const GNM_SEQ_BOND_WEIGHT: f64 = 4.0;
const GNM_ZERO_EIG_TOL: f64 = 1e-6;
const GNM_MAX_QL_ITERS: usize = 40;

/// Cohesive output summary of bounded pure-Rust GNM spectral mechanics (`INV-V40-GNM-BOUNDED`).
#[derive(Clone, Debug, Default)]
pub struct GnmSpectrumSummary {
    /// `[L * 3]` `f16` bits: `[gnm_msf, gnm_fast_stiffness, gnm_mean_reff]`.
    pub gnm_dynamics_f16: Vec<u16>,
    /// `true` iff `>= 1` valid component (`16 <= n_c <= 384`) solved and zero components exceeded `384`.
    pub has_gnm_dynamics: bool,
    /// Number of solved connected components (`16 <= n_c <= 384`).
    pub valid_components: usize,
    /// Size of the largest connected component observed across all modeled Cα residues.
    pub max_component_size: usize,
}

/// Pure-Rust Householder tridiagonalization (`tred2`, Golub & Van Loan Alg. 8.3.1) of a symmetric
/// `n × n` matrix `a` (row-major). Overwrites `a` in-place with the orthogonal transformation `Q`
/// (`Q^T A Q = T`) and returns `(diag[0..n], subdiag[0..n])` (`subdiag[0] = 0.0`).
fn householder_tridiagonalize(mat: &mut [f64], dim: usize) -> (Vec<f64>, Vec<f64>) {
    let mut diag = vec![0.0f64; dim];
    let mut subdiag = vec![0.0f64; dim];

    for row in (1..dim).rev() {
        let prev = row - 1;
        let mut norm_sq = 0.0f64;
        let mut scale = 0.0f64;
        if prev > 0 {
            for col in 0..=prev {
                scale += mat[row * dim + col].abs();
            }
            if scale == 0.0 {
                subdiag[row] = mat[row * dim + prev];
            } else {
                for col in 0..=prev {
                    let scaled = mat[row * dim + col] / scale;
                    mat[row * dim + col] = scaled;
                    norm_sq += scaled * scaled;
                }
                let head = mat[row * dim + prev];
                let signed_norm = if head >= 0.0 {
                    -norm_sq.sqrt()
                } else {
                    norm_sq.sqrt()
                };
                subdiag[row] = scale * signed_norm;
                norm_sq -= head * signed_norm;
                mat[row * dim + prev] = head - signed_norm;
                let mut dot_acc = 0.0f64;
                for j in 0..=prev {
                    mat[j * dim + row] = mat[row * dim + j] / norm_sq;
                    let mut g_sum = 0.0f64;
                    for col in 0..=j {
                        g_sum += mat[j * dim + col] * mat[row * dim + col];
                    }
                    for col in (j + 1)..=prev {
                        g_sum += mat[col * dim + j] * mat[row * dim + col];
                    }
                    subdiag[j] = g_sum / norm_sq;
                    dot_acc += subdiag[j] * mat[row * dim + j];
                }
                let half_proj = dot_acc / (norm_sq + norm_sq);
                for j in 0..=prev {
                    let f_j = mat[row * dim + j];
                    let g_j = subdiag[j] - half_proj * f_j;
                    subdiag[j] = g_j;
                    for col in 0..=j {
                        mat[j * dim + col] -= f_j * subdiag[col] + g_j * mat[row * dim + col];
                    }
                }
            }
        } else {
            subdiag[row] = mat[row * dim + prev];
        }
        diag[row] = norm_sq;
    }

    diag[0] = 0.0;
    subdiag[0] = 0.0;
    for row in 0..dim {
        if diag[row] != 0.0 {
            for j in 0..row {
                let mut dot = 0.0f64;
                for col in 0..row {
                    dot += mat[row * dim + col] * mat[col * dim + j];
                }
                for col in 0..row {
                    mat[col * dim + j] -= dot * mat[col * dim + row];
                }
            }
        }
        diag[row] = mat[row * dim + row];
        mat[row * dim + row] = 1.0;
        for j in 0..row {
            mat[j * dim + row] = 0.0;
            mat[row * dim + j] = 0.0;
        }
    }
    (diag, subdiag)
}

/// Pure-Rust implicit symmetric QL with Wilkinson shift (`tql2`) on tridiagonal `(diag, subdiag)` with
/// column-major orthogonal eigenvectors `z_col` (`z_col[col * dim + row]`). Returns `false` on
/// non-convergence or non-finite intermediate values.
fn implicit_ql_tridiagonal(
    diag: &mut [f64],
    subdiag: &mut [f64],
    z_col: &mut [f64],
    dim: usize,
) -> bool {
    if dim <= 1 {
        return true;
    }
    for row in 1..dim {
        subdiag[row - 1] = subdiag[row];
    }
    subdiag[dim - 1] = 0.0;

    for lo in 0..dim {
        let mut iter = 0usize;
        loop {
            let mut hi = lo;
            while hi + 1 < dim {
                let dd = diag[hi].abs() + diag[hi + 1].abs();
                if subdiag[hi].abs() <= f64::EPSILON * dd {
                    break;
                }
                hi += 1;
            }
            if hi == lo {
                break;
            }
            iter += 1;
            if iter > GNM_MAX_QL_ITERS {
                return false;
            }
            let mut shift = (diag[lo + 1] - diag[lo]) / (2.0 * subdiag[lo]);
            let rad = shift.hypot(1.0);
            shift = diag[hi] - diag[lo] + subdiag[lo] / (shift + rad.copysign(shift));
            let mut sin_r = 1.0f64;
            let mut cos_r = 1.0f64;
            let mut bulge = 0.0f64;

            for idx in (lo..hi).rev() {
                let off_s = sin_r * subdiag[idx];
                let off_c = cos_r * subdiag[idx];
                let hyp = off_s.hypot(shift);
                subdiag[idx + 1] = hyp;
                if hyp == 0.0 {
                    diag[idx + 1] -= bulge;
                    subdiag[hi] = 0.0;
                    break;
                }
                sin_r = off_s / hyp;
                cos_r = shift / hyp;
                shift = diag[idx + 1] - bulge;
                let step = (diag[idx] - shift) * sin_r + 2.0 * cos_r * off_c;
                bulge = sin_r * step;
                diag[idx + 1] = shift + bulge;
                shift = cos_r * step - off_c;

                // Rotate contiguous columns `idx` and `idx + 1` of `z_col`.
                let (left, right) = z_col.split_at_mut((idx + 1) * dim);
                let col_i = &mut left[idx * dim..(idx + 1) * dim];
                let col_ip1 = &mut right[..dim];
                for (zi, zip1) in col_i.iter_mut().zip(col_ip1.iter_mut()) {
                    let old_ip1 = *zip1;
                    let old_i = *zi;
                    *zip1 = sin_r * old_i + cos_r * old_ip1;
                    *zi = cos_r * old_i - sin_r * old_ip1;
                }
            }
            diag[lo] -= bulge;
            subdiag[lo] = shift;
            subdiag[hi] = 0.0;
            if !diag[lo].is_finite() {
                return false;
            }
        }
    }
    true
}

/// Solves exact GNM spectral mechanics (`[msf, fast_stiffness, mean_reff]`) for a single connected
/// component of `16 <= n_c <= 384` residues, writing results directly into `gnm_out`.
#[expect(
    clippy::cast_possible_truncation,
    reason = "GNM MSF, Kirchhoff stiffness, and effective resistance are bounded non-negative f64 values"
)]
fn solve_gnm_single_component(
    comp_orig_indices: &[usize],
    ca_coords: &[[f64; 3]],
    gnm_out: &mut [u16],
) -> bool {
    let n = comp_orig_indices.len();
    let cutoff_sq = GNM_CONTACT_CUTOFF_A * GNM_CONTACT_CUTOFF_A;
    let mut gamma = vec![0.0f64; n * n];
    let mut deg = vec![0.0f64; n];
    let mut nbr12_offsets = Vec::with_capacity(n + 1);
    let mut nbr12_dst: Vec<usize> = Vec::with_capacity(n * 24);

    for a in 0..n {
        nbr12_offsets.push(nbr12_dst.len());
        let orig_a = comp_orig_indices[a];
        let pa = ca_coords[orig_a];
        for b in 0..n {
            if a == b {
                continue;
            }
            let orig_b = comp_orig_indices[b];
            let pb = ca_coords[orig_b];
            let dx = pa[0] - pb[0];
            let dy = pa[1] - pb[1];
            let dz = pa[2] - pb[2];
            let d2 = dx * dx + dy * dy + dz * dz;
            let mut w = 0.0f64;
            if d2 <= cutoff_sq && d2 > 1e-12 {
                w += (-d2 / GNM_SIGMA_SQ).exp();
                nbr12_dst.push(b);
            }
            if orig_a.abs_diff(orig_b) == 1 {
                w += GNM_SEQ_BOND_WEIGHT;
            }
            if w > 0.0 {
                gamma[a * n + b] = -w;
                deg[a] += w;
            }
        }
        gamma[a * n + a] = deg[a];
    }
    nbr12_offsets.push(nbr12_dst.len());

    let (mut evals, mut subdiag) = householder_tridiagonalize(&mut gamma, n);
    // Transpose orthogonal Q in-place to column-major so `implicit_ql_tridiagonal` rotates contiguous slices.
    for r in 0..n {
        for c in (r + 1)..n {
            gamma.swap(r * n + c, c * n + r);
        }
    }
    if !implicit_ql_tridiagonal(&mut evals, &mut subdiag, &mut gamma, n) {
        return false;
    }

    // Identify single smallest eigenvalue (zero mode lambda_0 of this connected component) to drop.
    let zero_mode_idx = evals
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(idx, _)| idx);

    let mut g_diag = vec![0.0f64; n];
    let mut sum_gij = vec![0.0f64; n];
    let mut nz_modes = 0usize;
    for (k, &lam) in evals.iter().enumerate() {
        if k == zero_mode_idx || !lam.is_finite() || lam <= GNM_ZERO_EIG_TOL {
            continue;
        }
        nz_modes += 1;
        let inv_lam = 1.0 / lam;
        let v = &gamma[k * n..(k + 1) * n];
        for a in 0..n {
            let va = v[a];
            let scaled_va = inv_lam * va;
            g_diag[a] += scaled_va * va;
            let s = nbr12_offsets[a];
            let e = nbr12_offsets[a + 1];
            let mut sum_vb = 0.0f64;
            for &b in &nbr12_dst[s..e] {
                sum_vb += v[b];
            }
            sum_gij[a] += scaled_va * sum_vb;
        }
    }
    if nz_modes == 0 {
        return false;
    }

    for (a, &orig_idx) in comp_orig_indices.iter().enumerate() {
        let ga = g_diag[a].max(0.0);
        let msf = ga.ln_1p().clamp(0.0, 65_000.0) as f32;
        let fast_stiff = deg[a].clamp(0.0, 65_000.0) as f32;
        let s = nbr12_offsets[a];
        let e = nbr12_offsets[a + 1];
        let deg12 = e - s;
        let mean_reff = if deg12 > 0 {
            let mut sum_gb = 0.0f64;
            for &b in &nbr12_dst[s..e] {
                sum_gb += g_diag[b].max(0.0);
            }
            let num = ((deg12 as f64) * ga + sum_gb - 2.0 * sum_gij[a]).max(0.0);
            (num / (deg12 as f64)).clamp(0.0, 65_000.0) as f32
        } else {
            0.0f32
        };
        let dst = orig_idx * NUM_GNM_DYNAMICS_CHANNELS;
        gnm_out[dst] = f32_to_f16_bits(msf);
        gnm_out[dst + 1] = f32_to_f16_bits(fast_stiff);
        gnm_out[dst + 2] = f32_to_f16_bits(mean_reff);
    }
    true
}

/// Computes strictly sequence-free bounded pure-Rust GNM spectral mechanics (`[L, 3]` `f16`:
/// `[gnm_msf, gnm_fast_stiffness, gnm_mean_reff]`) with BFS connected-component decomposition
/// (`INV-V40-GNM-BOUNDED`):
/// - Isolated fragments with `n_c < 16` are masked cleanly to `0.0`.
/// - If ANY connected component exceeds `n_c > 384`, deterministically abstains
///   (`has_gnm_dynamics = false`, all zeros).
#[must_use]
pub fn compute_bounded_gnm_dynamics(
    coord_n_ca_c_o_f32: &[f32],
    coord_mask_u8: &[u8],
) -> GnmSpectrumSummary {
    let l = coord_mask_u8.len();
    let mut summary = GnmSpectrumSummary {
        gnm_dynamics_f16: vec![0u16; l * NUM_GNM_DYNAMICS_CHANNELS],
        has_gnm_dynamics: false,
        valid_components: 0,
        max_component_size: 0,
    };
    if l < GNM_MIN_COMPONENT_SIZE || coord_n_ca_c_o_f32.len() < l * BACKBONE_COORD_FLOATS {
        return summary;
    }

    let mut ca_coords = vec![[0.0f64; 3]; l];
    let mut valid_nodes: Vec<usize> = Vec::with_capacity(l);
    for (i, &m) in coord_mask_u8.iter().enumerate() {
        if m == 0 {
            continue;
        }
        let b = i * BACKBONE_COORD_FLOATS;
        let ca = [
            f64::from(coord_n_ca_c_o_f32[b + 3]),
            f64::from(coord_n_ca_c_o_f32[b + 4]),
            f64::from(coord_n_ca_c_o_f32[b + 5]),
        ];
        if ca.iter().all(|v| v.is_finite()) {
            ca_coords[i] = ca;
            valid_nodes.push(i);
        }
    }
    let n_valid = valid_nodes.len();
    if n_valid < GNM_MIN_COMPONENT_SIZE {
        return summary;
    }

    // BFS connected-component decomposition on Cα <= 12 A + valid sequential |i - j| == 1 edges.
    let cutoff_sq = GNM_CONTACT_CUTOFF_A * GNM_CONTACT_CUTOFF_A;
    let mut visited = vec![false; n_valid];
    let mut queue = std::collections::VecDeque::new();
    let mut components: Vec<Vec<usize>> = Vec::new();

    for start in 0..n_valid {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        queue.clear();
        queue.push_back(start);
        let mut comp = Vec::new();
        while let Some(u) = queue.pop_front() {
            let orig_u = valid_nodes[u];
            comp.push(orig_u);
            let pu = ca_coords[orig_u];
            for v in 0..n_valid {
                if visited[v] {
                    continue;
                }
                let orig_v = valid_nodes[v];
                let connected = if orig_u.abs_diff(orig_v) == 1 {
                    true
                } else {
                    let pv = ca_coords[orig_v];
                    let dx = pu[0] - pv[0];
                    let dy = pu[1] - pv[1];
                    let dz = pu[2] - pv[2];
                    let d2 = dx * dx + dy * dy + dz * dz;
                    d2 <= cutoff_sq && d2 > 1e-12
                };
                if connected {
                    visited[v] = true;
                    queue.push_back(v);
                }
            }
        }
        if comp.len() > summary.max_component_size {
            summary.max_component_size = comp.len();
        }
        // Deterministic abstention whenever ANY component exceeds 384 residues (`INV-V40-GNM-BOUNDED`).
        if comp.len() > GNM_MAX_COMPONENT_SIZE {
            return summary;
        }
        if comp.len() >= GNM_MIN_COMPONENT_SIZE {
            comp.sort_unstable();
            components.push(comp);
        }
    }

    if components.is_empty() {
        return summary;
    }

    for comp in &components {
        if !solve_gnm_single_component(comp, &ca_coords, &mut summary.gnm_dynamics_f16) {
            summary.gnm_dynamics_f16.fill(0);
            summary.has_gnm_dynamics = false;
            summary.valid_components = 0;
            return summary;
        }
        summary.valid_components += 1;
    }
    summary.has_gnm_dynamics = true;
    summary
}

// Wimley-White whole-residue octanol-water hydrophobicity (`-DeltaG_woct`, kcal/mol, A..Y order).
const WW_HYDRO: [f64; NUM_AA_CHANNELS] = [
    -0.50, 0.02, -3.64, -3.63, 1.71, -1.15, -2.33, 1.12, -2.80, 1.25, 0.67, -0.85, -0.14, -0.77,
    -1.81, -0.46, -0.25, 0.46, 2.09, 0.71,
];

// Zamyatnin (1972) amino acid residue volumes (A^3, A..Y order).
const VOL_AA: [f64; NUM_AA_CHANNELS] = [
    88.6, 108.5, 111.1, 138.4, 189.9, 60.1, 153.2, 166.7, 168.6, 166.7, 162.9, 114.1, 112.7, 143.8,
    173.4, 89.0, 116.1, 140.0, 227.8, 193.6,
];

// Pace & Scholtz (1998) alpha-helix propensity penalty (kcal/mol, A..Y order).
const HELIX_PENALTY: [f64; NUM_AA_CHANNELS] = [
    0.00, 0.68, 0.69, 0.40, 0.54, 1.00, 0.61, 0.41, 0.26, 0.21, 0.24, 0.65, 3.16, 0.39, 0.21, 0.50,
    0.66, 0.61, 0.49, 0.53,
];

// Kim & Berg (1993) / Minor & Kim beta-sheet propensity penalty (kcal/mol, A..Y order).
const SHEET_PENALTY: [f64; NUM_AA_CHANNELS] = [
    0.80, 0.48, 1.38, 0.99, 0.14, 1.80, 0.82, 0.00, 0.73, 0.49, 0.28, 0.92, 3.00, 0.77, 0.55, 0.30,
    0.17, 0.18, 0.46, 0.04,
];

/// Miyazawa & Jernigan (1996, *J. Mol. Biol.* 256:623–644, Table 3) symmetric `20×20` contact
/// energy matrix in canonical `ACDEFGHIKLMNPQRSTVWY` (`0..20`) order (`RT` units).
const MJ_MAT: [[f64; NUM_AA_CHANNELS]; NUM_AA_CHANNELS] = build_mj_matrix_canonical();

const fn build_mj_matrix_canonical() -> [[f64; NUM_AA_CHANNELS]; NUM_AA_CHANNELS] {
    // Original Table 3 order `CMFILVWYAGTSNQDEHRKP` mapped to alphabetical `ACDEFGHIKLMNPQRSTVWY`.
    const ORDER: [usize; 20] = [
        1, 10, 4, 7, 9, 17, 18, 19, 0, 5, 16, 15, 11, 13, 2, 3, 6, 14, 8, 12,
    ];
    const UPPER: [&[f64]; 20] = [
        &[
            -5.44, -4.99, -5.80, -5.50, -5.83, -4.96, -4.95, -4.16, -3.57, -3.16, -3.11, -2.86,
            -2.59, -2.85, -2.41, -2.27, -3.60, -2.57, -1.95, -3.07,
        ],
        &[
            -5.46, -6.56, -6.02, -6.41, -5.32, -5.55, -4.91, -3.94, -3.39, -3.51, -3.03, -2.95,
            -3.30, -2.57, -2.89, -3.98, -3.12, -2.48, -3.45,
        ],
        &[
            -7.26, -6.84, -7.28, -6.29, -6.16, -5.66, -4.81, -4.13, -4.28, -4.02, -3.75, -4.10,
            -3.48, -3.56, -4.77, -3.98, -3.36, -4.25,
        ],
        &[
            -6.54, -7.04, -6.05, -5.78, -5.25, -4.58, -3.78, -4.03, -3.52, -3.24, -3.67, -3.17,
            -3.27, -4.14, -3.63, -3.01, -3.76,
        ],
        &[
            -7.37, -6.48, -6.14, -5.67, -4.91, -4.16, -4.34, -3.92, -3.74, -4.04, -3.40, -3.59,
            -4.54, -4.03, -3.37, -4.20,
        ],
        &[
            -5.52, -5.18, -4.62, -4.04, -3.38, -3.46, -3.05, -2.83, -3.07, -2.48, -2.67, -3.58,
            -3.07, -2.49, -3.32,
        ],
        &[
            -5.06, -4.66, -3.82, -3.42, -3.22, -2.99, -3.07, -3.11, -2.84, -2.99, -3.98, -3.41,
            -2.69, -3.73,
        ],
        &[
            -4.17, -3.36, -3.01, -3.01, -2.78, -2.76, -2.97, -2.76, -2.79, -3.52, -3.16, -2.60,
            -3.19,
        ],
        &[
            -2.72, -2.31, -2.32, -2.01, -1.84, -1.89, -1.70, -1.51, -2.41, -1.83, -1.31, -2.03,
        ],
        &[
            -2.24, -2.08, -1.82, -1.74, -1.66, -1.59, -1.22, -2.15, -1.72, -1.15, -1.87,
        ],
        &[
            -2.12, -1.96, -1.88, -1.90, -1.80, -1.74, -2.42, -1.90, -1.31, -1.90,
        ],
        &[
            -1.67, -1.58, -1.49, -1.63, -1.48, -2.11, -1.62, -1.05, -1.57,
        ],
        &[-1.68, -1.71, -1.68, -1.51, -2.08, -1.64, -1.21, -1.53],
        &[-1.54, -1.46, -1.42, -1.98, -1.80, -1.29, -1.73],
        &[-1.21, -1.02, -2.32, -2.29, -1.68, -1.33],
        &[-0.91, -2.15, -2.27, -1.80, -1.26],
        &[-3.05, -2.16, -1.35, -2.25],
        &[-1.55, -0.59, -1.70],
        &[-0.12, -0.97],
        &[-1.75],
    ];
    let mut mat = [[0.0f64; 20]; 20];
    let mut i = 0usize;
    while i < 20 {
        let ai = ORDER[i];
        let row = UPPER[i];
        let mut off = 0usize;
        while off < row.len() {
            let aj = ORDER[i + off];
            let v = row[off];
            mat[ai][aj] = v;
            mat[aj][ai] = v;
            off += 1;
        }
        i += 1;
    }
    mat
}

#[inline]
fn cross_f64(u: [f64; 3], v: [f64; 3]) -> [f64; 3] {
    [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ]
}

#[inline]
fn dot3_f64(u: [f64; 3], v: [f64; 3]) -> f64 {
    u[0] * v[0] + u[1] * v[1] + u[2] * v[2]
}

#[inline]
fn sub3_f64(u: [f64; 3], v: [f64; 3]) -> [f64; 3] {
    [u[0] - v[0], u[1] - v[1], u[2] - v[2]]
}

#[inline]
fn norm3_f64(u: [f64; 3]) -> f64 {
    dot3_f64(u, u).sqrt()
}

fn backbone_phi_deg(coord_n_ca_c_o_f32: &[f32], coord_mask_u8: &[u8], i: usize) -> Option<f64> {
    if i == 0 || coord_mask_u8[i - 1] == 0 || coord_mask_u8[i] == 0 {
        return None;
    }
    let bp = (i - 1) * BACKBONE_COORD_FLOATS;
    let bi = i * BACKBONE_COORD_FLOATS;
    let c_prev = [
        f64::from(coord_n_ca_c_o_f32[bp + 6]),
        f64::from(coord_n_ca_c_o_f32[bp + 7]),
        f64::from(coord_n_ca_c_o_f32[bp + 8]),
    ];
    let n_i = [
        f64::from(coord_n_ca_c_o_f32[bi]),
        f64::from(coord_n_ca_c_o_f32[bi + 1]),
        f64::from(coord_n_ca_c_o_f32[bi + 2]),
    ];
    if norm3_f64(sub3_f64(n_i, c_prev)) >= 2.5 {
        return None;
    }
    let ca_i = [
        f64::from(coord_n_ca_c_o_f32[bi + 3]),
        f64::from(coord_n_ca_c_o_f32[bi + 4]),
        f64::from(coord_n_ca_c_o_f32[bi + 5]),
    ];
    let c_i = [
        f64::from(coord_n_ca_c_o_f32[bi + 6]),
        f64::from(coord_n_ca_c_o_f32[bi + 7]),
        f64::from(coord_n_ca_c_o_f32[bi + 8]),
    ];
    let b0 = sub3_f64(c_prev, n_i);
    let b1_raw = sub3_f64(ca_i, n_i);
    let b2 = sub3_f64(c_i, ca_i);
    let n1 = norm3_f64(b1_raw);
    if !n1.is_finite() || n1 < 1e-6 {
        return None;
    }
    let b1 = [b1_raw[0] / n1, b1_raw[1] / n1, b1_raw[2] / n1];
    let b0_dot = dot3_f64(b0, b1);
    let b2_dot = dot3_f64(b2, b1);
    let proj_v = [
        b0[0] - b0_dot * b1[0],
        b0[1] - b0_dot * b1[1],
        b0[2] - b0_dot * b1[2],
    ];
    let proj_w = [
        b2[0] - b2_dot * b1[0],
        b2[1] - b2_dot * b1[1],
        b2[2] - b2_dot * b1[2],
    ];
    let cos_phi = dot3_f64(proj_v, proj_w);
    let sin_phi = dot3_f64(cross_f64(b1, proj_v), proj_w);
    let deg = sin_phi.atan2(cos_phi).to_degrees();
    deg.is_finite().then_some(deg)
}

struct PhysDdgNeighborhood {
    valid_idx: Vec<usize>,
    wt_idx: Vec<usize>,
    cv12: Vec<f64>,
    nbr_aa_counts: Vec<[u32; NUM_AA_CHANNELS]>,
}

fn build_phys_ddg_neighborhood(
    anchor_seq: &[Residue],
    coord_n_ca_c_o_f32: &[f32],
    coord_mask_u8: &[u8],
) -> PhysDdgNeighborhood {
    let l = anchor_seq.len();
    let mut valid_idx: Vec<usize> = Vec::with_capacity(l);
    let mut ca = vec![[0.0f64; 3]; l];
    let mut cb_eff = vec![[0.0f64; 3]; l];
    let mut wt_idx = vec![0usize; l];

    for i in 0..l {
        let aa = anchor_seq[i].as_usize();
        wt_idx[i] = aa.min(19);
        if coord_mask_u8[i] == 0 || aa >= NUM_AA_CHANNELS {
            continue;
        }
        let b = i * BACKBONE_COORD_FLOATS;
        let n_p = [
            f64::from(coord_n_ca_c_o_f32[b]),
            f64::from(coord_n_ca_c_o_f32[b + 1]),
            f64::from(coord_n_ca_c_o_f32[b + 2]),
        ];
        let ca_p = [
            f64::from(coord_n_ca_c_o_f32[b + 3]),
            f64::from(coord_n_ca_c_o_f32[b + 4]),
            f64::from(coord_n_ca_c_o_f32[b + 5]),
        ];
        let c_p = [
            f64::from(coord_n_ca_c_o_f32[b + 6]),
            f64::from(coord_n_ca_c_o_f32[b + 7]),
            f64::from(coord_n_ca_c_o_f32[b + 8]),
        ];
        if !ca_p.iter().all(|v| v.is_finite()) {
            continue;
        }
        ca[i] = ca_p;
        cb_eff[i] = if aa == 5 {
            ca_p
        } else {
            let bv = sub3_f64(ca_p, n_p);
            let cv = sub3_f64(c_p, ca_p);
            let av = cross_f64(bv, cv);
            [
                -0.582_734_31 * av[0] + 0.568_028_27 * bv[0] - 0.540_674_66 * cv[0] + ca_p[0],
                -0.582_734_31 * av[1] + 0.568_028_27 * bv[1] - 0.540_674_66 * cv[1] + ca_p[1],
                -0.582_734_31 * av[2] + 0.568_028_27 * bv[2] - 0.540_674_66 * cv[2] + ca_p[2],
            ]
        };
        valid_idx.push(i);
    }

    let mut cv12 = vec![0.0f64; l];
    let mut nbr_aa_counts = vec![[0u32; NUM_AA_CHANNELS]; l];
    if valid_idx.len() < 2 {
        return PhysDdgNeighborhood {
            valid_idx,
            wt_idx,
            cv12,
            nbr_aa_counts,
        };
    }

    for &i in &valid_idx {
        let ca_i = ca[i];
        let cb_i = cb_eff[i];
        let mut sum_u = [0.0f64; 3];
        let mut deg12 = 0u32;
        for &j in &valid_idx {
            if i == j {
                continue;
            }
            let diff_ca = sub3_f64(ca_i, ca[j]);
            let d2_ca = dot3_f64(diff_ca, diff_ca);
            if d2_ca <= 144.0 && d2_ca > 1e-12 {
                let inv_d = 1.0 / d2_ca.sqrt();
                sum_u[0] += diff_ca[0] * inv_d;
                sum_u[1] += diff_ca[1] * inv_d;
                sum_u[2] += diff_ca[2] * inv_d;
                deg12 += 1;
            }
            if i.abs_diff(j) >= 2 {
                let diff_cb = sub3_f64(cb_i, cb_eff[j]);
                if dot3_f64(diff_cb, diff_cb) <= 64.0 {
                    nbr_aa_counts[i][wt_idx[j]] += 1;
                }
            }
        }
        if deg12 > 0 {
            let inv_deg = 1.0 / f64::from(deg12);
            let mean_u = [sum_u[0] * inv_deg, sum_u[1] * inv_deg, sum_u[2] * inv_deg];
            cv12[i] = (1.0 - norm3_f64(mean_u)).clamp(0.0, 1.0);
        }
    }

    PhysDdgNeighborhood {
        valid_idx,
        wt_idx,
        cv12,
        nbr_aa_counts,
    }
}

/// Computes pure-physics side-chain `ΔΔG` (`[L * 20]` `f16` bits; `0` ML weights):
/// `0.6 * MJ(<8A Cβ) + Wimley-White solvation + steric clash/cavity + 0.7 * DSSP/Gly backbone strain`
/// (`INV-V40-SHARD-V4-2`). Higher = fitter / more stabilizing; exact `0.0` at WT and unmodeled sites.
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Composite physical ddG is clamped to [-50.0, 50.0] before casting to f32/f16"
)]
pub fn compute_pure_physics_ddg_f16(
    anchor_seq: &[Residue],
    coord_n_ca_c_o_f32: &[f32],
    coord_mask_u8: &[u8],
    hse_up_down_f16: &[u16],
    dssp_3di_u8: &[u8],
) -> (Vec<u16>, bool) {
    let l = anchor_seq.len();
    let mut out = vec![0u16; l * NUM_AA_CHANNELS];
    if l < 2 || coord_mask_u8.len() != l || coord_n_ca_c_o_f32.len() < l * BACKBONE_COORD_FLOATS {
        return (out, false);
    }

    let nb = build_phys_ddg_neighborhood(anchor_seq, coord_n_ca_c_o_f32, coord_mask_u8);
    if nb.valid_idx.len() < 2 {
        return (out, false);
    }

    let has_hse = hse_up_down_f16.len() >= l * NUM_HSE_CHANNELS;
    let has_dssp = dssp_3di_u8.len() == l;

    for &i in &nb.valid_idx {
        let wt = nb.wt_idx[i];
        let burial = if has_hse {
            let hse_up =
                f64::from(f16_bits_to_f32(hse_up_down_f16[i * NUM_HSE_CHANNELS])).clamp(0.0, 1.0);
            f64::midpoint(hse_up, nb.cv12[i])
        } else {
            nb.cv12[i]
        };
        let b_centered = burial - 0.30;
        let b2 = burial * burial;
        let dssp_2bit = if has_dssp { dssp_3di_u8[i] & 0x03 } else { 0 };
        let pos_phi_gly = wt == 5
            && backbone_phi_deg(coord_n_ca_c_o_f32, coord_mask_u8, i)
                .is_some_and(|phi| phi > 15.0 && phi < 165.0);

        let mut e_mj = [0.0f64; NUM_AA_CHANNELS];
        for (a, slot) in e_mj.iter_mut().enumerate() {
            let mut acc = 0.0f64;
            for (b, &cnt) in nb.nbr_aa_counts[i].iter().enumerate() {
                if cnt > 0 {
                    acc += f64::from(cnt) * MJ_MAT[a][b];
                }
            }
            *slot = acc;
        }
        let e_mj_wt = e_mj[wt];

        let base = i * NUM_AA_CHANNELS;
        for a in 0..NUM_AA_CHANNELS {
            if a == wt {
                out[base + a] = 0;
                continue;
            }
            let ddg_solv = b_centered * (WW_HYDRO[a] - WW_HYDRO[wt]);
            let dvol = (VOL_AA[a] - VOL_AA[wt]) / 100.0;
            let ddg_steric = if dvol > 0.0 {
                -2.5 * b2 * dvol
            } else {
                -1.2 * b2 * (-dvol)
            };
            let mut ddg_bb = match dssp_2bit {
                1 => -(HELIX_PENALTY[a] - HELIX_PENALTY[wt]),
                2 => -(SHEET_PENALTY[a] - SHEET_PENALTY[wt]),
                _ => 0.0,
            };
            if pos_phi_gly {
                ddg_bb -= 2.5;
            }
            let ddg_mj = -(e_mj[a] - e_mj_wt);
            let comp =
                (0.6 * ddg_mj + ddg_solv + ddg_steric + 0.7 * ddg_bb).clamp(-50.0, 50.0) as f32;
            out[base + a] = f32_to_f16_bits(comp);
        }
    }

    (out, true)
}
