//! Pure-Rust Bounded Gaussian Network Model (GNM) Spectral Mechanics (`INV-V40-GNM-BOUNDED`) and
//! Pure-Physics Side-Chain `ΔΔG` Proxy (`MJ + Rose Globular Transfer + Steric + Backbone Strain`)
//! (`pvault_core::biophysics::pvvep::struct_physics`, `INV-V50-WTFREE-2`, `INV-W1-PHYS-UNITS-1`).
//!
//! Single source of truth hoisted from `pvault-vep-train::struct_aux` and shared identically
//! across `PVVSHD04` training shard generation and live `PVVEP07` (`Struct3dTowerV3`) inference
//! with `#![forbid(unsafe_code)]`, zero extra crate dependencies, and compile-time typed physical
//! energy units (`RtUnits` vs. `KcalPerMol`).

use super::types::{NUM_AA_CHANNELS, f16_bits_to_f32, f32_to_f16_bits};
use crate::types::Residue;
use core::ops::{Add, Neg, Sub};

/// Number of backbone coordinate floats per residue (`N, CA, C, O × 3`).
const BACKBONE_COORD_FLOATS: usize = 12;
/// Number of normalized HSE channels per residue (`[hse_up, hse_down]`).
const NUM_HSE_CHANNELS: usize = 2;

/// Thermal energy conversion constant $RT$ at $T = 300\,\text{K}$ in $\text{kcal/mol}$
/// ($R = 1.9872042586 \times 10^{-3}\,\text{kcal}\cdot\text{mol}^{-1}\cdot\text{K}^{-1} \times 300\,\text{K} \approx 0.59616\,\text{kcal/mol}$;
/// `INV-W1-PHYS-UNITS-1`).
pub const RT_300K_KCAL_PER_MOL: f64 = 0.596_16;

/// Zero-cost domain unit newtype for dimensionless thermal energy units ($RT$), preventing raw
/// mixing with [`KcalPerMol`] (`INV-W1-PHYS-UNITS-1`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, PartialOrd)]
pub struct RtUnits(pub f64);

impl RtUnits {
    /// Converts thermal energy units ($RT$) to $\text{kcal/mol}$ at $T = 300\,\text{K}$.
    #[inline]
    #[must_use]
    pub const fn to_kcal_per_mol(self) -> KcalPerMol {
        KcalPerMol(self.0 * RT_300K_KCAL_PER_MOL)
    }
}

impl Add for RtUnits {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self(self.0 + rhs.0)
    }
}

impl Sub for RtUnits {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self(self.0 - rhs.0)
    }
}

impl Neg for RtUnits {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        Self(-self.0)
    }
}

/// Zero-cost domain unit newtype for thermodynamic free energies in $\text{kcal/mol}$, preventing
/// raw mixing with [`RtUnits`] (`INV-W1-PHYS-UNITS-1`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, PartialOrd)]
pub struct KcalPerMol(pub f64);

impl KcalPerMol {
    /// Scales a free energy in $\text{kcal/mol}$ by a dimensionless factor.
    #[inline]
    #[must_use]
    pub const fn scale(self, factor: f64) -> Self {
        Self(self.0 * factor)
    }
}

impl Add for KcalPerMol {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self(self.0 + rhs.0)
    }
}

impl Sub for KcalPerMol {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self(self.0 - rhs.0)
    }
}

impl Neg for KcalPerMol {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        Self(-self.0)
    }
}

/// Number of bounded GNM spectral dynamics channels per residue (`[gnm_msf, gnm_fast_stiffness, gnm_mean_reff]`).
pub const NUM_GNM_DYNAMICS_CHANNELS: usize = 3;

/// Minimum connected-component size evaluated in bounded pure-Rust GNM (`n_c < 16` masked to `0.0`).
pub const GNM_MIN_COMPONENT_SIZE: usize = 16;
/// Maximum connected-component size solved in bounded pure-Rust GNM (`n_c > 384` abstains cleanly).
pub const GNM_MAX_COMPONENT_SIZE: usize = 384;
const GNM_CONTACT_CUTOFF_A: f64 = 12.0;
const GNM_CONTACT_CUTOFF_SQ: f64 = GNM_CONTACT_CUTOFF_A * GNM_CONTACT_CUTOFF_A;
/// Maximum squared `Cα–Cα` distance (`4.5 Å^2 = 20.25 Å^2`) for a valid sequential `(i, i + 1)`
/// peptide-bond spring in both GNM BFS and Kirchhoff Laplacian assembly (`INV-W1-PHYS-UNITS-1`).
const GNM_SEQ_PEPTIDE_MAX_CA_DIST_SQ: f64 = 20.25;
const GNM_MIN_DIST_SQ: f64 = 1e-12;
const GNM_SIGMA_SQ: f64 = 49.0;
const GNM_SEQ_BOND_WEIGHT: f64 = 4.0;
const GNM_ZERO_EIG_TOL: f64 = 1e-6;
const GNM_MAX_QL_ITERS: usize = 40;

/// Canonical GNM edge classification shared identically by BFS connected-component discovery and
/// [`build_gnm_laplacian`] (`INV-W1-PHYS-UNITS-1`).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
struct GnmPairEdge {
    within_contact_cutoff: bool,
    has_seq_bond: bool,
    weight: f64,
}

impl GnmPairEdge {
    #[inline]
    fn is_connected(self) -> bool {
        self.weight > 0.0
    }
}

/// Canonical GNM adjacency & spring-weight predicate gating sequential `(i, i + 1)` peptide springs
/// on `coord_mask[i] != 0 && coord_mask[j] != 0`, finite coordinates, and `dist_sq <= 20.25`
/// (`<= 4.5 Å`; `INV-W1-PHYS-UNITS-1`).
#[inline]
fn gnm_pair_edge(
    orig_a: usize,
    orig_b: usize,
    ca_coords: &[[f64; 3]],
    coord_mask_u8: &[u8],
) -> GnmPairEdge {
    if orig_a == orig_b
        || coord_mask_u8.get(orig_a).copied().unwrap_or(0) == 0
        || coord_mask_u8.get(orig_b).copied().unwrap_or(0) == 0
    {
        return GnmPairEdge::default();
    }
    let pa = ca_coords[orig_a];
    let pb = ca_coords[orig_b];
    if !pa.iter().all(|v| v.is_finite()) || !pb.iter().all(|v| v.is_finite()) {
        return GnmPairEdge::default();
    }
    let dx = pa[0] - pb[0];
    let dy = pa[1] - pb[1];
    let dz = pa[2] - pb[2];
    let d2 = dx * dx + dy * dy + dz * dz;
    if !d2.is_finite() {
        return GnmPairEdge::default();
    }
    let within_contact_cutoff = d2 <= GNM_CONTACT_CUTOFF_SQ && d2 > GNM_MIN_DIST_SQ;
    let has_seq_bond = orig_a.abs_diff(orig_b) == 1 && d2 <= GNM_SEQ_PEPTIDE_MAX_CA_DIST_SQ;
    let mut weight = 0.0f64;
    if within_contact_cutoff {
        weight += (-d2 / GNM_SIGMA_SQ).exp();
    }
    if has_seq_bond {
        weight += GNM_SEQ_BOND_WEIGHT;
    }
    GnmPairEdge {
        within_contact_cutoff,
        has_seq_bond,
        weight,
    }
}

/// Assembled Kirchhoff Laplacian and `<= 12 Å` contact CSR for one GNM connected component.
struct GnmLaplacian {
    gamma: Vec<f64>,
    deg: Vec<f64>,
    nbr12_offsets: Vec<usize>,
    nbr12_dst: Vec<usize>,
}

/// Builds the symmetric Kirchhoff Laplacian `Gamma` over `comp_orig_indices` using the single
/// canonical [`gnm_pair_edge`] adjacency predicate (`INV-W1-PHYS-UNITS-1`).
fn build_gnm_laplacian(
    comp_orig_indices: &[usize],
    ca_coords: &[[f64; 3]],
    coord_mask_u8: &[u8],
) -> GnmLaplacian {
    let n = comp_orig_indices.len();
    let mut gamma = vec![0.0f64; n * n];
    let mut deg = vec![0.0f64; n];
    let mut nbr12_offsets = Vec::with_capacity(n + 1);
    let mut nbr12_dst: Vec<usize> = Vec::with_capacity(n * 24);

    for (a, &orig_a) in comp_orig_indices.iter().enumerate() {
        nbr12_offsets.push(nbr12_dst.len());
        for (b, &orig_b) in comp_orig_indices.iter().enumerate() {
            if a == b {
                continue;
            }
            let edge = gnm_pair_edge(orig_a, orig_b, ca_coords, coord_mask_u8);
            if edge.within_contact_cutoff {
                nbr12_dst.push(b);
            }
            if edge.is_connected() {
                gamma[a * n + b] = -edge.weight;
                deg[a] += edge.weight;
            }
        }
        gamma[a * n + a] = deg[a];
    }
    nbr12_offsets.push(nbr12_dst.len());

    GnmLaplacian {
        gamma,
        deg,
        nbr12_offsets,
        nbr12_dst,
    }
}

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
    coord_mask_u8: &[u8],
    gnm_out: &mut [u16],
) -> bool {
    let n = comp_orig_indices.len();
    let GnmLaplacian {
        mut gamma,
        deg,
        nbr12_offsets,
        nbr12_dst,
    } = build_gnm_laplacian(comp_orig_indices, ca_coords, coord_mask_u8);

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

    // BFS connected-component decomposition using the exact same `gnm_pair_edge` predicate as
    // `build_gnm_laplacian` (Cα <= 12 Å contacts + sequential peptide springs gated on <= 4.5 Å).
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
            for v in 0..n_valid {
                if visited[v] {
                    continue;
                }
                let orig_v = valid_nodes[v];
                if gnm_pair_edge(orig_u, orig_v, &ca_coords, coord_mask_u8).is_connected() {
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
        if !solve_gnm_single_component(
            comp,
            &ca_coords,
            coord_mask_u8,
            &mut summary.gnm_dynamics_f16,
        ) {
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

/// Experimentally grounded globular water-to-core transfer free energy in `kcal/mol` at `300 K`
/// (`A..Y` canonical order; higher = more favorable in buried globular core; `INV-W1-PHYS-UNITS-1`).
///
/// Derived directly from Rose, Geselowitz, Lesser, Lee, & Zehfus (1985), *Science* 229(4716):834–838,
/// Table 2 mean fractional area burial `f_buried` across soluble globular proteins via exact
/// Boltzmann transfer free energy `RT_300K * ln(f / (1 - f))`
/// (`f = [0.74, 0.91, 0.62, 0.62, 0.88, 0.72, 0.78, 0.88, 0.52, 0.85, 0.85, 0.63, 0.64, 0.62, 0.64, 0.66, 0.70, 0.86, 0.85, 0.76]`).
const GLOBULAR_TRANSFER_DG: [KcalPerMol; NUM_AA_CHANNELS] = [
    KcalPerMol(0.623_565), // A (f=0.74)
    KcalPerMol(1.379_297), // C (f=0.91)
    KcalPerMol(0.291_849), // D (f=0.62)
    KcalPerMol(0.291_849), // E (f=0.62)
    KcalPerMol(1.187_807), // F (f=0.88)
    KcalPerMol(0.563_050), // G (f=0.72)
    KcalPerMol(0.754_540), // H (f=0.78)
    KcalPerMol(1.187_807), // I (f=0.88)
    KcalPerMol(0.047_718), // K (f=0.52)
    KcalPerMol(1.034_100), // L (f=0.85)
    KcalPerMol(1.034_100), // M (f=0.85)
    KcalPerMol(0.317_286), // N (f=0.63)
    KcalPerMol(0.343_009), // P (f=0.64)
    KcalPerMol(0.291_849), // Q (f=0.62)
    KcalPerMol(0.343_009), // R (f=0.64)
    KcalPerMol(0.395_429), // S (f=0.66)
    KcalPerMol(0.505_125), // T (f=0.70)
    KcalPerMol(1.082_203), // V (f=0.86)
    KcalPerMol(1.034_100), // W (f=0.85)
    KcalPerMol(0.687_181), // Y (f=0.76)
];

// Zamyatnin (1972) amino acid residue volumes (A^3, A..Y order).
const VOL_AA: [f64; NUM_AA_CHANNELS] = [
    88.6, 108.5, 111.1, 138.4, 189.9, 60.1, 153.2, 166.7, 168.6, 166.7, 162.9, 114.1, 112.7, 143.8,
    173.4, 89.0, 116.1, 140.0, 227.8, 193.6,
];

// Pace & Scholtz (1998) alpha-helix propensity penalty (kcal/mol, A..Y order).
const HELIX_PENALTY: [KcalPerMol; NUM_AA_CHANNELS] = [
    KcalPerMol(0.00),
    KcalPerMol(0.68),
    KcalPerMol(0.69),
    KcalPerMol(0.40),
    KcalPerMol(0.54),
    KcalPerMol(1.00),
    KcalPerMol(0.61),
    KcalPerMol(0.41),
    KcalPerMol(0.26),
    KcalPerMol(0.21),
    KcalPerMol(0.24),
    KcalPerMol(0.65),
    KcalPerMol(3.16),
    KcalPerMol(0.39),
    KcalPerMol(0.21),
    KcalPerMol(0.50),
    KcalPerMol(0.66),
    KcalPerMol(0.61),
    KcalPerMol(0.49),
    KcalPerMol(0.53),
];

// Kim & Berg (1993) / Minor & Kim (1994) beta-sheet propensity penalty (kcal/mol, A..Y order).
const SHEET_PENALTY: [KcalPerMol; NUM_AA_CHANNELS] = [
    KcalPerMol(0.80),
    KcalPerMol(0.48),
    KcalPerMol(1.38),
    KcalPerMol(0.99),
    KcalPerMol(0.14),
    KcalPerMol(1.80),
    KcalPerMol(0.82),
    KcalPerMol(0.00),
    KcalPerMol(0.73),
    KcalPerMol(0.49),
    KcalPerMol(0.28),
    KcalPerMol(0.92),
    KcalPerMol(3.00),
    KcalPerMol(0.77),
    KcalPerMol(0.55),
    KcalPerMol(0.30),
    KcalPerMol(0.17),
    KcalPerMol(0.18),
    KcalPerMol(0.46),
    KcalPerMol(0.04),
];

/// Miyazawa & Jernigan (1996, *J. Mol. Biol.* 256:623–644, Table 3) symmetric `20×20` contact
/// energy matrix in canonical `ACDEFGHIKLMNPQRSTVWY` (`0..20`) order, typed in [`RtUnits`].
const MJ_MAT: [[RtUnits; NUM_AA_CHANNELS]; NUM_AA_CHANNELS] = build_mj_matrix_canonical();

const fn build_mj_matrix_canonical() -> [[RtUnits; NUM_AA_CHANNELS]; NUM_AA_CHANNELS] {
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
    let mut mat = [[RtUnits(0.0); 20]; 20];
    let mut i = 0usize;
    while i < 20 {
        let ai = ORDER[i];
        let row = UPPER[i];
        let mut off = 0usize;
        while off < row.len() {
            let aj = ORDER[i + off];
            let v = RtUnits(row[off]);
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

/// Computes pure-physics side-chain `ΔΔG` (`[L * 20]` `f16` bits in `kcal/mol`; `0` ML weights):
/// `RT * MJ(<8A Cβ) + Rose globular water-to-core transfer + steric clash/cavity + 0.7 * DSSP/Gly backbone strain`
/// (`INV-V40-SHARD-V4-2`, `INV-W1-PHYS-UNITS-1`). Higher = fitter / more stabilizing; exact `0.0` at WT and unmodeled sites.
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Composite physical ddG in kcal/mol is clamped to [-50.0, 50.0] before casting to f32/f16"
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

        let mut e_mj = [RtUnits(0.0); NUM_AA_CHANNELS];
        for (a, slot) in e_mj.iter_mut().enumerate() {
            let mut acc = 0.0f64;
            for (b, &cnt) in nb.nbr_aa_counts[i].iter().enumerate() {
                if cnt > 0 {
                    acc += f64::from(cnt) * MJ_MAT[a][b].0;
                }
            }
            *slot = RtUnits(acc);
        }
        let e_mj_wt = e_mj[wt];

        let base = i * NUM_AA_CHANNELS;
        for a in 0..NUM_AA_CHANNELS {
            if a == wt {
                out[base + a] = 0;
                continue;
            }
            let ddg_mj: KcalPerMol = (-(e_mj[a] - e_mj_wt)).to_kcal_per_mol();
            let ddg_solv: KcalPerMol =
                (GLOBULAR_TRANSFER_DG[a] - GLOBULAR_TRANSFER_DG[wt]).scale(b_centered);
            let dvol = (VOL_AA[a] - VOL_AA[wt]) / 100.0;
            let ddg_steric = KcalPerMol(if dvol > 0.0 {
                -2.5 * b2 * dvol
            } else {
                -1.2 * b2 * (-dvol)
            });
            let mut ddg_bb = match dssp_2bit {
                1 => -(HELIX_PENALTY[a] - HELIX_PENALTY[wt]),
                2 => -(SHEET_PENALTY[a] - SHEET_PENALTY[wt]),
                _ => KcalPerMol(0.0),
            };
            if pos_phi_gly {
                ddg_bb = ddg_bb - KcalPerMol(2.5);
            }
            let total_kcal: KcalPerMol = ddg_mj + ddg_solv + ddg_steric + ddg_bb.scale(0.7);
            let comp = total_kcal.0.clamp(-50.0, 50.0) as f32;
            out[base + a] = f32_to_f16_bits(comp);
        }
    }

    (out, true)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_helical_coords(l: usize, shift_after: Option<(usize, f32)>) -> Vec<f32> {
        let mut coords = vec![0.0f32; l * BACKBONE_COORD_FLOATS];
        for i in 0..l {
            let t = i as f32;
            let b = i * BACKBONE_COORD_FLOATS;
            let x_shift = shift_after.map_or(0.0, |(cut, dx)| if i >= cut { dx } else { 0.0 });
            coords[b + 3] = 2.3 * (t * 1.745).cos() + x_shift;
            coords[b + 4] = 2.3 * (t * 1.745).sin();
            coords[b + 5] = 1.5 * t;
        }
        coords
    }

    #[test]
    fn gnm_chain_break_over_12a_splits_bfs_and_zeroes_laplacian_spring() {
        // Two 20-residue continuous helices placed > 25 A apart with all coord_mask == 1
        // (no unmodeled gap residue between index 19 and 20, purely a spatial chain break).
        let l = 40usize;
        let coords = build_helical_coords(l, Some((20, 40.0)));
        let mask = vec![1u8; l];

        // 1. BFS must split into 2 independent 20-residue components (max_component_size == 20).
        let gnm = compute_bounded_gnm_dynamics(&coords, &mask);
        assert!(gnm.has_gnm_dynamics);
        assert_eq!(
            gnm.valid_components, 2,
            "chain break > 12 A must split BFS into 2 components"
        );
        assert_eq!(gnm.max_component_size, 20);

        // 2. Direct Laplacian assembly across all 40 indices must have exact 0.0 spring across (19, 20)
        // while preserving full sequential peptide springs on continuous bonds (18, 19) and (20, 21).
        let ca: Vec<[f64; 3]> = (0..l)
            .map(|i| {
                let b = i * BACKBONE_COORD_FLOATS;
                [
                    f64::from(coords[b + 3]),
                    f64::from(coords[b + 4]),
                    f64::from(coords[b + 5]),
                ]
            })
            .collect();
        let all_idx: Vec<usize> = (0..l).collect();
        let lap = build_gnm_laplacian(&all_idx, &ca, &mask);
        assert_eq!(
            lap.gamma[19 * l + 20],
            0.0,
            "Laplacian must have exact zero spring across > 12 A chain break"
        );
        assert_eq!(lap.gamma[20 * l + 19], 0.0);
        assert!(
            lap.gamma[18 * l + 19] <= -GNM_SEQ_BOND_WEIGHT,
            "continuous bond (18, 19) must retain sequential spring"
        );
        assert!(
            lap.gamma[20 * l + 21] <= -GNM_SEQ_BOND_WEIGHT,
            "continuous bond (20, 21) must retain sequential spring"
        );

        // 3. Continuous 20-residue fragment solved alone must be bit-identical to the first
        // 20-residue fragment of the split 40-residue chain.
        let coords_frag0 = coords[..20 * BACKBONE_COORD_FLOATS].to_vec();
        let gnm_frag0 = compute_bounded_gnm_dynamics(&coords_frag0, &[1u8; 20]);
        assert!(gnm_frag0.has_gnm_dynamics);
        assert_eq!(gnm_frag0.valid_components, 1);
        assert_eq!(
            &gnm.gnm_dynamics_f16[..20 * NUM_GNM_DYNAMICS_CHANNELS],
            &gnm_frag0.gnm_dynamics_f16[..],
            "split component dynamics must be bit-identical to isolated fragment"
        );
    }

    #[test]
    fn typed_energy_units_and_rose_globular_transfer_scale_consistency() {
        // Verify zero-cost layout & exact RT -> kcal/mol conversion.
        assert_eq!(core::mem::size_of::<RtUnits>(), core::mem::size_of::<f64>());
        assert_eq!(
            core::mem::size_of::<KcalPerMol>(),
            core::mem::size_of::<f64>()
        );
        let one_rt = RtUnits(1.0).to_kcal_per_mol();
        assert!((one_rt.0 - RT_300K_KCAL_PER_MOL).abs() < 1e-12);

        // Verify Rose et al. (1985) globular transfer free energies match RT * ln(f / (1 - f))
        // and place hydrophobic core residues (I, F, V, L) strictly above charged polar (K, D, E, R).
        let rose_f: [f64; NUM_AA_CHANNELS] = [
            0.74, 0.91, 0.62, 0.62, 0.88, 0.72, 0.78, 0.88, 0.52, 0.85, 0.85, 0.63, 0.64, 0.62,
            0.64, 0.66, 0.70, 0.86, 0.85, 0.76,
        ];
        for (a, &f) in rose_f.iter().enumerate() {
            let expected = RtUnits((f / (1.0 - f)).ln()).to_kcal_per_mol();
            assert!(
                (GLOBULAR_TRANSFER_DG[a].0 - expected.0).abs() < 1e-5,
                "Rose transfer dG mismatch at aa={a}: {} vs {}",
                GLOBULAR_TRANSFER_DG[a].0,
                expected.0
            );
        }
        // Core hydrophobic (I=7, L=9, V=17, F=4) > charged polar (D=2, E=3, K=8, R=14)
        for &hydro in &[4usize, 7, 9, 17] {
            for &polar in &[2usize, 3, 8, 14] {
                assert!(GLOBULAR_TRANSFER_DG[hydro] > GLOBULAR_TRANSFER_DG[polar]);
            }
        }
    }
}
