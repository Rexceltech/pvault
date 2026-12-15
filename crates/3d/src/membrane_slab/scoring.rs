//! Shared Water-to-Lipid Transfer Energy Tables, Deterministic Fibonacci-Hemisphere
//! Normals, Strict $O(M)$ Memory-Bounded 1D Bilayer Slab Sweep, & $3\times 3$ Jacobi Eigensolver
//! (`INV-3D-MEMBRANE-SLAB-1`, `INV-3D-MEMBRANE-SLAB-PERF-2`).

use core::f64::consts::{PI, TAU};
use pvault_core::types::Residue;

/// Hard upper bound on dense `1.0 Å` histogram bin buffers (`2,048` bins = `<= 32 KiB`),
/// preventing coordinate-magnitude OOM denial-of-service on elongated or malformed structures
/// (`INV-3D-MEMBRANE-SLAB-PERF-2`). Spans exceeding this bound fall back to an exact
/// $O(M \log M)$ two-pointer sliding-window sweep.
pub(crate) const MAX_HIST_BINS: usize = 2_048;

/// Width (`3.0 Å`) of each flanking phospholipid headgroup aromatic-belt zone positioned
/// strictly outside the hydrophobic core `[z_center - half_thickness - band, z_center - half_thickness)`
/// and `(z_center + half_thickness, z_center + half_thickness + band]`
/// (`Lomize et al. 2022 PPM 3.0`; `Ulmschneider et al. 2005`; `INV-W1B-SLAB-DISJOINT-1`).
pub(crate) const AROMATIC_BELT_HALF_BAND_A: f64 = 3.0;

/// Number of deterministic coarse Fibonacci upper-hemisphere normals for Branch A (`α-TM`).
/// Max nearest-neighbor angular radius $\approx 6.8^\circ$, refined by `[4.5°, 1.0°]` to `< 1.0°`.
pub(crate) const COARSE_ALPHA_HEMI_DIRS: usize = 64;

/// Number of deterministic coarse Fibonacci upper-hemisphere normals for Branch B (`β-OMP`),
/// supplemented by all 3 eigenvectors of the β-sheet component's strand orientation tensor.
pub(crate) const COARSE_BETA_HEMI_DIRS: usize = 48;

/// Exact whole-residue octanol-to-water transfer free energies (kcal/mol; **positive = lipid-favorable**,
/// **negative = water-preferring**) ordered by `Residue::as_usize()`
/// (`A, C, D, E, F, G, H, I, K, L, M, N, P, Q, R, S, T, V, W, Y`).
///
/// Verbatim negated $\Delta G_{\text{woct}}$ ($\Delta G_{\text{oct}\to\text{wat}} = -\Delta G_{\text{woct}}$)
/// from White & Wimley (1999) *Annu. Rev. Biophys. Biomol. Struct.* 28:319–365, Table 2 (extending
/// Wimley, Creamer & White 1996 *Biochemistry* 35:5109–5124) at physiological pH 7.4 (charged
/// `D⁻, E⁻, K⁺, R⁺`; neutral `H⁰` with sidechain `pKa ≈ 6.0`). Because this is a whole-residue
/// scale, `Gly (-1.15)` and `Ala (-0.50)` include the peptide-bond desolvation penalty.
const TRANSFER_ENERGY_KCAL: [f32; 20] = [
    -0.50, // A (dG_woct = +0.50)
    0.02,  // C (dG_woct = -0.02)
    -3.64, // D- (dG_woct = +3.64)
    -3.63, // E- (dG_woct = +3.63)
    1.71,  // F (dG_woct = -1.71)
    -1.15, // G (dG_woct = +1.15)
    -0.11, // H0 (dG_woct = +0.11, physiological pH 7.4 neutral imidazole)
    1.12,  // I (dG_woct = -1.12)
    -2.80, // K+ (dG_woct = +2.80)
    1.25,  // L (dG_woct = -1.25)
    0.67,  // M (dG_woct = -0.67)
    -0.85, // N (dG_woct = +0.85)
    -0.14, // P (dG_woct = +0.14)
    -0.77, // Q (dG_woct = +0.77)
    -1.81, // R+ (dG_woct = +1.81)
    -0.46, // S (dG_woct = +0.46)
    -0.25, // T (dG_woct = +0.25)
    0.46,  // V (dG_woct = -0.46)
    2.09,  // W (dG_woct = -2.09)
    0.71,  // Y (dG_woct = -0.71)
];

/// Full 20-AA whole-residue water-to-POPC bilayer-interface transfer free energies
/// ($-\Delta G_{\text{wif}}$, kcal/mol; **positive = interface-favorable**, **negative = water-preferring**)
/// ordered by `Residue::as_usize()` (`A, C, D, E, F, G, H, I, K, L, M, N, P, Q, R, S, T, V, W, Y`),
/// verbatim from Wimley & White (1996) *Nat. Struct. Biol.* 3:842–848 Table 1 / White & Wimley
/// (1999) Table 2 at physiological pH 7.4 (charged `D⁻, E⁻, K⁺, R⁺`; neutral `H⁰` matching
/// `TRANSFER_ENERGY_KCAL`), evaluated in twin flanking `3.0 Å` bands strictly outside
/// `|z - z_center| <= half_thickness` (`INV-W1B-SLAB-DISJOINT-1`, `A6`).
///
/// Retaining all 20 residues preserves full polar/charged interfacial desolvation penalties
/// (`D: -1.23`, `E: -2.02`, `K: -0.99`, `R: -0.81`, `Q: -0.58`, `N: -0.42`) alongside favorable
/// aromatic/hydrophobic headgroup anchors (`W: +1.85`, `F: +1.13`, `Y: +0.94`, `L: +0.56`, `I: +0.31`).
const INTERFACE_TRANSFER_ENERGY_KCAL: [f32; 20] = [
    -0.17, // A (dG_wif = +0.17)
    0.24,  // C (dG_wif = -0.24)
    -1.23, // D- (dG_wif = +1.23)
    -2.02, // E- (dG_wif = +2.02)
    1.13,  // F (dG_wif = -1.13)
    -0.01, // G (dG_wif = +0.01)
    -0.17, // H0 (dG_wif = +0.17, physiological pH 7.4 neutral imidazole)
    0.31,  // I (dG_wif = -0.31)
    -0.99, // K+ (dG_wif = +0.99)
    0.56,  // L (dG_wif = -0.56)
    0.23,  // M (dG_wif = -0.23)
    -0.42, // N (dG_wif = +0.42)
    -0.45, // P (dG_wif = +0.45)
    -0.58, // Q (dG_wif = +0.58)
    -0.81, // R+ (dG_wif = +0.81)
    -0.13, // S (dG_wif = +0.13)
    -0.14, // T (dG_wif = +0.14)
    -0.07, // V (dG_wif = +0.07)
    1.85,  // W (dG_wif = -1.85)
    0.94,  // Y (dG_wif = -0.94)
];

/// Returns White & Wimley (1999) Table 2 whole-residue octanol-to-water transfer free energy
/// ($-\Delta G_{\text{woct}}$ in kcal/mol; positive = lipid-favorable; `0.0` for non-canonical).
#[inline]
#[must_use]
pub(crate) fn transfer_energy_kcal(res: Residue) -> f32 {
    let idx = res.as_usize();
    if idx < 20 {
        TRANSFER_ENERGY_KCAL[idx]
    } else {
        0.0
    }
}

/// Returns Wimley & White (1996) Table 1 whole-residue water-to-POPC bilayer-interface transfer
/// free energy ($-\Delta G_{\text{wif}}$ in kcal/mol; positive = interface-favorable; `0.0` for
/// non-canonical residues, `A6`).
#[inline]
#[must_use]
pub(crate) fn interface_transfer_energy_kcal(res: Residue) -> f32 {
    let idx = res.as_usize();
    if idx < 20 {
        INTERFACE_TRANSFER_ENERGY_KCAL[idx]
    } else {
        0.0
    }
}

/// Returns `true` for formally charged sidechains (`D, E, K, R`) at physiological pH 7.4.
#[inline]
#[must_use]
pub(crate) const fn is_charged_residue(res: Residue) -> bool {
    matches!(res, Residue::D | Residue::E | Residue::K | Residue::R)
}

/// A single weighted 1D projection along a candidate bilayer normal $\mathbf{n}$.
#[derive(Copy, Clone, Debug)]
pub(crate) struct ProjectedSample {
    pub(crate) z: f64,
    pub(crate) core_e: f32,
    pub(crate) aro_e: f32,
}

/// Best 1D slab window `(z_center_rel, half_thickness_a, score)` found along a fixed normal $\mathbf{n}$.
#[derive(Copy, Clone, Debug)]
pub(crate) struct SlabWindow1d {
    pub(crate) z_center_rel: f64,
    pub(crate) half_thickness_a: f32,
    pub(crate) score: f32,
}

impl SlabWindow1d {
    pub(crate) const EMPTY: Self = Self {
        z_center_rel: 0.0,
        half_thickness_a: 0.0,
        score: f32::NEG_INFINITY,
    };
}

/// Reusable scratch buffers keeping the 1D slab sweep free of inner-loop heap churn.
#[derive(Default)]
pub(crate) struct SlabSweepScratch {
    pub(crate) samples: Vec<ProjectedSample>,
    pub(crate) core_pref: Vec<f32>,
    pub(crate) aro_pref: Vec<f32>,
}

/// Generates `count` deterministic unit vectors uniformly covering the upper hemisphere
/// (`n[2] >= 0`) via the golden-angle Fibonacci lattice (`Swinbank & Purser 2006`).
#[expect(
    clippy::cast_precision_loss,
    reason = "count <= 256 fits exactly in IEEE-754 f64 mantissa"
)]
pub(crate) fn generate_fibonacci_hemisphere(count: usize, out: &mut Vec<[f64; 3]>) {
    out.clear();
    if count == 0 {
        return;
    }
    out.reserve(count);
    let golden_angle = PI * (3.0 - 5.0_f64.sqrt());
    let inv_n = 1.0 / (count as f64);
    for i in 0..count {
        // Uniformly distributed z in (0, 1] across the upper hemisphere (antipodal n == -n).
        let z = 1.0 - ((i as f64) + 0.5) * inv_n;
        let r = (1.0 - z * z).max(0.0).sqrt();
        let theta = golden_angle * (i as f64);
        let (sin_t, cos_t) = theta.sin_cos();
        out.push([r * cos_t, r * sin_t, z]);
    }
}

/// Computes an orthonormal tangent basis `(e1, e2)` perpendicular to unit normal `n` in `f64`.
#[inline]
#[must_use]
pub(crate) fn orthonormal_tangent_basis_f64(n: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let ref_axis = if n[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let e1_raw = cross_f64(n, ref_axis);
    let e1 = normalize_f64(e1_raw).unwrap_or([1.0, 0.0, 0.0]);
    let e2_raw = cross_f64(n, e1);
    let e2 = normalize_f64(e2_raw).unwrap_or([0.0, 1.0, 0.0]);
    (e1, e2)
}

#[inline]
#[must_use]
pub(crate) fn dot_f64(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0].mul_add(b[0], a[1].mul_add(b[1], a[2] * b[2]))
}

#[inline]
#[must_use]
pub(crate) fn cross_f64(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1].mul_add(b[2], -(a[2] * b[1])),
        a[2].mul_add(b[0], -(a[0] * b[2])),
        a[0].mul_add(b[1], -(a[1] * b[0])),
    ]
}

#[inline]
#[must_use]
pub(crate) fn normalize_f64(v: [f64; 3]) -> Option<[f64; 3]> {
    let sq = dot_f64(v, v);
    if !sq.is_finite() || sq <= 1e-18 {
        return None;
    }
    let inv = sq.sqrt().recip();
    Some([v[0] * inv, v[1] * inv, v[2] * inv])
}

/// Evaluates the optimal 1D bilayer slab window `(z_center_rel, half_thickness_a, score)` along a
/// fixed normal over `scratch.samples` at `bin_width_a` (`1.0 Å` fine or `2.0 Å` coarse) for
/// half-thicknesses `half_thicknesses_a` (in Å).
///
/// Uses a reusable bounded prefix-sum buffer strictly capped at `MAX_HIST_BINS = 2_048` bins
/// (`<= 16 KiB`), zeroing strictly `0..=n_bins`, and falls back to an exact $O(M \log M)$ sorted
/// two-pointer sweep whenever `span / bin_width_a > MAX_HIST_BINS` (`INV-3D-MEMBRANE-SLAB-PERF-2`).
pub(crate) fn sweep_1d_slab_window(
    scratch: &mut SlabSweepScratch,
    half_thicknesses_a: &[usize],
    bin_width_a: f64,
) -> SlabWindow1d {
    if scratch.samples.is_empty() || half_thicknesses_a.is_empty() || bin_width_a <= 0.0 {
        return SlabWindow1d::EMPTY;
    }
    let mut z_min = f64::INFINITY;
    let mut z_max = f64::NEG_INFINITY;
    for s in &scratch.samples {
        if s.z.is_finite() {
            z_min = z_min.min(s.z);
            z_max = z_max.max(s.z);
        }
    }
    if !z_min.is_finite() || !z_max.is_finite() {
        return SlabWindow1d::EMPTY;
    }
    let span_bins = (z_max - z_min) / bin_width_a;
    if !span_bins.is_finite() || span_bins > (MAX_HIST_BINS as f64) {
        return sweep_1d_slab_exact_two_pointer(&mut scratch.samples, half_thicknesses_a);
    }

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "span_bins is finite and bounded in [0.0, MAX_HIST_BINS = 2048.0]"
    )]
    let n_bins = (span_bins.floor() as usize) + 1;
    let inv_bin_w = 1.0 / bin_width_a;
    let z_origin = (z_min * inv_bin_w).floor() * bin_width_a;

    if scratch.core_pref.len() <= n_bins {
        scratch.core_pref.resize(n_bins + 1, 0.0);
        scratch.aro_pref.resize(n_bins + 1, 0.0);
    }
    let core_slice = &mut scratch.core_pref[..=n_bins];
    let aro_slice = &mut scratch.aro_pref[..=n_bins];
    core_slice.fill(0.0);
    aro_slice.fill(0.0);
    fill_prefix_sums(
        &scratch.samples,
        z_origin,
        inv_bin_w,
        n_bins,
        core_slice,
        aro_slice,
    );
    scan_prefix_sums(
        core_slice,
        aro_slice,
        z_origin,
        bin_width_a,
        n_bins,
        half_thicknesses_a,
    )
}

fn fill_prefix_sums(
    samples: &[ProjectedSample],
    z_origin: f64,
    inv_bin_w: f64,
    n_bins: usize,
    core_pref: &mut [f32],
    aro_pref: &mut [f32],
) {
    for s in samples {
        let rel = (s.z - z_origin) * inv_bin_w;
        if !rel.is_finite() || rel < 0.0 {
            continue;
        }
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "rel >= 0.0 is clamped below n_bins <= MAX_HIST_BINS (2048)"
        )]
        let bin = (rel as usize).min(n_bins - 1);
        core_pref[bin + 1] += s.core_e;
        aro_pref[bin + 1] += s.aro_e;
    }
    for b in 1..=n_bins {
        core_pref[b] += core_pref[b - 1];
        aro_pref[b] += aro_pref[b - 1];
    }
}

#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "bin index <= MAX_HIST_BINS (2048) and half-thickness <= 17 are exact in f32/f64"
)]
fn scan_prefix_sums(
    core_pref: &[f32],
    aro_pref: &[f32],
    z_origin: f64,
    bin_width_a: f64,
    n_bins: usize,
    half_thicknesses_a: &[usize],
) -> SlabWindow1d {
    let mut best = SlabWindow1d::EMPTY;
    let band = ((AROMATIC_BELT_HALF_BAND_A / bin_width_a).round() as usize).max(1);
    for &h_a in half_thicknesses_a {
        let h = (((h_a as f64) / bin_width_a).round() as usize).max(1);
        let h_f32 = h_a as f32;
        for c in 0..=n_bins {
            let core_lo = c.saturating_sub(h);
            let core_hi = (c + h).min(n_bins);
            let core = core_pref[core_hi] - core_pref[core_lo];

            let lo_belt_a = c.saturating_sub(h + band);
            let lo_belt_b = core_lo;
            let hi_belt_a = core_hi;
            let hi_belt_b = (c + h + band).min(n_bins);
            let aro = (aro_pref[lo_belt_b] - aro_pref[lo_belt_a])
                + (aro_pref[hi_belt_b] - aro_pref[hi_belt_a]);

            let score = core + aro;
            let better = score > best.score + 1e-6
                || ((score - best.score).abs() <= 1e-6
                    && (h_f32 - 14.0).abs() < (best.half_thickness_a - 14.0).abs());
            if better {
                best = SlabWindow1d {
                    z_center_rel: z_origin + (c as f64) * bin_width_a,
                    half_thickness_a: h_f32,
                    score,
                };
            }
        }
    }
    best
}

/// Exact $O(M \log M)$ two-pointer sliding-window slab sweep used when coordinate span exceeds
/// `MAX_HIST_BINS = 2_048 Å`, guaranteeing strict $O(M)$ memory and total immunity to OOM
/// from extreme finite coordinates (`1e12 Å`).
#[expect(
    clippy::cast_precision_loss,
    reason = "half-thickness <= 17 fits exactly in f32/f64"
)]
pub(super) fn sweep_1d_slab_exact_two_pointer(
    samples: &mut [ProjectedSample],
    half_thicknesses_bins: &[usize],
) -> SlabWindow1d {
    samples.sort_by(|a, b| a.z.total_cmp(&b.z));
    let m = samples.len();
    let mut best = SlabWindow1d::EMPTY;
    let band = AROMATIC_BELT_HALF_BAND_A;

    for &h_bins in half_thicknesses_bins {
        let h = h_bins as f64;
        let h_f32 = h_bins as f32;
        let mut core_lo = 0usize;
        let mut core_hi = 0usize;
        let mut core_sum = 0.0_f32;

        let mut lb_lo = 0usize;
        let mut lb_hi = 0usize;
        let mut lb_sum = 0.0_f32;

        let mut hb_lo = 0usize;
        let mut hb_hi = 0usize;
        let mut hb_sum = 0.0_f32;

        for idx in 0..m {
            let zc = samples[idx].z;
            let c_left = zc - h;
            let c_right = zc + h;
            while core_hi < m && samples[core_hi].z <= c_right {
                core_sum += samples[core_hi].core_e;
                core_hi += 1;
            }
            while core_lo < core_hi && samples[core_lo].z < c_left {
                core_sum -= samples[core_lo].core_e;
                core_lo += 1;
            }

            let l_left = zc - (h + band);
            let l_right = c_left;
            while lb_hi < m && samples[lb_hi].z < l_right {
                lb_sum += samples[lb_hi].aro_e;
                lb_hi += 1;
            }
            while lb_lo < lb_hi && samples[lb_lo].z < l_left {
                lb_sum -= samples[lb_lo].aro_e;
                lb_lo += 1;
            }

            let u_left = c_right;
            let u_right = zc + (h + band);
            while hb_hi < m && samples[hb_hi].z <= u_right {
                hb_sum += samples[hb_hi].aro_e;
                hb_hi += 1;
            }
            while hb_lo < hb_hi && samples[hb_lo].z <= u_left {
                hb_sum -= samples[hb_lo].aro_e;
                hb_lo += 1;
            }

            let score = core_sum + lb_sum + hb_sum;
            let better = score > best.score + 1e-6
                || ((score - best.score).abs() <= 1e-6
                    && (h_f32 - 14.0).abs() < (best.half_thickness_a - 14.0).abs());
            if better {
                best = SlabWindow1d {
                    z_center_rel: zc,
                    half_thickness_a: h_f32,
                    score,
                };
            }
        }
    }
    best
}

/// Inserts a coarse normal candidate into a top-`K` list while keeping entries angularly separated
/// by at least `min_sep_cos` (`|n_a · n_b| < min_sep_cos`), ensuring multi-basin refinement.
pub(crate) fn insert_separated_candidate(
    top: &mut Vec<([f64; 3], SlabWindow1d)>,
    max_keep: usize,
    min_sep_cos: f64,
    normal: [f64; 3],
    win: SlabWindow1d,
) {
    if !win.score.is_finite() {
        return;
    }
    for (existing_n, existing_w) in top.iter_mut() {
        if dot_f64(*existing_n, normal).abs() >= min_sep_cos {
            if win.score > existing_w.score {
                *existing_n = normal;
                *existing_w = win;
            }
            return;
        }
    }
    if top.len() < max_keep {
        top.push((normal, win));
        return;
    }
    if let Some((worst_idx, (_, worst_w))) = top
        .iter()
        .enumerate()
        .min_by(|(_, (_, a)), (_, (_, b))| a.score.total_cmp(&b.score))
        && win.score > worst_w.score
    {
        top[worst_idx] = (normal, win);
    }
}

/// Deterministic 2-stage hexagonal tangent-plane local refinement ($\Delta\theta = 4.5^\circ
/// \to 1.0^\circ$, 6 directions per stage), converging to $< 1.0^\circ$ angular accuracy.
pub(crate) fn refine_normal_tangent_plane<F>(
    seed_normal: [f64; 3],
    seed_win: SlabWindow1d,
    mut eval: F,
) -> ([f64; 3], SlabWindow1d)
where
    F: FnMut([f64; 3]) -> SlabWindow1d,
{
    const STEP_DEGS: [f64; 2] = [4.5, 1.0];
    let mut best_n = seed_normal;
    let mut best_w = seed_win;

    for step_deg in STEP_DEGS {
        let step_rad = step_deg * (PI / 180.0);
        let sin_s = step_rad.sin();
        let cos_s = step_rad.cos();
        let (e1, e2) = orthonormal_tangent_basis_f64(best_n);
        let mut improved_n = best_n;
        let mut improved_w = best_w;
        for hex in 0..6usize {
            #[expect(
                clippy::cast_precision_loss,
                reason = "hex < 6 fits exactly in IEEE-754 f64 mantissa"
            )]
            let phi = (hex as f64) * (TAU / 6.0);
            let (sp, cp) = phi.sin_cos();
            let raw = [
                cos_s * best_n[0] + sin_s * (cp * e1[0] + sp * e2[0]),
                cos_s * best_n[1] + sin_s * (cp * e1[1] + sp * e2[1]),
                cos_s * best_n[2] + sin_s * (cp * e1[2] + sp * e2[2]),
            ];
            let Some(cand_n) = normalize_f64(raw) else {
                continue;
            };
            let cand_w = eval(cand_n);
            if cand_w.score > improved_w.score + 1e-6 {
                improved_n = cand_n;
                improved_w = cand_w;
            }
        }
        best_n = improved_n;
        best_w = improved_w;
    }
    (best_n, best_w)
}
