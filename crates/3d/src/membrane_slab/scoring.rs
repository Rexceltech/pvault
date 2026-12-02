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

/// Half-width (`3.0 Å`) of the twin phospholipid headgroup aromatic-belt zones centered at
/// `z_center ± half_thickness` (`Lomize et al. 2022 PPM 3.0`; `Ulmschneider et al. 2005`).
pub(crate) const AROMATIC_BELT_HALF_BAND_A: f64 = 3.0;

/// Number of deterministic coarse Fibonacci upper-hemisphere normals for Branch A (`α-TM`).
/// Max nearest-neighbor angular radius $\approx 6.8^\circ$, refined by `[5.0°, 1.8°, 0.6°]` to `< 0.6°`.
pub(crate) const COARSE_ALPHA_HEMI_DIRS: usize = 64;

/// Number of deterministic coarse Fibonacci upper-hemisphere normals for Branch B (`β-OMP`),
/// supplemented by all 3 eigenvectors of the β-sheet component's strand orientation tensor.
pub(crate) const COARSE_BETA_HEMI_DIRS: usize = 48;

/// Canonical water-to-hydrocarbon transfer energies (kcal/mol; **positive = lipid-favorable**,
/// **negative = polar/charged water-preferring**) ordered by `Residue::as_usize()`
/// (`A, C, D, E, F, G, H, I, K, L, M, N, P, Q, R, S, T, V, W, Y`).
///
/// Grounded in Wimley & White (1996) *Nat. Struct. Biol.* 3:842–848, Moon & Fleming (2011)
/// *PNAS* 108:10174–10177, and Lomize et al. (2012/2022) PPM water-to-bilayer core transfer scales.
const TRANSFER_ENERGY_KCAL: [f32; 20] = [
    0.50,  // A
    0.70,  // C
    -2.60, // D
    -2.50, // E
    1.75,  // F
    0.00,  // G (neutral backbone reference)
    -0.85, // H
    1.85,  // I
    -2.70, // K
    1.80,  // L
    1.25,  // M
    -1.35, // N
    -0.90, // P
    -1.30, // Q
    -2.80, // R
    -0.55, // S
    -0.35, // T
    1.50,  // V
    1.45,  // W (hydrophobic core + strong interfacial anchor)
    0.75,  // Y (moderate core + interfacial anchor)
];

/// Interfacial phospholipid-headgroup aromatic-belt anchor bonus (kcal/mol) evaluated in twin
/// `±3.0 Å` bands around `z_center ± half_thickness` (`Wimley & White 1996`; `Lomize et al. 2022`).
const AROMATIC_BELT_BONUS_KCAL: [f32; 20] = [
    0.0, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    1.65, // W
    0.95, // Y
];

/// Returns canonical water-to-hydrocarbon transfer energy (kcal/mol, positive = lipid-favorable).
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

/// Returns interfacial `Trp`/`Tyr`/`Phe` headgroup-belt bonus (kcal/mol).
#[inline]
#[must_use]
pub(crate) fn aromatic_belt_bonus_kcal(res: Residue) -> f32 {
    let idx = res.as_usize();
    if idx < 20 {
        AROMATIC_BELT_BONUS_KCAL[idx]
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
        for c in 0..n_bins {
            let lo = c.saturating_sub(h);
            let hi = (c + h + 1).min(n_bins);
            let core = core_pref[hi] - core_pref[lo];

            let lo_belt_a = c.saturating_sub(h + band);
            let lo_belt_b = (c + band + 1).saturating_sub(h).min(n_bins);
            let hi_belt_a = (c + h).saturating_sub(band).min(n_bins);
            let hi_belt_b = (c + h + band + 1).min(n_bins);
            let aro = (aro_pref[lo_belt_b] - aro_pref[lo_belt_a])
                + (aro_pref[hi_belt_b] - aro_pref[hi_belt_a]);

            let score = core + aro;
            let better = score > best.score + 1e-6
                || ((score - best.score).abs() <= 1e-6
                    && (h_f32 - 14.0).abs() < (best.half_thickness_a - 14.0).abs());
            if better {
                best = SlabWindow1d {
                    z_center_rel: z_origin + ((c as f64) + 0.5) * bin_width_a,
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
            let l_right = zc - (h - band);
            while lb_hi < m && samples[lb_hi].z <= l_right {
                lb_sum += samples[lb_hi].aro_e;
                lb_hi += 1;
            }
            while lb_lo < lb_hi && samples[lb_lo].z < l_left {
                lb_sum -= samples[lb_lo].aro_e;
                lb_lo += 1;
            }

            let u_left = zc + (h - band);
            let u_right = zc + (h + band);
            while hb_hi < m && samples[hb_hi].z <= u_right {
                hb_sum += samples[hb_hi].aro_e;
                hb_hi += 1;
            }
            while hb_lo < hb_hi && samples[hb_lo].z < u_left {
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

/// Exact deterministic $3\times 3$ symmetric cyclic Jacobi eigensolver returning all three
/// normalized eigenvectors sorted by descending eigenvalue.
pub(crate) fn jacobi_eigenvectors_sym3x3(
    mut mat: [[f64; 3]; 3],
) -> Option<([f64; 3], [[f64; 3]; 3])> {
    let mut vecs = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..15 {
        let mut max_off = 0.0_f64;
        for (r, c) in [(0, 1), (0, 2), (1, 2)] {
            let off = mat[r][c];
            if off.abs() > max_off {
                max_off = off.abs();
            }
            if off.abs() <= 1e-12 {
                continue;
            }
            let tau = (mat[c][c] - mat[r][r]) / (2.0 * off);
            let tan = if tau >= 0.0 {
                1.0 / (tau + (1.0 + tau * tau).sqrt())
            } else {
                -1.0 / (-tau + (1.0 + tau * tau).sqrt())
            };
            let cos = 1.0 / (1.0 + tan * tan).sqrt();
            let sin = tan * cos;
            let dr = mat[r][r];
            let dc = mat[c][c];
            mat[r][r] = dr - tan * off;
            mat[c][c] = dc + tan * off;
            mat[r][c] = 0.0;
            mat[c][r] = 0.0;
            let other = 3 - r - c;
            let mor = mat[other][r];
            let moc = mat[other][c];
            mat[other][r] = cos * mor - sin * moc;
            mat[r][other] = mat[other][r];
            mat[other][c] = sin * mor + cos * moc;
            mat[c][other] = mat[other][c];
            for row in &mut vecs {
                let vr = row[r];
                let vc = row[c];
                row[r] = cos * vr - sin * vc;
                row[c] = sin * vr + cos * vc;
            }
        }
        if max_off <= 1e-12 {
            break;
        }
    }
    let mut pairs = [
        (mat[0][0], [vecs[0][0], vecs[1][0], vecs[2][0]]),
        (mat[1][1], [vecs[0][1], vecs[1][1], vecs[2][1]]),
        (mat[2][2], [vecs[0][2], vecs[1][2], vecs[2][2]]),
    ];
    for (val, _) in &pairs {
        if !val.is_finite() {
            return None;
        }
    }
    pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
    let e0 = normalize_f64(pairs[0].1)?;
    let e1 = normalize_f64(pairs[1].1)?;
    let e2 = normalize_f64(pairs[2].1)?;
    Some(([pairs[0].0, pairs[1].0, pairs[2].0], [e0, e1, e2]))
}
