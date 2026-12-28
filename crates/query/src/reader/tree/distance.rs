//! Pairwise Evolutionary Distance Matrix (Kimura, Uncorrected p-distance, & Pairwise LG+Γ4 ML)
//! (`pvault_query::reader::tree::distance`).

use super::asr::{GAMMA4_ALPHA1_RATES, lg_spectral_eigenvalues_and_modes};
use super::{ColumnOccupancyThreshold, EvolutionaryDistanceMetric, MAX_EVOLUTIONARY_DISTANCE};
use pvault_codec::delta_codec::CENTROID_GAP_BYTE;
use pvault_core::simd::{
    EKEBERG_CANONICAL_AA_BOUND as CANONICAL_AA_COUNT, count_pairwise_mismatches_and_shared,
};
use rayon::prelude::*;
use std::sync::LazyLock;

/// Minimum unordered leaf pair count above which `LgGamma4Ml` pairwise MLE dispatches to Rayon
/// (`128` pairs = `>= 17` leaves), avoiding thread-pool dispatch overhead on tiny trees while
/// keeping `64..=256`-leaf `LgGamma4Ml` trees sub-second (`INV-TREE-LGML-RAYON-3`).
const LG_ML_PAR_PAIR_THRESHOLD: usize = 128;

/// Number of unordered canonical amino-acid pairs `(a <= b)` in `0..20` (`20 * 21 / 2`).
const UPPER_TRI_PAIRS: usize = 210;

/// Lower search boundary (`1e-6` substitutions/site) for interior `LgGamma4Ml` MLE optimization
/// (`mismatches > 0`), keeping single-substitution distances unclipped up to `MAX_SEQ_LEN = 65,535`
/// (`INV-E59-LGGAMMA4-ML-2`).
const LG_ML_T_MIN: f64 = 1e-6;

/// Convergence tolerance for pairwise `LgGamma4Ml` MLE optimization.
const LG_ML_TOL: f64 = 1e-6;

/// Saturation boundary margin for continuous distance metrics (`KimuraProtein`, `LgGamma4Ml`).
const SATURATION_EPS: f32 = 1e-4;

/// Coarse bracketing grid spanning `[1e-6, 5.0]` for global-peak location before Newton/Brent
/// refinement.
const LG_ML_BRACKET_GRID: [f64; 11] = [
    LG_ML_T_MIN,
    1e-4,
    1e-3,
    1e-2,
    0.05,
    0.2,
    0.5,
    1.0,
    2.0,
    3.5,
    5.0,
];

/// Output of [`compute_pairwise_distance_slab`]: symmetric flat distance slab plus exact fraction
/// of unordered leaf pairs hitting metric saturation or zero shared overlap.
pub(super) struct PairwiseDistanceSlab {
    pub(super) slab: Vec<f32>,
    pub(super) saturated_pair_fraction: Option<f32>,
}

/// Precomputed L1-resident (`33.6 KiB`) LG spectral mode-product table (`C_{ab}[m] = L_{am} R_{mb}`)
/// for all `210` unordered canonical residue pairs `0 <= a <= b < 20` (`INV-E59-LGGAMMA4-ML-2`).
struct LgGamma4ModeTable {
    eigenvalues: [f64; 20],
    mode_products: Box<[[f64; 20]; UPPER_TRI_PAIRS]>,
}

static LG_GAMMA4_MODE_TABLE: LazyLock<LgGamma4ModeTable> = LazyLock::new(|| {
    let (eigenvalues, left_by_mode, right_by_mode) = lg_spectral_eigenvalues_and_modes();
    let mut mode_products = Box::new([[0.0_f64; 20]; UPPER_TRI_PAIRS]);
    for (m, (left_m, right_m)) in left_by_mode.iter().zip(right_by_mode.iter()).enumerate() {
        for (a, &la) in left_m.iter().enumerate() {
            for (b, &rb) in right_m.iter().enumerate().skip(a) {
                let pidx = upper_tri_pair_index(a, b);
                mode_products[pidx][m] = la * rb;
            }
        }
    }
    LgGamma4ModeTable {
        eigenvalues: *eigenvalues,
        mode_products,
    }
});

#[inline]
const fn upper_tri_pair_index(a: usize, b: usize) -> usize {
    let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
    lo * 20 - (lo * (lo + 1)) / 2 + hi
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "total_leaves <= 512 fits losslessly in u16"
)]
fn fill_lg_gamma4_ml_parallel(
    matrix: &[u8],
    total_leaves: usize,
    c_len: usize,
    max_nodes: usize,
    cols_opt: Option<&[u16]>,
    slab: &mut [f32],
) -> u64 {
    let total_pairs_usize = total_leaves.saturating_mul(total_leaves.saturating_sub(1)) / 2;
    let mut pair_coords = Vec::with_capacity(total_pairs_usize);
    for i in 0..total_leaves {
        for j in (i + 1)..total_leaves {
            pair_coords.push((i as u16, j as u16));
        }
    }
    // Force LazyLock initialization once prior to parallel workers entering the hot loop.
    let _ = &*LG_GAMMA4_MODE_TABLE;
    let pair_results: Vec<(f32, bool)> = pair_coords
        .par_iter()
        .map(|&(i_u16, j_u16)| {
            let i = usize::from(i_u16);
            let j = usize::from(j_u16);
            let row_i = &matrix[i * c_len..(i + 1) * c_len];
            let row_j = &matrix[j * c_len..(j + 1) * c_len];
            compute_lg_gamma4_ml_distance(row_i, row_j, cols_opt)
        })
        .collect();

    let mut saturated_pairs = 0u64;
    for (&(i_u16, j_u16), &(dist, is_saturated)) in pair_coords.iter().zip(&pair_results) {
        let i = usize::from(i_u16);
        let j = usize::from(j_u16);
        saturated_pairs += u64::from(is_saturated);
        slab[i * max_nodes + j] = dist;
        slab[j * max_nodes + i] = dist;
    }
    saturated_pairs
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "total_leaves <= 512, min_col_occupancy >= 0.0, c_len <= u16::MAX, and pair counts <= 131_072 fit cleanly in f32"
)]
pub(super) fn compute_pairwise_distance_slab(
    aligned_matrix: &[u8],
    total_leaves: usize,
    c_len: usize,
    max_nodes: usize,
    metric: EvolutionaryDistanceMetric,
    min_col_occupancy: ColumnOccupancyThreshold,
) -> PairwiseDistanceSlab {
    let mut col_non_gap = vec![0u32; c_len];
    let mut has_ambiguous = false;
    for i in 0..total_leaves {
        let row = &aligned_matrix[i * c_len..(i + 1) * c_len];
        for (c, &b) in row.iter().enumerate() {
            if b < CANONICAL_AA_COUNT {
                col_non_gap[c] += 1;
            } else if b != CENTROID_GAP_BYTE {
                has_ambiguous = true;
            }
        }
    }

    let normalized_storage: Vec<u8> = if has_ambiguous {
        aligned_matrix
            .iter()
            .map(|&b| {
                if b < CANONICAL_AA_COUNT {
                    b
                } else {
                    CENTROID_GAP_BYTE
                }
            })
            .collect()
    } else {
        Vec::new()
    };
    let matrix: &[u8] = if has_ambiguous {
        &normalized_storage
    } else {
        aligned_matrix
    };

    let min_count = ((total_leaves as f32) * min_col_occupancy.get()).ceil() as u32;
    let mut active_cols: Vec<u16> = (0..c_len)
        .filter(|&c| col_non_gap[c] >= min_count)
        .map(|c| c as u16)
        .collect();
    if active_cols.is_empty() {
        active_cols = (0..c_len).map(|c| c as u16).collect();
    }

    let mut slab = vec![0.0f32; max_nodes * max_nodes];
    let all_cols_active = active_cols.len() == c_len;
    let total_pairs_usize = total_leaves.saturating_mul(total_leaves.saturating_sub(1)) / 2;
    let total_pairs = total_pairs_usize as u64;

    let saturated_pairs = if metric == EvolutionaryDistanceMetric::LgGamma4Ml
        && total_pairs_usize >= LG_ML_PAR_PAIR_THRESHOLD
    {
        let cols_opt = (!all_cols_active).then_some(active_cols.as_slice());
        fill_lg_gamma4_ml_parallel(matrix, total_leaves, c_len, max_nodes, cols_opt, &mut slab)
    } else {
        let mut sat = 0u64;
        for i in 0..total_leaves {
            let row_i = &matrix[i * c_len..(i + 1) * c_len];
            for j in (i + 1)..total_leaves {
                let row_j = &matrix[j * c_len..(j + 1) * c_len];
                let (dist, is_saturated) = match metric {
                    EvolutionaryDistanceMetric::LgGamma4Ml => {
                        let cols_opt = (!all_cols_active).then_some(active_cols.as_slice());
                        compute_lg_gamma4_ml_distance(row_i, row_j, cols_opt)
                    }
                    EvolutionaryDistanceMetric::KimuraProtein
                    | EvolutionaryDistanceMetric::UncorrectedP => {
                        let (mismatches, shared) = if all_cols_active {
                            count_pairwise_overlap_full(row_i, row_j)
                        } else {
                            count_pairwise_overlap_masked(row_i, row_j, &active_cols)
                        };
                        compute_distance_from_counts(mismatches, shared, metric)
                    }
                };
                sat += u64::from(is_saturated);
                slab[i * max_nodes + j] = dist;
                slab[j * max_nodes + i] = dist;
            }
        }
        sat
    };

    let saturated_pair_fraction =
        (total_pairs > 0).then_some((saturated_pairs as f32) / (total_pairs as f32));

    PairwiseDistanceSlab {
        slab,
        saturated_pair_fraction,
    }
}

#[inline]
fn count_pairwise_overlap_full(row_a: &[u8], row_b: &[u8]) -> (u32, u32) {
    count_pairwise_mismatches_and_shared(row_a, row_b, CENTROID_GAP_BYTE)
}

#[inline]
fn count_pairwise_overlap_masked(row_a: &[u8], row_b: &[u8], active_cols: &[u16]) -> (u32, u32) {
    let mut mismatches = 0u32;
    let mut shared = 0u32;
    for &c_u16 in active_cols {
        let c = c_u16 as usize;
        let a = row_a[c];
        let b = row_b[c];
        if a != CENTROID_GAP_BYTE && b != CENTROID_GAP_BYTE {
            shared += 1;
            mismatches += u32::from(a != b);
        }
    }
    (mismatches, shared)
}

/// Converts canonical pairwise `(mismatches, shared)` counts to `(distance, is_saturated)`.
///
/// Under [`EvolutionaryDistanceMetric::KimuraProtein`], $d = -\ln(1 - p - 0.2 p^2)$ reaches
/// `MAX_EVOLUTIONARY_DISTANCE = 5.0` substitutions/site at $\arg = e^{-5} \approx 0.006738$
/// ($p \approx 0.8491$); both `arg <= 1e-3` and `arg in (1e-3, exp(-5.0)]` saturate cleanly at
/// `MAX_EVOLUTIONARY_DISTANCE = 5.0`.
#[inline]
fn compute_distance_from_counts(
    mismatches: u32,
    shared: u32,
    metric: EvolutionaryDistanceMetric,
) -> (f32, bool) {
    if shared == 0 {
        return (MAX_EVOLUTIONARY_DISTANCE, true);
    }
    if mismatches == 0 {
        return (0.0, false);
    }
    let p = (mismatches as f32) / (shared as f32);
    match metric {
        EvolutionaryDistanceMetric::UncorrectedP => (p.clamp(0.0, 1.0), mismatches == shared),
        EvolutionaryDistanceMetric::KimuraProtein => {
            let arg = 1.0 - p - 0.2 * p * p;
            if arg <= 1e-3 {
                (MAX_EVOLUTIONARY_DISTANCE, true)
            } else {
                let d = (-arg.ln()).clamp(0.0, MAX_EVOLUTIONARY_DISTANCE);
                (d, d >= MAX_EVOLUTIONARY_DISTANCE - SATURATION_EPS)
            }
        }
        EvolutionaryDistanceMetric::LgGamma4Ml => (MAX_EVOLUTIONARY_DISTANCE, true),
    }
}

/// Accumulates unordered canonical amino-acid pair counts into a stack-allocated 210-entry
/// upper-triangle histogram (`[u32; 210]`), returning `(counts, shared, mismatches)`.
fn accumulate_unordered_pair_counts(
    row_a: &[u8],
    row_b: &[u8],
    active_cols: Option<&[u16]>,
) -> ([u32; UPPER_TRI_PAIRS], u32, u32) {
    let mut counts = [0u32; UPPER_TRI_PAIRS];
    let mut shared = 0u32;
    let mut mismatches = 0u32;
    if let Some(cols) = active_cols {
        for &c_u16 in cols {
            let c = usize::from(c_u16);
            let a = row_a[c];
            let b = row_b[c];
            if a < CANONICAL_AA_COUNT && b < CANONICAL_AA_COUNT {
                shared += 1;
                mismatches += u32::from(a != b);
                counts[upper_tri_pair_index(usize::from(a), usize::from(b))] += 1;
            }
        }
    } else {
        for (&a, &b) in row_a.iter().zip(row_b.iter()) {
            if a < CANONICAL_AA_COUNT && b < CANONICAL_AA_COUNT {
                shared += 1;
                mismatches += u32::from(a != b);
                counts[upper_tri_pair_index(usize::from(a), usize::from(b))] += 1;
            }
        }
    }
    (counts, shared, mismatches)
}

/// Evaluates the pairwise LG+Γ4 log-likelihood $\tilde{\ell}(t) = \sum_{a \le b} N_{ab} \ln \bar{P}_{ab}(t)$
/// (up to the $t$-independent stationary constant) using the factorized 20-mode Gamma mixture.
#[inline]
fn eval_lg_gamma4_ll(table: &LgGamma4ModeTable, active_pairs: &[(u8, f64)], t: f64) -> f64 {
    let mut w0 = [0.0_f64; 20];
    for (m, slot) in w0.iter_mut().enumerate() {
        let lam = table.eigenvalues[m];
        let mut acc = 0.0_f64;
        for &rate in &GAMMA4_ALPHA1_RATES {
            acc += (lam * f64::from(rate) * t).exp();
        }
        *slot = 0.25 * acc;
    }
    let mut ll = 0.0_f64;
    for &(pidx, count) in active_pairs {
        let mp = &table.mode_products[usize::from(pidx)];
        let mut p = 0.0_f64;
        for m in 0..20 {
            p += mp[m] * w0[m];
        }
        ll += count * p.max(f64::MIN_POSITIVE).ln();
    }
    ll
}

/// Evaluates `(\tilde{\ell}(t), \tilde{\ell}'(t), \tilde{\ell}''(t))` analytically at `t`.
#[inline]
fn eval_lg_gamma4_ll_and_derivs(
    table: &LgGamma4ModeTable,
    active_pairs: &[(u8, f64)],
    t: f64,
) -> (f64, f64, f64) {
    let mut w0 = [0.0_f64; 20];
    let mut w1 = [0.0_f64; 20];
    let mut w2 = [0.0_f64; 20];
    for m in 0..20 {
        let lam = table.eigenvalues[m];
        let mut a0 = 0.0_f64;
        let mut a1 = 0.0_f64;
        let mut a2 = 0.0_f64;
        for &rate in &GAMMA4_ALPHA1_RATES {
            let lr = lam * f64::from(rate);
            let e = (lr * t).exp();
            a0 += e;
            a1 += lr * e;
            a2 += lr * lr * e;
        }
        w0[m] = 0.25 * a0;
        w1[m] = 0.25 * a1;
        w2[m] = 0.25 * a2;
    }
    let mut ll = 0.0_f64;
    let mut d1 = 0.0_f64;
    let mut d2 = 0.0_f64;
    for &(pidx, count) in active_pairs {
        let mp = &table.mode_products[usize::from(pidx)];
        let mut p = 0.0_f64;
        let mut dp = 0.0_f64;
        let mut d2p = 0.0_f64;
        for m in 0..20 {
            let c = mp[m];
            p += c * w0[m];
            dp += c * w1[m];
            d2p += c * w2[m];
        }
        let p_safe = p.max(f64::MIN_POSITIVE);
        ll += count * p_safe.ln();
        let ratio = dp / p_safe;
        d1 += count * ratio;
        d2 += count * ((d2p / p_safe) - ratio * ratio);
    }
    (ll, d1, d2)
}

/// Solves the 1D pairwise Le & Gascuel (2008) + Yang (1994) discrete Γ4 (`alpha = 1.0`) maximum
/// likelihood distance over `[LG_ML_T_MIN, MAX_EVOLUTIONARY_DISTANCE]`, returning `(dist, is_saturated)`
/// (`INV-E59-LGGAMMA4-ML-2`).
#[expect(
    clippy::cast_possible_truncation,
    reason = "pidx < 210 fits in u8, and clamped ML distance in [0.0, 5.0] fits cleanly in f32"
)]
pub(crate) fn compute_lg_gamma4_ml_distance(
    row_a: &[u8],
    row_b: &[u8],
    active_cols: Option<&[u16]>,
) -> (f32, bool) {
    let (counts, shared, mismatches) = accumulate_unordered_pair_counts(row_a, row_b, active_cols);
    if shared == 0 {
        return (MAX_EVOLUTIONARY_DISTANCE, true);
    }
    if mismatches == 0 {
        return (0.0, false);
    }

    let mut active_pairs = [(0u8, 0.0_f64); UPPER_TRI_PAIRS];
    let mut n_active = 0usize;
    for (pidx, &cnt) in counts.iter().enumerate() {
        if cnt > 0 {
            active_pairs[n_active] = (pidx as u8, f64::from(cnt));
            n_active += 1;
        }
    }
    let pairs = &active_pairs[..n_active];
    let table = &*LG_GAMMA4_MODE_TABLE;
    let t_max = f64::from(MAX_EVOLUTIONARY_DISTANCE);

    // 1. Coarse global grid scan over [1e-6, 5.0] to bracket the global maximum cleanly.
    let mut best_idx = 0usize;
    let mut best_ll = f64::NEG_INFINITY;
    for (idx, &t) in LG_ML_BRACKET_GRID.iter().enumerate() {
        let ll = eval_lg_gamma4_ll(table, pairs, t);
        if ll > best_ll {
            best_ll = ll;
            best_idx = idx;
        }
    }

    // 2. Check boundary monotonicity before interior refinement.
    if best_idx == 0 {
        let (_, d1_lo, _) = eval_lg_gamma4_ll_and_derivs(table, pairs, LG_ML_T_MIN);
        if d1_lo <= 0.0 {
            return (LG_ML_T_MIN as f32, false);
        }
    }
    if best_idx == LG_ML_BRACKET_GRID.len() - 1 {
        let (_, d1_hi, _) = eval_lg_gamma4_ll_and_derivs(table, pairs, t_max);
        if d1_hi >= 0.0 {
            return (MAX_EVOLUTIONARY_DISTANCE, true);
        }
    }

    // 3. Safeguarded Newton-Raphson with midpoint bisection fallback inside [lo, hi].
    let mut lo = LG_ML_BRACKET_GRID[best_idx.saturating_sub(1)];
    let mut hi = LG_ML_BRACKET_GRID[(best_idx + 1).min(LG_ML_BRACKET_GRID.len() - 1)];
    let mut t = LG_ML_BRACKET_GRID[best_idx];
    let mut best_t = t;
    let mut best_opt_ll = best_ll;

    for _ in 0..28 {
        let (ll, d1, d2) = eval_lg_gamma4_ll_and_derivs(table, pairs, t);
        if ll > best_opt_ll {
            best_opt_ll = ll;
            best_t = t;
        }
        if d1.abs() <= 1e-9 || (hi - lo) <= LG_ML_TOL * (1.0 + t) {
            break;
        }
        if d1 > 0.0 {
            lo = lo.max(t);
        } else {
            hi = hi.min(t);
        }
        let next_t = if d2 < -1e-12 {
            let cand = t - d1 / d2;
            if cand > lo && cand < hi {
                cand
            } else {
                f64::midpoint(lo, hi)
            }
        } else {
            f64::midpoint(lo, hi)
        };
        if (next_t - t).abs() <= LG_ML_TOL * 0.25 * (1.0 + t) {
            let (ll_next, _, _) = eval_lg_gamma4_ll_and_derivs(table, pairs, next_t);
            if ll_next > best_opt_ll {
                best_t = next_t;
            }
            break;
        }
        t = next_t;
    }

    let dist = (best_t as f32).clamp(0.0, MAX_EVOLUTIONARY_DISTANCE);
    let saturated = dist >= MAX_EVOLUTIONARY_DISTANCE - SATURATION_EPS;
    (dist, saturated)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pvault_core::types::Residue;

    fn encode_row(s: &str) -> Vec<u8> {
        s.bytes()
            .map(|b| {
                if b == b'-' {
                    CENTROID_GAP_BYTE
                } else {
                    Residue::from_ascii(b).expect("residue").as_u8()
                }
            })
            .collect()
    }

    #[test]
    fn ambiguous_residues_skipped_symmetrically_in_full_and_masked_kimura_paths() {
        // 1. All-X pair must never count X == X as an identity (shared == 0 -> MAX_EVOLUTIONARY_DISTANCE)
        let mut all_x = encode_row("XXXXXXXX");
        all_x.extend(encode_row("XXXXXXXX"));
        for &metric in &[
            EvolutionaryDistanceMetric::KimuraProtein,
            EvolutionaryDistanceMetric::UncorrectedP,
            EvolutionaryDistanceMetric::LgGamma4Ml,
        ] {
            let out_x = compute_pairwise_distance_slab(
                &all_x,
                2,
                8,
                3,
                metric,
                ColumnOccupancyThreshold::default(),
            );
            assert_eq!(out_x.slab[1], MAX_EVOLUTIONARY_DISTANCE);
            assert_eq!(out_x.saturated_pair_fraction, Some(1.0));
        }

        // 2. Mixed canonical + all 6 ambiguous codes (B, Z, J, U, O, X):
        //    First 4 cols are identical canonical `ACDE`; last 6 cols are `BZJUOX` vs `ACDEFG`.
        //    Ambiguous sites must be excluded symmetrically -> 0 mismatches / 4 shared -> d == 0.0.
        let mut mixed = encode_row("ACDEBZJUOX");
        mixed.extend(encode_row("ACDEACDEFG"));
        for &metric in &[
            EvolutionaryDistanceMetric::KimuraProtein,
            EvolutionaryDistanceMetric::UncorrectedP,
            EvolutionaryDistanceMetric::LgGamma4Ml,
        ] {
            let out_full = compute_pairwise_distance_slab(
                &mixed,
                2,
                10,
                3,
                metric,
                ColumnOccupancyThreshold::new_clamped(0.0),
            );
            assert_eq!(
                out_full.slab[1], 0.0,
                "Full path must ignore B/Z/J/U/O/X mismatches for {metric:?}"
            );
            assert_eq!(out_full.saturated_pair_fraction, Some(0.0));
            let out_masked = compute_pairwise_distance_slab(
                &mixed,
                2,
                10,
                3,
                metric,
                ColumnOccupancyThreshold::new_clamped(1.0),
            );
            assert_eq!(
                out_masked.slab[1], 0.0,
                "Masked path must ignore B/Z/J/U/O/X mismatches for {metric:?}"
            );
        }

        // 3. Partial canonical divergence with ambiguous tail (`ACDE` vs `ACFG`, 2/4 mismatches -> p = 0.5)
        //    plus `XXXXXX` vs `XXXXXX` (must NOT dilute p from 0.5 to 0.2!).
        let mut partial = encode_row("ACDEXXXXXX");
        partial.extend(encode_row("ACFGXXXXXX"));
        let out_p = compute_pairwise_distance_slab(
            &partial,
            2,
            10,
            3,
            EvolutionaryDistanceMetric::UncorrectedP,
            ColumnOccupancyThreshold::new_clamped(0.0),
        );
        assert!(
            (out_p.slab[1] - 0.5).abs() < 1e-6,
            "X==X must not dilute p=0.5, got {}",
            out_p.slab[1]
        );
        let out_k = compute_pairwise_distance_slab(
            &partial,
            2,
            10,
            3,
            EvolutionaryDistanceMetric::KimuraProtein,
            ColumnOccupancyThreshold::new_clamped(0.0),
        );
        let expected_kimura = -(1.0f32 - 0.5 - 0.2 * 0.25).ln();
        assert!(
            (out_k.slab[1] - expected_kimura).abs() < 1e-5,
            "Expected Kimura(0.5)={expected_kimura}, got {}",
            out_k.slab[1]
        );

        // 4. Kimura saturation reconciles cleanly with MAX_EVOLUTIONARY_DISTANCE = 5.0 at p >= 0.8491
        assert_eq!(
            compute_distance_from_counts(85, 100, EvolutionaryDistanceMetric::KimuraProtein),
            (MAX_EVOLUTIONARY_DISTANCE, true)
        );
        let (d84, sat84) =
            compute_distance_from_counts(84, 100, EvolutionaryDistanceMetric::KimuraProtein);
        assert!(d84 < MAX_EVOLUTIONARY_DISTANCE && !sat84);
    }

    #[test]
    fn lg_gamma4_ml_symmetry_twilight_discrimination_long_seq_and_optimality() {
        // 1. Twilight-zone (15% ID = 15/100 matches): Kimura saturates at 5.0, while LG+Gamma4 ML
        //    stays finite and discriminates conservative substitutions (I<->V, D<->E, K<->R) from
        //    radical substitutions (W<->G, C<->P, F<->D).
        let base_cons = "ACDEFGHIKLMNPQR".to_owned() + &"IVDEKR".repeat(14) + "I";
        let mut_cons = "ACDEFGHIKLMNPQR".to_owned() + &"VIEDRK".repeat(14) + "V";
        let base_rad = "ACDEFGHIKLMNPQR".to_owned() + &"WGCFPY".repeat(14) + "W";
        let mut_rad = "ACDEFGHIKLMNPQR".to_owned() + &"GWFDCP".repeat(14) + "G";
        assert_eq!(base_cons.len(), 100);
        assert_eq!(mut_cons.len(), 100);
        assert_eq!(base_rad.len(), 100);
        assert_eq!(mut_rad.len(), 100);

        let a_cons = encode_row(&base_cons);
        let b_cons = encode_row(&mut_cons);
        let a_rad = encode_row(&base_rad);
        let b_rad = encode_row(&mut_rad);

        let (d_cons_ab, sat_cons) = compute_lg_gamma4_ml_distance(&a_cons, &b_cons, None);
        let (d_cons_ba, _) = compute_lg_gamma4_ml_distance(&b_cons, &a_cons, None);
        assert_eq!(
            d_cons_ab.to_bits(),
            d_cons_ba.to_bits(),
            "LG+Gamma4 ML must be bit-symmetric"
        );
        assert!(
            d_cons_ab > 0.5 && d_cons_ab < MAX_EVOLUTIONARY_DISTANCE && !sat_cons,
            "Conservative 15%-ID pair should be finite and unsaturated under LG+Gamma4 ML, got {d_cons_ab}"
        );

        let (d_rad, _) = compute_lg_gamma4_ml_distance(&a_rad, &b_rad, None);
        assert!(
            d_rad > d_cons_ab + 0.5,
            "Radical 15%-ID substitutions ({d_rad}) must yield strictly greater ML distance than conservative ({d_cons_ab})"
        );

        // 2. First-order optimality & grid-oracle check on the conservative pair
        let (counts, _, _) = accumulate_unordered_pair_counts(&a_cons, &b_cons, None);
        let pairs: Vec<(u8, f64)> = counts
            .iter()
            .enumerate()
            .filter(|&(_, &c)| c > 0)
            .map(|(i, &c)| (u8::try_from(i).expect("u8"), f64::from(c)))
            .collect();
        let table = &*LG_GAMMA4_MODE_TABLE;
        let t_opt = f64::from(d_cons_ab);
        let (ll_opt, d1_opt, _) = eval_lg_gamma4_ll_and_derivs(table, &pairs, t_opt);
        assert!(
            d1_opt.abs() < 1e-2,
            "Interior MLE derivative must vanish, got d1={d1_opt} at t={t_opt}"
        );
        let ll_left = eval_lg_gamma4_ll(table, &pairs, (t_opt - 0.01).max(LG_ML_T_MIN));
        let ll_right = eval_lg_gamma4_ll(table, &pairs, (t_opt + 0.01).min(5.0));
        assert!(
            ll_opt >= ll_left && ll_opt >= ll_right,
            "MLE t={t_opt} must dominate neighbors: {ll_opt} vs ({ll_left}, {ll_right})"
        );

        // 3. Long-protein single-substitution unclipped distance (L = 20,000, 1 substitution -> t* ~ 5e-5 < 1e-4)
        let long_a = vec![0u8; 20_000]; // all 'A'
        let mut long_b = long_a.clone();
        long_b[10_000] = 19; // 'V'
        let (d_long, sat_long) = compute_lg_gamma4_ml_distance(&long_a, &long_b, None);
        assert!(
            !sat_long && d_long > 1e-5 && d_long < 1e-4,
            "20,000-aa 1-sub pair must resolve unclipped below 1e-4, got {d_long}"
        );
    }

    #[test]
    fn lg_gamma4_ml_parallel_matches_sequential_bit_exact_and_is_subsecond_at_64_leaves() {
        let leaves = 64usize;
        let c_len = 256usize;
        let max_nodes = 2 * leaves - 1;
        let mut matrix = vec![0u8; leaves * c_len];
        for i in 0..leaves {
            for c in 0..c_len {
                matrix[i * c_len + c] = u8::try_from((i * 7 + c * 3 + (i ^ c)) % 20).expect("aa");
            }
        }

        let t0 = std::time::Instant::now();
        let par_out = compute_pairwise_distance_slab(
            &matrix,
            leaves,
            c_len,
            max_nodes,
            EvolutionaryDistanceMetric::LgGamma4Ml,
            ColumnOccupancyThreshold::default(),
        );
        let elapsed = t0.elapsed();
        assert!(
            elapsed.as_millis() < 1_000,
            "64-leaf 256-col parallel LgGamma4Ml took {elapsed:?} (expected < 1s)"
        );

        // Verify bit-exact parity against direct sequential calls across sample pairs.
        for i in [0usize, 1, 17, 31, 62] {
            for j in (i + 1)..leaves {
                let row_i = &matrix[i * c_len..(i + 1) * c_len];
                let row_j = &matrix[j * c_len..(j + 1) * c_len];
                let (seq_d, _) = compute_lg_gamma4_ml_distance(row_i, row_j, None);
                assert_eq!(
                    par_out.slab[i * max_nodes + j].to_bits(),
                    seq_d.to_bits(),
                    "Parallel LgGamma4Ml must match sequential bit-for-bit at ({i},{j})"
                );
                assert_eq!(
                    par_out.slab[j * max_nodes + i].to_bits(),
                    seq_d.to_bits(),
                    "Parallel LgGamma4Ml slab must be bit-symmetric at ({j},{i})"
                );
            }
        }
    }
}
