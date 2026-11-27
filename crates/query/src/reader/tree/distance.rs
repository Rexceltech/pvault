//! Pairwise Evolutionary Distance Matrix (Kimura & Uncorrected p-distance) (`pvault_query::reader::tree::distance`).

use super::{ColumnOccupancyThreshold, EvolutionaryDistanceMetric, MAX_EVOLUTIONARY_DISTANCE};
use pvault_codec::delta_codec::CENTROID_GAP_BYTE;
use pvault_core::simd::count_pairwise_mismatches_and_shared;

/// Number of canonical standard amino acids (`Residue::A..=Residue::Y`, `0..20`).
/// Extended/ambiguous codes (`B = 20, Z = 21, J = 22, U = 23, O = 24, X = 25`) and
/// `CENTROID_GAP_BYTE` (`255`) are excluded symmetrically from pairwise identity and divergence counts.
const CANONICAL_AA_COUNT: u8 = 20;

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "total_leaves <= 512, min_col_occupancy >= 0.0, and c_len <= u16::MAX"
)]
pub(super) fn compute_pairwise_distance_slab(
    aligned_matrix: &[u8],
    total_leaves: usize,
    c_len: usize,
    max_nodes: usize,
    metric: EvolutionaryDistanceMetric,
    min_col_occupancy: ColumnOccupancyThreshold,
) -> Vec<f32> {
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

    // Zero-allocation fast path when no ambiguous/extended residues (`B, Z, J, U, O, X`) exist;
    // otherwise materialize a single flat normalized slab mapping `b >= 20 -> CENTROID_GAP_BYTE`
    // so both full-column SIMD and masked-column overlap loops skip ambiguous sites symmetrically.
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

    for i in 0..total_leaves {
        let row_i = &matrix[i * c_len..(i + 1) * c_len];
        for j in (i + 1)..total_leaves {
            let row_j = &matrix[j * c_len..(j + 1) * c_len];
            let (mismatches, shared) = if all_cols_active {
                count_pairwise_overlap_full(row_i, row_j)
            } else {
                count_pairwise_overlap_masked(row_i, row_j, &active_cols)
            };
            let dist = compute_distance_from_counts(mismatches, shared, metric);
            slab[i * max_nodes + j] = dist;
            slab[j * max_nodes + i] = dist;
        }
    }

    slab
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

/// Converts canonical pairwise `(mismatches, shared)` counts to evolutionary distance.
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
) -> f32 {
    if shared == 0 {
        return MAX_EVOLUTIONARY_DISTANCE;
    }
    if mismatches == 0 {
        return 0.0;
    }
    let p = (mismatches as f32) / (shared as f32);
    match metric {
        EvolutionaryDistanceMetric::UncorrectedP => p.clamp(0.0, 1.0),
        EvolutionaryDistanceMetric::KimuraProtein => {
            let arg = 1.0 - p - 0.2 * p * p;
            if arg <= 1e-3 {
                MAX_EVOLUTIONARY_DISTANCE
            } else {
                (-arg.ln()).clamp(0.0, MAX_EVOLUTIONARY_DISTANCE)
            }
        }
    }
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
        let slab_x = compute_pairwise_distance_slab(
            &all_x,
            2,
            8,
            3,
            EvolutionaryDistanceMetric::KimuraProtein,
            ColumnOccupancyThreshold::default(),
        );
        assert_eq!(slab_x[1], MAX_EVOLUTIONARY_DISTANCE);

        // 2. Mixed canonical + all 6 ambiguous codes (B, Z, J, U, O, X):
        //    First 4 cols are identical canonical `ACDE`; last 6 cols are `BZJUOX` vs `ACDEFG`.
        //    Ambiguous sites must be excluded symmetrically -> 0 mismatches / 4 shared -> d == 0.0.
        let mut mixed = encode_row("ACDEBZJUOX");
        mixed.extend(encode_row("ACDEACDEFG"));
        for &metric in &[
            EvolutionaryDistanceMetric::KimuraProtein,
            EvolutionaryDistanceMetric::UncorrectedP,
        ] {
            let slab_full = compute_pairwise_distance_slab(
                &mixed,
                2,
                10,
                3,
                metric,
                ColumnOccupancyThreshold::new_clamped(0.0),
            );
            assert_eq!(
                slab_full[1], 0.0,
                "Full SIMD path must ignore B/Z/J/U/O/X mismatches for {metric:?}"
            );
            // Masked path (min_col_occupancy = 1.0 filters out cols 4..10 where col_non_gap == 1)
            let slab_masked = compute_pairwise_distance_slab(
                &mixed,
                2,
                10,
                3,
                metric,
                ColumnOccupancyThreshold::new_clamped(1.0),
            );
            assert_eq!(
                slab_masked[1], 0.0,
                "Masked path must ignore B/Z/J/U/O/X mismatches for {metric:?}"
            );
        }

        // 3. Partial canonical divergence with ambiguous tail (`ACDE` vs `ACFG`, 2/4 mismatches -> p = 0.5)
        //    plus `XXXXXX` vs `XXXXXX` (must NOT dilute p from 0.5 to 0.2!).
        let mut partial = encode_row("ACDEXXXXXX");
        partial.extend(encode_row("ACFGXXXXXX"));
        let slab_p = compute_pairwise_distance_slab(
            &partial,
            2,
            10,
            3,
            EvolutionaryDistanceMetric::UncorrectedP,
            ColumnOccupancyThreshold::new_clamped(0.0),
        );
        assert!(
            (slab_p[1] - 0.5).abs() < 1e-6,
            "X==X must not dilute p=0.5, got {}",
            slab_p[1]
        );
        let slab_k = compute_pairwise_distance_slab(
            &partial,
            2,
            10,
            3,
            EvolutionaryDistanceMetric::KimuraProtein,
            ColumnOccupancyThreshold::new_clamped(0.0),
        );
        let expected_kimura = -(1.0f32 - 0.5 - 0.2 * 0.25).ln();
        assert!(
            (slab_k[1] - expected_kimura).abs() < 1e-5,
            "Expected Kimura(0.5)={expected_kimura}, got {}",
            slab_k[1]
        );

        // 4. Kimura saturation reconciles cleanly with MAX_EVOLUTIONARY_DISTANCE = 5.0 at p >= 0.8491
        assert_eq!(
            compute_distance_from_counts(85, 100, EvolutionaryDistanceMetric::KimuraProtein),
            MAX_EVOLUTIONARY_DISTANCE
        );
        assert!(
            compute_distance_from_counts(84, 100, EvolutionaryDistanceMetric::KimuraProtein)
                < MAX_EVOLUTIONARY_DISTANCE
        );
    }
}
