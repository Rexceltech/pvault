//! Pairwise Evolutionary Distance Matrix (Kimura & Uncorrected p-distance) (`pvault_query::reader::tree::distance`).

use super::{ColumnOccupancyThreshold, EvolutionaryDistanceMetric, MAX_EVOLUTIONARY_DISTANCE};
use pvault_codec::delta_codec::CENTROID_GAP_BYTE;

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
    for i in 0..total_leaves {
        let row = &aligned_matrix[i * c_len..(i + 1) * c_len];
        for (c, &b) in row.iter().enumerate() {
            if b != CENTROID_GAP_BYTE {
                col_non_gap[c] += 1;
            }
        }
    }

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
        let row_i = &aligned_matrix[i * c_len..(i + 1) * c_len];
        for j in (i + 1)..total_leaves {
            let row_j = &aligned_matrix[j * c_len..(j + 1) * c_len];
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
    let mut mismatches = 0u32;
    let mut shared = 0u32;
    for (&a, &b) in row_a.iter().zip(row_b) {
        if a != CENTROID_GAP_BYTE && b != CENTROID_GAP_BYTE {
            shared += 1;
            mismatches += u32::from(a != b);
        }
    }
    (mismatches, shared)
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
