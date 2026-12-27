//! Clade Conservation, Effective MSA Depth (`Neff`), & Zero-Shot Epistatic DMS Engine
//! (`pvault_query::reader::conservation`).

use crate::reader::VaultReader;
use pvault_codec::delta_codec::{
    CENTROID_GAP_BYTE, DeltaDecodeContext, accumulate_record_column_counts_with_lut,
    decode_record_to_centroid_columns_with_lut_into,
};
use pvault_core::blosum::{BLOSUM62_BG_PROBS, blosum62_dirichlet_column_delta_e};
use pvault_core::types::{
    CentroidCol0, ClusterId, ClusterMemberRole, LogoResidueCount, Residue, SeqId,
};
use pvault_storage::backend::VaultStorage;
use rayon::prelude::*;
use roaring::RoaringBitmap;

/// Minimum observed non-gap residues required in a column before `ConstructViolation` is emitted.
pub const MIN_VIOLATION_NON_GAP_COUNT: u32 = 5;

/// Minimum Ekeberg-weighted effective column depth (`neff_col >= 5.0`) required before a column
/// can qualify as ultraconserved (`INV-W1-CONSERVATION-NEFF-6`), preventing `10×`/`100×`
/// identical clones (`neff == 1.0`) from passing `is_ultraconserved()`.
pub const MIN_ULTRACONSERVED_NEFF_COL: f32 = 5.0;

/// Canonical Ekeberg et al. (2013) *Physical Review E* 87(1), 012707 sequence-reweighting
/// identity threshold numerator (`4/5 = 0.80`, `INV-S3A-5`).
pub const NEFF_EKEBERG_IDENTITY_NUMERATOR: u32 = 4;

/// Canonical Ekeberg et al. (2013) sequence-reweighting identity threshold denominator (`4/5 = 0.80`).
pub const NEFF_EKEBERG_IDENTITY_DENOMINATOR: u32 = 5;

/// Maximum strided MSA rows decoded in-pass for single-cluster Ekeberg (2013) `Neff` (`INV-S3A-5`).
///
/// Single-cluster conservation profiles (`conservation.rs`) cap strided sampling at `1,024` rows
/// (`1 MiB` nominal L2 matrix budget via [`ekeberg_sample_cap_for_len`], matching hoisted
/// `MAX_EPISTASIS_SAMPLED_ROWS = 1,024` so genuinely deep primary clusters accurately clear
/// `POOLED_EPISTASIS_SHALLOW_NEFF_THRESHOLD = 100.0` without redundant pooling), whereas pooled
/// epistasis tables (`epistasis_pool.rs`) accumulate up to `2,048` Pass-1 / `4,096` extended rows
/// for linear column conservation and GEMME before exact `<= 1,024`-row bitmask stratification.
pub const NEFF_EKEBERG_MAX_SAMPLED_ROWS: usize = 1_024;

/// Minimum strided row sample floor on very long centroids so small/medium clusters stay exact.
pub const NEFF_EKEBERG_MIN_SAMPLED_ROWS: usize = 128;

/// Nominal L2-resident flat matrix byte budget (`1 MiB`) bounding single-cluster `Neff` work.
pub const NEFF_EKEBERG_MATRIX_BUDGET_BYTES: usize = 1_048_576;

/// Canonical gap / non-canonical sentinel boundary (`0..20` = canonical AA, `>= 20` = gap/ambiguous).
const EKEBERG_CANONICAL_AA_COUNT: u8 = 20;

#[inline]
fn ekeberg_sample_cap_for_len(c_len: usize) -> usize {
    NEFF_EKEBERG_MATRIX_BUDGET_BYTES
        .checked_div(c_len)
        .unwrap_or(NEFF_EKEBERG_MAX_SAMPLED_ROWS)
        .clamp(NEFF_EKEBERG_MIN_SAMPLED_ROWS, NEFF_EKEBERG_MAX_SAMPLED_ROWS)
}

/// Unified output of Ekeberg et al. (2013) 80%-identity (`4/5`) symmetric non-gap Jaccard
/// sequence reweighting (`INV-EKEBERG-UNIFIED-2`, `INV-S3A-5`).
#[derive(Clone, Debug, PartialEq)]
pub struct EkebergWeightingResult {
    /// Per-input-row inverse-neighbor weights (`w_s = 1 / m_s` for non-gap rows, `0.0` for all-gap rows).
    pub weights: Vec<f32>,
    /// Bit-exact `N!`-permutation-invariant effective depth `M_eff = sum(1 / m_s)` summed via
    /// ascending-multiplicity histogram in `f64`.
    pub neff: f32,
}

#[derive(Copy, Clone, Debug)]
struct UniqueEkebergRow {
    row_offset: usize,
    non_gap_count: u32,
    multiplicity: u32,
}

const ALL_GAP_ROW_SENTINEL: u32 = u32::MAX;

struct CoalescedEkebergMsa {
    unique: Vec<UniqueEkebergRow>,
    row_to_unique: Vec<u32>,
    total_valid_rows: usize,
}

#[inline]
fn hash_canonical_row(row: &[u8]) -> (u64, u32) {
    let mut hash = pvault_core::hash::Fnv1a64::new();
    let mut non_gap = 0u32;
    for &b in row {
        let norm = b.min(EKEBERG_CANONICAL_AA_COUNT);
        non_gap += u32::from(norm < EKEBERG_CANONICAL_AA_COUNT);
        hash.update_byte(norm);
    }
    (hash.finish(), non_gap)
}

#[inline]
fn canonical_rows_equal(a: &[u8], b: &[u8]) -> bool {
    a.iter().zip(b.iter()).all(|(&lhs, &rhs)| {
        lhs.min(EKEBERG_CANONICAL_AA_COUNT) == rhs.min(EKEBERG_CANONICAL_AA_COUNT)
    })
}

fn coalesce_unique_canonical_rows(
    flat_msa: &[u8],
    n_rows: usize,
    l_cols: usize,
) -> CoalescedEkebergMsa {
    let mut unique: Vec<UniqueEkebergRow> = Vec::with_capacity(n_rows.min(64));
    let mut row_to_unique: Vec<u32> = vec![ALL_GAP_ROW_SENTINEL; n_rows];
    // Flat open-addressed hash table + intrusive singly-linked chain over `unique` indices
    // (zero jagged `Vec<Vec<_>>` heap allocations).
    let bucket_count = n_rows.saturating_mul(2).max(16).next_power_of_two();
    let bucket_mask = bucket_count - 1;
    let mut bucket_heads: Vec<u32> = vec![ALL_GAP_ROW_SENTINEL; bucket_count];
    let mut unique_hashes: Vec<u64> = Vec::with_capacity(n_rows.min(64));
    let mut unique_next: Vec<u32> = Vec::with_capacity(n_rows.min(64));
    let mut total_valid_rows = 0usize;

    for (r, row_slot) in row_to_unique.iter_mut().enumerate().take(n_rows) {
        let row_offset = r * l_cols;
        let row = &flat_msa[row_offset..row_offset + l_cols];
        let (hash, non_gap_count) = hash_canonical_row(row);
        if non_gap_count == 0 {
            continue;
        }
        total_valid_rows += 1;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "bucket_mask is power-of-two minus one (< 2^31); masking hash to usize index is lossless"
        )]
        let bucket = (hash as usize) & bucket_mask;
        let mut cursor = bucket_heads[bucket];
        let mut matched_idx = None;
        while cursor != ALL_GAP_ROW_SENTINEL {
            let u_idx = cursor as usize;
            let cand = unique[u_idx];
            if unique_hashes[u_idx] == hash
                && cand.non_gap_count == non_gap_count
                && canonical_rows_equal(row, &flat_msa[cand.row_offset..cand.row_offset + l_cols])
            {
                matched_idx = Some(u_idx);
                break;
            }
            cursor = unique_next[u_idx];
        }
        if let Some(u_idx) = matched_idx {
            unique[u_idx].multiplicity = unique[u_idx].multiplicity.saturating_add(1);
            *row_slot = u32::try_from(u_idx).unwrap_or(ALL_GAP_ROW_SENTINEL);
        } else {
            let new_idx = unique.len();
            let new_idx_u32 = u32::try_from(new_idx).unwrap_or(ALL_GAP_ROW_SENTINEL);
            unique.push(UniqueEkebergRow {
                row_offset,
                non_gap_count,
                multiplicity: 1,
            });
            unique_hashes.push(hash);
            unique_next.push(bucket_heads[bucket]);
            bucket_heads[bucket] = new_idx_u32;
            *row_slot = new_idx_u32;
        }
    }
    CoalescedEkebergMsa {
        unique,
        row_to_unique,
        total_valid_rows,
    }
}

fn compute_unique_row_neighbor_counts(
    flat_msa: &[u8],
    l_cols: usize,
    unique: &[UniqueEkebergRow],
) -> Vec<u32> {
    let u_len = unique.len();
    let eval_upper_row = |u: usize, neighbors: &mut [u32]| {
        let row_u_meta = unique[u];
        let row_u = &flat_msa[row_u_meta.row_offset..row_u_meta.row_offset + l_cols];
        let u_s = row_u_meta.non_gap_count;
        let mult_u = row_u_meta.multiplicity;
        neighbors[u] = neighbors[u].saturating_add(mult_u);
        for v in (u + 1)..u_len {
            let row_v_meta = unique[v];
            let u_t = row_v_meta.non_gap_count;
            let u_min = u_s.min(u_t);
            let u_max = u_s.max(u_t);
            if u64::from(u_min) * u64::from(NEFF_EKEBERG_IDENTITY_DENOMINATOR)
                < u64::from(u_max) * u64::from(NEFF_EKEBERG_IDENTITY_NUMERATOR)
            {
                continue;
            }
            let row_v = &flat_msa[row_v_meta.row_offset..row_v_meta.row_offset + l_cols];
            if pvault_core::simd::ekeberg_pair_ge_80pct(row_u, row_v, u_s, u_t) {
                neighbors[u] = neighbors[u].saturating_add(row_v_meta.multiplicity);
                neighbors[v] = neighbors[v].saturating_add(mult_u);
            }
        }
    };

    if u_len >= 128 {
        (0..u_len)
            .into_par_iter()
            .fold(
                || vec![0u32; u_len],
                |mut local, u| {
                    eval_upper_row(u, &mut local);
                    local
                },
            )
            .reduce(
                || vec![0u32; u_len],
                |mut a, b| {
                    for (dst, src) in a.iter_mut().zip(b) {
                        *dst = dst.saturating_add(src);
                    }
                    a
                },
            )
    } else {
        let mut neighbors = vec![0u32; u_len];
        for u in 0..u_len {
            eval_upper_row(u, &mut neighbors);
        }
        neighbors
    }
}

#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "Neighbor cardinalities m <= total_valid_rows fit losslessly in f64; M_eff <= n_rows fits cleanly in f32"
)]
fn sum_neff_from_neighbor_histogram(
    unique: &[UniqueEkebergRow],
    neighbors: &[u32],
    total_valid_rows: usize,
) -> f32 {
    let mut count_by_m = vec![0u32; total_valid_rows + 1];
    for (row_meta, &m_u) in unique.iter().zip(neighbors.iter()) {
        let m_idx = usize::try_from(m_u)
            .unwrap_or(total_valid_rows)
            .clamp(1, total_valid_rows);
        count_by_m[m_idx] = count_by_m[m_idx].saturating_add(row_meta.multiplicity);
    }

    let mut m_eff = 0.0f64;
    for (m, &cnt) in count_by_m.iter().enumerate().skip(1) {
        if cnt > 0 {
            m_eff += f64::from(cnt) / (m as f64);
        }
    }
    m_eff as f32
}

/// Computes unified exact Ekeberg et al. (2013) *Physical Review E* 87(1), 012707 `80%` (`4/5`)
/// symmetric non-gap Jaccard inverse-neighbor sequence weights (`weights[r] = 1 / m_r`, `0.0` for
/// all-gap rows) and bit-exact `N!`-permutation-invariant effective depth `neff = sum(1 / m_r)`
/// in a single coalesced upper-triangle SIMD pass (`INV-EKEBERG-UNIFIED-2`, `INV-S3A-5`).
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    reason = "Neighbor counts m_u <= n_rows fit cleanly in f32 for inverse-neighbor sequence weights"
)]
pub fn compute_ekeberg_weights_and_neff(
    flat_msa: &[u8],
    n_rows: usize,
    l_cols: usize,
) -> EkebergWeightingResult {
    if n_rows == 0 || l_cols == 0 || flat_msa.len() < n_rows.saturating_mul(l_cols) {
        return EkebergWeightingResult {
            weights: Vec::new(),
            neff: 0.0,
        };
    }
    let coalesced = coalesce_unique_canonical_rows(flat_msa, n_rows, l_cols);
    if coalesced.total_valid_rows == 0 {
        return EkebergWeightingResult {
            weights: vec![0.0f32; n_rows],
            neff: 0.0,
        };
    }
    if coalesced.unique.len() == 1 {
        let w_valid = 1.0 / (coalesced.unique[0].multiplicity.max(1) as f32);
        let weights = coalesced
            .row_to_unique
            .iter()
            .map(|&u| {
                if u == ALL_GAP_ROW_SENTINEL {
                    0.0
                } else {
                    w_valid
                }
            })
            .collect();
        return EkebergWeightingResult { weights, neff: 1.0 };
    }

    let neighbors = compute_unique_row_neighbor_counts(flat_msa, l_cols, &coalesced.unique);
    let neff =
        sum_neff_from_neighbor_histogram(&coalesced.unique, &neighbors, coalesced.total_valid_rows);
    let weights = coalesced
        .row_to_unique
        .iter()
        .map(|&u| {
            if u == ALL_GAP_ROW_SENTINEL {
                0.0
            } else {
                1.0 / (neighbors[u as usize].max(1) as f32)
            }
        })
        .collect();
    EkebergWeightingResult { weights, neff }
}

/// Computes exact Ekeberg et al. (2013) *Physical Review E* 87(1), 012707 Eq. 5 effective
/// sequence depth (`M_eff = sum(1 / m_s)`) at `80%` (`4/5`) symmetric non-gap Jaccard
/// identity over a flat row-major `n_rows × l_cols` canonical AA matrix (`0..20` = canonical AA,
/// `>= 20` = gap/non-canonical), with bit-exact `N!`-permutation invariance (`INV-S3A-5`).
#[cfg(test)]
#[must_use]
fn compute_ekeberg_neff(flat_msa: &[u8], n_rows: usize, l_cols: usize) -> f32 {
    if n_rows == 0 || l_cols == 0 || flat_msa.len() < n_rows.saturating_mul(l_cols) {
        return 0.0;
    }
    let coalesced = coalesce_unique_canonical_rows(flat_msa, n_rows, l_cols);
    if coalesced.total_valid_rows == 0 {
        return 0.0;
    }
    if coalesced.unique.len() == 1 {
        return 1.0;
    }

    let neighbors = compute_unique_row_neighbor_counts(flat_msa, l_cols, &coalesced.unique);
    sum_neff_from_neighbor_histogram(&coalesced.unique, &neighbors, coalesced.total_valid_rows)
}

/// Population sampling regime for Ekeberg (2013) `Neff` and per-column weighted AA estimation.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum EkebergPopulationBasis {
    /// `flat_msa` (`n_rows`) is the complete evaluated population (e.g., cross-cluster pooled matrix
    /// or un-subsampled cluster); yields `0.0 ULP` exact Ekeberg `M_eff` and `neff_col`.
    ExactMatrix = 1,
    /// `flat_msa` (`n_rows` decoded rows after compaction) is an evenly strided subsample of
    /// `sampled_slot_count` attempted slots (`sampled_valid.len()`) drawn without replacement from
    /// `matched_seq_count` cluster sequences (`D3-H5`). Reduces to `ExactMatrix` whenever
    /// `sampled_slot_count == 0` or `sampled_slot_count >= matched_seq_count as usize`.
    StridedClusterSample {
        matched_seq_count: u32,
        sampled_slot_count: usize,
    } = 2,
}

impl EkebergPopulationBasis {
    #[inline]
    const fn population_cap(self, n_rows: usize) -> u32 {
        match self {
            Self::ExactMatrix => {
                if n_rows > u32::MAX as usize {
                    u32::MAX
                } else {
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "Guarded by n_rows <= u32::MAX"
                    )]
                    {
                        n_rows as u32
                    }
                }
            }
            Self::StridedClusterSample {
                matched_seq_count, ..
            } => matched_seq_count,
        }
    }

    /// Returns `Some((inv_inclusion_prob, n_non_gap_est))` when genuinely strided subsampling is
    /// active (`0 < sampled_slot_count < matched_seq_count`), or `None` when exact un-subsampled
    /// Ekeberg weighting applies (`0.0 ULP` identity).
    #[inline]
    #[expect(
        clippy::cast_precision_loss,
        reason = "Cluster sizes and sampled counts (<= 1024) fit accurately in f64 (53-bit significand)"
    )]
    fn horvitz_thompson_scale(self, n_sample: usize) -> Option<(f64, f64)> {
        let Self::StridedClusterSample {
            matched_seq_count,
            sampled_slot_count,
        } = self
        else {
            return None;
        };
        let n_matched = usize::try_from(matched_seq_count).unwrap_or(usize::MAX);
        if sampled_slot_count == 0 || sampled_slot_count >= n_matched {
            return None;
        }
        let inv_pi = f64::from(matched_seq_count) / (sampled_slot_count as f64);
        let n_non_gap_est = (n_sample as f64) * inv_pi;
        Some((inv_pi, n_non_gap_est))
    }
}

/// Evaluates the Horvitz–Thompson estimated full-cluster 80%-ID neighbor cardinality
/// `E[m_full | m_sample] = 1 + ((N_non_gap_hat - 1) / (n_sample - 1)) * (m_sample - 1)` clamped to
/// `[1.0, N_non_gap_hat]` (`D3-H5`).
#[inline]
#[expect(
    clippy::cast_precision_loss,
    reason = "Sample neighbor counts m_sample <= n_sample <= 1024 fit losslessly in f64"
)]
fn horvitz_thompson_full_neighbor_count(
    m_sample: usize,
    n_sample: usize,
    n_non_gap_est: f64,
) -> f64 {
    if n_sample <= 1 {
        return n_non_gap_est.max(1.0);
    }
    let m_f = m_sample as f64;
    let n_s_minus_1 = (n_sample - 1) as f64;
    let n_pop_minus_1 = (n_non_gap_est - 1.0).max(0.0);
    (1.0 + (n_pop_minus_1 / n_s_minus_1) * (m_f - 1.0)).clamp(1.0, n_non_gap_est.max(1.0))
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "M_eff <= matched_seq_count fits cleanly in f32"
)]
fn sum_neff_from_neighbor_histogram_ht(
    unique: &[UniqueEkebergRow],
    neighbors: &[u32],
    total_valid_rows: usize,
    inv_pi: f64,
    n_non_gap_est: f64,
) -> f32 {
    if total_valid_rows <= 1 {
        return if total_valid_rows == 1 { 1.0 } else { 0.0 };
    }
    let mut count_by_m = vec![0u32; total_valid_rows + 1];
    for (row_meta, &m_u) in unique.iter().zip(neighbors.iter()) {
        let m_idx = usize::try_from(m_u)
            .unwrap_or(total_valid_rows)
            .clamp(1, total_valid_rows);
        count_by_m[m_idx] = count_by_m[m_idx].saturating_add(row_meta.multiplicity);
    }

    let mut m_eff = 0.0f64;
    for (m, &cnt) in count_by_m.iter().enumerate().skip(1) {
        if cnt > 0 {
            let m_full = horvitz_thompson_full_neighbor_count(m, total_valid_rows, n_non_gap_est);
            m_eff += f64::from(cnt) * (inv_pi / m_full);
        }
    }
    m_eff as f32
}

/// Result of Ekeberg (2013) 80%-identity sequence reweighting over the MSA matrix (with unbiased
/// Horvitz–Thompson neighbor-expectation rescaling when `basis` is a strided cluster subsample,
/// `D3-H5`), returning `(neff, neff_per_sqrt_len, per_col_weighted_aa)` in a single pass.
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "Cluster sequence counts and lengths fit cleanly in f32/f64"
)]
fn compute_ekeberg_neff_and_weighted_columns(
    flat_msa: &[u8],
    n_rows: usize,
    l_cols: usize,
    basis: EkebergPopulationBasis,
) -> (f32, f32, Vec<[f32; 20]>) {
    let pop_cap = basis.population_cap(n_rows);
    if pop_cap == 0 || l_cols == 0 {
        return (0.0, 0.0, Vec::new());
    }
    if pop_cap == 1 || n_rows <= 1 || flat_msa.len() < n_rows.saturating_mul(l_cols) {
        let clamped_neff = 1.0f32.clamp(1.0, pop_cap as f32);
        let per_sqrt = clamped_neff / (l_cols.max(1) as f32).sqrt();
        return (clamped_neff, per_sqrt, Vec::new());
    }
    let coalesced = coalesce_unique_canonical_rows(flat_msa, n_rows, l_cols);
    if coalesced.total_valid_rows == 0 {
        let clamped_neff = 1.0f32.clamp(1.0, pop_cap as f32);
        let per_sqrt = clamped_neff / (l_cols.max(1) as f32).sqrt();
        return (clamped_neff, per_sqrt, Vec::new());
    }

    let neighbors = if coalesced.unique.len() == 1 {
        vec![coalesced.unique[0].multiplicity.max(1)]
    } else {
        compute_unique_row_neighbor_counts(flat_msa, l_cols, &coalesced.unique)
    };

    let ht_scale = basis.horvitz_thompson_scale(coalesced.total_valid_rows);
    let mut col_weighted_f64 = vec![[0.0f64; 20]; l_cols];
    for (row_meta, &m_u) in coalesced.unique.iter().zip(neighbors.iter()) {
        let m_idx = usize::try_from(m_u)
            .unwrap_or(coalesced.total_valid_rows)
            .clamp(1, coalesced.total_valid_rows);
        let w_u = match ht_scale {
            Some((inv_pi, n_non_gap_est)) if coalesced.total_valid_rows >= 2 => {
                let m_full = horvitz_thompson_full_neighbor_count(
                    m_idx,
                    coalesced.total_valid_rows,
                    n_non_gap_est,
                );
                f64::from(row_meta.multiplicity) * (inv_pi / m_full)
            }
            Some(_) => {
                // Single non-gap observation in a strided sample: fail conservative (no extrapolation).
                1.0
            }
            None => f64::from(row_meta.multiplicity) / (m_idx as f64),
        };
        let row = &flat_msa[row_meta.row_offset..row_meta.row_offset + l_cols];
        for (c, &b) in row.iter().enumerate() {
            if b < EKEBERG_CANONICAL_AA_COUNT {
                col_weighted_f64[c][usize::from(b)] += w_u;
            }
        }
    }

    let raw_neff = match ht_scale {
        Some((inv_pi, n_non_gap_est)) => sum_neff_from_neighbor_histogram_ht(
            &coalesced.unique,
            &neighbors,
            coalesced.total_valid_rows,
            inv_pi,
            n_non_gap_est,
        ),
        None => sum_neff_from_neighbor_histogram(
            &coalesced.unique,
            &neighbors,
            coalesced.total_valid_rows,
        ),
    };
    let clamped_neff = raw_neff.clamp(1.0, pop_cap as f32);
    let per_sqrt = clamped_neff / (l_cols.max(1) as f32).sqrt();

    let col_weighted_f32: Vec<[f32; 20]> = col_weighted_f64
        .into_iter()
        .map(|row| {
            let mut out = [0.0f32; 20];
            for (dst, src) in out.iter_mut().zip(row) {
                *dst = src as f32;
            }
            out
        })
        .collect();
    (clamped_neff, per_sqrt, col_weighted_f32)
}

/// Applies Ekeberg-reweighted canonical amino acid frequencies and weighted effective column
/// depth `neff_col = sum(w_s * I[a_{s,i} < 20])` to finalized column stats, keeping
/// `aa_frequencies`, `dominant_residue`, `top_residues`, `neff_col`, `shannon_entropy_bits`,
/// `smoothed_entropy_bits`, `info_content_bits`, and `dms_delta_e` mutually self-consistent
/// (`INV-5`, `INV-W1-CONSERVATION-NEFF-6`).
fn apply_ekeberg_reweighted_column_stats(
    columns: &mut [ColumnConservationStats],
    centroid: &[Residue],
    col_counts: &[[u32; Residue::COUNT]],
    weighted_cols: &[[f32; 20]],
    neff: f32,
) {
    let max_entropy_bits = 20.0f32.log2();
    for (col_idx, (col, &centroid_aa)) in columns.iter_mut().zip(centroid.iter()).enumerate() {
        let canon_total: u32 = col_counts
            .get(col_idx)
            .map_or(0, |cnt| cnt[..20].iter().sum());
        #[expect(
            clippy::cast_precision_loss,
            reason = "canon_total in a single cluster fits cleanly in f32"
        )]
        let canon_total_f = canon_total as f32;
        let neff_col = if let Some(w_aa) = weighted_cols.get(col_idx) {
            let w_sum: f32 = w_aa.iter().copied().sum();
            if w_sum.is_finite() && w_sum > 0.0 {
                let inv_w = 1.0 / w_sum;
                let mut aa_freqs = [0.0f32; 20];
                let mut entropy = 0.0f32;
                for (&wa, dst) in w_aa.iter().zip(aa_freqs.iter_mut()) {
                    if wa > 0.0 {
                        let p = wa * inv_w;
                        *dst = p;
                        entropy -= p * p.log2();
                    }
                }
                entropy = entropy.clamp(0.0, max_entropy_bits);
                col.aa_frequencies = aa_freqs;
                col.shannon_entropy_bits = entropy;
                col.info_content_bits =
                    (col.occupancy * (max_entropy_bits - entropy).max(0.0)).max(0.0);
                if let Some(dom) = dominant_canonical_residue_from_freqs(&aa_freqs) {
                    col.dominant_residue = dom;
                }
                col.top_residues =
                    top_residues_from_weighted_freqs(&aa_freqs, canon_total, centroid_aa);
                w_sum.clamp(0.0, canon_total_f.min(neff.max(0.0)))
            } else {
                (neff * col.occupancy).clamp(0.0, canon_total_f.min(neff.max(0.0)))
            }
        } else {
            (neff * col.occupancy).clamp(0.0, canon_total_f.min(neff.max(0.0)))
        };
        col.neff_col = neff_col;
        col.smoothed_entropy_bits =
            compute_dirichlet_smoothed_entropy_bits_from_freqs(&col.aa_frequencies, neff_col);
        col.dms_delta_e =
            blosum62_dirichlet_column_delta_e(&col.aa_frequencies, neff_col, centroid_aa);
    }
}

/// Computes `(neff, neff_per_sqrt_len)` from a flat sampled MSA matrix under Ekeberg et al. (2013)
/// 80%-identity reweighting, clamping non-empty clades to `[1.0, matched_seq_count]` (`INV-S3A-5`).
#[cfg(test)]
#[inline]
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    reason = "Cluster sequence counts and centroid length fit cleanly in f32 for Neff ratios"
)]
pub(crate) fn compute_ekeberg_neff_and_per_sqrt_len(
    flat_msa: &[u8],
    n_rows: usize,
    l_cols: usize,
    matched_seq_count: u32,
) -> (f32, f32) {
    if matched_seq_count == 0 || l_cols == 0 {
        return (0.0, 0.0);
    }
    let raw_neff = if matched_seq_count == 1 || n_rows <= 1 {
        1.0
    } else {
        compute_ekeberg_neff(flat_msa, n_rows, l_cols)
    };
    let clamped_neff = raw_neff.clamp(1.0, matched_seq_count as f32);
    let per_sqrt = clamped_neff / (l_cols.max(1) as f32).sqrt();
    (clamped_neff, per_sqrt)
}

/// Effective MSA depth (`Neff`) foldability classification (`1 byte`, non-zero niche).
#[repr(u8)]
#[derive(
    Copy,
    Clone,
    Debug,
    Default,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    serde::Serialize,
    serde::Deserialize,
)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum FoldabilityTier {
    /// $\text{Neff} < 16$: shallow homologous depth; single-sequence or template priors recommended.
    #[default]
    InsufficientShallow = 1,
    /// $16 \le \text{Neff} < 64$: moderate evolutionary covariance signal.
    ModerateConfidence = 2,
    /// $\text{Neff} \ge 64$: deep co-evolutionary signal ready for `AlphaFold2/3` / `ColabFold`.
    AlphaFold3Ready = 3,
}

const _: () = assert!(core::mem::size_of::<Option<FoldabilityTier>>() == 1);

impl FoldabilityTier {
    #[inline]
    #[must_use]
    pub fn from_neff(neff: f32) -> Self {
        if neff >= 64.0 {
            Self::AlphaFold3Ready
        } else if neff >= 16.0 {
            Self::ModerateConfidence
        } else {
            Self::InsufficientShallow
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InsufficientShallow => "insufficient_shallow",
            Self::ModerateConfidence => "moderate_confidence",
            Self::AlphaFold3Ready => "alphafold3_ready",
        }
    }
}

pub use pvault_core::epistasis::{
    ColumnEpistasisCoupling, ColumnEpistasisReport, ConstructBatchRankEntry,
    ConstructFitnessSummary, DEFAULT_DMS_TOP_K, DmsCoordinateFrame, DmsSingleMutantEntry,
    EpistasisGatingMode, HoistedColumn3dContacts, MAX_CONSTRUCT_BATCH_SIZE,
    MAX_CONSTRUCT_MUTATED_SITES, MAX_CONSTRUCT_SEQ_LEN, MAX_DMS_WINDOW_COLS, MutationalEffectClass,
    WindowedDmsReport,
};

/// Dirichlet pseudocount concentration $\alpha = 0.10$ distributed over normalized canonical
/// 20-state [`BLOSUM62_BG_PROBS`] (`INV-WAVE5-CLADE-ENTROPY-1`).
pub const CLADE_DIRICHLET_ALPHA: f32 = 0.10;

/// Computes Dirichlet-smoothed 20-state Shannon entropy (`alpha = 0.10`, normalized BLOSUM62
/// background `q_a`) from canonical amino acid frequencies `aa_frequencies` (`sum == 1.0`)
/// scaled by finite effective column depth `neff_col`, shared across unpooled `conservation.rs`
/// and pooled `epistasis_pool.rs` (`INV-WAVE5-CLADE-ENTROPY-1`, `INV-W1-CONSERVATION-NEFF-6`,
/// `INV-WAVE4-CLADE-LOG-ODDS-TOLERANCE-3`).
#[inline]
#[must_use]
pub(super) fn compute_dirichlet_smoothed_entropy_bits_from_freqs(
    aa_frequencies: &[f32; 20],
    neff_col: f32,
) -> f32 {
    if !neff_col.is_finite() || neff_col <= 0.0 {
        return 20.0f32.log2();
    }
    let freq_sum: f32 = aa_frequencies.iter().copied().sum();
    if !freq_sum.is_finite() || freq_sum <= 0.0 {
        return 20.0f32.log2();
    }
    let bg_sum: f32 = BLOSUM62_BG_PROBS[..20].iter().sum();
    let inv_bg = if bg_sum > 0.0 { 1.0 / bg_sum } else { 0.05 };
    let inv_denom = 1.0 / (neff_col + CLADE_DIRICHLET_ALPHA);
    let inv_freq_sum = 1.0 / freq_sum;
    let mut h_smooth = 0.0f32;
    for (r_idx, &q_raw) in BLOSUM62_BG_PROBS[..20].iter().enumerate() {
        let q_a = q_raw * inv_bg;
        let p_obs = (aa_frequencies[r_idx] * inv_freq_sum).max(0.0);
        let p_a = (neff_col * p_obs + CLADE_DIRICHLET_ALPHA * q_a) * inv_denom;
        if p_a > 0.0 {
            h_smooth -= p_a * p_a.log2();
        }
    }
    h_smooth.max(0.0)
}

/// Deterministic argmax over canonical Ekeberg-reweighted `aa_frequencies` (tie-broken by
/// ascending canonical `Residue` index `0..20`), returning `None` when `aa_frequencies` is all zero.
#[inline]
#[must_use]
pub(super) fn dominant_canonical_residue_from_freqs(aa_frequencies: &[f32; 20]) -> Option<Residue> {
    let mut best_idx: Option<usize> = None;
    let mut best_freq = 0.0f32;
    for (idx, &f) in aa_frequencies.iter().enumerate() {
        if f.is_finite() && f > best_freq {
            best_freq = f;
            best_idx = Some(idx);
        }
    }
    best_idx.map(|i| Residue::ALL[i])
}

/// Derives top-4 sequence logo residues directly from Ekeberg-reweighted `aa_frequencies`
/// (strictly descending by weighted frequency with ascending canonical `Residue` index tie-break),
/// guaranteeing `top_residues[0].residue == dominant_residue` (`INV-W1-CONSERVATION-NEFF-6`).
#[must_use]
pub(super) fn top_residues_from_weighted_freqs(
    aa_frequencies: &[f32; 20],
    canon_total: u32,
    fallback_aa: Residue,
) -> [LogoResidueCount; 4] {
    let mut ranked = [LogoResidueCount {
        residue: fallback_aa,
        count: 0,
    }; 4];
    let mut ranked_freqs = [0.0f32; 4];
    #[expect(
        clippy::cast_precision_loss,
        reason = "canon_total in a single cluster fits cleanly in f32"
    )]
    let canon_total_f = canon_total as f32;
    for (aa_idx, &f) in aa_frequencies.iter().enumerate() {
        if !f.is_finite() || f <= 0.0 {
            continue;
        }
        let res = Residue::ALL[aa_idx];
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "f in (0, 1] and canon_total_f >= 0; rounded positive weighted count fits in u32"
        )]
        let weighted_count = if canon_total > 0 {
            (f * canon_total_f).round().max(1.0) as u32
        } else {
            0
        };
        for slot in 0..4 {
            if f > ranked_freqs[slot] {
                for shift in (slot + 1..4).rev() {
                    ranked[shift] = ranked[shift - 1];
                    ranked_freqs[shift] = ranked_freqs[shift - 1];
                }
                ranked[slot] = LogoResidueCount {
                    residue: res,
                    count: weighted_count,
                };
                ranked_freqs[slot] = f;
                break;
            }
        }
    }
    ranked
}

#[inline]
#[expect(
    clippy::cast_precision_loss,
    reason = "Sequence counts in a single cluster fit within f32 mantissa for smoothed entropy"
)]
fn compute_dirichlet_smoothed_entropy_bits(
    counts: &[u32; Residue::COUNT],
    canon_total: u32,
) -> f32 {
    if canon_total == 0 {
        return 20.0f32.log2();
    }
    let canon_f = canon_total as f32;
    let inv_canon = 1.0 / canon_f;
    let mut freqs = [0.0f32; 20];
    for (dst, &c) in freqs.iter_mut().zip(counts[..20].iter()) {
        *dst = (c as f32) * inv_canon;
    }
    compute_dirichlet_smoothed_entropy_bits_from_freqs(&freqs, canon_f)
}

/// Per-column evolutionary conservation, logo, and zero-shot DMS statistics computed across a filtered clade.
#[derive(Clone, Debug, PartialEq)]
pub struct ColumnConservationStats {
    pub col_idx: CentroidCol0,
    pub dominant_residue: Residue,
    pub non_gap_count: u32,
    /// Ekeberg-reweighted effective canonical column depth (`sum_s w_s * I[a_{s,i} < 20]`),
    /// initialized to `canon_total as f32` for direct unweighted `from_counts` construction and
    /// overwritten with exact weighted `w_sum` by `apply_ekeberg_reweighted_column_stats` /
    /// `summarize_pooled_column` (`INV-W1-CONSERVATION-NEFF-6`).
    pub neff_col: f32,
    pub occupancy: f32,
    pub shannon_entropy_bits: f32,
    /// Dirichlet-smoothed 20-state column entropy ($\alpha = 0.10$) preventing artificial
    /// `H = 0.00 bits` collapse on finite clades while leaving empirical `shannon_entropy_bits` untouched.
    pub smoothed_entropy_bits: f32,
    pub info_content_bits: f32,
    pub top_residues: [LogoResidueCount; 4],
    /// Empirical canonical amino acid frequency distribution across the 20 canonical amino acids
    /// (`Residue::ALL[0..20]`, summing to `1.0` when canonical residues are present, or `0.0` if none).
    pub aa_frequencies: [f32; 20],
    /// Site-independent Dirichlet-regularized log-odds mutational landscape (`Delta E_i`)
    /// across the 20 canonical amino acids (`Residue::ALL[0..20]`).
    pub dms_delta_e: [f32; 20],
}

impl ColumnConservationStats {
    /// Summarizes a 26-element amino acid frequency table into a `ColumnConservationStats` entry.
    #[must_use]
    #[expect(
        clippy::cast_precision_loss,
        reason = "Sequence counts in a single cluster fit within f32 mantissa for entropy/DMS ratios"
    )]
    pub fn from_counts(
        col_idx: CentroidCol0,
        counts: &[u32; Residue::COUNT],
        matched_seq_count: u32,
        fallback_aa: Residue,
    ) -> Self {
        let max_entropy_bits = 20.0f32.log2();
        let non_gap_total: u32 = counts.iter().sum();
        let canon_total: u32 = counts[..20].iter().sum();
        let occupancy = if matched_seq_count > 0 {
            (non_gap_total as f32) / (matched_seq_count as f32)
        } else {
            0.0
        };

        let mut entropy = if canon_total > 0 {
            0.0f32
        } else {
            max_entropy_bits
        };
        let mut ranked = [LogoResidueCount {
            residue: fallback_aa,
            count: 0,
        }; 4];
        let mut aa_frequencies = [0.0f32; 20];

        if canon_total > 0 {
            let inv_canon = 1.0 / (canon_total as f32);
            for (r_idx, &c) in counts[..20].iter().enumerate() {
                if c == 0 {
                    continue;
                }
                let p = (c as f32) * inv_canon;
                aa_frequencies[r_idx] = p;
                entropy -= p * p.log2();
            }
            entropy = entropy.clamp(0.0, max_entropy_bits);
        }

        if non_gap_total > 0 {
            for (r_idx, &c) in counts.iter().enumerate() {
                if c == 0 {
                    continue;
                }
                let res = Residue::ALL[r_idx];
                for slot in 0..4 {
                    if c > ranked[slot].count {
                        for shift in (slot + 1..4).rev() {
                            ranked[shift] = ranked[shift - 1];
                        }
                        ranked[slot] = LogoResidueCount {
                            residue: res,
                            count: c,
                        };
                        break;
                    }
                }
            }
        }

        // Unified PSI-BLAST BLOSUM62 conditional Dirichlet posterior (Henikoff & Henikoff 1996;
        // Altschul et al. 1997, beta = 10.0). `compute_filtered_column_profile` overwrites this
        // with effective column depth `M_eff_i = neff * occupancy_i` once clade `neff` is known.
        let dms_delta_e =
            blosum62_dirichlet_column_delta_e(&aa_frequencies, canon_total as f32, fallback_aa);

        let smoothed_entropy_bits = compute_dirichlet_smoothed_entropy_bits(counts, canon_total);
        let info_content_bits = if canon_total > 0 {
            (occupancy * (max_entropy_bits - entropy).max(0.0)).max(0.0)
        } else {
            0.0
        };
        Self {
            col_idx,
            dominant_residue: ranked[0].residue,
            non_gap_count: non_gap_total,
            neff_col: canon_total as f32,
            occupancy,
            shannon_entropy_bits: entropy,
            smoothed_entropy_bits,
            info_content_bits,
            top_residues: ranked,
            aa_frequencies,
            dms_delta_e,
        }
    }

    /// Frequency of the dominant residue: returns the Ekeberg-reweighted canonical frequency
    /// `aa_frequencies[dominant_residue]` when canonical frequencies are populated, falling back
    /// to raw `top_residues[0].count / non_gap_count` only when `aa_frequencies` is all zero
    /// (e.g., all-`X` ambiguous columns).
    #[inline]
    #[must_use]
    #[expect(
        clippy::cast_precision_loss,
        reason = "Sequence counts in a single cluster fit within f32 mantissa"
    )]
    pub fn dominant_frequency(&self) -> f32 {
        let dom_idx = self.dominant_residue.as_usize();
        if dom_idx < 20 {
            let f = self.aa_frequencies[dom_idx];
            if f.is_finite() && f > 0.0 {
                return f;
            }
        }
        if self.non_gap_count == 0 {
            0.0
        } else {
            (self.top_residues[0].count as f32) / (self.non_gap_count as f32)
        }
    }

    /// Returns `true` when this column satisfies the Dirichlet-smoothed ultraconserved lock threshold
    /// (`non_gap_count >= MIN_VIOLATION_NON_GAP_COUNT && neff_col >= MIN_ULTRACONSERVED_NEFF_COL && occupancy >= 0.70 && dominant_frequency >= 0.90 && shannon_entropy_bits <= 0.15 && smoothed_entropy_bits <= 0.25`,
    /// `INV-W1-CONSERVATION-NEFF-6`).
    #[inline]
    #[must_use]
    pub fn is_ultraconserved(&self) -> bool {
        self.non_gap_count >= MIN_VIOLATION_NON_GAP_COUNT
            && self.neff_col.is_finite()
            && self.neff_col >= MIN_ULTRACONSERVED_NEFF_COL
            && self.occupancy >= 0.70
            && self.dominant_frequency() >= 0.90
            && self.shannon_entropy_bits <= 0.15
            && self.smoothed_entropy_bits <= 0.25
    }
}

/// Single-query unanchored evolutionary impossibility conjunction (`INV-WAVE-A1-UNANCHORED-DELTA-E`,
/// `INV-W1-CONSERVATION-NEFF-6`): returns `true` iff a clade column is deeply conserved
/// (`neff >= 50.0`, `neff_col > 0.0`, `occupancy >= 0.80`, `smoothed_entropy_bits <= 1.0`) AND
/// `query_aa` incurs a centroid-invariant site log-odds penalty `Delta_h_i <= -5.0 nats` relative
/// to `col_stat.dominant_residue`
/// (`LN_2 * blosum62_dirichlet_column_delta_e(&col_stat.aa_frequencies, neff_col.min(neff), dominant)[query_aa]`).
#[inline]
#[must_use]
pub fn is_single_query_evolutionary_impossibility(
    col_stat: &ColumnConservationStats,
    neff: f32,
    query_aa: Residue,
) -> bool {
    let q_idx = query_aa.as_usize();
    let dom_idx = col_stat.dominant_residue.as_usize();
    if q_idx >= 20
        || dom_idx >= 20
        || query_aa == col_stat.dominant_residue
        || col_stat.non_gap_count == 0
        || !neff.is_finite()
        || !col_stat.neff_col.is_finite()
        || col_stat.neff_col <= 0.0
        || !col_stat.occupancy.is_finite()
        || !col_stat.smoothed_entropy_bits.is_finite()
        || neff < 50.0
        || col_stat.occupancy < 0.80
        || col_stat.smoothed_entropy_bits > 1.0
    {
        return false;
    }
    let freq_sum: f32 = col_stat.aa_frequencies.iter().copied().sum();
    if !freq_sum.is_finite() || freq_sum <= 0.0 {
        return false;
    }
    let neff_col = col_stat.neff_col.min(neff);
    let delta_bits = blosum62_dirichlet_column_delta_e(
        &col_stat.aa_frequencies,
        neff_col,
        col_stat.dominant_residue,
    )[q_idx];
    delta_bits.is_finite() && (delta_bits * core::f32::consts::LN_2) <= -5.0
}

/// Complete clade-specific conservation & effective MSA depth profile for a cluster subset.
#[derive(Clone, Debug, PartialEq)]
pub struct CladeConservationProfile {
    pub cluster_id: ClusterId,
    pub matched_seq_count: u32,
    pub total_cluster_seqs: u32,
    pub neff: f32,
    pub neff_per_sqrt_len: f32,
    pub foldability_tier: FoldabilityTier,
    /// Unfiltered `M`-column cluster centroid reference sequence (`Domain 4`), invariant across facet filters.
    pub centroid_residues: Vec<Residue>,
    pub columns: Vec<ColumnConservationStats>,
}

pub trait VaultConservationExt<S: VaultStorage> {
    /// Clade-Specific Conservation Comparison (`< 2 ms`):
    /// Computes exact per-column Shannon entropy, occupancy, and top-4 sequence logo frequencies across
    /// `filtered_seqs` (or the entire cluster when `None`) using the **$O(1)$ `DeltaOp::Match` differential
    /// prefix-sum accumulator** (`accumulate_record_column_counts_with_lut`) with zero `.a3m` string allocations.
    fn compute_filtered_column_profile(
        &self,
        cluster_id: ClusterId,
        filtered_seqs: Option<&RoaringBitmap>,
    ) -> anyhow::Result<CladeConservationProfile>;
}

impl<S: VaultStorage> VaultConservationExt<S> for VaultReader<S> {
    fn compute_filtered_column_profile(
        &self,
        cluster_id: ClusterId,
        filtered_seqs: Option<&RoaringBitmap>,
    ) -> anyhow::Result<CladeConservationProfile> {
        let view = self.index_view();
        let meta = view
            .cluster_meta(cluster_id)
            .ok_or_else(|| anyhow::anyhow!("ClusterId {} out of bounds", cluster_id.get()))?;
        let profile = self.unpack_centroid_profile(cluster_id)?;
        let c_len = profile.residues.len();

        let seq_range = meta.seq_id_range();
        let matched_ids: Vec<u32> = match filtered_seqs {
            Some(bm) => bm.range(seq_range).collect(),
            None => seq_range.collect(),
        };

        let matched_seq_count = u32::try_from(matched_ids.len()).unwrap_or(u32::MAX);
        if matched_ids.is_empty() || c_len == 0 {
            return Ok(CladeConservationProfile {
                cluster_id,
                matched_seq_count: 0,
                total_cluster_seqs: meta.member_count,
                neff: 0.0,
                neff_per_sqrt_len: 0.0,
                foldability_tier: FoldabilityTier::InsufficientShallow,
                centroid_residues: profile.residues,
                columns: Vec::new(),
            });
        }

        let ConservationSinglePassFold {
            match_diff,
            mut col_counts,
            sampled_rows_flat,
            sampled_valid_count,
            sampled_slot_count,
        } = fold_counts_and_neff_sample(self, &view, cluster_id, &meta, &profile, &matched_ids)?;

        let (mut columns, _) = finalize_column_stats_from_counts(
            &profile.residues,
            &match_diff,
            &mut col_counts,
            matched_seq_count,
        );

        let (neff, neff_per_sqrt_len, weighted_cols) = compute_ekeberg_neff_and_weighted_columns(
            &sampled_rows_flat,
            sampled_valid_count,
            c_len,
            EkebergPopulationBasis::StridedClusterSample {
                matched_seq_count,
                sampled_slot_count,
            },
        );
        let foldability_tier = FoldabilityTier::from_neff(neff);

        // Apply Ekeberg-reweighted `aa_frequencies`, `dominant_residue`, entropies, and
        // `dms_delta_e` (`M_eff_i = neff * occupancy_i`) under the unified BLOSUM62 Dirichlet
        // posterior (beta = 10.0), matching `epistasis_pool.rs` and eliminating paralog-burst bias.
        apply_ekeberg_reweighted_column_stats(
            &mut columns,
            &profile.residues,
            &col_counts,
            &weighted_cols,
            neff,
        );

        Ok(CladeConservationProfile {
            cluster_id,
            matched_seq_count,
            total_cluster_seqs: meta.member_count,
            neff,
            neff_per_sqrt_len,
            foldability_tier,
            centroid_residues: profile.residues,
            columns,
        })
    }
}

/// Computes a [`CladeConservationProfile`] (per-column Ekeberg-reweighted Shannon entropy,
/// occupancy, dominant residues, `neff`, `neff_per_sqrt_len`, and `foldability_tier`) directly
/// from a flat row-major canonical aligned residue matrix (`n_rows * ref_len`, `0..20` canonical
/// AA, `>= 20` gap/ambiguous) using the single-source-of-truth conservation routines (`E59` Part 2).
#[must_use]
pub fn compute_conservation_profile_from_flat_matrix(
    cluster_id: ClusterId,
    reference_residues: Vec<Residue>,
    flat_msa: &[u8],
    n_rows: usize,
    total_seqs: u32,
) -> CladeConservationProfile {
    let ref_len = reference_residues.len();
    if n_rows == 0 || ref_len == 0 || flat_msa.len() != n_rows.saturating_mul(ref_len) {
        return CladeConservationProfile {
            cluster_id,
            matched_seq_count: 0,
            total_cluster_seqs: total_seqs,
            neff: 0.0,
            neff_per_sqrt_len: 0.0,
            foldability_tier: FoldabilityTier::InsufficientShallow,
            centroid_residues: reference_residues,
            columns: Vec::new(),
        };
    }

    let mut col_counts = vec![[0u32; Residue::COUNT]; ref_len];
    for r in 0..n_rows {
        let row = &flat_msa[r * ref_len..(r + 1) * ref_len];
        for (c, &b) in row.iter().enumerate() {
            if let Some(res) = Residue::from_u8(b) {
                col_counts[c][res.as_usize()] = col_counts[c][res.as_usize()].saturating_add(1);
            }
        }
    }
    let zero_diff = vec![0i32; ref_len];
    let n_rows_u32 = u32::try_from(n_rows).unwrap_or(u32::MAX);
    let (mut columns, _) = finalize_column_stats_from_counts(
        &reference_residues,
        &zero_diff,
        &mut col_counts,
        n_rows_u32,
    );
    let (neff, neff_per_sqrt_len, weighted_cols) = compute_ekeberg_neff_and_weighted_columns(
        flat_msa,
        n_rows,
        ref_len,
        EkebergPopulationBasis::ExactMatrix,
    );
    let foldability_tier = FoldabilityTier::from_neff(neff);
    apply_ekeberg_reweighted_column_stats(
        &mut columns,
        &reference_residues,
        &col_counts,
        &weighted_cols,
        neff,
    );

    CladeConservationProfile {
        cluster_id,
        matched_seq_count: n_rows_u32,
        total_cluster_seqs: total_seqs.max(n_rows_u32),
        neff,
        neff_per_sqrt_len,
        foldability_tier,
        centroid_residues: reference_residues,
        columns,
    }
}

pub(super) fn finalize_column_stats_from_counts(
    centroid: &[Residue],
    match_diff: &[i32],
    col_counts: &mut [[u32; Residue::COUNT]],
    matched_seq_count: u32,
) -> (Vec<ColumnConservationStats>, f32) {
    let mut running_matches: i32 = 0;
    let mut columns = Vec::with_capacity(centroid.len());
    let mut entropy_sum = 0.0f32;
    for (col_idx, (&centroid_aa, counts)) in centroid.iter().zip(col_counts.iter_mut()).enumerate()
    {
        running_matches += match_diff[col_idx];
        if running_matches > 0 {
            counts[centroid_aa.as_usize()] =
                counts[centroid_aa.as_usize()].saturating_add(running_matches.cast_unsigned());
        }
        let Some(c_pos) = CentroidCol0::try_from_usize(col_idx) else {
            continue;
        };
        let col_stat =
            ColumnConservationStats::from_counts(c_pos, counts, matched_seq_count, centroid_aa);
        entropy_sum += col_stat.shannon_entropy_bits;
        columns.push(col_stat);
    }
    (columns, entropy_sum)
}

/// Raw output of a single-pass parallel cluster column count + strided sampled MSA fold
/// (`ClusterColumnFoldCtx::fold_counts_and_strided_sample`).
pub(super) struct ClusterColumnFoldResult {
    pub(super) match_diff: Vec<i32>,
    pub(super) col_counts: Vec<[u32; Residue::COUNT]>,
    pub(super) sampled_cols: Vec<u8>,
    pub(super) sampled_valid: Vec<u8>,
}

/// Shared borrowed context for single-pass parallel cluster MSA column-count accumulation and
/// evenly strided row sampling across `reader/conservation.rs` and `reader/epistasis.rs`.
pub(super) struct ClusterColumnFoldCtx<'a> {
    pub(super) view: &'a pvault_storage::format::PinnedIndexView<'a>,
    pub(super) cluster_id: ClusterId,
    pub(super) meta: &'a pvault_core::types::RawClusterMeta,
    pub(super) profile: &'a crate::reader::CentroidProfile,
    pub(super) block_bytes: &'a [u8],
    pub(super) tables: &'a pvault_codec::tables::FrozenStaticCdfTables,
    pub(super) luts: &'a pvault_codec::tables::StaticDecodeLutTables,
}

impl ClusterColumnFoldCtx<'_> {
    fn decode_sampled_row(
        &self,
        raw_id: u32,
        row_cols: &mut [u8],
        counts: &mut [[u32; Residue::COUNT]],
    ) -> bool {
        let Some((entry, role)) = SeqId::new(raw_id).and_then(|seq_id| {
            self.view
                .resolve_cluster_member(self.cluster_id, self.meta, seq_id)
        }) else {
            return false;
        };
        match role {
            ClusterMemberRole::Centroid => {
                row_cols.copy_from_slice(pvault_core::simd::residue_slice_as_u8(
                    &self.profile.residues,
                ));
                for (col_cnt, &res) in counts.iter_mut().zip(self.profile.residues.iter()) {
                    col_cnt[res.as_usize()] += 1;
                }
                true
            }
            ClusterMemberRole::DeltaRecord { .. } => {
                let Some(rec) = role.slice_from_block(self.block_bytes) else {
                    return false;
                };
                let ctx = DeltaDecodeContext {
                    tables: self.tables,
                    luts: self.luts,
                    centroid: &self.profile.residues,
                    col_entropy_bins: &self.profile.entropy_bins,
                    pct_id_to_centroid: entry.pct_id_to_centroid,
                };
                if decode_record_to_centroid_columns_with_lut_into(&ctx, rec, row_cols).is_err() {
                    return false;
                }
                for (col_cnt, &byte) in counts.iter_mut().zip(row_cols.iter()) {
                    let aa_idx = usize::from(byte);
                    if aa_idx < Residue::COUNT {
                        col_cnt[aa_idx] += 1;
                    }
                }
                true
            }
        }
    }

    fn accumulate_unsampled_row(
        &self,
        raw_id: u32,
        diff: &mut [i32],
        counts: &mut [[u32; Residue::COUNT]],
    ) {
        let Some((entry, role)) = SeqId::new(raw_id).and_then(|seq_id| {
            self.view
                .resolve_cluster_member(self.cluster_id, self.meta, seq_id)
        }) else {
            return;
        };
        match role {
            ClusterMemberRole::Centroid => {
                diff[0] += 1;
                diff[self.profile.residues.len()] -= 1;
            }
            ClusterMemberRole::DeltaRecord { .. } => {
                if let Some(rec) = role.slice_from_block(self.block_bytes) {
                    let ctx = DeltaDecodeContext {
                        tables: self.tables,
                        luts: self.luts,
                        centroid: &self.profile.residues,
                        col_entropy_bins: &self.profile.entropy_bins,
                        pct_id_to_centroid: entry.pct_id_to_centroid,
                    };
                    let _ = accumulate_record_column_counts_with_lut(&ctx, rec, diff, counts);
                }
            }
        }
    }

    pub(super) fn fold_counts_and_strided_sample(
        &self,
        matched_ids: &[u32],
        max_sampled_rows: usize,
    ) -> ClusterColumnFoldResult {
        let c_len = self.profile.residues.len();
        let total = matched_ids.len();
        let n_sampled = total.min(max_sampled_rows);
        let mut sampled_cols = vec![CENTROID_GAP_BYTE; n_sampled * c_len];
        let mut sampled_valid = vec![0u8; n_sampled];
        let min_grain = pvault_storage::config::PvaultResourceConfig::global()
            .query
            .rayon_grain_for_centroid_len(c_len);
        let chunk_stride = (total / n_sampled.max(1)).max(1);
        let slot_grain = (min_grain / chunk_stride).max(1);

        let (match_diff, col_counts) = (0..n_sampled)
            .into_par_iter()
            .zip(sampled_cols.par_chunks_mut(c_len))
            .zip(sampled_valid.par_iter_mut())
            .with_min_len(slot_grain)
            .fold(
                || (vec![0i32; c_len + 1], vec![[0u32; Residue::COUNT]; c_len]),
                |(mut diff, mut counts), ((slot_idx, row_cols), valid_slot)| {
                    let start_idx = strided_sample_index(slot_idx, total, n_sampled);
                    let end_idx = if slot_idx + 1 < n_sampled {
                        strided_sample_index(slot_idx + 1, total, n_sampled)
                    } else {
                        total
                    };
                    *valid_slot = u8::from(self.decode_sampled_row(
                        matched_ids[start_idx],
                        row_cols,
                        &mut counts,
                    ));
                    for &raw_id in &matched_ids[start_idx + 1..end_idx] {
                        self.accumulate_unsampled_row(raw_id, &mut diff, &mut counts);
                    }
                    (diff, counts)
                },
            )
            .reduce(
                || (vec![0i32; c_len + 1], vec![[0u32; Residue::COUNT]; c_len]),
                |(mut diff_a, mut counts_a), (diff_b, counts_b)| {
                    diff_a.iter_mut().zip(&diff_b).for_each(|(a, b)| *a += *b);
                    for (ca, cb) in counts_a.iter_mut().zip(&counts_b) {
                        ca.iter_mut().zip(cb).for_each(|(x, y)| *x += *y);
                    }
                    (diff_a, counts_a)
                },
            );

        ClusterColumnFoldResult {
            match_diff,
            col_counts,
            sampled_cols,
            sampled_valid,
        }
    }
}

struct ConservationSinglePassFold {
    match_diff: Vec<i32>,
    col_counts: Vec<[u32; Residue::COUNT]>,
    sampled_rows_flat: Vec<u8>,
    sampled_valid_count: usize,
    sampled_slot_count: usize,
}

#[inline]
const fn strided_sample_index(slot_idx: usize, total: usize, n_sampled: usize) -> usize {
    if total <= n_sampled {
        slot_idx
    } else {
        (slot_idx * total) / n_sampled
    }
}

fn compact_valid_sampled_rows(
    sampled_cols: Vec<u8>,
    sampled_valid: &[u8],
    c_len: usize,
) -> (Vec<u8>, usize) {
    let valid_count = sampled_valid.iter().filter(|&&v| v != 0).count();
    if valid_count == sampled_valid.len() {
        return (sampled_cols, valid_count);
    }
    let mut compacted = Vec::with_capacity(valid_count * c_len);
    for (row, &is_valid) in sampled_cols.chunks_exact(c_len).zip(sampled_valid) {
        if is_valid != 0 {
            compacted.extend_from_slice(row);
        }
    }
    (compacted, valid_count)
}

fn fold_counts_and_neff_sample<S: VaultStorage>(
    reader: &VaultReader<S>,
    view: &pvault_storage::format::PinnedIndexView<'_>,
    cluster_id: ClusterId,
    meta: &pvault_core::types::RawClusterMeta,
    profile: &crate::reader::CentroidProfile,
    matched_ids: &[u32],
) -> anyhow::Result<ConservationSinglePassFold> {
    let c_len = profile.residues.len();
    let block_bytes = if meta.member_count > 1 {
        let extent = meta
            .delta_extent()
            .ok_or_else(|| anyhow::anyhow!("Invalid cluster delta extent"))?;
        reader.storage().fetch_extent(extent)?
    } else {
        bytes::Bytes::new()
    };
    let fold_ctx = ClusterColumnFoldCtx {
        view,
        cluster_id,
        meta,
        profile,
        block_bytes: &block_bytes,
        tables: &view.header().global_rans_cdfs,
        luts: reader.decode_luts(),
    };

    let total = matched_ids.len();
    if total == 1 {
        let mut diff = vec![0i32; c_len + 1];
        let mut counts = vec![[0u32; Residue::COUNT]; c_len];
        fold_ctx.accumulate_unsampled_row(matched_ids[0], &mut diff, &mut counts);
        return Ok(ConservationSinglePassFold {
            match_diff: diff,
            col_counts: counts,
            sampled_rows_flat: Vec::new(),
            sampled_valid_count: 1,
            sampled_slot_count: 1,
        });
    }

    let ClusterColumnFoldResult {
        match_diff,
        col_counts,
        sampled_cols,
        sampled_valid,
    } = fold_ctx.fold_counts_and_strided_sample(matched_ids, ekeberg_sample_cap_for_len(c_len));

    let sampled_slot_count = sampled_valid.len();
    let (sampled_rows_flat, sampled_valid_count) =
        compact_valid_sampled_rows(sampled_cols, &sampled_valid, c_len);
    Ok(ConservationSinglePassFold {
        match_diff,
        col_counts,
        sampled_rows_flat,
        sampled_valid_count,
        sampled_slot_count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use pvault_core::types::TopologyMode;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::fmt::Write as _;
    use std::io::Cursor;

    #[test]
    fn test_ekeberg_neff_clones_mixtures_paralog_burst_permutation_and_monotonicity() {
        let l_cols = 40usize;
        let base: Vec<u8> = (0..l_cols)
            .map(|c| u8::try_from(c % 20).expect("mod 20 fits u8"))
            .collect();

        // 1. 100 identical clones -> exact Neff == 1.0
        let mut clones_100 = Vec::with_capacity(100 * l_cols);
        for _ in 0..100 {
            clones_100.extend_from_slice(&base);
        }
        let neff_clones = compute_ekeberg_neff(&clones_100, 100, l_cols);
        assert!(
            (neff_clones - 1.0).abs() < 1e-6,
            "100 identical clones must yield Neff == 1.0, got {neff_clones}"
        );
        assert_eq!(
            FoldabilityTier::from_neff(neff_clones),
            FoldabilityTier::InsufficientShallow
        );

        // 2. 100 identical clones + 19 pairwise-diverged (< 80% id) homologs -> exact Neff == 20.0
        let mut mixture = clones_100.clone();
        for k in 1..=19usize {
            for col in 0..l_cols {
                mixture.push(u8::try_from((col + k) % 20).expect("mod 20 fits u8"));
            }
        }
        let neff_mix = compute_ekeberg_neff(&mixture, 119, l_cols);
        assert!(
            (neff_mix - 20.0).abs() < 1e-5,
            "100 clones + 19 diverse <80%-id homologs must yield Neff == 20.0, got {neff_mix}"
        );
        assert_eq!(
            FoldabilityTier::from_neff(neff_mix),
            FoldabilityTier::ModerateConfidence
        );

        // 3. Zero paralog-burst inflation: 1 centroid + 100 identical copies of a 50%-id paralog -> exact Neff == 2.0
        let mut paralog = base.clone();
        for slot in paralog.iter_mut().take(l_cols / 2) {
            *slot = (*slot + 1) % 20;
        }
        let mut paralog_burst = Vec::with_capacity(101 * l_cols);
        paralog_burst.extend_from_slice(&base);
        for _ in 0..100 {
            paralog_burst.extend_from_slice(&paralog);
        }
        let neff_paralog = compute_ekeberg_neff(&paralog_burst, 101, l_cols);
        assert!(
            (neff_paralog - 2.0).abs() < 1e-6,
            "1 centroid + 100 identical 50%-id paralog clones must yield Neff == 2.0, got {neff_paralog}"
        );

        // 4. Bit-exact permutation invariance across reversed and interleaved row orderings
        let mut rev_mix = Vec::with_capacity(mixture.len());
        for r in (0..119).rev() {
            rev_mix.extend_from_slice(&mixture[r * l_cols..(r + 1) * l_cols]);
        }
        let mut stride_mix = Vec::with_capacity(mixture.len());
        for step in 0..119 {
            let r = (step * 37 + 11) % 119;
            stride_mix.extend_from_slice(&mixture[r * l_cols..(r + 1) * l_cols]);
        }
        assert_eq!(
            neff_mix.to_bits(),
            compute_ekeberg_neff(&rev_mix, 119, l_cols).to_bits()
        );
        assert_eq!(
            neff_mix.to_bits(),
            compute_ekeberg_neff(&stride_mix, 119, l_cols).to_bits()
        );
    }

    #[test]
    fn test_ekeberg_neff_monotonicity_rayon_path_and_degenerates() {
        let l_cols = 40usize;
        let base: Vec<u8> = (0..l_cols)
            .map(|c| u8::try_from(c % 20).expect("mod 20 fits u8"))
            .collect();

        // 1. Monotonic non-decreasing Neff across sequence divergence and exact 80% (4/5) boundary
        let build_diverged_pair = |diffs: usize| -> Vec<u8> {
            let mut msa = Vec::with_capacity(2 * l_cols);
            msa.extend_from_slice(&base);
            let mut other = base.clone();
            for slot in other.iter_mut().take(diffs) {
                *slot = (*slot + 1) % 20;
            }
            msa.extend_from_slice(&other);
            msa
        };
        let n_100 = compute_ekeberg_neff(&build_diverged_pair(0), 2, l_cols);
        let n_85 = compute_ekeberg_neff(&build_diverged_pair(6), 2, l_cols);
        let n_80 = compute_ekeberg_neff(&build_diverged_pair(8), 2, l_cols); // 32/40 == 0.80 -> neighbor
        let n_77 = compute_ekeberg_neff(&build_diverged_pair(9), 2, l_cols); // 31/40 == 0.775 < 0.80 -> distinct
        let n_50 = compute_ekeberg_neff(&build_diverged_pair(20), 2, l_cols);
        assert!((n_100 - 1.0).abs() < 1e-6);
        assert!((n_85 - 1.0).abs() < 1e-6);
        assert!((n_80 - 1.0).abs() < 1e-6);
        assert!((n_77 - 2.0).abs() < 1e-6);
        assert!((n_50 - 2.0).abs() < 1e-6);
        assert!(n_100 <= n_85 && n_85 <= n_80 && n_80 < n_77 && n_77 <= n_50);

        // 6. Parallel Rayon path (`unique_rows == 160 >= 128`) and degenerate inputs
        let mut diverse_160 = Vec::with_capacity(160 * l_cols);
        for r in 0..160usize {
            let mut x = (r as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x517c_c1b7_2722_0a95;
            for _ in 0..l_cols {
                x ^= x >> 12;
                x ^= x << 25;
                x ^= x >> 27;
                let aa = u8::try_from((x.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 56) % 20)
                    .expect("mod 20 fits u8");
                diverse_160.push(aa);
            }
        }
        let neff_160 = compute_ekeberg_neff(&diverse_160, 160, l_cols);
        assert!((155.0..=160.0).contains(&neff_160), "got {neff_160}");
        assert_eq!(compute_ekeberg_neff(&[], 0, l_cols), 0.0);
        let all_x = vec![Residue::X.as_u8(); 10 * l_cols];
        assert_eq!(compute_ekeberg_neff(&all_x, 10, l_cols), 0.0);
        let (clamped_x, _) = compute_ekeberg_neff_and_per_sqrt_len(&all_x, 10, l_cols, 10);
        assert_eq!(clamped_x, 1.0);
    }

    #[test]
    fn test_rm50_vault_cluster_profile_neff_paralog_vs_diverged() -> anyhow::Result<()> {
        // Cluster 0: 20 near-identical sequences (>=95% identity to centroid)
        // Cluster 1: 20 diverged homologs (~50% identity to centroid)
        let mut sto = String::from(
            "# STOCKHOLM 1.0\n#=GF ID TightParalogs\n#=GF AC PF90001.1\nC0_00 ACDEFGHIKLMNPQRSTVWY\n",
        );
        for i in 1..20 {
            let _ = writeln!(sto, "C0_{i:02} ACDEFGHIKLMNPQRSTVWY");
        }
        sto.push_str("//\n# STOCKHOLM 1.0\n#=GF ID DivergedHomologs\n#=GF AC PF90002.1\nC1_00 ACDEFGHIKLMNPQRSTVWY\n");
        let aas = b"ACDEFGHIKLMNPQRSTVWY";
        for i in 1..20 {
            let mut seq = Vec::with_capacity(20);
            for col in 0..20 {
                if col < 10 {
                    seq.push(aas[col]);
                } else {
                    seq.push(aas[(col + i) % 20]);
                }
            }
            let s = String::from_utf8(seq)?;
            let _ = writeln!(sto, "C1_{i:02} {s}");
        }
        sto.push_str("//\n");

        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
        let tmp = tempfile::tempdir()?;
        let vault_path = tmp.path().join("rm50.pvault");
        writer.finish(&vault_path)?;

        let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;
        let cid0 = ClusterId::new(0).ok_or_else(|| anyhow::anyhow!("cid0"))?;
        let cid1 = ClusterId::new(1).ok_or_else(|| anyhow::anyhow!("cid1"))?;
        let prof_tight = reader.compute_filtered_column_profile(cid0, None)?;
        let prof_div = reader.compute_filtered_column_profile(cid1, None)?;

        assert_eq!(prof_tight.matched_seq_count, 20);
        assert_eq!(prof_div.matched_seq_count, 20);
        assert_eq!(prof_tight.centroid_residues.len(), 20);
        let empty_bm = RoaringBitmap::new();
        let prof_empty = reader.compute_filtered_column_profile(cid0, Some(&empty_bm))?;
        assert_eq!(prof_empty.matched_seq_count, 0);
        assert!(prof_empty.columns.is_empty());
        assert_eq!(prof_empty.centroid_residues, prof_tight.centroid_residues);
        assert!(
            prof_tight.neff < prof_div.neff,
            "Tight paralog Neff ({}) must be strictly less than diverged Neff ({})",
            prof_tight.neff,
            prof_div.neff
        );
        assert!(
            prof_tight.neff < 2.0,
            "20 identical sequences in B90Plus should yield Neff < 2.0, got {}",
            prof_tight.neff
        );
        Ok(())
    }

    #[test]
    fn test_conservation_entropy_strictly_over_canonical_20_alphabet() {
        let col0 = CentroidCol0::new(0).expect("col0");
        let max_h = 20.0f32.log2();

        // 1. All-X ambiguous column -> max entropy, zero info content, zero canonical freqs
        let mut all_x = [0u32; Residue::COUNT];
        all_x[Residue::X.as_usize()] = 25;
        let x_stat = ColumnConservationStats::from_counts(col0, &all_x, 25, Residue::X);
        assert!((x_stat.shannon_entropy_bits - max_h).abs() < 1e-6);
        assert!((x_stat.smoothed_entropy_bits - max_h).abs() < 1e-6);
        assert_eq!(x_stat.info_content_bits, 0.0);
        assert_eq!(x_stat.aa_frequencies, [0.0f32; 20]);
        assert_eq!(x_stat.non_gap_count, 25);

        // 2. Pure canonical A mixed with ambiguous X/B/Z must preserve H = 0.0 and freq[A] = 1.0
        let mut mixed_a = [0u32; Residue::COUNT];
        mixed_a[Residue::A.as_usize()] = 18;
        mixed_a[Residue::X.as_usize()] = 4;
        mixed_a[Residue::B.as_usize()] = 2;
        mixed_a[Residue::Z.as_usize()] = 1;
        let a_stat = ColumnConservationStats::from_counts(col0, &mixed_a, 25, Residue::A);
        assert_eq!(a_stat.shannon_entropy_bits, 0.0);
        assert!((a_stat.aa_frequencies[Residue::A.as_usize()] - 1.0).abs() < 1e-6);

        // 3. Uniform 20 canonical AAs + ambiguous X/B/Z must never exceed log2(20)
        let mut uniform_plus_ambig = [10u32; Residue::COUNT];
        uniform_plus_ambig[Residue::X.as_usize()] = 50;
        let u_stat =
            ColumnConservationStats::from_counts(col0, &uniform_plus_ambig, 310, Residue::A);
        assert!(
            u_stat.shannon_entropy_bits <= max_h + 1e-6,
            "entropy {} exceeded log2(20) = {max_h}",
            u_stat.shannon_entropy_bits
        );
        assert!((u_stat.shannon_entropy_bits - max_h).abs() < 1e-5);
    }

    #[test]
    fn test_single_query_impossibility_guards_non_finite_and_empty_stats() {
        let col0 = CentroidCol0::new(0).expect("col0");
        let mut counts = [0u32; Residue::COUNT];
        counts[Residue::W.as_usize()] = 100;
        let valid_w = ColumnConservationStats::from_counts(col0, &counts, 100, Residue::W);
        assert!(is_single_query_evolutionary_impossibility(
            &valid_w,
            100.0,
            Residue::D
        ));
        assert!(!is_single_query_evolutionary_impossibility(
            &valid_w,
            f32::NAN,
            Residue::D
        ));
        assert!(!is_single_query_evolutionary_impossibility(
            &valid_w,
            f32::INFINITY,
            Residue::D
        ));

        let mut zero_freq = valid_w.clone();
        zero_freq.aa_frequencies = [0.0; 20];
        assert!(!is_single_query_evolutionary_impossibility(
            &zero_freq,
            100.0,
            Residue::D
        ));

        let mut zero_nongap = valid_w.clone();
        zero_nongap.non_gap_count = 0;
        assert!(!is_single_query_evolutionary_impossibility(
            &zero_nongap,
            100.0,
            Residue::D
        ));

        let mut non_canonical_dom = valid_w.clone();
        non_canonical_dom.dominant_residue = Residue::X;
        assert!(!is_single_query_evolutionary_impossibility(
            &non_canonical_dom,
            100.0,
            Residue::D
        ));

        let mut nan_entropy = valid_w;
        nan_entropy.smoothed_entropy_bits = f32::NAN;
        assert!(!is_single_query_evolutionary_impossibility(
            &nan_entropy,
            100.0,
            Residue::D
        ));
    }

    #[test]
    fn test_conservation_ekeberg_reweights_aa_frequencies_dominant_and_dms_against_paralog_burst()
    -> anyhow::Result<()> {
        // 100 identical clones carrying 'A' at col 0 + 20 pairwise-diverged (< 80% id) homologs
        // all carrying 'W' at col 0. Under Ekeberg reweighting:
        //  - 100 clones share total weight 1.0
        //  - 20 diverse homologs carry weight 1.0 each (total 20.0)
        //  - aa_frequencies[W] ~= 20/21 (~0.952), aa_frequencies[A] ~= 1/21 (~0.048)
        //  - dominant_residue == W and dominant_frequency() ~= 0.952 (no paralog-burst split-brain!)
        let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID BurstFam\n#=GF AC PF90099.1\n");
        let clone_seq = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKL";
        for i in 0..100 {
            let _ = writeln!(sto, "CLONE_{i:03} {clone_seq}");
        }
        let aas = b"ACDEFGHIKLMNPQRSTVWY";
        for d in 0..20usize {
            let mut seq = Vec::with_capacity(30);
            seq.push(b'W');
            for col in 1..30 {
                // Ensure every diverse homolog differs by > 25% from every other sequence
                let idx = (col * 7 + d * 11 + (d * col) % 5) % 20;
                seq.push(aas[idx]);
            }
            let s = String::from_utf8(seq)?;
            let _ = writeln!(sto, "DIV_{d:02} {s}");
        }
        sto.push_str("//\n");

        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
        let tmp = tempfile::tempdir()?;
        let vault_path = tmp.path().join("paralog_burst_freqs.pvault");
        writer.finish(&vault_path)?;

        let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;
        let cid0 = ClusterId::new(0).ok_or_else(|| anyhow::anyhow!("cid0"))?;
        let prof = reader.compute_filtered_column_profile(cid0, None)?;
        let col0 = &prof.columns[0];
        assert_eq!(col0.dominant_residue, Residue::W);
        assert!(
            col0.aa_frequencies[Residue::W.as_usize()] > 0.90,
            "expected Ekeberg-reweighted freq[W] > 0.90, got {}",
            col0.aa_frequencies[Residue::W.as_usize()]
        );
        assert!(
            col0.dominant_frequency() > 0.90,
            "expected dominant_frequency() > 0.90, got {}",
            col0.dominant_frequency()
        );
        assert!(
            col0.dms_delta_e[Residue::W.as_usize()] > col0.dms_delta_e[Residue::A.as_usize()],
            "expected dms_delta_e[W] ({}) > dms_delta_e[A] ({})",
            col0.dms_delta_e[Residue::W.as_usize()],
            col0.dms_delta_e[Residue::A.as_usize()]
        );
        Ok(())
    }

    #[test]
    fn test_unified_ekeberg_weights_and_neff_mixed_clone_allgap_rayon_and_naive_parity() {
        // 1. Mixed single unique clone + all-gap rows: fast path must assign 0.0 to all-gap rows
        //    and 1 / m_valid to valid clones so sum(weights) == 1.0 == neff!
        let l_cols = 48usize;
        let clone = [2u8; 48];
        let gap = [EKEBERG_CANONICAL_AA_COUNT; 48];
        let mut mixed = Vec::new();
        mixed.extend_from_slice(&clone);
        mixed.extend_from_slice(&gap);
        mixed.extend_from_slice(&clone);
        mixed.extend_from_slice(&gap);
        mixed.extend_from_slice(&clone);
        let res_mixed = compute_ekeberg_weights_and_neff(&mixed, 5, l_cols);
        assert_eq!(res_mixed.neff, 1.0);
        assert_eq!(res_mixed.weights[1], 0.0);
        assert_eq!(res_mixed.weights[3], 0.0);
        for &r in &[0usize, 2, 4] {
            assert!((res_mixed.weights[r] - (1.0 / 3.0)).abs() < 1e-6);
        }
        let sum_w: f32 = res_mixed.weights.iter().copied().sum();
        assert!((sum_w - res_mixed.neff).abs() < 1e-6);

        // 2. Rayon path (u_len >= 128) parity against naive O(N^2) scalar oracle + N! permutation invariance
        let n_rows = 150usize;
        let mut flat = vec![0u8; n_rows * l_cols];
        for r in 0..n_rows {
            let row = &mut flat[r * l_cols..(r + 1) * l_cols];
            if r % 25 == 0 {
                row.fill(200); // high-bit gap row -> weight 0.0
                continue;
            }
            // Group 0..15 share identical copies (multiplicity > 1); others diverged
            let seed = if r < 10 { 0usize } else { r };
            for (c, slot) in row.iter_mut().enumerate() {
                *slot = if (c + seed) % 11 == 0 {
                    EKEBERG_CANONICAL_AA_COUNT
                } else {
                    u8::try_from((seed * 7 + c * 3) % 20).expect("fits u8")
                };
            }
        }
        let res = compute_ekeberg_weights_and_neff(&flat, n_rows, l_cols);
        assert_eq!(res.weights.len(), n_rows);

        // Naive O(N^2) reference
        let mut naive_w = vec![0.0f32; n_rows];
        for s in 0..n_rows {
            let rs = &flat[s * l_cols..(s + 1) * l_cols];
            let us = rs
                .iter()
                .filter(|&&b| b < EKEBERG_CANONICAL_AA_COUNT)
                .count();
            if us == 0 {
                continue;
            }
            let mut m = 0u32;
            for t in 0..n_rows {
                let rt = &flat[t * l_cols..(t + 1) * l_cols];
                let mut matches = 0usize;
                let mut union = 0usize;
                for (&a, &b) in rs.iter().zip(rt.iter()) {
                    let ao = a < EKEBERG_CANONICAL_AA_COUNT;
                    let bo = b < EKEBERG_CANONICAL_AA_COUNT;
                    if ao || bo {
                        union += 1;
                        if ao && bo && a == b {
                            matches += 1;
                        }
                    }
                }
                if union > 0 && matches * 5 >= union * 4 {
                    m += 1;
                }
            }
            #[expect(clippy::cast_precision_loss, reason = "m <= 150 fits exactly in f32")]
            {
                naive_w[s] = 1.0 / (m as f32);
            }
        }
        for (r, &expected_w) in naive_w.iter().enumerate().take(n_rows) {
            assert_eq!(
                res.weights[r].to_bits(),
                expected_w.to_bits(),
                "row {r} weight mismatch vs naive oracle"
            );
        }
        assert_eq!(
            res.neff.to_bits(),
            compute_ekeberg_neff(&flat, n_rows, l_cols).to_bits()
        );

        // Reverse permutation -> bit-exact neff and exact reversed weights
        let mut rev = Vec::with_capacity(flat.len());
        for r in (0..n_rows).rev() {
            rev.extend_from_slice(&flat[r * l_cols..(r + 1) * l_cols]);
        }
        let res_rev = compute_ekeberg_weights_and_neff(&rev, n_rows, l_cols);
        assert_eq!(res.neff.to_bits(), res_rev.neff.to_bits());
        for r in 0..n_rows {
            assert_eq!(
                res.weights[r].to_bits(),
                res_rev.weights[n_rows - 1 - r].to_bits()
            );
        }
    }

    fn make_diverse_ekeberg_row(seed: usize, l_cols: usize) -> Vec<u8> {
        let mut state = (seed as u64)
            .wrapping_add(1)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15);
        (0..l_cols)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                u8::try_from(state % 20).expect("mod 20 fits u8")
            })
            .collect()
    }

    #[test]
    fn test_horvitz_thompson_strided_neff_and_neff_col_rescaling() {
        let l_cols = 40usize;
        let base = make_diverse_ekeberg_row(0, l_cols);

        // 1. N = 2,000 identical clones sampled at n = 1,024 and n = 128 -> exact Neff == 1.0
        for sample_n in [1_024usize, 128] {
            let mut flat = Vec::with_capacity(sample_n * l_cols);
            for _ in 0..sample_n {
                flat.extend_from_slice(&base);
            }
            let (neff, _, wcols) = compute_ekeberg_neff_and_weighted_columns(
                &flat,
                sample_n,
                l_cols,
                EkebergPopulationBasis::StridedClusterSample {
                    matched_seq_count: 2_000,
                    sampled_slot_count: sample_n,
                },
            );
            assert!(
                (neff - 1.0).abs() < 1e-5,
                "2000 identical clones (sample={sample_n}) must yield Neff == 1.0, got {neff}"
            );
            let col0_sum: f32 = wcols[0].iter().sum();
            assert!((col0_sum - 1.0).abs() < 1e-5);
        }

        // 2. N = 2,000 pairwise-diverse sequences sampled at n = 1,024 -> Neff == 2,000.0
        let n_div = 1_024usize;
        let mut flat_div = Vec::with_capacity(n_div * l_cols);
        for s in 0..n_div {
            flat_div.extend_from_slice(&make_diverse_ekeberg_row(s, l_cols));
        }
        let (neff_div, _, wcols_div) = compute_ekeberg_neff_and_weighted_columns(
            &flat_div,
            n_div,
            l_cols,
            EkebergPopulationBasis::StridedClusterSample {
                matched_seq_count: 2_000,
                sampled_slot_count: n_div,
            },
        );
        assert!(
            (neff_div - 2_000.0).abs() < 1e-2,
            "2000 diverse sequences must rescale to ~2000.0 (not capped at 1024), got {neff_div}"
        );
        let col0_div: f32 = wcols_div[0].iter().sum();
        assert!((col0_div - 2_000.0).abs() < 1e-2);

        // Verify neff_col clamping when a sparse column has canon_total < sampled HT projection
        let centroid: Vec<Residue> = base
            .iter()
            .map(|&b| Residue::from_u8(b).expect("canonical"))
            .collect();
        let mut col_counts = vec![[0u32; Residue::COUNT]; l_cols];
        for col in &mut col_counts {
            col[0] = 2_000;
        }
        col_counts[1] = [0u32; Residue::COUNT];
        col_counts[1][0] = 1;
        let zero_diff = vec![0i32; l_cols];
        let (mut cols, _) =
            finalize_column_stats_from_counts(&centroid, &zero_diff, &mut col_counts, 2_000);
        apply_ekeberg_reweighted_column_stats(
            &mut cols,
            &centroid,
            &col_counts,
            &wcols_div,
            neff_div,
        );
        assert!(cols[1].neff_col <= 1.0 && cols[1].neff_col >= 0.0);
        assert!((cols[0].neff_col - 2_000.0).abs() < 1e-2);

        // 3. Mixed cluster: 50 diverse families x 40 clones = 2,000 seqs, strided to 1,024 -> Neff ~= 50.0
        let families: Vec<Vec<u8>> = (0..50)
            .map(|s| make_diverse_ekeberg_row(s, l_cols))
            .collect();
        let mut flat_mix = Vec::with_capacity(1_024 * l_cols);
        for slot in 0..1_024usize {
            let full_idx = strided_sample_index(slot, 2_000, 1_024);
            flat_mix.extend_from_slice(&families[full_idx / 40]);
        }
        let (neff_mix, _, _) = compute_ekeberg_neff_and_weighted_columns(
            &flat_mix,
            1_024,
            l_cols,
            EkebergPopulationBasis::StridedClusterSample {
                matched_seq_count: 2_000,
                sampled_slot_count: 1_024,
            },
        );
        assert!(
            (neff_mix - 50.0).abs() < 2.5,
            "50 families x 40 clones strided to 1024 must yield Neff ~= 50.0, got {neff_mix}"
        );
    }

    #[test]
    fn test_horvitz_thompson_strided_neff_corrupt_and_exact_edges() {
        let l_cols = 40usize;
        let families: Vec<Vec<u8>> = (0..50)
            .map(|s| make_diverse_ekeberg_row(s, l_cols))
            .collect();

        // 1. Exact 0.0 ULP identity when N <= sample_cap (un-subsampled)
        let n_exact = 80usize;
        let mut flat_exact = Vec::with_capacity(n_exact * l_cols);
        for i in 0..n_exact {
            flat_exact.extend_from_slice(&families[i % 25]);
        }
        let exact_ref = compute_ekeberg_neff(&flat_exact, n_exact, l_cols);
        let (exact_sub, _, _) = compute_ekeberg_neff_and_weighted_columns(
            &flat_exact,
            n_exact,
            l_cols,
            EkebergPopulationBasis::StridedClusterSample {
                matched_seq_count: 80,
                sampled_slot_count: 80,
            },
        );
        assert_eq!(exact_sub.to_bits(), exact_ref.to_bits());

        // 2. Corrupt un-subsampled cluster (500 matched, 500 attempted slots, 50 decoded) -> Neff == 50.0
        let mut flat_50 = Vec::with_capacity(50 * l_cols);
        for fam in families.iter().take(50) {
            flat_50.extend_from_slice(fam);
        }
        let (neff_unsub_corrupt, _, _) = compute_ekeberg_neff_and_weighted_columns(
            &flat_50,
            50,
            l_cols,
            EkebergPopulationBasis::StridedClusterSample {
                matched_seq_count: 500,
                sampled_slot_count: 500,
            },
        );
        assert!((neff_unsub_corrupt - 50.0).abs() < 1e-5);

        // 3. Corrupt subsampled cluster (2,000 matched, 1,024 attempted slots, 24 decoded diverse)
        let mut flat_24 = Vec::with_capacity(24 * l_cols);
        for fam in families.iter().take(24) {
            flat_24.extend_from_slice(fam);
        }
        let (neff_sub_corrupt, _, _) = compute_ekeberg_neff_and_weighted_columns(
            &flat_24,
            24,
            l_cols,
            EkebergPopulationBasis::StridedClusterSample {
                matched_seq_count: 2_000,
                sampled_slot_count: 1_024,
            },
        );
        let expected_corrupt = 24.0 * (2_000.0 / 1_024.0);
        assert!((neff_sub_corrupt - expected_corrupt).abs() < 1e-3);

        // 4. Single non-gap row among all-gap rows in strided sample -> conservative Neff == 1.0
        let mut flat_one_valid = vec![CENTROID_GAP_BYTE; 10 * l_cols];
        flat_one_valid[..l_cols].copy_from_slice(&families[0]);
        let (neff_one, _, wcols_one) = compute_ekeberg_neff_and_weighted_columns(
            &flat_one_valid,
            10,
            l_cols,
            EkebergPopulationBasis::StridedClusterSample {
                matched_seq_count: 2_000,
                sampled_slot_count: 1_024,
            },
        );
        assert!(neff_one.is_finite() && (neff_one - 1.0).abs() < 1e-6);
        let col0_one: f32 = wcols_one[0].iter().sum();
        assert!(col0_one.is_finite() && (col0_one - 1.0).abs() < 1e-6);
    }
}
