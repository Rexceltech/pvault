//! 1,024-Row Bitmask Algebra, Dirichlet Pairwise Epistasis, and Coverage-Damped MI / APC Marginals.

use super::contacts_csr::HoistedColumn3dContacts;
use super::{
    EPISTASIS_DIRICHLET_LAMBDA, MAX_EPISTASIS_SAMPLED_ROWS, MI_COVERAGE_DAMPING_KAPPA,
    MIN_APC_COUPLED_PAIR_BITS, MIN_EPISTASIS_SEQ_SEP, NON_GAP_BITMASK_SLOT,
    SAMPLED_ROW_BITMASK_WORDS,
};

/// Fixed 1,024-bit row bitmask over up to 1,024 sampled homolog sequences (`128 bytes`, `INV-EPISTASIS-1024-CONTACT-APC-1`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct SampledRowBitmask(pub [u64; SAMPLED_ROW_BITMASK_WORDS]);

impl SampledRowBitmask {
    #[inline]
    pub fn set(&mut self, row_idx: usize) {
        let word = row_idx >> 6;
        let bit = row_idx & 63;
        if let Some(slot) = self.0.get_mut(word) {
            *slot |= 1u64 << bit;
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        let w = &self.0;
        (w[0]
            | w[1]
            | w[2]
            | w[3]
            | w[4]
            | w[5]
            | w[6]
            | w[7]
            | w[8]
            | w[9]
            | w[10]
            | w[11]
            | w[12]
            | w[13]
            | w[14]
            | w[15])
            == 0
    }

    #[inline]
    #[must_use]
    pub const fn popcnt(self) -> u32 {
        self.and_popcnt(self)
    }

    #[inline]
    #[must_use]
    pub const fn and_popcnt(self, other: Self) -> u32 {
        let a = &self.0;
        let b = &other.0;
        (a[0] & b[0]).count_ones()
            + (a[1] & b[1]).count_ones()
            + (a[2] & b[2]).count_ones()
            + (a[3] & b[3]).count_ones()
            + (a[4] & b[4]).count_ones()
            + (a[5] & b[5]).count_ones()
            + (a[6] & b[6]).count_ones()
            + (a[7] & b[7]).count_ones()
            + (a[8] & b[8]).count_ones()
            + (a[9] & b[9]).count_ones()
            + (a[10] & b[10]).count_ones()
            + (a[11] & b[11]).count_ones()
            + (a[12] & b[12]).count_ones()
            + (a[13] & b[13]).count_ones()
            + (a[14] & b[14]).count_ones()
            + (a[15] & b[15]).count_ones()
    }
}

/// Computes single-site marginal probabilities `(p_a, p_b)` and joint probability `p_ab`
/// Computes the regularized marginal and joint probabilities `(p_a, p_b, p_ab)`
/// under the marginally consistent symmetric $20 \times 20$ Bayesian Dirichlet prior
/// ($\alpha_{\text{aa}} = \lambda / 20$, $\alpha_{\text{pair}} = \lambda / 400$, $\lambda = 1.0$)
/// over `n_ij` co-occurring non-gap rows (`RM-52`, `EPI-2`).
#[inline]
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    reason = "Row counts <= 1024 fit exactly in f32 mantissa"
)]
pub fn dirichlet_epistatic_probs(c_ab: u32, c_a: u32, c_b: u32, n_ij: u32) -> (f32, f32, f32) {
    const LAMBDA: f32 = EPISTASIS_DIRICHLET_LAMBDA;
    const AA_PRIOR: f32 = LAMBDA / 20.0;
    const PAIR_PRIOR: f32 = LAMBDA / 400.0;
    let inv_denom = 1.0 / ((n_ij as f32) + LAMBDA);
    let p_a = ((c_a as f32) + AA_PRIOR) * inv_denom;
    let p_b = ((c_b as f32) + AA_PRIOR) * inv_denom;
    let p_ab = ((c_ab as f32) + PAIR_PRIOR) * inv_denom;
    (p_a, p_b, p_ab)
}

/// Computes the pairwise log-odds epistatic enrichment `log2(p_ab / (p_a * p_b + p_00))` in bits
/// under the symmetric Bayesian Dirichlet prior (`RM-52`, `EPI-2`), guaranteeing strictly negative
/// and strictly monotonic log-odds across `c_a = 0, 1, 2` whenever `c_ab == 0`.
#[inline]
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    reason = "Row counts <= 1024 fit exactly in f32 mantissa"
)]
pub fn pairwise_epistatic_log2_bits(c_ab: u32, c_a: u32, c_b: u32, n_ij: u32) -> f32 {
    const LAMBDA: f32 = EPISTASIS_DIRICHLET_LAMBDA;
    const PAIR_PRIOR: f32 = LAMBDA / 400.0;
    if n_ij == 0 {
        return 0.0;
    }
    let (p_a, p_b, p_ab) = dirichlet_epistatic_probs(c_ab, c_a, c_b, n_ij);
    let p_00 = PAIR_PRIOR / ((n_ij as f32) + LAMBDA);
    let p_ind = p_a * p_b + p_00;
    if p_ind <= 0.0 || p_ab <= 0.0 {
        0.0
    } else {
        (p_ab / p_ind).log2()
    }
}

struct BitmaskMiLookups {
    log2_count: [f64; MAX_EPISTASIS_SAMPLED_ROWS + 1],
    count_log2_count: [f64; MAX_EPISTASIS_SAMPLED_ROWS + 1],
}

#[expect(
    clippy::cast_precision_loss,
    reason = "k <= 1024 fits losslessly in f64"
)]
static BITMASK_MI_LOOKUPS: std::sync::LazyLock<BitmaskMiLookups> = std::sync::LazyLock::new(|| {
    let mut log2_count = [0.0f64; MAX_EPISTASIS_SAMPLED_ROWS + 1];
    let mut count_log2_count = [0.0f64; MAX_EPISTASIS_SAMPLED_ROWS + 1];
    for k in 1..=MAX_EPISTASIS_SAMPLED_ROWS {
        let kf = k as f64;
        let l2 = kf.log2();
        log2_count[k] = l2;
        count_log2_count[k] = kf * l2;
    }
    BitmaskMiLookups {
        log2_count,
        count_log2_count,
    }
});

/// Computes coverage-damped, gap-excluded non-gap Mutual Information (bits, $\ge 0.0$) between two
/// pre-extracted non-empty bitmask slices (`obs_a`, `obs_b`) using stack-only marginals (`INV-W3A-1`).
///
/// Applies pre-APC empirical-Bayes coverage shrinkage `w_ij = n_ij / (n_ij + 10)`
/// (`MI_COVERAGE_DAMPING_KAPPA = 10.0`) prior to Dunn et al. (2008) Average Product Correction so
/// sparse overhang column pairs (`n_ij <= 10` co-occurring non-gap rows) cannot inject noisy
/// finite-sample MI inflation into column marginals $\overline{\text{MI}}_i$ or global $\overline{\text{MI}}$.
#[must_use]
pub(super) fn column_pair_damped_mi_bits_prehoisted(
    obs_a: &[SampledRowBitmask],
    non_gap_a: SampledRowBitmask,
    obs_b: &[SampledRowBitmask],
    non_gap_b: SampledRowBitmask,
) -> f64 {
    if obs_a.len() < 2 || obs_b.len() < 2 {
        return 0.0;
    }
    let n_ij = non_gap_a.and_popcnt(non_gap_b);
    if n_ij == 0 {
        return 0.0;
    }

    let luts = &*BITMASK_MI_LOOKUPS;
    let mut marg_a = [0u32; 20];
    let mut sum_ca_log2 = 0.0f64;
    for (ia, &mask_a) in obs_a.iter().enumerate() {
        let c_a = mask_a.and_popcnt(non_gap_b);
        marg_a[ia] = c_a;
        sum_ca_log2 += luts.count_log2_count[c_a as usize];
    }

    let mut marg_b = [0u32; 20];
    let mut sum_cb_log2 = 0.0f64;
    for (ib, &mask_b) in obs_b.iter().enumerate() {
        let c_b = mask_b.and_popcnt(non_gap_a);
        marg_b[ib] = c_b;
        sum_cb_log2 += luts.count_log2_count[c_b as usize];
    }

    let mut sum_cab_log2 = 0.0f64;
    for (ia, &mask_a) in obs_a.iter().enumerate() {
        let mut rem_a = marg_a[ia];
        if rem_a == 0 {
            continue;
        }
        for (ib, &mask_b) in obs_b.iter().enumerate() {
            if marg_b[ib] == 0 {
                continue;
            }
            let c_ab = mask_a.and_popcnt(mask_b);
            if c_ab != 0 {
                sum_cab_log2 += luts.count_log2_count[c_ab as usize];
                rem_a -= c_ab;
                if rem_a == 0 {
                    break;
                }
            }
        }
    }

    let n_ij_f = f64::from(n_ij);
    let mi = luts.log2_count[n_ij as usize] + (sum_cab_log2 - sum_ca_log2 - sum_cb_log2) / n_ij_f;
    let w_ij = n_ij_f / (n_ij_f + MI_COVERAGE_DAMPING_KAPPA);
    mi.max(0.0) * w_ij
}

/// Computes the symmetric $M \times M$ matrix of coverage-damped, gap-excluded non-gap Mutual Information
/// directly from `1,024`-bit [`SampledRowBitmask`] columns.
#[must_use]
pub fn compute_damped_mi_matrix_from_bitmasks(
    col_residue_masks: &[[SampledRowBitmask; 21]],
    ranked_cols: &[usize],
) -> Vec<f64> {
    let m = ranked_cols.len();
    let mut mi_matrix = vec![0.0f64; m * m];
    if m < 2 {
        return mi_matrix;
    }

    let luts = &*BITMASK_MI_LOOKUPS;
    let mut obs_slab = vec![SampledRowBitmask::default(); m * 20];
    let mut obs_counts = vec![0u8; m];
    for (slot_idx, &col_idx) in ranked_cols.iter().enumerate() {
        if let Some(masks) = col_residue_masks.get(col_idx) {
            let mut count = 0usize;
            let base = slot_idx * 20;
            for &mask in &masks[..20] {
                if !mask.is_empty() {
                    obs_slab[base + count] = mask;
                    count += 1;
                }
            }
            obs_counts[slot_idx] = u8::try_from(count).unwrap_or(0);
        }
    }

    let mut marg_a = [0u32; 20];
    let mut marg_b = [0u32; 20];

    for a in 0..m {
        let len_a = usize::from(obs_counts[a]);
        if len_a < 2 {
            continue;
        }
        let obs_a = &obs_slab[a * 20..a * 20 + len_a];
        let non_gap_a = col_residue_masks[ranked_cols[a]][NON_GAP_BITMASK_SLOT];

        for b in (a + 1)..m {
            let len_b = usize::from(obs_counts[b]);
            if len_b < 2 {
                continue;
            }
            let obs_b = &obs_slab[b * 20..b * 20 + len_b];
            let non_gap_b = col_residue_masks[ranked_cols[b]][NON_GAP_BITMASK_SLOT];
            let n_ij = non_gap_a.and_popcnt(non_gap_b);
            if n_ij == 0 {
                continue;
            }

            let mut sum_ca_log2 = 0.0f64;
            for (ia, &mask_a) in obs_a.iter().enumerate() {
                let c_a = mask_a.and_popcnt(non_gap_b);
                marg_a[ia] = c_a;
                sum_ca_log2 += luts.count_log2_count[c_a as usize];
            }
            let mut sum_cb_log2 = 0.0f64;
            for (ib, &mask_b) in obs_b.iter().enumerate() {
                let c_b = mask_b.and_popcnt(non_gap_a);
                marg_b[ib] = c_b;
                sum_cb_log2 += luts.count_log2_count[c_b as usize];
            }

            let mut sum_cab_log2 = 0.0f64;
            for (ia, &mask_a) in obs_a.iter().enumerate() {
                let mut rem_a = marg_a[ia];
                if rem_a == 0 {
                    continue;
                }
                for (ib, &mask_b) in obs_b.iter().enumerate() {
                    if marg_b[ib] == 0 {
                        continue;
                    }
                    let c_ab = mask_a.and_popcnt(mask_b);
                    if c_ab != 0 {
                        sum_cab_log2 += luts.count_log2_count[c_ab as usize];
                        rem_a -= c_ab;
                        if rem_a == 0 {
                            break;
                        }
                    }
                }
            }

            let n_ij_f = f64::from(n_ij);
            let mi = luts.log2_count[n_ij as usize]
                + (sum_cab_log2 - sum_ca_log2 - sum_cb_log2) / n_ij_f;
            let w_ij = n_ij_f / (n_ij_f + MI_COVERAGE_DAMPING_KAPPA);
            let damped_mi = mi.max(0.0) * w_ij;
            mi_matrix[a * m + b] = damped_mi;
            mi_matrix[b * m + a] = damped_mi;
        }
    }

    mi_matrix
}

#[inline]
#[expect(
    clippy::cast_precision_loss,
    reason = "Popcnt <= 1024 fits exactly in f32 mantissa"
)]
fn column_bitmask_shannon_entropy_bits(masks: &[SampledRowBitmask; 21]) -> (usize, f32) {
    let n_non_gap = masks[NON_GAP_BITMASK_SLOT].popcnt();
    if n_non_gap == 0 {
        return (0, 0.0);
    }
    let inv_n = 1.0 / (n_non_gap as f32);
    let mut active_states = 0usize;
    let mut h = 0.0f32;
    for mask in &masks[..20] {
        let c = mask.popcnt();
        if c > 0 {
            active_states += 1;
            let p = (c as f32) * inv_n;
            h -= p * p.log2();
        }
    }
    (active_states, h.max(0.0))
}

/// Computes per-column APC marginal Mutual Information `(col_apc_marginal, mean_apc_mi)` across
/// up to 256 highest-entropy polymorphic columns for [`EpistasisGatingMode::ApcBackgroundCorrected`].
#[must_use]
pub fn compute_apc_marginals_from_bitmasks(
    col_residue_masks: &[[SampledRowBitmask; 21]],
) -> (Vec<f32>, f32) {
    let (marginals, mean_mi, _) =
        compute_apc_marginals_and_coupled_pairs_from_bitmasks(col_residue_masks);
    (marginals, mean_mi)
}

/// Computes per-column APC marginal Mutual Information `(col_apc_marginal, mean_apc_mi)` AND the
/// symmetric sparse CSR of positive-`MI_APC` (`>= 0.05` bits, `|i - j| >= MIN_EPISTASIS_SEQ_SEP`)
/// coupled pairs for [`EpistasisGatingMode::ApcBackgroundCorrected`] (Dunn et al. 2008).
#[must_use]
pub fn compute_apc_marginals_and_coupled_pairs_from_bitmasks(
    col_residue_masks: &[[SampledRowBitmask; 21]],
) -> (Vec<f32>, f32, Option<HoistedColumn3dContacts>) {
    let (marginals, mean_mi, csr, _) =
        compute_apc_marginals_and_weighted_coupled_pairs_from_bitmasks(col_residue_masks);
    (marginals, mean_mi, csr)
}

/// Computes per-column APC marginal Mutual Information, the symmetric sparse CSR of positive-`MI_APC`
/// coupled pairs, and the parallel per-edge `mi_apc_bits` weights aligned 1:1 with `csr.neighbors`.
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "Active column count m <= 256, column indices <= u16::MAX, and MI values fit in f32/f64"
)]
pub(super) fn compute_apc_marginals_and_weighted_coupled_pairs_from_bitmasks(
    col_residue_masks: &[[SampledRowBitmask; 21]],
) -> (
    Vec<f32>,
    f32,
    Option<HoistedColumn3dContacts>,
    Option<Vec<f32>>,
) {
    let c_len = col_residue_masks.len();
    let mut col_apc_marginal = vec![0.0f32; c_len];
    if c_len < 2 {
        return (col_apc_marginal, 0.0, None, None);
    }

    let mut poly_with_entropy: Vec<(usize, f32)> = (0..c_len)
        .filter_map(|c| {
            let (active_states, h) = column_bitmask_shannon_entropy_bits(&col_residue_masks[c]);
            (active_states >= 2).then_some((c, h))
        })
        .collect();
    if poly_with_entropy.len() > 256 {
        poly_with_entropy.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        poly_with_entropy.truncate(256);
        poly_with_entropy.sort_unstable_by_key(|&(col_idx, _)| col_idx);
    }
    let poly_cols: Vec<usize> = poly_with_entropy.into_iter().map(|(c, _)| c).collect();
    let m = poly_cols.len();
    if m < 2 {
        return (col_apc_marginal, 0.0, None, None);
    }

    let mi_matrix = compute_damped_mi_matrix_from_bitmasks(col_residue_masks, &poly_cols);
    let denom_col = (m - 1) as f64;
    let mut total_mi = 0.0f64;
    let mut col_means_f64 = vec![0.0f64; m];
    for (a, &col_idx) in poly_cols.iter().enumerate() {
        let sum_a: f64 = (0..m)
            .filter(|&b| b != a)
            .map(|b| mi_matrix[a * m + b])
            .sum();
        let mean_a = sum_a / denom_col;
        col_means_f64[a] = mean_a;
        col_apc_marginal[col_idx] = mean_a as f32;
        total_mi += sum_a;
    }
    let mean_apc_f64 = total_mi / ((m * (m - 1)) as f64);
    let mean_apc_mi = mean_apc_f64 as f32;

    let min_bits_f64 = f64::from(MIN_APC_COUPLED_PAIR_BITS);
    let mut coupled_pairs: Vec<(u16, u16, f32)> = Vec::new();
    for a in 0..m {
        let col_a = poly_cols[a];
        if col_a > usize::from(u16::MAX) {
            continue;
        }
        for b in (a + 1)..m {
            let col_b = poly_cols[b];
            if col_b > usize::from(u16::MAX) || col_b.abs_diff(col_a) < MIN_EPISTASIS_SEQ_SEP {
                continue;
            }
            let raw_mi = mi_matrix[a * m + b];
            let apc = if mean_apc_f64 > 1e-9 {
                (col_means_f64[a] * col_means_f64[b]) / mean_apc_f64
            } else {
                0.0
            };
            let mi_apc = raw_mi - apc;
            if mi_apc >= min_bits_f64 {
                coupled_pairs.push((col_a as u16, col_b as u16, mi_apc as f32));
            }
        }
    }
    let (apc_csr, apc_weights) = if coupled_pairs.is_empty() {
        (None, None)
    } else {
        let (csr, weights) = HoistedColumn3dContacts::from_weighted_symmetric_pairs(
            c_len,
            &coupled_pairs,
            MIN_APC_COUPLED_PAIR_BITS,
        );
        (Some(csr), Some(weights))
    };
    (col_apc_marginal, mean_apc_mi, apc_csr, apc_weights)
}
