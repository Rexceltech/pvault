//! Clean-Room GEMME ($T_{\text{JET}}$ & Global Epistatic Minimum-Evolutionary-Distance)
//! Mutational Fitness Engine (`pvault_core::epistasis::gemme`).
//!
//! Strictly clean-room Rust implementation of:
//! - Engelen, S., Trojan, L. A., Sacquin-Mora, S., Lavery, R., & Carbone, A. (2009).
//!   *Joint Evolutionary Trees: A Large-Scale Method To Predict Protein Interfaces Based
//!   on Sequence Sampling.* `PLoS` Comput. Biol. 5(1):e1000267.
//! - Laine, E., Karami, Y., & Carbone, A. (2019).
//!   *GEMME: A Simple and Fast Global Epistatic Model Predicting Mutational Effects.*
//!   Mol. Biol. Evol. 36(11):2604–2619 (Eqs. 1–8).
//!
//! Enforces:
//! - `INV-GEMME-DEPTH-GATE-1`: Graceful fallback to `IndependentDirichlet` on shallow/singleton
//!   or shape-mismatched MSAs.
//! - `INV-GEMME-CANONICAL-NORM-2`: Upfront canonical byte clamping (`0..20` AA, `20` gap) before
//!   deduplication, hashing, overlap filtering, and SIMD pairwise distance evaluation.
//! - `INV-GEMME-PERMUTATION-INVARIANT-3`: Exact $N!$-row permutation invariance via multiplicity-based
//!   single self-copy removal, canonical intrinsic ordering, deterministic UPGMA tie-breaking, and
//!   mid-rank tie averaging.
//! - `INV-GEMME-TJET-MONOTONIC-4`: Observed-clade gapped-sibling normalization guaranteeing exact
//!   `T_JET == 1.0` on 100%-conserved covered columns and `0.0` on zero-homolog overhangs.
//! - `INV-GEMME-MIN-DIST-AND-COMBINE-5`: $O(N \cdot L)$ single-pass $d_{\min}$ accumulation and
//!   active-site quantile-matched rank-normalized combination calibrated to canonical bit scale.
//! - `INV-GEMME-DEFF-MONOTONE-6` & `INV-GEMME-DEFF-CONTINUOUS-7`: Right-censored dead-zone convex
//!   L-estimator `d_eff(d1, d2)` guaranteeing exact IEEE-754 `f32` homolog-addition and coordinate
//!   monotonicity, global 1-Lipschitz C^0 continuity, exact diagonal identity `d_eff(d, d) == d`,
//!   and bounded singleton regularization on `[d1, max(d1, 1.0)]`.

use super::msa_mi::SampledRowBitmask;
use super::{FLAT_MSA_GAP_BYTE, MAX_EPISTASIS_SAMPLED_ROWS, canonical_aa_index};
use crate::simd::count_pairwise_mismatches_and_shared;
use crate::types::Residue;

/// Minimum sampled MSA rows required before GEMME $T_{\text{JET}}$ + minimum-distance epistasis activates.
pub const MIN_GEMME_SAMPLED_ROWS: usize = 8;

/// Minimum effective MSA depth ($N_{\text{eff}}$) required before GEMME activates (`INV-GEMME-DEPTH-GATE-1`).
pub const MIN_GEMME_EFFECTIVE_NEFF: f32 = 4.0;

/// Maximum canonical unique homologs pooled across stratified Joint Evolutionary Trees.
pub const MAX_GEMME_TREE_POOL: usize = 256;

/// Maximum number of stratified Joint Evolutionary Trees averaged for $T_{\text{JET}}$.
pub const MAX_GEMME_SUBTREES: usize = 8;

/// Maximum non-query homolog leaves per sub-tree (`1` query + `32` homologs = `33` leaves <= `64` mask bits).
pub const MAX_GEMME_SUBTREE_NON_QUERY: usize = 32;

/// Maximum total leaves per sub-tree (`query + MAX_GEMME_SUBTREE_NON_QUERY`).
const MAX_SUBTREE_LEAVES: usize = 1 + MAX_GEMME_SUBTREE_NON_QUERY;

/// Maximum total UPGMA nodes per sub-tree (`2 * MAX_SUBTREE_LEAVES - 1 = 65`).
const MAX_SUBTREE_NODES: usize = 2 * MAX_SUBTREE_LEAVES - 1;

/// Minimum column non-gap occupancy (`20%`) for full un-damped $T_{\text{JET}}$ weight (GEMME 80%-gap rule).
const GEMME_FULL_OCCUPANCY_FLOOR: f32 = 0.20;

/// Closed, niche-optimized evolutionary distance scope for GEMME $d_{\min}$ epistasis
/// (`1 byte`, non-zero niche; Laine et al. 2019 *MBE* 36:2604).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum GemmeDistanceScope {
    /// Evaluate trace-weighted evolutionary distance strictly over mutually aligned non-gap
    /// active columns (`A(q, s) = {c in active_cols : s_c < 20}`), guarded by a minimum
    /// aligned-column floor so partial-domain homologs retain true domain divergence while
    /// tiny fragments cannot yield spurious `d ~ 0`.
    #[default]
    AlignedDomainColumns = 1,
    /// Legacy full-query denominator (counting unaligned flanking gaps as full mismatches).
    FullQuery = 2,
}

const _: () = assert!(core::mem::size_of::<GemmeDistanceScope>() == 1);
const _: () = assert!(core::mem::size_of::<Option<GemmeDistanceScope>>() == 1);

/// Output of clean-room GEMME hoisting (`t_jet` conservation + decomposed & combined bit-scale landscapes).
#[derive(Clone, Debug, PartialEq)]
pub struct GemmeEpistasisResult {
    /// Per-column Joint Evolutionary Trace conservation $T_{\text{JET}}(i) \in [0.0, 1.0]$.
    pub t_jet: Vec<f32>,
    /// Per-column calibrated GEMME independent mutational effect $\Delta E_{\text{indep}}(i, a)$.
    pub dms_delta_e_indep: Vec<[f32; 20]>,
    /// Per-column signed quantile-matched GEMME global epistatic effect $\Delta E_{\text{epi}}(i, a)$
    /// spanning both negative deleterious and positive consensus-reversion tails (`0.0` at WT).
    pub dms_delta_e_epistatic: Vec<[f32; 20]>,
    /// Per-column combined GEMME effect $\Delta E_{\text{total}}(i, a) = \Delta E_{\text{indep}} + \Delta E_{\text{epi}}$.
    pub dms_delta_e_combined: Vec<[f32; 20]>,
}

/// Canonical unique homolog entry sorted by intrinsic query-divergence order (`INV-GEMME-PERMUTATION-INVARIANT-3`).
#[derive(Copy, Clone, Debug)]
struct CanonicalHomologKey {
    /// Index into `normalized_msa` (`row_idx * c_len .. (row_idx + 1) * c_len`).
    row_idx: usize,
    /// Quantized Hamming mismatch ratio to query (`round(p * 1_000_000)`).
    dist_q: u32,
    /// FNV-1a 64-bit hash over the normalized `L`-byte row slice.
    row_hash: u64,
}

/// Normalized, overlap-filtered, self-copy-deduplicated MSA workspace for GEMME computation.
struct PreparedGemmeMsa {
    c_len: usize,
    q_norm: Vec<u8>,
    /// Contiguous row-major normalized homolog matrix (`n_homologs * c_len`), excluding at most one exact copy of `q_norm`.
    homolog_msa: Vec<u8>,
    n_homologs: usize,
    /// Per-column non-gap occupancy strictly over `homolog_msa` (`0.0..=1.0`).
    col_non_gap_occ: Vec<f32>,
    /// Canonically sorted unique homolog indices into `homolog_msa`.
    unique_homologs: Vec<CanonicalHomologKey>,
}

/// Computes clean-room GEMME ($T_{\text{JET}}$ + $\Delta E_{\text{indep}}$ + $\Delta E_{\text{epi}}$)
/// directly from a row-major `n_rows × L` MSA matrix (`0..20` canonical AA, `>= 20` normalized to gap)
/// using the canonical [`GemmeDistanceScope::AlignedDomainColumns`] distance scope.
///
/// Returns `None` (clean abstention to [`super::EpistaticFitnessModel::IndependentDirichlet`]) when
/// `INV-GEMME-DEPTH-GATE-1` preconditions are not met or the landscape has zero variance.
#[must_use]
pub fn compute_gemme_epistasis_from_flat_msa(
    centroid_residues: &[Residue],
    flat_msa: &[u8],
    n_rows: usize,
    effective_neff: f32,
    base_dms_delta_e: &[[f32; 20]],
) -> Option<GemmeEpistasisResult> {
    compute_gemme_epistasis_from_flat_msa_with_scope(
        centroid_residues,
        flat_msa,
        n_rows,
        effective_neff,
        base_dms_delta_e,
        GemmeDistanceScope::AlignedDomainColumns,
    )
}

/// Computes clean-room GEMME with an explicit [`GemmeDistanceScope`] controlling whether
/// evolutionary distance $d(q, s)$ normalizes over mutually aligned domain columns or full query.
#[must_use]
pub fn compute_gemme_epistasis_from_flat_msa_with_scope(
    centroid_residues: &[Residue],
    flat_msa: &[u8],
    n_rows: usize,
    effective_neff: f32,
    base_dms_delta_e: &[[f32; 20]],
    distance_scope: GemmeDistanceScope,
) -> Option<GemmeEpistasisResult> {
    let c_len = centroid_residues.len();
    if c_len < 2
        || n_rows < MIN_GEMME_SAMPLED_ROWS
        || !effective_neff.is_finite()
        || effective_neff < MIN_GEMME_EFFECTIVE_NEFF
        || base_dms_delta_e.len() != c_len
        || n_rows.checked_mul(c_len) != Some(flat_msa.len())
    {
        return None;
    }

    let msa = prepare_normalized_gemme_msa(centroid_residues, flat_msa, n_rows)?;
    let t_jet = compute_joint_evolutionary_trace(&msa);
    let active_cols: Vec<usize> = (0..c_len)
        .filter(|&c| {
            msa.q_norm[c] < FLAT_MSA_GAP_BYTE && msa.col_non_gap_occ[c] > 0.0 && t_jet[c] > 0.0
        })
        .collect();
    if active_cols.is_empty() {
        return None;
    }

    let scaled_indep =
        compute_calibrated_indep_landscape(&msa.q_norm, &t_jet, base_dms_delta_e, &active_cols)?;
    let (raw_epi, epi_info_coverage) =
        compute_raw_epistatic_min_dist(&msa, &t_jet, &active_cols, distance_scope);
    let qnorm_epi =
        quantile_match_epistatic_to_indep(&msa.q_norm, &scaled_indep, &raw_epi, &active_cols);

    // Information-coverage & empirical-Bayes depth-calibrated GEMME combination weight
    // (`w_indep + w_epi == 1.0`, `INV-MSA-POOL-QUALITY-1`):
    // Modulates Laine et al. (2019) Eq. 8 (`0.50`) by joint empirical coverage AND smooth
    // James-Stein depth shrinkage `w_depth(Neff) = Neff / (Neff + 200.0)` so shallow/medium
    // MSAs shrink noisy finite-sample `d_min` variance toward `T_JET`-weighted independent
    // log-odds while deep families converge smoothly to full global epistatic weight.
    let w_depth = super::potts::epistatic_neff_shrinkage_weight(effective_neff);
    let w_epi = (0.50 * epi_info_coverage * w_depth).clamp(0.0, 0.50);
    let w_indep = 1.0 - w_epi;

    let mut dms_delta_e_indep = vec![[0.0f32; 20]; c_len];
    let mut dms_delta_e_epistatic = vec![[0.0f32; 20]; c_len];
    let mut dms_delta_e_combined = vec![[0.0f32; 20]; c_len];
    for &c in &active_cols {
        let q_aa = usize::from(msa.q_norm[c]);
        for a in 0..20 {
            if a == q_aa {
                continue;
            }
            let indep = w_indep * scaled_indep[c][a];
            let epi = w_epi * qnorm_epi[c][a];
            let total = indep + epi;
            if indep.is_finite() && epi.is_finite() && total.is_finite() {
                dms_delta_e_indep[c][a] = indep;
                dms_delta_e_epistatic[c][a] = epi;
                dms_delta_e_combined[c][a] = total;
            }
        }
    }

    Some(GemmeEpistasisResult {
        t_jet,
        dms_delta_e_indep,
        dms_delta_e_epistatic,
        dms_delta_e_combined,
    })
}

/// Computes clean-room GEMME by unpacking `col_residue_masks` into a canonical row-major `flat_msa`
/// (`O(N * L)` via `trailing_zeros`) and delegating to [`compute_gemme_epistasis_from_flat_msa`].
#[must_use]
pub fn compute_gemme_epistasis_from_bitmasks(
    centroid_residues: &[Residue],
    col_residue_masks: &[[SampledRowBitmask; 21]],
    sampled_rows: usize,
    effective_neff: f32,
    base_dms_delta_e: &[[f32; 20]],
) -> Option<GemmeEpistasisResult> {
    let c_len = centroid_residues.len();
    let n_rows = sampled_rows.min(MAX_EPISTASIS_SAMPLED_ROWS);
    if c_len < 2
        || n_rows < MIN_GEMME_SAMPLED_ROWS
        || !effective_neff.is_finite()
        || effective_neff < MIN_GEMME_EFFECTIVE_NEFF
        || col_residue_masks.len() != c_len
        || base_dms_delta_e.len() != c_len
    {
        return None;
    }

    let total_cells = n_rows.checked_mul(c_len)?;
    let mut flat_msa = vec![FLAT_MSA_GAP_BYTE; total_cells];
    let words_needed = n_rows.div_ceil(64);
    for (col_idx, masks) in col_residue_masks.iter().enumerate() {
        for (aa_idx, mask) in masks[..20].iter().enumerate() {
            let aa_u8 = u8::try_from(aa_idx).unwrap_or(FLAT_MSA_GAP_BYTE);
            for (word_idx, &raw_word) in mask.0[..words_needed].iter().enumerate() {
                let mut w = raw_word;
                let row_base = word_idx << 6;
                while w != 0 {
                    let bit = w.trailing_zeros() as usize;
                    let row = row_base + bit;
                    if row < n_rows {
                        flat_msa[row * c_len + col_idx] = aa_u8;
                    }
                    w &= w - 1;
                }
            }
        }
    }

    compute_gemme_epistasis_from_flat_msa(
        centroid_residues,
        &flat_msa,
        n_rows,
        effective_neff,
        base_dms_delta_e,
    )
}

#[inline]
fn normalize_aa_byte(b: u8) -> u8 {
    if b < FLAT_MSA_GAP_BYTE {
        b
    } else {
        FLAT_MSA_GAP_BYTE
    }
}

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "Quantized p-distance in [0.0, 1.0] scaled by 1e6 fits exactly in u32 (0..=1_000_000)"
)]
fn quantize_p_dist(mismatches: u32, shared: u32) -> u32 {
    if shared == 0 {
        1_000_000
    } else {
        let p = (f64::from(mismatches) / f64::from(shared)).clamp(0.0, 1.0);
        (p * 1_000_000.0).round() as u32
    }
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Column non-gap counts and homolog counts <= 1024 fit losslessly in f32 mantissa"
)]
fn prepare_normalized_gemme_msa(
    centroid_residues: &[Residue],
    flat_msa: &[u8],
    n_rows: usize,
) -> Option<PreparedGemmeMsa> {
    let c_len = centroid_residues.len();
    let mut q_norm = Vec::with_capacity(c_len);
    let mut q_non_gap = 0usize;
    for &res in centroid_residues {
        if let Some(idx) = canonical_aa_index(res) {
            q_norm.push(u8::try_from(idx).unwrap_or(FLAT_MSA_GAP_BYTE));
            q_non_gap += 1;
        } else {
            q_norm.push(FLAT_MSA_GAP_BYTE);
        }
    }
    if q_non_gap == 0 {
        return None;
    }

    let min_overlap = (q_non_gap / 4).clamp(1, 15);
    let mut homolog_msa = Vec::with_capacity(flat_msa.len());
    let mut scratch_row = vec![FLAT_MSA_GAP_BYTE; c_len];
    let mut skipped_one_self = false;
    let mut raw_keys: Vec<CanonicalHomologKey> = Vec::with_capacity(n_rows);
    let mut col_non_gap_counts = vec![0u32; c_len];

    for r in 0..n_rows {
        let src = &flat_msa[r * c_len..(r + 1) * c_len];
        for (dst, &b) in scratch_row.iter_mut().zip(src.iter()) {
            *dst = normalize_aa_byte(b);
        }
        let (mismatches, shared) =
            count_pairwise_mismatches_and_shared(&q_norm, &scratch_row, FLAT_MSA_GAP_BYTE);
        if (shared as usize) < min_overlap {
            continue;
        }
        // Permutation-invariant single self-copy removal (`INV-GEMME-PERMUTATION-INVARIANT-3`):
        // omit at most one exact normalized copy of `q_norm` regardless of input row order.
        if !skipped_one_self && mismatches == 0 && scratch_row == q_norm {
            skipped_one_self = true;
            continue;
        }

        let homolog_idx = raw_keys.len();
        for (cnt, &b) in col_non_gap_counts.iter_mut().zip(scratch_row.iter()) {
            *cnt += u32::from(b < FLAT_MSA_GAP_BYTE);
        }
        let dist_q = quantize_p_dist(mismatches, shared);
        homolog_msa.extend_from_slice(&scratch_row);
        raw_keys.push(CanonicalHomologKey {
            row_idx: homolog_idx,
            dist_q,
            row_hash: 0,
        });
    }

    let n_homologs = raw_keys.len();
    if n_homologs < 2 {
        return None;
    }

    let inv_n = 1.0 / (n_homologs as f32);
    let col_non_gap_occ: Vec<f32> = col_non_gap_counts
        .iter()
        .map(|&cnt| ((cnt as f32) * inv_n).clamp(0.0, 1.0))
        .collect();
    let unique_homologs =
        canonicalize_and_dedup_homolog_keys(raw_keys, &homolog_msa, &col_non_gap_counts, c_len);
    if unique_homologs.is_empty() {
        return None;
    }

    Some(PreparedGemmeMsa {
        c_len,
        q_norm,
        homolog_msa,
        n_homologs,
        col_non_gap_occ,
        unique_homologs,
    })
}

fn canonicalize_and_dedup_homolog_keys(
    mut raw_keys: Vec<CanonicalHomologKey>,
    homolog_msa: &[u8],
    col_non_gap_counts: &[u32],
    c_len: usize,
) -> Vec<CanonicalHomologKey> {
    // Hash strictly over covered columns (`col_non_gap_counts[c] > 0`) so adding or removing
    // zero-homolog terminal tags/overhangs is bit-for-bit invariant across tie-breaking & sub-trees.
    let covered_cols: Vec<usize> = col_non_gap_counts
        .iter()
        .enumerate()
        .filter_map(|(c, &cnt)| (cnt > 0).then_some(c))
        .collect();
    for key in &mut raw_keys {
        let row = &homolog_msa[key.row_idx * c_len..(key.row_idx + 1) * c_len];
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        for &c in &covered_cols {
            hash ^= u64::from(row[c]);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
        key.row_hash = hash;
    }

    raw_keys.sort_unstable_by(|a, b| {
        a.dist_q
            .cmp(&b.dist_q)
            .then_with(|| a.row_hash.cmp(&b.row_hash))
            .then_with(|| {
                let slice_a = &homolog_msa[a.row_idx * c_len..(a.row_idx + 1) * c_len];
                let slice_b = &homolog_msa[b.row_idx * c_len..(b.row_idx + 1) * c_len];
                slice_a.cmp(slice_b)
            })
    });

    let mut unique_homologs: Vec<CanonicalHomologKey> = Vec::with_capacity(raw_keys.len());
    for key in raw_keys {
        let is_dup = unique_homologs.last().is_some_and(|prev| {
            prev.dist_q == key.dist_q
                && prev.row_hash == key.row_hash
                && homolog_msa[prev.row_idx * c_len..(prev.row_idx + 1) * c_len]
                    == homolog_msa[key.row_idx * c_len..(key.row_idx + 1) * c_len]
        });
        if !is_dup {
            unique_homologs.push(key);
        }
    }
    unique_homologs
}

/// Computes $T_{\text{JET}}(i) \in [0.0, 1.0]$ across up to `MAX_GEMME_SUBTREES` (`8`) stratified
/// Joint Evolutionary Trees (`INV-GEMME-TJET-MONOTONIC-4`).
#[expect(
    clippy::cast_precision_loss,
    reason = "Participating tree counts <= 8 fit losslessly in f32 mantissa"
)]
fn compute_joint_evolutionary_trace(msa: &PreparedGemmeMsa) -> Vec<f32> {
    let n_unique = msa.unique_homologs.len();
    let pool_n = n_unique.min(MAX_GEMME_TREE_POOL);
    let mut pool_rows: Vec<usize> = Vec::with_capacity(pool_n);
    for s in 0..pool_n {
        let idx = (s * n_unique) / pool_n;
        pool_rows.push(msa.unique_homologs[idx].row_idx);
    }

    let n_trees = if pool_n < 14 {
        1
    } else {
        (pool_n / 7).clamp(1, MAX_GEMME_SUBTREES)
    };

    let mut dist_slab = vec![0.0f32; MAX_SUBTREE_NODES * MAX_SUBTREE_NODES];
    let mut trace_sum = vec![0.0f32; msa.c_len];
    let mut trace_trees = vec![0u32; msa.c_len];
    let mut subtree_homologs: Vec<(usize, usize)> = Vec::with_capacity(MAX_GEMME_SUBTREE_NON_QUERY);

    for tree_k in 0..n_trees {
        subtree_homologs.clear();
        let mut idx = tree_k;
        while idx < pool_n && subtree_homologs.len() < MAX_GEMME_SUBTREE_NON_QUERY {
            // Canonical rank = `1 + idx` (strictly greater than query rank `0`).
            subtree_homologs.push((pool_rows[idx], 1 + idx));
            idx += n_trees;
        }
        if subtree_homologs.is_empty() {
            continue;
        }
        accumulate_subtree_trace(
            msa,
            &subtree_homologs,
            &mut dist_slab,
            &mut trace_sum,
            &mut trace_trees,
        );
    }

    let mut t_jet = vec![0.0f32; msa.c_len];
    for c in 0..msa.c_len {
        if msa.q_norm[c] >= FLAT_MSA_GAP_BYTE || trace_trees[c] == 0 {
            continue;
        }
        let occ = msa.col_non_gap_occ[c];
        if occ <= 0.0 {
            continue;
        }
        let occ_factor = (occ / GEMME_FULL_OCCUPANCY_FLOOR).clamp(0.0, 1.0);
        let mean_trace = trace_sum[c] / (trace_trees[c] as f32);
        t_jet[c] = (occ_factor * mean_trace).clamp(0.0, 1.0);
    }
    t_jet
}

/// Runs compact L1-resident UPGMA (`<= 33` leaves) on one stratified sub-tree and accumulates
/// observed-clade normalized trace levels into `(trace_sum, trace_trees)`.
#[expect(
    clippy::cast_precision_loss,
    reason = "Leaf counts <= 33 and merge step counts <= 32 fit losslessly in f32 mantissa"
)]
fn accumulate_subtree_trace(
    msa: &PreparedGemmeMsa,
    subtree_homologs: &[(usize, usize)],
    dist_slab: &mut [f32],
    trace_sum: &mut [f32],
    trace_trees: &mut [u32],
) {
    let m = 1 + subtree_homologs.len();
    let stride = 2 * m - 1;
    let c_len = msa.c_len;

    let leaf_slice = |leaf_idx: usize| -> &[u8] {
        if leaf_idx == 0 {
            &msa.q_norm
        } else {
            let row_idx = subtree_homologs[leaf_idx - 1].0;
            &msa.homolog_msa[row_idx * c_len..(row_idx + 1) * c_len]
        }
    };

    for i in 0..m {
        dist_slab[i * stride + i] = 0.0;
        let row_i = leaf_slice(i);
        for j in (i + 1)..m {
            let row_j = leaf_slice(j);
            let (mismatches, shared) =
                count_pairwise_mismatches_and_shared(row_i, row_j, FLAT_MSA_GAP_BYTE);
            let d = if shared == 0 {
                1.0f32
            } else {
                ((mismatches as f32) / (shared as f32)).clamp(0.0, 1.0)
            };
            dist_slab[i * stride + j] = d;
            dist_slab[j * stride + i] = d;
        }
    }

    let (query_merges, merge_count) =
        run_upgma_query_merges(subtree_homologs, dist_slab, m, stride);

    for c in 0..c_len {
        let q_aa = msa.q_norm[c];
        if q_aa >= FLAT_MSA_GAP_BYTE {
            continue;
        }
        // Start at the query leaf itself (`1` observed, `1` conserved).
        let mut observed_leaves = 1u32;
        let mut conserved_leaves = 1u32;
        let mut max_observed_height = 0.0f32;
        let mut conserved_height = 0.0f32;
        let mut broken = false;

        for &(sib_mask, merge_height) in &query_merges[..merge_count] {
            let mut non_gap_in_sib = 0u32;
            let mut mismatch_in_sib = false;
            let mut mask = sib_mask;
            while mask != 0 {
                let leaf_idx = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let aa = leaf_slice(leaf_idx)[c];
                if aa < FLAT_MSA_GAP_BYTE {
                    non_gap_in_sib += 1;
                    if aa != q_aa {
                        mismatch_in_sib = true;
                    }
                }
            }
            if non_gap_in_sib == 0 {
                continue;
            }
            observed_leaves += non_gap_in_sib;
            max_observed_height = merge_height;
            if !broken {
                if mismatch_in_sib {
                    broken = true;
                } else {
                    conserved_leaves += non_gap_in_sib;
                    conserved_height = merge_height;
                }
            }
        }

        if observed_leaves <= 1 {
            continue;
        }
        // Equal-weight 50/50 subtree trace blend (Engelen et al. 2009 `JET` + UPGMA branch height):
        // combines normalized UPGMA divergence height (`conserved_height / max_observed_height`,
        // sensitive to ancient deep-branch conservation) with balanced-tree-equivalent log2 clade
        // depth (`(1 + log2(K)) / (1 + log2(N))`, invariant to caterpillar merge stretching and
        // bounded away from `0.0` when a single close paralog diverges). Both terms equal `1.0`
        // identically on 100%-conserved covered columns (ignoring 100%-gapped partial siblings).
        let height_trace = if max_observed_height > 1e-6 {
            (conserved_height / max_observed_height).clamp(0.0, 1.0)
        } else if !broken {
            1.0
        } else {
            0.0
        };
        let log2_clade_trace = ((1.0 + (conserved_leaves as f32).log2())
            / (1.0 + (observed_leaves as f32).log2()))
        .clamp(0.0, 1.0);
        let t_k = (0.5 * height_trace + 0.5 * log2_clade_trace).clamp(0.0, 1.0);
        trace_sum[c] += t_k;
        trace_trees[c] += 1;
    }
}

/// Executes deterministic UPGMA over `m <= 33` leaves (`0` = query) and returns the ordered list of
/// `(sibling_leaf_bitmask, merge_height)` merges along the query-to-root path.
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "m <= 33 cluster sizes fit in f32; quantized UPGMA distances in [0, 1] scaled by 1e6 fit in u32"
)]
fn run_upgma_query_merges(
    subtree_homologs: &[(usize, usize)],
    dist_slab: &mut [f32],
    m: usize,
    stride: usize,
) -> ([(u64, f32); MAX_GEMME_SUBTREE_NON_QUERY], usize) {
    let mut active = [0usize; MAX_SUBTREE_LEAVES];
    let mut active_len = m;
    let mut cluster_size = [0u32; MAX_SUBTREE_NODES];
    let mut cluster_mask = [0u64; MAX_SUBTREE_NODES];
    let mut min_canon_rank = [usize::MAX; MAX_SUBTREE_NODES];

    for i in 0..m {
        active[i] = i;
        cluster_size[i] = 1;
        cluster_mask[i] = 1u64 << i;
        min_canon_rank[i] = if i == 0 { 0 } else { subtree_homologs[i - 1].1 };
    }

    let mut query_merges = [(0u64, 0.0f32); MAX_GEMME_SUBTREE_NON_QUERY];
    let mut merge_count = 0usize;
    let mut next_node = m;

    while active_len > 1 {
        let mut best_a = 0usize;
        let mut best_b = 1usize;
        let mut best_key = (u32::MAX, usize::MAX, usize::MAX);

        for a_idx in 0..active_len {
            let u = active[a_idx];
            let rank_u = min_canon_rank[u];
            for (b_idx, &v) in active.iter().enumerate().take(active_len).skip(a_idx + 1) {
                let d_uv = dist_slab[u * stride + v].clamp(0.0, 1.0);
                let d_q = (f64::from(d_uv) * 1_000_000.0).round() as u32;
                let rank_v = min_canon_rank[v];
                let (lo_r, hi_r) = if rank_u <= rank_v {
                    (rank_u, rank_v)
                } else {
                    (rank_v, rank_u)
                };
                let key = (d_q, lo_r, hi_r);
                if key < best_key {
                    best_key = key;
                    best_a = a_idx;
                    best_b = b_idx;
                }
            }
        }

        let u = active[best_a];
        let v = active[best_b];
        let merge_height = (0.5 * dist_slab[u * stride + v]).clamp(0.0, 0.5);
        let mask_u = cluster_mask[u];
        let mask_v = cluster_mask[v];
        if (mask_u & 1) != 0 && merge_count < MAX_GEMME_SUBTREE_NON_QUERY {
            query_merges[merge_count] = (mask_v, merge_height);
            merge_count += 1;
        } else if (mask_v & 1) != 0 && merge_count < MAX_GEMME_SUBTREE_NON_QUERY {
            query_merges[merge_count] = (mask_u, merge_height);
            merge_count += 1;
        }

        let w = next_node;
        next_node += 1;
        let sz_u = cluster_size[u];
        let sz_v = cluster_size[v];
        let sz_w = sz_u + sz_v;
        cluster_size[w] = sz_w;
        cluster_mask[w] = mask_u | mask_v;
        min_canon_rank[w] = min_canon_rank[u].min(min_canon_rank[v]);

        let inv_w = 1.0 / (sz_w as f32);
        let w_u = (sz_u as f32) * inv_w;
        let w_v = (sz_v as f32) * inv_w;

        // Replace `best_a` with `w`, compact `best_b` out.
        active[best_a] = w;
        active_len -= 1;
        for shift in best_b..active_len {
            active[shift] = active[shift + 1];
        }

        dist_slab[w * stride + w] = 0.0;
        for &k in &active[..active_len] {
            if k == w {
                continue;
            }
            let d_wk =
                (w_u * dist_slab[u * stride + k] + w_v * dist_slab[v * stride + k]).clamp(0.0, 1.0);
            dist_slab[w * stride + k] = d_wk;
            dist_slab[k * stride + w] = d_wk;
        }
    }

    (query_merges, merge_count)
}

/// Computes $T_{\text{JET}}$-weighted independent log-odds calibrated to the RMS bit-scale of
/// `base_dms_delta_e` strictly over `active_cols` (Laine et al. 2019 Eq. 2).
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "Active entry count M <= 19 * 65535 fits losslessly in f64; final f32 calibration is bounded"
)]
fn compute_calibrated_indep_landscape(
    q_norm: &[u8],
    t_jet: &[f32],
    base_dms_delta_e: &[[f32; 20]],
    active_cols: &[usize],
) -> Option<Vec<[f32; 20]>> {
    let c_len = q_norm.len();
    let mut sum_sq_dir = 0.0f64;
    let mut sum_sq_indep = 0.0f64;
    let mut count = 0usize;

    for &c in active_cols {
        let q_aa = usize::from(q_norm[c]);
        let t_c = f64::from(t_jet[c]);
        let base_row = &base_dms_delta_e[c];
        for (a, &raw_dir) in base_row.iter().enumerate() {
            if a == q_aa {
                continue;
            }
            let dir_val = if raw_dir.is_finite() {
                f64::from(raw_dir)
            } else {
                0.0
            };
            let indep_val = t_c * dir_val;
            sum_sq_dir += dir_val * dir_val;
            sum_sq_indep += indep_val * indep_val;
            count += 1;
        }
    }

    if count == 0 {
        return None;
    }
    let rms_dir = (sum_sq_dir / (count as f64)).sqrt();
    let rms_indep = (sum_sq_indep / (count as f64)).sqrt();
    if !rms_dir.is_finite() || !rms_indep.is_finite() || rms_dir <= 1e-6 || rms_indep <= 1e-6 {
        return None;
    }
    let scale = (rms_dir / rms_indep) as f32;

    let mut scaled = vec![[0.0f32; 20]; c_len];
    for &c in active_cols {
        let q_aa = usize::from(q_norm[c]);
        let factor = t_jet[c] * scale;
        let base_row = &base_dms_delta_e[c];
        for (a, &raw_dir) in base_row.iter().enumerate() {
            if a == q_aa || !raw_dir.is_finite() {
                continue;
            }
            let v = raw_dir * factor;
            if v.is_finite() {
                scaled[c][a] = v;
            }
        }
    }
    Some(scaled)
}

/// Dead-zone gap tolerance `tau` for the monotone right-censored 2nd-minimum GEMME distance
/// regularizer (`INV-GEMME-DEFF-MONOTONE-6`, Laine et al. 2019 *MBE* 36:2604).
/// Corroborated homolog pairs with `d2_tilde - d1 <= tau` incur zero regularization penalty.
const GEMME_SECOND_MIN_OUTLIER_GAP: f32 = 0.05;

/// Convex shrinkage weight `alpha` in `(0, 1]` applied to excess second-minimum distance
/// `max(0, d2_tilde - d1 - tau)` in [`effective_gemme_min_dist`].
const GEMME_SECOND_MIN_SHRINKAGE_ALPHA: f32 = 0.50;

/// Evaluates the continuous, IEEE-754-monotone right-censored L-estimator `d_eff(d1, d2)` over the
/// first two evolutionary distance order statistics (`INV-GEMME-DEFF-MONOTONE-6`,
/// `INV-GEMME-DEFF-CONTINUOUS-7`).
///
/// For finite `d1 >= 0` and `d2` in `[d1, +inf]` (where `d2 = +inf` denotes a singleton
/// observation), defines `d_ceil = max(d1, 1.0)`, `d2_tilde = clamp(d2, d1, d_ceil)` (or `d_ceil`
/// when `d2` is non-finite), and:
/// `d_eff(d1, d2) = clamp(max(d1, (1 - alpha) * d1 + alpha * (d2_tilde - tau)), d1, d2_tilde)`.
///
/// Expressing the affine branch as `(1 - alpha) * d1 + alpha * (d2_tilde - tau)` rather than
/// `d1 + alpha * (d2_tilde - d1 - tau)` avoids subtraction cancellation in `d1`, preserving exact
/// non-decreasing monotonicity in both arguments under IEEE-754 `f32` rounding.
#[inline]
fn effective_gemme_min_dist(d1: f32, d2: f32) -> f32 {
    if !d1.is_finite() {
        return d1;
    }
    let d1_clean = if d1 <= 0.0 { 0.0 } else { d1 };
    let d_ceil = d1_clean.max(1.0);
    let d2_tilde = if d2.is_finite() {
        d2.clamp(d1_clean, d_ceil)
    } else {
        d_ceil
    };
    let one_minus_alpha = 1.0 - GEMME_SECOND_MIN_SHRINKAGE_ALPHA;
    let shrunk = one_minus_alpha * d1_clean
        + GEMME_SECOND_MIN_SHRINKAGE_ALPHA * (d2_tilde - GEMME_SECOND_MIN_OUTLIER_GAP);
    d1_clean.max(shrunk).clamp(d1_clean, d2_tilde)
}

/// Minimum globally aligned (`>= 50%` active-column coverage) homolog rows required before global
/// sequence-distance epistasis contributes non-zero weight (Laine et al. 2019 50%-gap filter).
const MIN_GEMME_GLOBAL_COV_ROWS: usize = 4;

/// Computes Laine et al. (2019) Eqs. 3–6 raw epistatic minimum-evolutionary-distance score in a
/// single $O(N \cdot L)$ pass over qualifying homolog rows under `distance_scope`, returning
/// `(raw_epi, epi_info_coverage)`.
///
/// Under [`GemmeDistanceScope::AlignedDomainColumns`] (default), trace-weighted evolutionary
/// distance evaluates strictly over mutually aligned non-gap active columns (`A(q, s)`) with a
/// minimum aligned-column floor `(active_cols.len() / 5).clamp(15, 30).min(active_cols.len().div_ceil(2))`,
/// preserving true domain divergence for partial-domain homologs on multi-domain queries while
/// rejecting tiny fragments.
/// - Observed `a != q_i`: `E_raw(i, a) = -d_eff(i, a) in [-d_max, 0.0]` (Eq. 5).
/// - Unobserved `a != q_i`: `E_raw(i, a) = -(d_max + T_JET(i)) < -d_max` (Eq. 6), strictly worse
///   than every observed substitution across the protein and ordered by site conservation `T_JET(i)`.
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "Active column/homolog totals fit losslessly in f64; normalized ratios in [0, 1] fit in f32"
)]
fn compute_raw_epistatic_min_dist(
    msa: &PreparedGemmeMsa,
    t_jet: &[f32],
    active_cols: &[usize],
    distance_scope: GemmeDistanceScope,
) -> (Vec<[f32; 20]>, f32) {
    let c_len = msa.c_len;
    let mut min_dist_1 = vec![[f32::INFINITY; 20]; c_len];
    let mut min_dist_2 = vec![[f32::INFINITY; 20]; c_len];
    let mut total_active_t_jet = 0.0f64;
    for &c in active_cols {
        let q_aa = usize::from(msa.q_norm[c]);
        min_dist_1[c][q_aa] = 0.0;
        min_dist_2[c][q_aa] = 0.0;
        total_active_t_jet += f64::from(t_jet[c]);
    }
    if !total_active_t_jet.is_finite() || total_active_t_jet <= 1e-6 {
        return (vec![[0.0f32; 20]; c_len], 0.0);
    }

    let min_aligned_non_gap = match distance_scope {
        GemmeDistanceScope::AlignedDomainColumns => active_cols
            .len()
            .div_ceil(2)
            .min((active_cols.len() / 4).max(40))
            .max(1),
        GemmeDistanceScope::FullQuery => active_cols.len().div_ceil(2),
    };
    let mut n_qualifying_rows = 0usize;
    let mut sum_qualifying_tjet_cov = 0.0f64;
    for r in 0..msa.n_homologs {
        let row = &msa.homolog_msa[r * c_len..(r + 1) * c_len];
        let mut row_non_gap = 0usize;
        let mut aligned_t_jet = 0.0f64;
        let mut matched_t_jet = 0.0f64;
        for &c in active_cols {
            let s_aa = row[c];
            if s_aa < FLAT_MSA_GAP_BYTE {
                let tc = f64::from(t_jet[c]);
                row_non_gap += 1;
                aligned_t_jet += tc;
                if s_aa == msa.q_norm[c] {
                    matched_t_jet += tc;
                }
            }
        }
        if row_non_gap < min_aligned_non_gap {
            continue;
        }
        let d_s_f64 = match distance_scope {
            GemmeDistanceScope::AlignedDomainColumns => {
                if !aligned_t_jet.is_finite() || aligned_t_jet <= 1e-6 {
                    continue;
                }
                // Empirical-Bayes missing-span shrinkage (`gamma = 0.25`, neutral background
                // `d_0 = 0.50`): exact `1 - M/A` on full-length alignments (`A == T`), while
                // damping high-variance short partial-domain fragments without applying FullQuery's
                // 100% mismatch penalty to unaligned flanking domains.
                let missing_t_jet = (total_active_t_jet - aligned_t_jet).max(0.0);
                let mismatched_t_jet = (aligned_t_jet - matched_t_jet).max(0.0);
                let prior_w = 0.25 * missing_t_jet;
                (mismatched_t_jet + prior_w * 0.50) / (aligned_t_jet + prior_w)
            }
            GemmeDistanceScope::FullQuery => 1.0 - (matched_t_jet / total_active_t_jet),
        };
        n_qualifying_rows += 1;
        sum_qualifying_tjet_cov += (aligned_t_jet / total_active_t_jet).clamp(0.0, 1.0);
        let d_s = d_s_f64.clamp(0.0, 1.0) as f32;
        for &c in active_cols {
            let s_aa = usize::from(row[c]);
            if s_aa < 20 {
                if d_s < min_dist_1[c][s_aa] {
                    min_dist_2[c][s_aa] = min_dist_1[c][s_aa];
                    min_dist_1[c][s_aa] = d_s;
                } else if d_s < min_dist_2[c][s_aa] {
                    min_dist_2[c][s_aa] = d_s;
                }
            }
        }
    }

    if n_qualifying_rows < MIN_GEMME_GLOBAL_COV_ROWS {
        return (vec![[0.0f32; 20]; c_len], 0.0);
    }
    let aligned_cov_frac = match distance_scope {
        GemmeDistanceScope::AlignedDomainColumns => {
            (sum_qualifying_tjet_cov / (msa.n_homologs as f64)).clamp(0.0, 1.0)
        }
        GemmeDistanceScope::FullQuery => {
            ((n_qualifying_rows as f64) / (msa.n_homologs as f64)).clamp(0.0, 1.0)
        }
    };
    let (raw_epi, observed_landscape_frac) =
        finalize_raw_epistatic_scores(&msa.q_norm, t_jet, active_cols, &min_dist_1, &min_dist_2);
    let epi_info_coverage = (aligned_cov_frac * observed_landscape_frac).clamp(0.0, 1.0) as f32;
    (raw_epi, epi_info_coverage)
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Observed/total active non-WT entry counts <= 19 * 65535 fit losslessly in f64"
)]
fn finalize_raw_epistatic_scores(
    q_norm: &[u8],
    t_jet: &[f32],
    active_cols: &[usize],
    min_dist_1: &[[f32; 20]],
    min_dist_2: &[[f32; 20]],
) -> (Vec<[f32; 20]>, f64) {
    let c_len = q_norm.len();
    let mut eff_dist = vec![[f32::INFINITY; 20]; c_len];
    let mut d_max = 0.25f32;
    let mut observed_non_wt = 0usize;
    for &c in active_cols {
        let q_aa = usize::from(q_norm[c]);
        for a in 0..20 {
            if a == q_aa {
                eff_dist[c][a] = 0.0;
                continue;
            }
            let d1 = min_dist_1[c][a];
            if !d1.is_finite() {
                continue;
            }
            let d2 = min_dist_2[c][a];
            let d_eff = effective_gemme_min_dist(d1, d2);
            eff_dist[c][a] = d_eff;
            observed_non_wt += 1;
            if d_eff > d_max {
                d_max = d_eff;
            }
        }
    }
    d_max = d_max.clamp(0.25, 1.0);

    let mut raw_epi = vec![[0.0f32; 20]; c_len];
    for &c in active_cols {
        let q_aa = usize::from(q_norm[c]);
        let unobs_penalty = -(d_max + t_jet[c]);
        for a in 0..20 {
            if a == q_aa {
                continue;
            }
            let d = eff_dist[c][a];
            raw_epi[c][a] = if d.is_finite() { -d } else { unobs_penalty };
        }
    }
    let total_non_wt = active_cols.len() * 19;
    let observed_landscape_frac = if total_non_wt > 0 {
        ((observed_non_wt as f64) / (total_non_wt as f64)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (raw_epi, observed_landscape_frac)
}

/// Maps `raw_epi` onto the exact signed empirical bit-scale order statistics of `scaled_indep`
/// strictly over `active_cols` with exact mid-rank tie averaging (Laine et al. 2019 Eq. 8;
/// `INV-GEMME-SIGNED-TAIL-4`), preserving positive-tail rank resolution on consensus-reversion
/// substitutions while keeping WT identity strictly `0.0`.
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "Tie group sizes <= 19 * 65535 fit losslessly in f64; final bit-scale value fits in f32"
)]
fn quantile_match_epistatic_to_indep(
    q_norm: &[u8],
    scaled_indep: &[[f32; 20]],
    raw_epi: &[[f32; 20]],
    active_cols: &[usize],
) -> Vec<[f32; 20]> {
    let c_len = q_norm.len();
    let total_entries = active_cols.len() * 19;
    let mut indep_quantiles: Vec<f32> = Vec::with_capacity(total_entries);
    let mut epi_ranked: Vec<(f32, usize, u8)> = Vec::with_capacity(total_entries);

    for &c in active_cols {
        let q_aa = usize::from(q_norm[c]);
        for a in 0..20 {
            if a == q_aa {
                continue;
            }
            let q_val = scaled_indep[c][a];
            indep_quantiles.push(if q_val.is_finite() { q_val } else { 0.0 });
            epi_ranked.push((raw_epi[c][a], c, u8::try_from(a).unwrap_or(0)));
        }
    }

    indep_quantiles.sort_unstable_by(f32::total_cmp);
    epi_ranked.sort_unstable_by(|lhs, rhs| {
        lhs.0
            .total_cmp(&rhs.0)
            .then_with(|| lhs.1.cmp(&rhs.1))
            .then_with(|| lhs.2.cmp(&rhs.2))
    });

    let mut qnorm_epi = vec![[0.0f32; 20]; c_len];
    let mut idx = 0usize;
    while idx < epi_ranked.len() {
        let key_val = epi_ranked[idx].0;
        let mut end = idx + 1;
        while end < epi_ranked.len() && (epi_ranked[end].0 - key_val).abs() <= 1e-7 {
            end += 1;
        }
        let mut sum_q = 0.0f64;
        for &q_val in &indep_quantiles[idx..end] {
            sum_q += f64::from(q_val);
        }
        let mean_q = (sum_q / ((end - idx) as f64)) as f32;
        for &(_, col, aa_u8) in &epi_ranked[idx..end] {
            qnorm_epi[col][usize::from(aa_u8)] = mean_q;
        }
        idx = end;
    }

    qnorm_epi
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_monotonicity_grid() -> Vec<f32> {
        let mut vals = Vec::with_capacity(140);
        for i in 0..=100u16 {
            vals.push(f32::from(i) * 0.01);
        }
        for &extra in &[
            0.0001_f32,
            0.001,
            0.0199,
            0.02,
            0.0201,
            0.0499,
            0.05,
            0.0501,
            0.0699,
            0.07,
            0.0701,
            0.5999,
            0.60,
            0.6001,
            0.9499,
            0.95,
            0.9501,
            0.9999,
            1.0_f32.next_up(),
            1.25,
            2.0,
        ] {
            vals.push(extra);
        }
        vals.sort_by(f32::total_cmp);
        vals.dedup();
        vals
    }

    #[test]
    fn effective_gemme_min_dist_dense_grid_and_ulp_monotonicity() {
        let grid = build_monotonicity_grid();
        for (i, &d1) in grid.iter().enumerate() {
            let d_inf = effective_gemme_min_dist(d1, f32::INFINITY);
            assert!(
                d_inf.is_finite(),
                "singleton d_eff must be finite for d1={d1}"
            );
            assert!(
                d_inf >= d1 && d_inf <= d1.max(1.0),
                "singleton d_eff={d_inf} out of [{d1}, {}]",
                d1.max(1.0)
            );
            let mut prev_d2_val = d1;
            for &d2 in &grid[i..] {
                let val = effective_gemme_min_dist(d1, d2);
                assert!(val.is_finite(), "d_eff must be finite for ({d1}, {d2})");
                assert!(
                    val >= d1 && val <= d1.max(1.0),
                    "d_eff({d1}, {d2})={val} outside [{d1}, {}]",
                    d1.max(1.0)
                );
                assert!(
                    val >= prev_d2_val,
                    "non-monotone in d2 at d1={d1}, d2={d2}: {val} < {prev_d2_val}"
                );
                assert!(
                    val <= d_inf,
                    "homolog addition increased d_eff: d_eff({d1}, {d2})={val} > d_eff({d1}, inf)={d_inf}"
                );
                prev_d2_val = val;

                // ULP-level monotonicity in both coordinates
                let d1_up = d1.next_up();
                if d1_up <= d2 {
                    let v_d1_up = effective_gemme_min_dist(d1_up, d2);
                    assert!(
                        v_d1_up >= val,
                        "ULP regression in d1 at ({d1}, {d2}): {v_d1_up} < {val}"
                    );
                }
                let d2_up = d2.next_up();
                let v_d2_up = effective_gemme_min_dist(d1, d2_up);
                assert!(
                    v_d2_up >= val,
                    "ULP regression in d2 at ({d1}, {d2}): {v_d2_up} < {val}"
                );
            }
        }

        // Fixed d2, increasing d1 <= d2 (including d2 = +inf)
        let mut d2_candidates = grid.clone();
        d2_candidates.push(f32::INFINITY);
        for &d2 in &d2_candidates {
            let mut prev = 0.0_f32;
            for &d1 in &grid {
                if d1 > d2 {
                    break;
                }
                let val = effective_gemme_min_dist(d1, d2);
                assert!(
                    val >= prev,
                    "non-monotone in d1 at fixed d2={d2}: d1={d1} gave {val} < {prev}"
                );
                prev = val;
            }
        }
    }

    #[test]
    fn effective_gemme_min_dist_continuity_and_lipschitz_bound() {
        let delta = 1e-4_f32;
        let eps = 1e-5_f32;
        for &d1 in &[0.0_f32, 0.02, 0.15, 0.50, 0.90, 0.98] {
            let mut prev = effective_gemme_min_dist(d1, d1);
            let mut step = 1u32;
            loop {
                let d2 = d1 + f32::from(u16::try_from(step).expect("step fits u16")) * delta;
                let cur = effective_gemme_min_dist(d1, d2);
                let jump = cur - prev;
                assert!(
                    jump >= 0.0 && jump <= GEMME_SECOND_MIN_SHRINKAGE_ALPHA * delta + eps,
                    "discontinuity or Lipschitz violation in d2 at d1={d1}, d2={d2}: jump={jump}"
                );
                prev = cur;
                if d2 >= 1.05 {
                    break;
                }
                step += 1;
            }
            // Right-censoring continuity at d2 = 1.0 -> +inf
            assert_eq!(
                effective_gemme_min_dist(d1, 1.0).to_bits(),
                effective_gemme_min_dist(d1, f32::INFINITY).to_bits(),
                "d_eff must saturate continuously at d2 = 1.0 for d1={d1}"
            );
        }

        // 1-Lipschitz continuity in d1 at fixed d2 (including former gap threshold and singleton)
        for &d2 in &[0.05_f32, 0.10, 0.60, 1.0, f32::INFINITY] {
            let upper = if d2.is_finite() { d2 } else { 1.05 };
            let mut prev = effective_gemme_min_dist(0.0, d2);
            let mut step = 1u32;
            loop {
                let d1 = f32::from(u16::try_from(step).expect("step fits u16")) * delta;
                if d1 > upper {
                    break;
                }
                let cur = effective_gemme_min_dist(d1, d2);
                let jump = cur - prev;
                assert!(
                    jump >= 0.0 && jump <= delta + eps,
                    "discontinuity or 1-Lipschitz violation in d1 at d1={d1}, d2={d2}: jump={jump}"
                );
                prev = cur;
                step += 1;
            }
        }
    }

    #[test]
    fn effective_gemme_min_dist_diagonal_singleton_and_defensive_bounds() {
        for &d in &[0.0_f32, 0.01, 0.02, 0.05, 0.25, 0.60, 1.0, 1.75, f32::MAX] {
            let diag = effective_gemme_min_dist(d, d);
            assert_eq!(
                diag.to_bits(),
                d.to_bits(),
                "exact diagonal identity violated for d={d}: got {diag}"
            );
        }

        // Singleton artifact (0.02, +inf) must be regularized >= supported (0.02, 0.60) > corroborated (0.02, 0.05)
        let d_corr = effective_gemme_min_dist(0.02, 0.05);
        let d_supp = effective_gemme_min_dist(0.02, 0.60);
        let d_sing = effective_gemme_min_dist(0.02, f32::INFINITY);
        assert_eq!(d_corr.to_bits(), 0.02_f32.to_bits());
        assert!(
            d_sing >= d_supp && d_supp > d_corr,
            "expected singleton ({d_sing}) >= supported ({d_supp}) > corroborated ({d_corr})"
        );

        // Defensive edge-case handling
        assert_eq!(
            effective_gemme_min_dist(-0.0, 0.0).to_bits(),
            0.0_f32.to_bits()
        );
        assert_eq!(
            effective_gemme_min_dist(-0.5, -0.2).to_bits(),
            0.0_f32.to_bits()
        );
        assert_eq!(
            effective_gemme_min_dist(0.4, 0.1).to_bits(),
            0.4_f32.to_bits()
        );
        assert_eq!(
            effective_gemme_min_dist(0.2, f32::NAN).to_bits(),
            effective_gemme_min_dist(0.2, f32::INFINITY).to_bits()
        );
        assert_eq!(
            effective_gemme_min_dist(0.2, f32::NEG_INFINITY).to_bits(),
            effective_gemme_min_dist(0.2, f32::INFINITY).to_bits()
        );
        assert!(!effective_gemme_min_dist(f32::INFINITY, f32::INFINITY).is_finite());
        assert!(effective_gemme_min_dist(f32::NAN, 0.5).is_nan());
    }

    #[test]
    fn finalize_raw_epistatic_scores_homolog_addition_monotonicity_and_eq5_eq6_order() {
        let q_norm = [0u8, 1u8];
        let t_jet = [0.80_f32, 0.50_f32];
        let active_cols = [0usize, 1usize];

        let mut min_d1 = [[f32::INFINITY; 20]; 2];
        let mut min_d2 = [[f32::INFINITY; 20]; 2];
        min_d1[0][0] = 0.0;
        min_d2[0][0] = 0.0;
        min_d1[1][1] = 0.0;
        min_d2[1][1] = 0.0;

        // Col 0 mutations:
        // aa=1: corroborated close pair (0.02, 0.05)
        min_d1[0][1] = 0.02;
        min_d2[0][1] = 0.05;
        // aa=2: supported close+distant pair (0.02, 0.60)
        min_d1[0][2] = 0.02;
        min_d2[0][2] = 0.60;
        // aa=3: singleton artifact (0.02, +inf)
        min_d1[0][3] = 0.02;
        min_d2[0][3] = f32::INFINITY;
        // aa=4: extreme singleton at d1 = 1.0 (must still beat unobserved aa=5)
        min_d1[0][4] = 1.0;
        min_d2[0][4] = f32::INFINITY;

        let (raw_base, _) =
            finalize_raw_epistatic_scores(&q_norm, &t_jet, &active_cols, &min_d1, &min_d2);
        assert_eq!(raw_base[0][0], 0.0);
        assert!(
            raw_base[0][3] <= raw_base[0][2] && raw_base[0][2] < raw_base[0][1],
            "singleton ({}) must score <= supported ({}) < corroborated ({})",
            raw_base[0][3],
            raw_base[0][2],
            raw_base[0][1]
        );
        assert!(
            raw_base[0][4] > raw_base[0][5],
            "observed extreme singleton ({}) must strictly beat Eq.6 unobserved ({})",
            raw_base[0][4],
            raw_base[0][5]
        );

        // Adding a second homolog at any d_new in [0, 1] carrying singleton aa=3 must NEVER decrease raw_epi[0][3]
        for &d_new in &[0.0_f32, 0.01, 0.02, 0.05, 0.07, 0.25, 0.60, 0.99, 1.0] {
            let mut d1_after = min_d1;
            let mut d2_after = min_d2;
            if d_new < d1_after[0][3] {
                d2_after[0][3] = d1_after[0][3];
                d1_after[0][3] = d_new;
            } else if d_new < d2_after[0][3] {
                d2_after[0][3] = d_new;
            }
            let (raw_after, _) =
                finalize_raw_epistatic_scores(&q_norm, &t_jet, &active_cols, &d1_after, &d2_after);
            assert!(
                raw_after[0][3] >= raw_base[0][3],
                "adding homolog at d_new={d_new} penalized aa=3: {} < {}",
                raw_after[0][3],
                raw_base[0][3]
            );
        }
    }
}
