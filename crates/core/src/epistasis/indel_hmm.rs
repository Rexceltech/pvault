//! Durbin et al. (1998) Occupancy-Weighted Profile-HMM Indel Scoring (`INV-EPISTASIS-HMM-INDEL-1`).
//!
//! Hoists per-column match-state occupancy, empirical adjacent-column transition log-odds
//! (`M->D`, `D->D`, `D->M`), junction co-occupancy, and Henikoff & Henikoff (1996) BLOSUM62
//! Dirichlet column relative entropy (`I_c = D_KL(p_hat_c || q)`) in a single
//! `O(L)` pass over `col_residue_masks` with zero `PVEP` v2 or `.pvault` wire format changes.

use super::msa_mi::SampledRowBitmask;
use super::{NON_GAP_BITMASK_SLOT, SAMPLED_ROW_BITMASK_WORDS};
use crate::blosum::{BLOSUM62_BG_PROBS, BLOSUM62_CONDITIONAL_PROBS, PSI_BLAST_DIRICHLET_BETA};
use crate::types::{CentroidCol, Construct, ConstructPos1, FrameProjection, Residue};

/// Canonical Durbin et al. (1998) / Plan-7 prior mean for match-state occupancy.
pub const HMM_OCC_PRIOR_MATCH: f32 = 0.95;
/// Occupancy Dirichlet prior concentration (`kappa_occ = 1.0`).
pub const HMM_OCC_CONCENTRATION: f32 = 1.0;
/// Unified Dirichlet concentration for profile-HMM transition posteriors (`beta_trans = 10.0`).
pub const HMM_TRANS_DIRICHLET_BETA: f32 = PSI_BLAST_DIRICHLET_BETA;
/// Plan-7 prior transition `P_0(M -> M)` (2-way `{M, D}` conditional normalization).
pub const HMM_PRIOR_MM: f32 = 0.95;
/// Plan-7 prior transition `P_0(M -> D) = 1 - P_0(M -> M)`.
pub const HMM_PRIOR_MD: f32 = 0.05;
/// Plan-7 prior transition `P_0(D -> D)` (affine geometric deletion length mean ~2.86 aa).
pub const HMM_PRIOR_DD: f32 = 0.65;
/// Plan-7 prior transition `P_0(D -> M) = 1 - P_0(D -> D)`.
pub const HMM_PRIOR_DM: f32 = 0.35;
/// Plan-7 prior transition `P_0(M -> I)` (2-way `{M, I}` conditional normalization).
pub const HMM_PRIOR_MI: f32 = 0.015;
/// Plan-7 prior transition `P_0(I -> I)` (`log2(0.50) = -1.0` bit per extended insert residue).
pub const HMM_PRIOR_II: f32 = 0.50;
/// Plan-7 prior transition `P_0(I -> M) = 1 - P_0(I -> I)`.
pub const HMM_PRIOR_IM: f32 = 0.50;

/// Normalized canonical 20-amino-acid Robinson & Robinson background frequencies (`sum == 1.0`).
const NORMALIZED_BG_PROBS_20: [f32; 20] = {
    let mut sum = 0.0f64;
    let mut i = 0usize;
    while i < 20 {
        sum += BLOSUM62_BG_PROBS[i] as f64;
        i += 1;
    }
    let mut out = [0.0f32; 20];
    let mut j = 0usize;
    while j < 20 {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "Normalized canonical background probabilities in (0, 1) fit cleanly in f32"
        )]
        {
            out[j] = ((BLOSUM62_BG_PROBS[j] as f64) / sum) as f32;
        }
        j += 1;
    }
    out
};

/// Per-column Durbin et al. (1998) profile-HMM occupancy, transition, and information-content
/// parameters hoisted in `O(L)` from `col_residue_masks` (`24 B/col`, `INV-EPISTASIS-HMM-INDEL-1`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ColumnIndelProfile {
    /// Smoothed match-state occupancy `occ_c` in `(0, 1)`.
    pub match_occupancy: f32,
    /// Deletion-open log-odds `min(0.0, log2(a_MD(c) / a_MM(c))) <= 0` (bits).
    pub del_open_bits: f32,
    /// Deletion-extend log-odds `min(0.0, log2(a_DD(c) / a_MM(c))) <= 0` (bits).
    pub del_extend_bits: f32,
    /// Deletion-close log-odds `min(0.0, log2(a_DM(c) / a_MM(c))) <= 0` (bits).
    pub del_close_bits: f32,
    /// Empirical adjacent-column joint non-gap occupancy `popcnt(M_{c-1} & M_c) / N` in `[0, 1]`.
    pub junction_co_occ: f32,
    /// Column relative entropy `I_c = D_KL(p_hat_c || q_BLOSUM62) >= 0` (bits).
    pub match_info_bits: f32,
}

/// Internal construct insertion run strictly bounded by two aligned centroid match columns
/// (`0 <= left_col < right_col < L`, `inserted_len >= 1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) struct IndelRunSpan {
    pub(super) left_col: usize,
    pub(super) right_col: usize,
    pub(super) inserted_len: u16,
    pub(super) after_construct_pos: Option<ConstructPos1>,
}

/// Category of an indel defect tracked for `ConstructBatchRankEntry::top_defect`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum IndelDefectKind {
    Deletion {
        start_col_1based: u16,
        end_col_1based: u16,
        construct_after_pos: Option<ConstructPos1>,
        construct_before_pos: Option<ConstructPos1>,
    },
    Insertion {
        after_col_1based: u16,
        after_construct_pos: Option<ConstructPos1>,
        inserted_len: u16,
    },
}

/// Highest-magnitude indel defect observed on a candidate construct.
#[derive(Copy, Clone, Debug)]
pub(super) struct ProjectedIndelDefect {
    pub(super) kind: IndelDefectKind,
    pub(super) penalty_bits: f32,
}

/// Builds a [`SampledRowBitmask`] with exact bits `0..min(sampled_rows, 1024)` set so malformed
/// extra bits above `sampled_rows` can never violate set-theoretic transition identities.
#[inline]
#[must_use]
pub(super) fn valid_rows_mask(sampled_rows: u16) -> SampledRowBitmask {
    let mut words = [0u64; SAMPLED_ROW_BITMASK_WORDS];
    let n = usize::from(sampled_rows).min(SAMPLED_ROW_BITMASK_WORDS * 64);
    let full_words = n >> 6;
    let rem_bits = n & 63;
    for slot in words.iter_mut().take(full_words) {
        *slot = u64::MAX;
    }
    if full_words < SAMPLED_ROW_BITMASK_WORDS && rem_bits > 0 {
        words[full_words] = (1u64 << rem_bits) - 1;
    }
    SampledRowBitmask(words)
}

#[inline]
#[must_use]
fn mask_and(a: SampledRowBitmask, b: SampledRowBitmask) -> SampledRowBitmask {
    let mut out = [0u64; SAMPLED_ROW_BITMASK_WORDS];
    for ((dst, &lhs), &rhs) in out.iter_mut().zip(a.0.iter()).zip(b.0.iter()) {
        *dst = lhs & rhs;
    }
    SampledRowBitmask(out)
}

#[inline]
#[must_use]
fn effective_count_scale(sampled_rows: u16, effective_neff: f32) -> f32 {
    if sampled_rows == 0 || !effective_neff.is_finite() || effective_neff <= 0.0 {
        return 0.0;
    }
    let n_f = f32::from(sampled_rows);
    (effective_neff.min(n_f)) / n_f
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Masked row counts <= 1024 fit losslessly in f32 mantissa"
)]
fn compute_column_match_info_bits(
    masks: &[SampledRowBitmask; 21],
    valid_mask: SampledRowBitmask,
    centroid_aa: Residue,
    n_m: u32,
    s_eff: f32,
) -> f32 {
    let mut freqs = [0.0f32; 20];
    let mut aa_sum = 0u32;
    if n_m > 0 {
        for (aa_idx, slot) in freqs.iter_mut().enumerate() {
            let c = masks[aa_idx].and_popcnt(valid_mask);
            aa_sum += c;
            *slot = c as f32;
        }
    }
    let m_eff_col = if aa_sum > 0 {
        let inv = 1.0 / (aa_sum as f32);
        for f in &mut freqs {
            *f *= inv;
        }
        s_eff * (n_m as f32)
    } else {
        let wt_idx = centroid_aa.as_usize();
        if wt_idx >= 20 {
            return 0.0;
        }
        freqs[wt_idx] = 1.0;
        0.0
    };

    let mut prior = [0.0f32; 20];
    for (b, &fb) in freqs.iter().enumerate() {
        if fb > 0.0 {
            let row = &BLOSUM62_CONDITIONAL_PROBS[b];
            for (g, &p_ab) in prior.iter_mut().zip(row.iter()) {
                *g += fb * p_ab;
            }
        }
    }

    let inv_denom = 1.0 / (m_eff_col + PSI_BLAST_DIRICHLET_BETA);
    let mut kl_bits = 0.0f32;
    for a in 0..20 {
        let p_a = ((m_eff_col * freqs[a]) + (PSI_BLAST_DIRICHLET_BETA * prior[a])) * inv_denom;
        if p_a > 1e-12 {
            kl_bits += p_a * (p_a / NORMALIZED_BG_PROBS_20[a]).log2();
        }
    }
    if kl_bits.is_finite() {
        kl_bits.max(0.0)
    } else {
        0.0
    }
}

/// Hoists the flat 1D `Vec<ColumnIndelProfile>` table in a single $O(L)$ pass over `col_residue_masks`.
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    reason = "Masked row counts <= 1024 fit losslessly in f32 mantissa"
)]
pub(super) fn hoist_column_indel_profiles(
    centroid_residues: &[Residue],
    col_residue_masks: &[[SampledRowBitmask; 21]],
    sampled_rows: u16,
    effective_neff: f32,
) -> Vec<ColumnIndelProfile> {
    let c_len = centroid_residues.len();
    if c_len == 0 {
        return Vec::new();
    }
    let valid_mask = valid_rows_mask(sampled_rows);
    let n_u32 = u32::from(sampled_rows);
    let n_f = f32::from(sampled_rows);
    let s_eff = effective_count_scale(sampled_rows, effective_neff);
    let n_eff_total = s_eff * n_f;
    let inv_occ_denom = 1.0 / (n_eff_total + HMM_OCC_CONCENTRATION);
    let prior_dd_mm_bits = (HMM_PRIOR_DD / HMM_PRIOR_MM).log2().min(0.0);
    let prior_dm_mm_bits = (HMM_PRIOR_DM / HMM_PRIOR_MM).log2().min(0.0);

    let mut profiles = Vec::with_capacity(c_len);
    let mut prev_mask = SampledRowBitmask::default();
    let mut prev_n_m = 0u32;

    for (col_idx, &centroid_aa) in centroid_residues.iter().enumerate() {
        let col_masks = col_residue_masks.get(col_idx);
        let cur_mask = col_masks.map_or_else(SampledRowBitmask::default, |m| {
            mask_and(m[NON_GAP_BITMASK_SLOT], valid_mask)
        });
        let cur_n_m = cur_mask.popcnt().min(n_u32);
        let match_occupancy = (s_eff * (cur_n_m as f32)
            + HMM_OCC_CONCENTRATION * HMM_OCC_PRIOR_MATCH)
            * inv_occ_denom;

        let (del_open_bits, del_extend_bits, del_close_bits, junction_co_occ) = if col_idx == 0 {
            let denom = n_eff_total + HMM_TRANS_DIRICHLET_BETA;
            let a_mm = (s_eff * (cur_n_m as f32) + HMM_TRANS_DIRICHLET_BETA * HMM_PRIOR_MM) / denom;
            let a_md = (1.0 - a_mm).max(1e-12);
            (
                (a_md / a_mm.max(1e-12)).log2().min(0.0),
                prior_dd_mm_bits,
                prior_dm_mm_bits,
                1.0f32,
            )
        } else {
            let c_mm = prev_mask.and_popcnt(cur_mask).min(prev_n_m.min(cur_n_m));
            let c_md = prev_n_m - c_mm;
            let prev_n_d = n_u32 - prev_n_m;
            let c_dm = cur_n_m - c_mm;
            let c_dd = prev_n_d.saturating_sub(c_dm);

            let m_denom = s_eff * (prev_n_m as f32) + HMM_TRANS_DIRICHLET_BETA;
            let a_mm = (s_eff * (c_mm as f32) + HMM_TRANS_DIRICHLET_BETA * HMM_PRIOR_MM) / m_denom;
            let a_md = (s_eff * (c_md as f32) + HMM_TRANS_DIRICHLET_BETA * HMM_PRIOR_MD) / m_denom;

            let d_denom = s_eff * (prev_n_d as f32) + HMM_TRANS_DIRICHLET_BETA;
            let a_dd = (s_eff * (c_dd as f32) + HMM_TRANS_DIRICHLET_BETA * HMM_PRIOR_DD) / d_denom;
            let a_dm = (s_eff * (c_dm as f32) + HMM_TRANS_DIRICHLET_BETA * HMM_PRIOR_DM) / d_denom;

            let a_mm_safe = a_mm.max(1e-12);
            let co_occ = if sampled_rows > 0 {
                (c_mm as f32) / n_f
            } else {
                1.0
            };
            (
                (a_md.max(1e-12) / a_mm_safe).log2().min(0.0),
                (a_dd.max(1e-12) / a_mm_safe).log2().min(0.0),
                (a_dm.max(1e-12) / a_mm_safe).log2().min(0.0),
                co_occ,
            )
        };

        let match_info_bits = col_masks.map_or(0.0, |m| {
            compute_column_match_info_bits(m, valid_mask, centroid_aa, cur_n_m, s_eff)
        });

        profiles.push(ColumnIndelProfile {
            match_occupancy,
            del_open_bits,
            del_extend_bits,
            del_close_bits,
            junction_co_occ,
            match_info_bits,
        });
        prev_mask = cur_mask;
        prev_n_m = cur_n_m;
    }

    profiles
}

/// Evaluates the closed-form Durbin et al. (1998) profile-HMM log-odds penalty (bits, $\le 0.0$)
/// for a contiguous deleted match-column run `[start_col..=end_col_inclusive]` (`INV-EPISTASIS-HMM-INDEL-MONOTONIC-2`).
#[inline]
#[must_use]
pub(super) fn score_deletion_run(
    profiles: &[ColumnIndelProfile],
    start_col: usize,
    end_col_inclusive: usize,
) -> f32 {
    if start_col > end_col_inclusive || end_col_inclusive >= profiles.len() {
        return 0.0;
    }
    let mut penalty = profiles[start_col].del_open_bits;
    for prof in &profiles[(start_col + 1)..=end_col_inclusive] {
        penalty += prof.del_extend_bits;
    }
    if end_col_inclusive + 1 < profiles.len() {
        penalty += profiles[end_col_inclusive + 1].del_close_bits;
    }
    for prof in &profiles[start_col..=end_col_inclusive] {
        penalty -= prof.match_occupancy * prof.match_info_bits;
    }
    penalty.min(0.0)
}

/// Evaluates the closed-form Durbin et al. (1998) profile-HMM log-odds penalty (bits, $\le -1.0$)
/// for an internal insertion of `span.inserted_len >= 1` construct residues strictly between
/// aligned flanking match columns `span.left_col` and `span.right_col` (`INV-EPISTASIS-HMM-INDEL-MONOTONIC-2`).
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    reason = "Masked row counts <= 1024 fit losslessly in f32 mantissa"
)]
pub(super) fn score_internal_insertion(
    profiles: &[ColumnIndelProfile],
    col_residue_masks: &[[SampledRowBitmask; 21]],
    sampled_rows: u16,
    effective_neff: f32,
    span: IndelRunSpan,
) -> f32 {
    let k = usize::from(span.inserted_len);
    if k == 0 || span.left_col >= span.right_col || span.right_col >= profiles.len() {
        return 0.0;
    }
    let f_cont = if span.right_col == span.left_col + 1 {
        profiles[span.right_col].junction_co_occ
    } else if sampled_rows > 0 {
        let valid_mask = valid_rows_mask(sampled_rows);
        let left_m = col_residue_masks
            .get(span.left_col)
            .map_or_else(SampledRowBitmask::default, |m| {
                mask_and(m[NON_GAP_BITMASK_SLOT], valid_mask)
            });
        let right_m = col_residue_masks
            .get(span.right_col)
            .map_or_else(SampledRowBitmask::default, |m| {
                mask_and(m[NON_GAP_BITMASK_SLOT], valid_mask)
            });
        (left_m.and_popcnt(right_m) as f32) / f32::from(sampled_rows)
    } else {
        1.0
    };
    let f_gap = (1.0 - f_cont).clamp(0.0, 1.0);
    let n_eff = effective_count_scale(sampled_rows, effective_neff) * f32::from(sampled_rows);
    let denom = n_eff + HMM_TRANS_DIRICHLET_BETA;
    let a_mi = (n_eff * f_gap + HMM_TRANS_DIRICHLET_BETA * HMM_PRIOR_MI) / denom;
    let a_mm_ins = (1.0 - a_mi).max(1e-12);
    let open_bits = (a_mi.max(1e-12) / a_mm_ins).log2().min(0.0);
    let close_bits = HMM_PRIOR_IM.log2();
    let extend_bits = f32::from(span.inserted_len - 1) * HMM_PRIOR_II.log2();

    let left_p = profiles[span.left_col];
    let right_p = profiles[span.right_col];
    let mean_occ = f32::midpoint(left_p.match_occupancy, right_p.match_occupancy);
    let mean_info = f32::midpoint(left_p.match_info_bits, right_p.match_info_bits);

    (open_bits + close_bits + extend_bits - mean_occ * mean_info).min(close_bits)
}

/// Projected column residues, `1-based` construct positions, and internal insertion runs
/// extracted in a single $O(L)$ pass over a [`FrameProjection<Construct, CentroidCol>`].
#[derive(Clone, Debug)]
pub(super) struct ProjectedConstructColumns {
    pub(super) residues_at_col: Vec<Option<Residue>>,
    pub(super) construct_pos_at_col: Vec<Option<ConstructPos1>>,
    pub(super) insertions: Vec<IndelRunSpan>,
}

/// Converts a `0-based` index inside a stripped construct slice plus its `0-based` cassette offset
/// into a canonical `1-based` [`ConstructPos1`].
#[inline]
#[must_use]
pub(super) fn construct_pos1_from_offset(
    construct_offset_0based: usize,
    q_idx: usize,
) -> Option<ConstructPos1> {
    construct_offset_0based
        .checked_add(q_idx)
        .and_then(|p0| p0.checked_add(1))
        .and_then(|p1| u16::try_from(p1).ok())
        .and_then(ConstructPos1::new)
}

/// Projects `construct_residues` onto `0..c_len` centroid columns and extracts all `1-based`
/// construct positions and internal construct insertion runs strictly between aligned flanking
/// columns in a single $O(L)$ pass (`INV-W3A-2`).
#[must_use]
pub(super) fn extract_projected_columns_and_insertions(
    proj: &FrameProjection<Construct, CentroidCol>,
    construct_residues: &[Residue],
    c_len: usize,
    construct_offset_0based: usize,
) -> ProjectedConstructColumns {
    let mut residues_at_col: Vec<Option<Residue>> = vec![None; c_len];
    let mut construct_pos_at_col: Vec<Option<ConstructPos1>> = vec![None; c_len];
    let mut insertions: Vec<IndelRunSpan> = Vec::new();
    let mut prev_aligned: Option<(usize, usize)> = None;

    for c_idx in 0..c_len {
        if let Some(q_pos) = proj.project_back_raw_0based(c_idx) {
            let q_idx = q_pos.as_usize();
            if let Some(&aa) = construct_residues.get(q_idx) {
                residues_at_col[c_idx] = Some(aa);
                construct_pos_at_col[c_idx] =
                    construct_pos1_from_offset(construct_offset_0based, q_idx);
                if let Some((prev_q, prev_c)) = prev_aligned {
                    let gap_q = q_idx.saturating_sub(prev_q + 1);
                    if gap_q > 0 {
                        insertions.push(IndelRunSpan {
                            left_col: prev_c,
                            right_col: c_idx,
                            inserted_len: u16::try_from(gap_q).unwrap_or(u16::MAX),
                            after_construct_pos: construct_pos1_from_offset(
                                construct_offset_0based,
                                prev_q,
                            ),
                        });
                    }
                }
                prev_aligned = Some((q_idx, c_idx));
            }
        }
    }
    ProjectedConstructColumns {
        residues_at_col,
        construct_pos_at_col,
        insertions,
    }
}
