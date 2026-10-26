//! 1D BLOSUM62 Sequence-to-Centroid Gotoh Affine-Gap Aligner (`pvault_core::search::align_dp::seq_dp`).

use super::{
    AlignerScratch, CentroidAlignment, DpPathStats, GAP_EXTEND, GAP_EXTEND_PACKED, GAP_OPEN,
    NEG_INF, NEG_INF_PACKED, TRACE_EXTEND_E, TRACE_EXTEND_F, TRACE_PRED_DELETE_FROM_QUERY,
    TRACE_PRED_INSERT_IN_CENTROID, TRACE_PRED_MATCH_OR_SUB, empty_centroid_alignment,
    entropy_adjusted_sub_and_gap, ge_packed_score, init_trace_first_row, pack_dp_score_only,
    terminal_overhang_gap_params, traceback_affine_dp, unpack_dp_stats,
};
use crate::blosum::BLOSUM62_SCORES;
use crate::delta::{compute_alignment_stats, extract_delta};
use crate::search::stats::{CompositionBiasMode, ScoringMode, compute_local_composition_bias};
use crate::types::{EntropyBin, QueryPos, Residue};

/// Two-pass thresholded affine-gap BLOSUM62 aligner with optional local composition bias
/// correction and entropy-weighted core scoring.
#[must_use]
pub fn align_query_to_centroid_with_options(
    query: &[Residue],
    centroid: &[Residue],
    min_pct_id: u8,
    comp_bias: CompositionBiasMode,
    scoring_mode: ScoringMode,
    centroid_entropy_bins: Option<&[EntropyBin]>,
    scratch: &mut AlignerScratch,
) -> Option<CentroidAlignment> {
    let query_len = query.len();
    let centroid_len = centroid.len();
    if query_len == 0 || centroid_len == 0 {
        if min_pct_id > 0 {
            return None;
        }
        return Some(empty_centroid_alignment(query, centroid));
    }

    if comp_bias == CompositionBiasMode::LocalSlidingWindow20 {
        compute_local_composition_bias(query, &mut scratch.comp_bias);
    } else {
        scratch.comp_bias.clear();
    }

    let entropy_bins = match scoring_mode {
        ScoringMode::EntropyWeightedCore => centroid_entropy_bins,
        ScoringMode::StandardBlosum62 => None,
    };

    if min_pct_id > 0 && u16::try_from(query_len.min(centroid_len)).is_ok() {
        let end_stats = score_and_stats_pass1_with_options(query, centroid, entropy_bins, scratch);
        let pct_id = (usize::from(end_stats.matches) * 100)
            .checked_div(usize::from(end_stats.aligned_cols))
            .map_or(0, |v| u8::try_from(v.min(100)).unwrap_or(100));
        if pct_id < min_pct_id {
            return None;
        }
    }

    let mut aln =
        align_with_trace_into_scratch_with_options(query, centroid, entropy_bins, scratch);
    if let Some(bins) = centroid_entropy_bins {
        aln.core_pct_id = aln.compute_core_pct_id(bins);
    }
    (aln.pct_id >= min_pct_id).then_some(aln)
}

/// Aligns `query` against the unpacked centroid currently stored in `scratch.target_aa`
/// without cloning or reallocating `scratch.target_aa`.
#[must_use]
pub fn align_query_to_scratch_target_with_options(
    query: &[Residue],
    min_pct_id: u8,
    comp_bias: CompositionBiasMode,
    scoring_mode: ScoringMode,
    centroid_entropy_bins: Option<&[EntropyBin]>,
    scratch: &mut AlignerScratch,
) -> Option<CentroidAlignment> {
    let target_aa = core::mem::take(&mut scratch.target_aa);
    let res = align_query_to_centroid_with_options(
        query,
        &target_aa,
        min_pct_id,
        comp_bias,
        scoring_mode,
        centroid_entropy_bins,
        scratch,
    );
    scratch.target_aa = target_aa;
    res
}

/// Two-pass thresholded affine-gap BLOSUM62 aligner using reusable `AlignerScratch` buffers.
///
/// - **Pass 1 (L1-resident row filter):** When `min_pct_id > 0`, runs the affine-gap DP recurrence
///   tracking `DpPathStats { matches, aligned_cols }` in 1D row buffers (`< 4.5 KiB`, zero `trace`
///   matrix writes) using the exact tie-breaking rules of `traceback_affine_dp`. If the resulting
///   `pct_id < min_pct_id`, returns `None` immediately without touching `scratch.trace`.
/// - **Pass 2 (Full traceback):** Executed only when `pct_id >= min_pct_id`, producing a
///   `CentroidAlignment` bit-for-bit identical to `align_query_to_centroid`.
#[must_use]
pub fn align_query_to_centroid_with_threshold(
    query: &[Residue],
    centroid: &[Residue],
    min_pct_id: u8,
    scratch: &mut AlignerScratch,
) -> Option<CentroidAlignment> {
    align_query_to_centroid_with_options(
        query,
        centroid,
        min_pct_id,
        CompositionBiasMode::Disabled,
        ScoringMode::StandardBlosum62,
        None,
        scratch,
    )
}

/// Fast affine-gap global/semi-global BLOSUM62 aligner producing `Delta(Q -> C_k)` (`CentroidAlignment`).
///
/// Uses a banded DP matrix when `|L_Q - L_C| <= band_half_width` (or full row-linear DP for short lengths)
/// so that `Decode(Q, query_to_centroid) == C_k` holds bit-for-bit.
#[must_use]
pub fn align_query_to_centroid(query: &[Residue], centroid: &[Residue]) -> CentroidAlignment {
    let query_len = query.len();
    let centroid_len = centroid.len();
    if query_len == 0 || centroid_len == 0 {
        return empty_centroid_alignment(query, centroid);
    }
    let mut scratch = AlignerScratch::new();
    align_with_trace_into_scratch_with_options(query, centroid, None, &mut scratch)
}

#[inline]
fn score_and_stats_pass1_with_options(
    query: &[Residue],
    centroid: &[Residue],
    entropy_bins: Option<&[EntropyBin]>,
    scratch: &mut AlignerScratch,
) -> DpPathStats {
    let query_len = query.len();
    let centroid_len = centroid.len();
    let stride = centroid_len + 1;

    scratch.h_packed.clear();
    scratch.h_packed.resize(stride, NEG_INF_PACKED);
    scratch.f_packed.clear();
    scratch.f_packed.resize(stride, NEG_INF_PACKED);

    let h_packed = &mut scratch.h_packed[..stride];
    let f_packed = &mut scratch.f_packed[..stride];
    let comp_bias = &scratch.comp_bias;

    let free_query_overhang = query_len > centroid_len;

    h_packed[0] = 0;
    for (c_idx, h_cell) in h_packed.iter_mut().enumerate().skip(1) {
        let c_i32 = i32::try_from(c_idx).unwrap_or(i32::MAX);
        let row0_score = if free_query_overhang {
            GAP_OPEN + (c_i32 - 1) * GAP_EXTEND
        } else {
            c_i32 * GAP_EXTEND
        };
        *h_cell = pack_dp_score_only(row0_score);
    }

    for (q_idx, &q_res) in query.iter().take(query_len).enumerate() {
        let is_last_q = q_idx + 1 == query_len;
        let q_bias = comp_bias.get(q_idx).copied().unwrap_or(0);
        let q_aa = q_res.as_usize();
        let scores_q = &BLOSUM62_SCORES[q_aa];
        let mut prev_h_diag = h_packed[0];

        // Advancing along column 0 is a pure Delete on Q (matches = 0, aligned_cols = 0)
        if free_query_overhang {
            h_packed[0] = 0;
        } else {
            let q_row_i32 = i32::try_from(q_idx + 1).unwrap_or(i32::MAX);
            h_packed[0] = pack_dp_score_only(q_row_i32 * GAP_EXTEND);
        }
        f_packed[0] = NEG_INF_PACKED;

        let mut e_val = NEG_INF_PACKED;

        for (c_idx, &c_res) in centroid.iter().enumerate() {
            let col = c_idx + 1;
            let is_last_c = col == centroid_len;
            let c_bin = entropy_bins.and_then(|bins| bins.get(c_idx).copied());
            let c_aa = c_res.as_usize();
            let (adj_sub, col_gap_open) =
                entropy_adjusted_sub_and_gap(i32::from(scores_q[c_aa]), q_bias, c_bin);
            let col_gap_open_packed = i64::from(col_gap_open) << 32;
            let (f_open_packed, f_ext_packed) = if is_last_c {
                if free_query_overhang {
                    (0, 0)
                } else {
                    (GAP_EXTEND_PACKED, GAP_EXTEND_PACKED)
                }
            } else {
                (col_gap_open_packed, GAP_EXTEND_PACKED)
            };
            let e_open_packed = if is_last_q && !free_query_overhang {
                GAP_EXTEND_PACKED
            } else {
                col_gap_open_packed
            };
            let sub_and_stats = (i64::from(adj_sub) << 32) | (i64::from(q_aa == c_aa) << 16) | 1;
            let diag = prev_h_diag + sub_and_stats;

            let h_up = h_packed[col];
            prev_h_diag = h_up;

            // Update F (vertical: deletion from query Q; free C-terminal overhang on col == centroid_len)
            let f_from_m = h_up + f_open_packed;
            let f_from_f = f_packed[col] + f_ext_packed;
            let f_curr = if ge_packed_score(f_from_f, f_from_m) {
                f_from_f
            } else {
                f_from_m
            };
            f_packed[col] = f_curr;

            // Update E (horizontal: insertion in centroid C_k; free C-terminal GAP_OPEN on row == query_len)
            let e_from_m = h_packed[col - 1] + e_open_packed;
            let e_from_e = e_val + GAP_EXTEND_PACKED;
            let e_curr = if ge_packed_score(e_from_e, e_from_m) {
                e_from_e
            } else {
                e_from_m
            };
            e_val = e_curr;

            // Best state for H(q_idx, c_idx) with exact tie-breaking (diag >= f_curr >= e_curr)
            let best_gap = if ge_packed_score(f_curr, e_curr) {
                f_curr
            } else {
                e_curr
            };
            h_packed[col] = if ge_packed_score(diag, best_gap) {
                diag
            } else {
                best_gap
            };
        }
    }

    unpack_dp_stats(h_packed[centroid_len])
}

#[inline]
fn align_with_trace_into_scratch_with_options(
    query: &[Residue],
    centroid: &[Residue],
    entropy_bins: Option<&[EntropyBin]>,
    scratch: &mut AlignerScratch,
) -> CentroidAlignment {
    let query_len = query.len();
    let centroid_len = centroid.len();
    let stride = centroid_len + 1;
    let trace_len = (query_len + 1) * stride;

    scratch.trace.clear();
    scratch.trace.resize(trace_len, 0u8);
    scratch.h_row.clear();
    scratch.h_row.resize(stride, NEG_INF);
    scratch.f_row.clear();
    scratch.f_row.resize(stride, NEG_INF);

    let trace = &mut scratch.trace[..trace_len];
    let h_row = &mut scratch.h_row[..stride];
    let f_row = &mut scratch.f_row[..stride];
    let comp_bias = &scratch.comp_bias;
    let free_query_overhang = query_len > centroid_len;

    init_trace_first_row(h_row, trace, centroid_len, free_query_overhang);

    for q_idx in 1..=query_len {
        let is_last_q = q_idx == query_len;
        let q_bias = comp_bias.get(q_idx - 1).copied().unwrap_or(0);
        let scores_q = &BLOSUM62_SCORES[query[q_idx - 1].as_usize()];
        let mut prev_h_diag = h_row[0];
        h_row[0] = if free_query_overhang {
            0
        } else {
            i32::try_from(q_idx).unwrap_or(i32::MAX) * GAP_EXTEND
        };
        f_row[0] = NEG_INF;
        trace[q_idx * stride] = if q_idx > 1 {
            TRACE_PRED_DELETE_FROM_QUERY | TRACE_EXTEND_F
        } else {
            TRACE_PRED_DELETE_FROM_QUERY
        };

        let mut e_val = NEG_INF;
        let row_trace = &mut trace[q_idx * stride..(q_idx + 1) * stride];
        for c_idx in 1..=centroid_len {
            let c_bin = entropy_bins.and_then(|bins| bins.get(c_idx - 1).copied());
            let c_aa = centroid[c_idx - 1].as_usize();
            let (sub_score, col_gap_open) =
                entropy_adjusted_sub_and_gap(i32::from(scores_q[c_aa]), q_bias, c_bin);
            let ((f_open, f_ext), e_open) = terminal_overhang_gap_params(
                col_gap_open,
                is_last_q,
                c_idx == centroid_len,
                free_query_overhang,
            );

            let f_from_m = h_row[c_idx] + f_open;
            let f_from_f = f_row[c_idx] + f_ext;
            let mut t_byte = TRACE_PRED_MATCH_OR_SUB;
            let f_curr = if f_from_f >= f_from_m {
                t_byte |= TRACE_EXTEND_F;
                f_from_f
            } else {
                f_from_m
            };
            f_row[c_idx] = f_curr;

            let e_from_m = h_row[c_idx - 1] + e_open;
            let e_from_e = e_val + GAP_EXTEND;
            let e_curr = if e_from_e >= e_from_m {
                t_byte |= TRACE_EXTEND_E;
                e_from_e
            } else {
                e_from_m
            };
            e_val = e_curr;

            let diag = prev_h_diag + sub_score;
            prev_h_diag = h_row[c_idx];

            if diag >= e_curr && diag >= f_curr {
                h_row[c_idx] = diag;
            } else if f_curr >= e_curr {
                h_row[c_idx] = f_curr;
                t_byte |= TRACE_PRED_DELETE_FROM_QUERY;
            } else {
                h_row[c_idx] = e_curr;
                t_byte |= TRACE_PRED_INSERT_IN_CENTROID;
            }
            row_trace[c_idx] = t_byte;
        }
    }

    let score = h_row[centroid_len];
    let cols = traceback_affine_dp(query, centroid, trace, stride);
    let delta = extract_delta(cols);
    let (pct_id_aligned, cov_query, cov_target) =
        compute_alignment_stats(query.len(), centroid.len(), &delta);

    let mut aln = CentroidAlignment {
        score,
        pct_id: pct_id_aligned,
        pct_id_aligned,
        core_pct_id: pct_id_aligned,
        cov_query,
        cov_target,
        query_start: QueryPos(delta.start_pos.0),
        query_to_centroid: delta,
    };
    if let Some(bins) = entropy_bins {
        aln.core_pct_id = aln.compute_core_pct_id(bins);
    }
    aln
}
