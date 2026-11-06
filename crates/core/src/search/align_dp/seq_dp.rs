//! 1D BLOSUM62 Sequence-to-Centroid Gotoh Affine-Gap Aligner (`pvault_core::search::align_dp::seq_dp`).

use super::{
    AlignerScratch, CentroidAlignment, DpPathStats, GAP_EXTEND, GAP_EXTEND_I16, GAP_OPEN, NEG_INF,
    NEG_INF_PACKED, OverhangMode, Pass1RowQuery, Pass1RowState, ScoreOnlyRowState,
    ScoreOnlyRowStateI16, TRACE_EXTEND_F, TRACE_PRED_DELETE_FROM_QUERY, TraceRowQuery,
    TraceRowState, empty_centroid_alignment, init_pass1_first_row, init_score_only_first_row,
    init_score_only_first_row_i16, init_trace_first_row, pack_dp_score_only,
    step_pass1_row_entropy_weighted, step_pass1_row_score_only_entropy,
    step_pass1_row_score_only_uniform, step_pass1_row_score_only_uniform_i16,
    step_pass1_row_uniform_gaps, step_trace_row_entropy_weighted, step_trace_row_uniform_gaps,
    traceback_affine_dp, unpack_dp_stats, with_tls_aligner_scratch,
};
use crate::blosum::BLOSUM62_SCORES;
use crate::delta::{compute_alignment_stats, extract_delta};
use crate::search::stats::{CompositionBiasMode, ScoringMode, compute_local_composition_bias};
use crate::simd::{MAX_I16_SCORE_ONLY_DP_LEN, NEG_INF_I16};
use crate::types::{EntropyBin, QueryPos, Residue};

/// Bundled scoring, threshold, and precomputed composition-bias options for 1D sequence-to-centroid
/// Gotoh dynamic programming (`INV-DP-SCORE-GATE-1`).
#[derive(Copy, Clone, Debug)]
pub struct SeqAlignmentOptions<'a> {
    pub min_pct_id: u8,
    pub min_score: i32,
    pub comp_bias: CompositionBiasMode,
    pub scoring_mode: ScoringMode,
    pub centroid_entropy_bins: Option<&'a [EntropyBin]>,
    pub precomputed_comp_bias: Option<&'a [i8]>,
}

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
    align_query_to_centroid_with_seq_options(
        query,
        centroid,
        SeqAlignmentOptions {
            min_pct_id,
            min_score: i32::MIN,
            comp_bias,
            scoring_mode,
            centroid_entropy_bins,
            precomputed_comp_bias: None,
        },
        scratch,
    )
}

/// Aligns `query` against `centroid` with explicit [`SeqAlignmentOptions`] (`min_score` Pass-1 gate
/// and optional precomputed composition bias).
#[must_use]
pub fn align_query_to_centroid_with_seq_options(
    query: &[Residue],
    centroid: &[Residue],
    opts: SeqAlignmentOptions<'_>,
    scratch: &mut AlignerScratch,
) -> Option<CentroidAlignment> {
    let query_len = query.len();
    let centroid_len = centroid.len();
    if query_len == 0 || centroid_len == 0 {
        if opts.min_pct_id > 0 || opts.min_score > 0 {
            return None;
        }
        return Some(empty_centroid_alignment(query, centroid));
    }

    if opts.precomputed_comp_bias.is_none() {
        if opts.comp_bias == CompositionBiasMode::LocalSlidingWindow20 {
            compute_local_composition_bias(query, &mut scratch.comp_bias);
        } else {
            scratch.comp_bias.clear();
        }
    }

    let entropy_bins = match opts.scoring_mode {
        ScoringMode::EntropyWeightedCore => opts.centroid_entropy_bins,
        ScoringMode::StandardBlosum62 => None,
    };

    if opts.min_score > i32::MIN {
        let end_score = score_pass1_seq_with_options(
            query,
            centroid,
            opts.precomputed_comp_bias,
            entropy_bins,
            scratch,
        );
        if end_score < opts.min_score {
            return None;
        }
    } else if opts.min_pct_id > 0 && u16::try_from(query_len.min(centroid_len)).is_ok() {
        let end_stats = score_and_stats_pass1_with_options(
            query,
            centroid,
            opts.precomputed_comp_bias,
            entropy_bins,
            scratch,
        );
        let pct_id = (usize::from(end_stats.matches) * 100)
            .checked_div(usize::from(end_stats.aligned_cols))
            .map_or(0, |v| u8::try_from(v.min(100)).unwrap_or(100));
        if pct_id < opts.min_pct_id {
            return None;
        }
    }

    let mut aln = align_with_trace_into_scratch_with_options(
        query,
        centroid,
        opts.precomputed_comp_bias,
        entropy_bins,
        scratch,
    );
    if let Some(bins) = opts.centroid_entropy_bins {
        aln.core_pct_id = aln.compute_core_pct_id(bins);
    }
    (aln.pct_id >= opts.min_pct_id && aln.score >= opts.min_score).then_some(aln)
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
    align_query_to_scratch_target_with_score_floor(
        query,
        SeqAlignmentOptions {
            min_pct_id,
            min_score: i32::MIN,
            comp_bias,
            scoring_mode,
            centroid_entropy_bins,
            precomputed_comp_bias: None,
        },
        scratch,
    )
}

/// Aligns `query` against `scratch.target_aa` with explicit [`SeqAlignmentOptions`].
#[must_use]
pub fn align_query_to_scratch_target_with_score_floor(
    query: &[Residue],
    opts: SeqAlignmentOptions<'_>,
    scratch: &mut AlignerScratch,
) -> Option<CentroidAlignment> {
    let target_aa = core::mem::take(&mut scratch.target_aa);
    let res = align_query_to_centroid_with_seq_options(query, &target_aa, opts, scratch);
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
    with_tls_aligner_scratch(|scratch| {
        scratch.comp_bias.clear();
        align_with_trace_into_scratch_with_options(query, centroid, None, None, scratch)
    })
}

#[inline]
fn score_pass1_seq_uniform_i16(
    query: &[Residue],
    centroid: &[Residue],
    precomputed_comp_bias: Option<&[i8]>,
    scratch: &mut AlignerScratch,
) -> i32 {
    let query_len = query.len();
    let centroid_len = centroid.len();
    let stride = centroid_len + 1;
    let padded_stride = stride + 16;

    scratch.h_row_i16.clear();
    scratch.h_row_i16.resize(padded_stride, NEG_INF_I16);
    scratch.f_row_i16.clear();
    scratch.f_row_i16.resize(padded_stride, NEG_INF_I16);

    let h_row = &mut scratch.h_row_i16[..padded_stride];
    let f_row = &mut scratch.f_row_i16[..padded_stride];
    let comp_bias: &[i8] = precomputed_comp_bias.unwrap_or(&scratch.comp_bias);
    let overhang = OverhangMode::for_lengths(query_len, centroid_len);
    init_score_only_first_row_i16(&mut h_row[..stride], centroid_len, overhang);

    for (q_idx, &q_res) in query.iter().take(query_len).enumerate() {
        let is_last_q = q_idx + 1 == query_len;
        let q_bias = comp_bias.get(q_idx).copied().unwrap_or(0);
        let scores_q = &BLOSUM62_SCORES[q_res.as_usize()];
        let prev_h_diag = h_row[0];

        h_row[0] = if overhang.free_query_overhang() {
            0
        } else {
            i16::try_from(q_idx + 1)
                .unwrap_or(i16::MAX)
                .saturating_mul(GAP_EXTEND_I16)
        };
        f_row[0] = NEG_INF_I16;

        step_pass1_row_score_only_uniform_i16(
            centroid,
            TraceRowQuery {
                scores_q,
                q_bias,
                q_gap_open: GAP_OPEN,
                q_gap_ext: GAP_EXTEND,
                is_last_q,
                overhang,
            },
            ScoreOnlyRowStateI16 {
                prev_h_diag,
                h_row,
                f_row,
            },
        );
    }

    i32::from(h_row[centroid_len])
}

#[inline]
fn score_pass1_seq_with_options(
    query: &[Residue],
    centroid: &[Residue],
    precomputed_comp_bias: Option<&[i8]>,
    entropy_bins: Option<&[EntropyBin]>,
    scratch: &mut AlignerScratch,
) -> i32 {
    let query_len = query.len();
    let centroid_len = centroid.len();
    if entropy_bins.is_none() && query_len.max(centroid_len) <= MAX_I16_SCORE_ONLY_DP_LEN {
        return score_pass1_seq_uniform_i16(query, centroid, precomputed_comp_bias, scratch);
    }
    let stride = centroid_len + 1;

    scratch.h_row.clear();
    scratch.h_row.resize(stride, NEG_INF);
    scratch.f_row.clear();
    scratch.f_row.resize(stride, NEG_INF);

    let h_row = &mut scratch.h_row[..stride];
    let f_row = &mut scratch.f_row[..stride];
    let comp_bias: &[i8] = precomputed_comp_bias.unwrap_or(&scratch.comp_bias);
    let overhang = OverhangMode::for_lengths(query_len, centroid_len);
    init_score_only_first_row(h_row, centroid_len, overhang);

    for (q_idx, &q_res) in query.iter().take(query_len).enumerate() {
        let is_last_q = q_idx + 1 == query_len;
        let q_bias = comp_bias.get(q_idx).copied().unwrap_or(0);
        let scores_q = &BLOSUM62_SCORES[q_res.as_usize()];
        let prev_h_diag = h_row[0];

        h_row[0] = if overhang.free_query_overhang() {
            0
        } else {
            i32::try_from(q_idx + 1).unwrap_or(i32::MAX) * GAP_EXTEND
        };
        f_row[0] = NEG_INF;

        let row_q = TraceRowQuery {
            scores_q,
            q_bias,
            q_gap_open: GAP_OPEN,
            q_gap_ext: GAP_EXTEND,
            is_last_q,
            overhang,
        };
        let row_state = ScoreOnlyRowState {
            prev_h_diag,
            h_row,
            f_row,
        };
        if let Some(bins) = entropy_bins {
            step_pass1_row_score_only_entropy(centroid, bins, row_q, row_state);
        } else {
            step_pass1_row_score_only_uniform(centroid, row_q, row_state);
        }
    }

    h_row[centroid_len]
}

#[inline]
fn score_and_stats_pass1_with_options(
    query: &[Residue],
    centroid: &[Residue],
    precomputed_comp_bias: Option<&[i8]>,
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
    let comp_bias: &[i8] = precomputed_comp_bias.unwrap_or(&scratch.comp_bias);

    let overhang = OverhangMode::for_lengths(query_len, centroid_len);
    init_pass1_first_row(h_packed, centroid_len, overhang);

    for (q_idx, &q_res) in query.iter().take(query_len).enumerate() {
        let is_last_q = q_idx + 1 == query_len;
        let q_bias = comp_bias.get(q_idx).copied().unwrap_or(0);
        let q_aa = q_res.as_usize();
        let scores_q = &BLOSUM62_SCORES[q_aa];
        let prev_h_diag = h_packed[0];

        // Advancing along column 0 is a pure Delete on Q (matches = 0, aligned_cols = 0)
        if overhang.free_query_overhang() {
            h_packed[0] = 0;
        } else {
            let q_row_i32 = i32::try_from(q_idx + 1).unwrap_or(i32::MAX);
            h_packed[0] = pack_dp_score_only(q_row_i32 * GAP_EXTEND);
        }
        f_packed[0] = NEG_INF_PACKED;

        let row_q = Pass1RowQuery {
            scores_q,
            q_aa,
            q_bias,
            is_last_q,
            overhang,
        };
        let row_state = Pass1RowState {
            prev_h_diag,
            h_packed,
            f_packed,
        };
        if let Some(bins) = entropy_bins {
            step_pass1_row_entropy_weighted(centroid, bins, row_q, row_state);
        } else {
            step_pass1_row_uniform_gaps(centroid, row_q, row_state);
        }
    }

    unpack_dp_stats(h_packed[centroid_len])
}

#[inline]
fn align_with_trace_into_scratch_with_options(
    query: &[Residue],
    centroid: &[Residue],
    precomputed_comp_bias: Option<&[i8]>,
    entropy_bins: Option<&[EntropyBin]>,
    scratch: &mut AlignerScratch,
) -> CentroidAlignment {
    let query_len = query.len();
    let centroid_len = centroid.len();
    let stride = centroid_len + 1;
    let trace_len = (query_len + 1) * stride;

    if scratch.trace.len() < trace_len {
        scratch.trace.resize(trace_len, 0u8);
    }
    scratch.h_row.clear();
    scratch.h_row.resize(stride, NEG_INF);
    scratch.f_row.clear();
    scratch.f_row.resize(stride, NEG_INF);

    let trace = &mut scratch.trace[..trace_len];
    let h_row = &mut scratch.h_row[..stride];
    let f_row = &mut scratch.f_row[..stride];
    let comp_bias: &[i8] = precomputed_comp_bias.unwrap_or(&scratch.comp_bias);
    let overhang = OverhangMode::for_lengths(query_len, centroid_len);

    init_trace_first_row(h_row, trace, centroid_len, overhang);

    for q_idx in 1..=query_len {
        let is_last_q = q_idx == query_len;
        let q_bias = comp_bias.get(q_idx - 1).copied().unwrap_or(0);
        let scores_q = &BLOSUM62_SCORES[query[q_idx - 1].as_usize()];
        let prev_h_diag = h_row[0];
        h_row[0] = if overhang.free_query_overhang() {
            0
        } else {
            i32::try_from(q_idx).unwrap_or(i32::MAX) * GAP_EXTEND
        };
        f_row[0] = NEG_INF;
        let row_trace = &mut trace[q_idx * stride..(q_idx + 1) * stride];
        row_trace[0] = if q_idx > 1 {
            TRACE_PRED_DELETE_FROM_QUERY | TRACE_EXTEND_F
        } else {
            TRACE_PRED_DELETE_FROM_QUERY
        };

        let row_q = TraceRowQuery {
            scores_q,
            q_bias,
            q_gap_open: GAP_OPEN,
            q_gap_ext: GAP_EXTEND,
            is_last_q,
            overhang,
        };
        let row_state = TraceRowState {
            prev_h_diag,
            h_row,
            f_row,
            row_trace,
        };
        if let Some(bins) = entropy_bins {
            step_trace_row_entropy_weighted(centroid, bins, row_q, row_state);
        } else {
            step_trace_row_uniform_gaps(centroid, row_q, row_state);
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
