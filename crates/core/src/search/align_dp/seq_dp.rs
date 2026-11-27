//! 1D BLOSUM62 Sequence-to-Centroid Gotoh Affine-Gap Aligner (`pvault_core::search::align_dp::seq_dp`).

use super::{
    AlignerScratch, CentroidAlignment, DpPathStats, GAP_EXTEND, GAP_EXTEND_I16, GAP_OPEN,
    GAP_OPEN_I16, NEG_INF, NEG_INF_PACKED, Pass1RowQuery, Pass1RowState, ScoreOnlyRowState,
    TRACE_EXTEND_F, TRACE_PRED_DELETE_FROM_QUERY, TraceRowQuery, TraceRowState,
    empty_centroid_alignment, init_pass1_first_row, init_score_only_first_row,
    init_score_only_first_row_i16, init_trace_first_row, step_pass1_row_score_only_uniform,
    step_pass1_row_uniform_gaps, step_pass1_row_uniform_gaps_banded, step_trace_row_uniform_gaps,
    traceback_affine_dp, unpack_dp_stats, with_tls_aligner_scratch,
};
use crate::blosum::BLOSUM62_SCORES;
use crate::search::stats::{CompositionBiasMode, ScoringMode, compute_local_composition_bias};
use crate::simd::{
    MAX_I16_SCORE_ONLY_DP_LEN, NEG_INF_I16, PrecomputedSimdRowI16, StripedProfileI32,
    score_striped_i32_simd, score_uniform_i16_matrix_simd, score_uniform_i32_matrix_simd,
};
use crate::types::{EntropyBin, Residue};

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
    align_query_to_centroid_with_seq_options_and_profile(query, centroid, opts, None, scratch)
}

#[inline]
fn align_query_to_centroid_with_seq_options_and_profile(
    query: &[Residue],
    centroid: &[Residue],
    opts: SeqAlignmentOptions<'_>,
    striped_i32: Option<&StripedProfileI32>,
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

    let ScoringMode::StandardBlosum62 = opts.scoring_mode;

    if opts.min_score > i32::MIN {
        let end_score = score_pass1_seq_with_options_and_profile(
            query,
            centroid,
            opts.precomputed_comp_bias,
            striped_i32,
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
        scratch,
    );
    if let Some(bins) = opts.centroid_entropy_bins {
        aln.core_pct_id = aln.compute_core_pct_id(query, bins);
    }
    (aln.pct_id >= opts.min_pct_id && aln.score >= opts.min_score).then_some(aln)
}

/// Aligns `query` against `scratch.target_aa` with explicit [`SeqAlignmentOptions`].
#[must_use]
pub fn align_query_to_scratch_target_with_score_floor(
    query: &[Residue],
    opts: SeqAlignmentOptions<'_>,
    scratch: &mut AlignerScratch,
) -> Option<CentroidAlignment> {
    align_query_to_scratch_target_with_striped_profile(query, opts, None, scratch)
}

/// Aligns `query` against `scratch.target_aa` with explicit [`SeqAlignmentOptions`] and an
/// optional hoisted [`StripedProfileI32`] for `> MAX_I16_SCORE_ONLY_DP_LEN` Pass-1 score gating
/// (`INV-SIMD-DP-I32-LONG-1`).
#[must_use]
pub fn align_query_to_scratch_target_with_striped_profile(
    query: &[Residue],
    opts: SeqAlignmentOptions<'_>,
    striped_i32: Option<&StripedProfileI32>,
    scratch: &mut AlignerScratch,
) -> Option<CentroidAlignment> {
    let target_aa = core::mem::take(&mut scratch.target_aa);
    let res = align_query_to_centroid_with_seq_options_and_profile(
        query,
        &target_aa,
        opts,
        striped_i32,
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

const MAX_UNBANDED_PASS1_PCT_ID_LEN: usize = 2048;
const BANDED_PASS1_MARGIN_COLS: usize = 128;

/// Computes exact aligned match and column counts (`DpPathStats { matches, aligned_cols }`)
/// between `query` and `target` using 1D-row Pass-1 affine-gap BLOSUM62 Gotoh DP (zero 2D traceback
/// allocation, reusing `scratch`, `INV-PERF-SIBLING-3`).
///
/// - For `max(query.len(), target.len()) <= 2048`, executes full 1D-row Pass-1 Gotoh DP bit-for-bit
///   matching [`align_query_to_centroid`]'s `(matches, aligned_cols)`.
/// - For `max(query.len(), target.len()) > 2048` with `min(query.len(), target.len()) <= u16::MAX`,
///   executes banded 1D-row Pass-1 Gotoh DP with half-band `|query.len() - target.len()| + 128`,
///   covering full-length constructs and `1.15x` orthologs up to `65,535` aa with `O(L)` memory.
/// - Returns `None` if either sequence is empty or `min(query.len(), target.len()) > u16::MAX`
///   (explicit `DpPathStats` `u16` bitfield overflow guard).
#[must_use]
pub fn align_pass1_stats(
    query: &[Residue],
    target: &[Residue],
    scratch: &mut AlignerScratch,
) -> Option<DpPathStats> {
    let q_len = query.len();
    let t_len = target.len();
    if q_len == 0 || t_len == 0 || u16::try_from(q_len.min(t_len)).is_err() {
        return None;
    }
    scratch.comp_bias.clear();
    let stats = if q_len.max(t_len) <= MAX_UNBANDED_PASS1_PCT_ID_LEN {
        score_and_stats_pass1_with_options(query, target, None, scratch)
    } else {
        score_and_stats_pass1_banded(query, target, scratch)
    };
    Some(stats)
}

/// Computes exact aligned sequence identity (`0..=100`, integer floor `(matches * 100) / aligned_cols`)
/// between `query` and `target` using [`align_pass1_stats`].
#[must_use]
pub fn align_pct_id_pass1(
    query: &[Residue],
    target: &[Residue],
    scratch: &mut AlignerScratch,
) -> Option<u8> {
    let stats = align_pass1_stats(query, target, scratch)?;
    let pct_id = (usize::from(stats.matches) * 100)
        .checked_div(usize::from(stats.aligned_cols))
        .map_or(0, |v| u8::try_from(v.min(100)).unwrap_or(100));
    Some(pct_id)
}

fn score_and_stats_pass1_banded(
    query: &[Residue],
    target: &[Residue],
    scratch: &mut AlignerScratch,
) -> DpPathStats {
    let query_len = query.len();
    let target_len = target.len();
    let stride = target_len + 1;
    let half_band = query_len
        .abs_diff(target_len)
        .saturating_add(BANDED_PASS1_MARGIN_COLS);

    scratch.h_packed.clear();
    scratch.h_packed.resize(stride, NEG_INF_PACKED);
    scratch.f_packed.clear();
    scratch.f_packed.resize(stride, NEG_INF_PACKED);

    let h_packed = &mut scratch.h_packed[..stride];
    let f_packed = &mut scratch.f_packed[..stride];
    let init_hi = half_band.min(target_len.saturating_sub(1));
    h_packed[..=init_hi].fill(0);

    for (q_idx, &q_res) in query.iter().enumerate() {
        let row_1b = q_idx + 1;
        let is_last_q = row_1b == query_len;
        let j_lo = row_1b.saturating_sub(half_band).max(1);
        let j_hi = row_1b.saturating_add(half_band).min(target_len);
        let prev_h_diag = h_packed[j_lo - 1];
        if j_lo == 1 {
            h_packed[0] = if is_last_q { NEG_INF_PACKED } else { 0 };
            f_packed[0] = NEG_INF_PACKED;
        } else {
            h_packed[j_lo - 1] = NEG_INF_PACKED;
            f_packed[j_lo - 1] = NEG_INF_PACKED;
        }
        let q_aa = q_res.as_usize();
        let row_q = Pass1RowQuery {
            scores_q: &BLOSUM62_SCORES[q_aa],
            q_aa,
            q_bias: 0,
            is_last_q,
        };
        let row_state = Pass1RowState {
            prev_h_diag,
            h_packed,
            f_packed,
        };
        step_pass1_row_uniform_gaps_banded(target, row_q, row_state, j_lo..=j_hi);
    }

    unpack_dp_stats(h_packed[target_len])
}

/// Fast affine-gap global/semi-global BLOSUM62 aligner producing `Delta(Q -> C_k)` (`CentroidAlignment`).
///
/// Automatically applies the Regime-1 certified prefix/suffix corridor-locking fast path when
/// canonical `AA_20` flanks match (`INV-BATCH-EVAL-FASTPATH-1`), falling back cleanly to full DP
/// so that `Decode(Q, query_to_centroid) == C_k` and all tie-breaking remain bit-identical.
#[must_use]
pub fn align_query_to_centroid(query: &[Residue], centroid: &[Residue]) -> CentroidAlignment {
    let query_len = query.len();
    let centroid_len = centroid.len();
    if query_len == 0 || centroid_len == 0 {
        return empty_centroid_alignment(query, centroid);
    }
    with_tls_aligner_scratch(|scratch| {
        align_query_to_centroid_into_scratch(query, centroid, scratch)
    })
}

/// Aligns `query` against `centroid` reusing caller-supplied `scratch`, invoking the Regime-1
/// certified prefix/suffix trim fast path before falling back to full Gotoh DP (`INV-BATCH-EVAL-FASTPATH-1`).
#[must_use]
pub fn align_query_to_centroid_into_scratch(
    query: &[Residue],
    centroid: &[Residue],
    scratch: &mut AlignerScratch,
) -> CentroidAlignment {
    if query.is_empty() || centroid.is_empty() {
        return empty_centroid_alignment(query, centroid);
    }
    scratch.comp_bias.clear();
    if let Some(aln) =
        super::fast_trim::try_align_query_to_centroid_regime1(query, centroid, scratch)
    {
        return aln;
    }
    align_with_trace_into_scratch_with_options(query, centroid, None, scratch)
}

#[cfg(test)]
pub(super) fn align_with_trace_untrimmed_reference(
    query: &[Residue],
    centroid: &[Residue],
    scratch: &mut AlignerScratch,
) -> CentroidAlignment {
    if query.is_empty() || centroid.is_empty() {
        return empty_centroid_alignment(query, centroid);
    }
    scratch.comp_bias.clear();
    align_with_trace_into_scratch_with_options(query, centroid, None, scratch)
}

#[inline]
fn score_pass1_seq_uniform_i16(
    query: &[Residue],
    centroid: &[Residue],
    precomputed_comp_bias: Option<&[i8]>,
    scratch: &mut AlignerScratch,
) -> Option<i32> {
    let query_len = query.len();
    let centroid_len = centroid.len();
    let stride = centroid_len + 1;
    let padded_stride = stride + 16;

    scratch.h_row_i16.clear();
    scratch.h_row_i16.resize(padded_stride, NEG_INF_I16);
    scratch.f_row_i16.clear();
    scratch.f_row_i16.resize(padded_stride, NEG_INF_I16);

    let comp_bias: &[i8] = precomputed_comp_bias.unwrap_or(&scratch.comp_bias);
    scratch.simd_rows_i16.clear();
    scratch.simd_rows_i16.reserve(query_len);
    for (q_idx, &q_res) in query.iter().take(query_len).enumerate() {
        let q_bias = comp_bias.get(q_idx).copied().unwrap_or(0);
        let row = PrecomputedSimdRowI16::try_from_row(
            &BLOSUM62_SCORES[q_res.as_usize()],
            q_bias,
            GAP_OPEN_I16,
            GAP_EXTEND_I16,
        )?;
        scratch.simd_rows_i16.push(row);
    }

    let h_row = &mut scratch.h_row_i16[..padded_stride];
    let f_row = &mut scratch.f_row_i16[..padded_stride];
    init_score_only_first_row_i16(&mut h_row[..stride], centroid_len);

    Some(score_uniform_i16_matrix_simd(
        &scratch.simd_rows_i16[..query_len],
        centroid,
        h_row,
        f_row,
    ))
}

#[inline]
fn score_pass1_seq_uniform_i32(
    query: &[Residue],
    centroid: &[Residue],
    precomputed_comp_bias: Option<&[i8]>,
    striped_i32: Option<&StripedProfileI32>,
    scratch: &mut AlignerScratch,
) -> Option<i32> {
    let query_len = query.len();
    let centroid_len = centroid.len();
    if let Some(profile) = striped_i32
        && profile.query_len() == query_len
    {
        return Some(score_striped_i32_simd(
            profile,
            centroid,
            &mut scratch.striped_h_i32,
            &mut scratch.striped_e_i32,
        ));
    }

    let comp_bias: &[i8] = precomputed_comp_bias.unwrap_or(&scratch.comp_bias);
    if query_len > MAX_I16_SCORE_ONLY_DP_LEN
        && centroid_len >= 64
        && let Some(profile) =
            StripedProfileI32::try_new_uniform_blosum62(query, comp_bias, GAP_OPEN, GAP_EXTEND)
    {
        return Some(score_striped_i32_simd(
            &profile,
            centroid,
            &mut scratch.striped_h_i32,
            &mut scratch.striped_e_i32,
        ));
    }

    let stride = centroid_len + 1;
    let padded_stride = stride + 8;
    scratch.h_row.clear();
    scratch.h_row.resize(padded_stride, NEG_INF);
    scratch.f_row.clear();
    scratch.f_row.resize(padded_stride, NEG_INF);

    scratch.simd_rows_i16.clear();
    scratch.simd_rows_i16.reserve(query_len);
    for (q_idx, &q_res) in query.iter().take(query_len).enumerate() {
        let q_bias = comp_bias.get(q_idx).copied().unwrap_or(0);
        let row = PrecomputedSimdRowI16::try_from_row(
            &BLOSUM62_SCORES[q_res.as_usize()],
            q_bias,
            GAP_OPEN_I16,
            GAP_EXTEND_I16,
        )?;
        scratch.simd_rows_i16.push(row);
    }

    let h_row = &mut scratch.h_row[..padded_stride];
    let f_row = &mut scratch.f_row[..padded_stride];
    init_score_only_first_row(&mut h_row[..stride], centroid_len);
    Some(score_uniform_i32_matrix_simd(
        &scratch.simd_rows_i16[..query_len],
        centroid,
        h_row,
        f_row,
    ))
}

#[inline]
fn score_pass1_seq_with_options_and_profile(
    query: &[Residue],
    centroid: &[Residue],
    precomputed_comp_bias: Option<&[i8]>,
    striped_i32: Option<&StripedProfileI32>,
    scratch: &mut AlignerScratch,
) -> i32 {
    let query_len = query.len();
    let centroid_len = centroid.len();
    if query_len.max(centroid_len) <= MAX_I16_SCORE_ONLY_DP_LEN
        && let Some(score) =
            score_pass1_seq_uniform_i16(query, centroid, precomputed_comp_bias, scratch)
    {
        return score;
    }
    if let Some(score) =
        score_pass1_seq_uniform_i32(query, centroid, precomputed_comp_bias, striped_i32, scratch)
    {
        return score;
    }
    let stride = centroid_len + 1;

    scratch.h_row.clear();
    scratch.h_row.resize(stride, NEG_INF);
    scratch.f_row.clear();
    scratch.f_row.resize(stride, NEG_INF);

    let h_row = &mut scratch.h_row[..stride];
    let f_row = &mut scratch.f_row[..stride];
    let comp_bias: &[i8] = precomputed_comp_bias.unwrap_or(&scratch.comp_bias);
    init_score_only_first_row(h_row, centroid_len);

    for (q_idx, &q_res) in query.iter().take(query_len).enumerate() {
        let is_last_q = q_idx + 1 == query_len;
        let q_bias = comp_bias.get(q_idx).copied().unwrap_or(0);
        let scores_q = &BLOSUM62_SCORES[q_res.as_usize()];
        let prev_h_diag = h_row[0];

        h_row[0] = if is_last_q { NEG_INF } else { 0 };
        f_row[0] = NEG_INF;

        let row_q = TraceRowQuery {
            scores_q,
            q_bias,
            q_gap_open: GAP_OPEN,
            q_gap_ext: GAP_EXTEND,
            is_last_q,
        };
        let row_state = ScoreOnlyRowState {
            prev_h_diag,
            h_row,
            f_row,
        };
        step_pass1_row_score_only_uniform(centroid, row_q, row_state);
    }

    h_row[centroid_len].max(0)
}

#[inline]
fn score_and_stats_pass1_with_options(
    query: &[Residue],
    centroid: &[Residue],
    precomputed_comp_bias: Option<&[i8]>,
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

    init_pass1_first_row(h_packed, centroid_len);

    for (q_idx, &q_res) in query.iter().take(query_len).enumerate() {
        let is_last_q = q_idx + 1 == query_len;
        let q_bias = comp_bias.get(q_idx).copied().unwrap_or(0);
        let q_aa = q_res.as_usize();
        let scores_q = &BLOSUM62_SCORES[q_aa];
        let prev_h_diag = h_packed[0];

        // Advancing along column 0 is a pure Delete on Q (matches = 0, aligned_cols = 0)
        h_packed[0] = if is_last_q { NEG_INF_PACKED } else { 0 };
        f_packed[0] = NEG_INF_PACKED;

        let row_q = Pass1RowQuery {
            scores_q,
            q_aa,
            q_bias,
            is_last_q,
        };
        let row_state = Pass1RowState {
            prev_h_diag,
            h_packed,
            f_packed,
        };
        step_pass1_row_uniform_gaps(centroid, row_q, row_state);
    }

    unpack_dp_stats(h_packed[centroid_len])
}

#[inline]
fn align_with_trace_into_scratch_with_options(
    query: &[Residue],
    centroid: &[Residue],
    precomputed_comp_bias: Option<&[i8]>,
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

    init_trace_first_row(h_row, trace, centroid_len);

    for q_idx in 1..=query_len {
        let is_last_q = q_idx == query_len;
        let q_bias = comp_bias.get(q_idx - 1).copied().unwrap_or(0);
        let scores_q = &BLOSUM62_SCORES[query[q_idx - 1].as_usize()];
        let prev_h_diag = h_row[0];
        h_row[0] = if is_last_q { NEG_INF } else { 0 };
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
        };
        let row_state = TraceRowState {
            prev_h_diag,
            h_row,
            f_row,
            row_trace,
        };
        step_trace_row_uniform_gaps(centroid, row_q, row_state);
    }

    let score = h_row[centroid_len].max(0);
    let cols = traceback_affine_dp(query, centroid, trace, stride);
    super::finalize_centroid_alignment_from_cols(score, query, centroid, cols, None)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_aa(s: &str) -> Vec<Residue> {
        s.bytes()
            .map(|b| Residue::from_ascii(b).expect("valid aa"))
            .collect()
    }

    #[test]
    fn test_align_pass1_stats_matches_full_traceback_bit_for_bit() {
        let mut scratch = AlignerScratch::new();
        let base = parse_aa(
            "MKVLWALLVTFLAGCQAKVEQAVETEPEPELRQQTEWQSGQRWELALGRFWDYLRWVQTLSEQVQEELLSSQVTQELRALMDETMKELKAYKSELEEQLTPVAEETRARLSKELQAAQARLGADMEDVCGRLVQYRGEVQAMLGQSTEELRVRLASHLRKLRKRLLRDADDLQKRLAVYQAGAREGAERGLSAIRERLGPLVEQGRVRAATVGSLAGQPLQERAQAWGERLRARMEEMGSRTRDRLDEVKEQVAEVRAKLEEQAQQIRLQAEAFQARLKSWFEPLVEDMQRQWAGLVEKVQAAVGTSAAPVPSDNH",
        );
        // 1. Missing loop deletion (crystal disorder)
        let mut del_loop = base.clone();
        del_loop.drain(80..95);
        // 2. Adversarial scattered 1-aa insertions
        let mut multi_ins = Vec::new();
        for (i, &r) in base[..120].iter().enumerate() {
            multi_ins.push(r);
            if i % 10 == 4 {
                multi_ins.push(Residue::G);
            }
        }
        // 3. Paralog (~50% id)
        let mut paralog = base[..140].to_vec();
        for i in (0..paralog.len()).step_by(2) {
            paralog[i] = Residue::ALL[(paralog[i].as_usize() + 5) % 20];
        }

        for (a, b) in [
            (&base[..], &del_loop[..]),
            (&del_loop[..], &base[..]),
            (&base[..120], &multi_ins[..]),
            (&base[..140], &paralog[..]),
        ] {
            let stats = align_pass1_stats(a, b, &mut scratch).expect("non-empty pass1 stats");
            let full = align_query_to_centroid(a, b);
            assert_eq!(usize::from(stats.aligned_cols), full.aligned_cols());
            let pass1_pct = (usize::from(stats.matches) * 100)
                .checked_div(usize::from(stats.aligned_cols))
                .map_or(0, |v| u8::try_from(v.min(100)).unwrap_or(100));
            assert_eq!(pass1_pct, full.pct_id_aligned);
        }
        assert!(align_pass1_stats(&[], &base, &mut scratch).is_none());
    }

    #[test]
    fn test_residue_x_never_scores_positive_identity_or_core_pct_id_while_preserving_lossless_delta()
     {
        let poly_x = vec![Residue::X; 30];
        let conserved = vec![EntropyBin::Conserved; 30];
        let mut scratch = AlignerScratch::new();

        let stats = align_pass1_stats(&poly_x, &poly_x, &mut scratch).expect("pass1 stats");
        assert_eq!(stats.matches, 0, "Pass-1 DP must not count X == X as match");

        let aln = align_query_to_centroid_with_seq_options(
            &poly_x,
            &poly_x,
            SeqAlignmentOptions {
                min_pct_id: 0,
                min_score: i32::MIN,
                comp_bias: CompositionBiasMode::Disabled,
                scoring_mode: ScoringMode::StandardBlosum62,
                centroid_entropy_bins: Some(&conserved),
                precomputed_comp_bias: None,
            },
            &mut scratch,
        )
        .expect("alignment with min_pct_id=0");
        assert_eq!(aln.score, 0);
        assert_eq!(aln.pct_id, 0);
        assert_eq!(aln.pct_id_aligned, 0);
        assert_eq!(aln.core_pct_id, 0);
        if let Some(ref lca) = aln.alignment {
            assert_eq!(lca.matches_1d, 0);
        }
        let decoded = crate::delta::decode_sequence(&poly_x, &aln.query_to_centroid)
            .expect("lossless delta decode");
        assert_eq!(decoded, poly_x);

        // Mixed canonical + X sequence: Pass-1 and Pass-2 identity must match bit-for-bit
        let mut mixed = parse_aa("ACDEFGHIKLMNPQRSTVWYACDEFGHIKL");
        for slot in mixed.iter_mut().take(15) {
            *slot = Residue::X;
        }
        let mixed_stats = align_pass1_stats(&mixed, &mixed, &mut scratch).expect("mixed pass1");
        let mixed_aln = align_query_to_centroid(&mixed, &mixed);
        let pass1_pct = (usize::from(mixed_stats.matches) * 100)
            .checked_div(usize::from(mixed_stats.aligned_cols))
            .unwrap_or(0);
        assert_eq!(mixed_stats.matches, 15);
        assert_eq!(pass1_pct, usize::from(mixed_aln.pct_id_aligned));
        assert_eq!(mixed_aln.pct_id_aligned, 50);
        assert_eq!(mixed_aln.compute_core_pct_id(&mixed, &conserved), 50);
    }

    #[test]
    fn score_pass1_seq_i32_simd_matches_full_traceback_above_1024aa() {
        let mut scratch = AlignerScratch::new();
        let make_seq = |len: usize, seed: usize| -> Vec<Residue> {
            (0..len)
                .map(|i| Residue::ALL[(i * 19 + seed * 13 + (i >> 2)) % Residue::COUNT])
                .collect()
        };
        for &(q_len, c_len) in &[
            (1_025usize, 1_025usize),
            (2_048, 300),
            (300, 2_048),
            (3_144, 160),
        ] {
            let query = make_seq(q_len, 3);
            let mut centroid = make_seq(c_len, 7);
            let shared = q_len.min(c_len).min(120);
            centroid[10..10 + shared].copy_from_slice(&query[25..25 + shared]);
            centroid[20] = Residue::X;
            centroid[21] = Residue::U;

            let full_unbiased =
                align_with_trace_untrimmed_reference(&query, &centroid, &mut scratch);
            let p1_unbiased = score_pass1_seq_with_options_and_profile(
                &query,
                &centroid,
                None,
                None,
                &mut scratch,
            );
            assert_eq!(
                p1_unbiased, full_unbiased.score,
                "unbiased Pass-1 i32 SIMD drift at ({q_len}, {c_len})"
            );

            let profile =
                StripedProfileI32::try_new_uniform_blosum62(&query, &[], GAP_OPEN, GAP_EXTEND)
                    .expect("striped profile");
            let p1_hoisted = score_pass1_seq_with_options_and_profile(
                &query,
                &centroid,
                None,
                Some(&profile),
                &mut scratch,
            );
            assert_eq!(
                p1_hoisted, full_unbiased.score,
                "hoisted Pass-1 i32 SIMD drift at ({q_len}, {c_len})"
            );

            // Also verify LocalSlidingWindow20 composition-biased parity
            let mut bias = Vec::new();
            compute_local_composition_bias(&query, &mut bias);
            let full_biased = align_with_trace_into_scratch_with_options(
                &query,
                &centroid,
                Some(&bias),
                &mut scratch,
            );
            let p1_biased = score_pass1_seq_with_options_and_profile(
                &query,
                &centroid,
                Some(&bias),
                None,
                &mut scratch,
            );
            assert_eq!(
                p1_biased, full_biased.score,
                "biased Pass-1 i32 SIMD drift at ({q_len}, {c_len})"
            );
        }
    }
}
