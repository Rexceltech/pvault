//! 1D BLOSUM62 Sequence-to-Centroid Gotoh Affine-Gap Aligner (`pvault_core::search::align_dp::seq_dp`).

use super::joint_3di_dp::LocalSwPeak;
use super::{
    AlignerScratch, CentroidAlignment, DpPathStats, GAP_EXTEND, GAP_EXTEND_I16, GAP_OPEN,
    GAP_OPEN_I16, LocalSwPass1Profile, NEG_INF, NEG_INF_PACKED, Pass1RowQuery, Pass1RowState,
    ScoreOnlyRowState, TRACE_EXTEND_F, TRACE_PRED_DELETE_FROM_QUERY, TRACE_PRED_STOP,
    TraceRowQuery, TraceRowState, empty_centroid_alignment, finalize_centroid_alignment_from_cols,
    init_pass1_first_row, init_score_only_first_row, init_score_only_first_row_i16,
    init_trace_first_row, pack_trace_byte, step_pass1_row_score_only_uniform,
    step_pass1_row_uniform_gaps, step_pass1_row_uniform_gaps_banded, step_trace_row_uniform_gaps,
    traceback_affine_dp, traceback_local_sw_to_cols, unpack_dp_stats, with_tls_aligner_scratch,
};
use crate::blosum::BLOSUM62_SCORES;
use crate::search::stats::{CompositionBiasMode, ScoringMode, compute_local_composition_bias};
use crate::simd::{
    MAX_I16_SCORE_ONLY_DP_LEN, NEG_INF_I16, PrecomputedSimdRowI16, StripedProfileI32,
    TraceMatrixI16Scratch, can_use_uniform_i16_trace_simd, fill_uniform_i16_trace_matrix_simd,
    score_striped_i32_simd, score_striped_local_sw_i32_simd, score_uniform_i16_matrix_simd,
    score_uniform_i32_matrix_simd, select_max_i32, try_fill_local_sw_1d_trace_simd,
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

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum PrecomputedRowReuse {
    BuildFromQuery,
    ReuseScratchSimdRows,
}

#[inline]
const fn prefer_direct_simd_i16_trace(query_len: usize, centroid_len: usize) -> bool {
    cfg!(any(
        all(
            target_arch = "x86_64",
            any(target_feature = "avx2", target_feature = "sse2")
        ),
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )) && query_len <= MAX_I16_SCORE_ONLY_DP_LEN
        && centroid_len <= MAX_I16_SCORE_ONLY_DP_LEN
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
    let mut row_reuse = PrecomputedRowReuse::BuildFromQuery;

    if opts.min_score > i32::MIN {
        let (end_score, reuse) = score_pass1_seq_with_options_and_profile(
            query,
            centroid,
            opts.precomputed_comp_bias,
            striped_i32,
            scratch,
        );
        if end_score < opts.min_score {
            return None;
        }
        row_reuse = reuse;
    } else if opts.min_pct_id > 0
        && !prefer_direct_simd_i16_trace(query_len, centroid_len)
        && u16::try_from(query_len.min(centroid_len)).is_ok()
    {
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

    let mut aln = align_with_trace_into_scratch_with_options_reusing(
        query,
        centroid,
        opts.precomputed_comp_bias,
        row_reuse,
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

/// Thresholded affine-gap BLOSUM62 aligner using reusable `AlignerScratch` buffers.
///
/// - For `max(query.len(), centroid.len()) <= MAX_I16_SCORE_ONLY_DP_LEN` on SIMD targets, runs
///   the vectorized `i16` Pass-2 traceback kernel directly (which is faster than the scalar `i64`
///   packed Pass-1 identity pre-pass on both accepts and rejects) and gates on exact `pct_id`.
/// - For longer pairs (`> MAX_I16_SCORE_ONLY_DP_LEN`) or non-SIMD targets when `min_pct_id > 0`,
///   runs the 1D-row Pass-1 packed `DpPathStats` filter first to avoid allocating multi-megabyte
///   traceback matrices for rejected candidates, then executes Pass-2 traceback only when
///   `pct_id >= min_pct_id`.
/// - Produces a `CentroidAlignment` bit-for-bit identical to `align_query_to_centroid`.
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
) -> (i32, PrecomputedRowReuse) {
    let query_len = query.len();
    let centroid_len = centroid.len();
    if query_len.max(centroid_len) <= MAX_I16_SCORE_ONLY_DP_LEN
        && let Some(score) =
            score_pass1_seq_uniform_i16(query, centroid, precomputed_comp_bias, scratch)
    {
        return (score, PrecomputedRowReuse::ReuseScratchSimdRows);
    }
    if let Some(score) =
        score_pass1_seq_uniform_i32(query, centroid, precomputed_comp_bias, striped_i32, scratch)
    {
        return (score, PrecomputedRowReuse::BuildFromQuery);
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

    (
        h_row[centroid_len].max(0),
        PrecomputedRowReuse::BuildFromQuery,
    )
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
fn populate_seq_simd_rows_i16(
    query: &[Residue],
    comp_bias: &[i8],
    out_rows: &mut Vec<PrecomputedSimdRowI16>,
) -> bool {
    out_rows.clear();
    out_rows.reserve(query.len());
    for (q_idx, &q_res) in query.iter().enumerate() {
        let q_bias = comp_bias.get(q_idx).copied().unwrap_or(0);
        let Some(row) = PrecomputedSimdRowI16::try_from_row(
            &BLOSUM62_SCORES[q_res.as_usize()],
            q_bias,
            GAP_OPEN_I16,
            GAP_EXTEND_I16,
        ) else {
            return false;
        };
        out_rows.push(row);
    }
    true
}

#[inline]
fn try_fill_seq_trace_uniform_i16(
    query: &[Residue],
    centroid: &[Residue],
    precomputed_comp_bias: Option<&[i8]>,
    row_reuse: PrecomputedRowReuse,
    scratch: &mut AlignerScratch,
) -> Option<i32> {
    let query_len = query.len();
    let centroid_len = centroid.len();
    if query_len.max(centroid_len) > MAX_I16_SCORE_ONLY_DP_LEN {
        return None;
    }

    if row_reuse == PrecomputedRowReuse::BuildFromQuery || scratch.simd_rows_i16.len() != query_len
    {
        let comp_bias: &[i8] = precomputed_comp_bias.unwrap_or(&scratch.comp_bias);
        if !populate_seq_simd_rows_i16(query, comp_bias, &mut scratch.simd_rows_i16) {
            return None;
        }
    }
    if !can_use_uniform_i16_trace_simd(&scratch.simd_rows_i16[..query_len], centroid_len) {
        return None;
    }

    let stride = centroid_len + 1;
    let padded_stride = stride + 16;
    let trace_len = (query_len + 1) * stride;
    if scratch.trace.len() < trace_len {
        scratch.trace.resize(trace_len, 0u8);
    }
    scratch.h_row_i16.clear();
    scratch.h_row_i16.resize(padded_stride, NEG_INF_I16);
    scratch.f_row_i16.clear();
    scratch.f_row_i16.resize(padded_stride, NEG_INF_I16);

    let mut trace_scratch = TraceMatrixI16Scratch {
        h_row: &mut scratch.h_row_i16[..padded_stride],
        f_row: &mut scratch.f_row_i16[..padded_stride],
        trace: &mut scratch.trace[..trace_len],
    };
    Some(fill_uniform_i16_trace_matrix_simd(
        &scratch.simd_rows_i16[..query_len],
        centroid,
        &mut trace_scratch,
    ))
}

#[inline]
fn align_with_trace_into_scratch_with_options(
    query: &[Residue],
    centroid: &[Residue],
    precomputed_comp_bias: Option<&[i8]>,
    scratch: &mut AlignerScratch,
) -> CentroidAlignment {
    align_with_trace_into_scratch_with_options_reusing(
        query,
        centroid,
        precomputed_comp_bias,
        PrecomputedRowReuse::BuildFromQuery,
        scratch,
    )
}

#[inline]
fn align_with_trace_into_scratch_with_options_reusing(
    query: &[Residue],
    centroid: &[Residue],
    precomputed_comp_bias: Option<&[i8]>,
    row_reuse: PrecomputedRowReuse,
    scratch: &mut AlignerScratch,
) -> CentroidAlignment {
    let query_len = query.len();
    let centroid_len = centroid.len();
    let stride = centroid_len + 1;
    let trace_len = (query_len + 1) * stride;

    if let Some(score) =
        try_fill_seq_trace_uniform_i16(query, centroid, precomputed_comp_bias, row_reuse, scratch)
    {
        let cols = traceback_affine_dp(query, centroid, &scratch.trace[..trace_len], stride);
        return super::finalize_centroid_alignment_from_cols(score, query, centroid, cols, None);
    }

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

/// Score-only 1D-row Pass-1 Local Smith–Waterman Gotoh DP for a single-sequence BLOSUM62 query
/// against `target` with affine gaps `(-11, -1)` and optional `comp_bias` (zero 2D trace allocation;
/// exact bit-for-bit parity with Pass-2 traceback score).
#[must_use]
pub fn score_pass1_seq_local_sw(
    query: &[Residue],
    target: &[Residue],
    comp_bias: &[i8],
    scratch: &mut AlignerScratch,
) -> i32 {
    let query_len = query.len().min(usize::from(u16::MAX));
    let target_len = target.len().min(usize::from(u16::MAX));
    if query_len == 0 || target_len == 0 {
        return 0;
    }
    let stride = target_len + 1;
    scratch.h_row.clear();
    scratch.h_row.resize(stride, 0);
    scratch.f_row.clear();
    scratch.f_row.resize(stride, 0);

    let h_row = &mut scratch.h_row[..stride];
    let f_row = &mut scratch.f_row[..stride];
    let gap_first = GAP_OPEN + GAP_EXTEND;
    let gap_ext = GAP_EXTEND;
    let mut best_score = 0i32;

    for (q_idx, &q_res) in query[..query_len].iter().enumerate() {
        let q_bias = i32::from(comp_bias.get(q_idx).copied().unwrap_or(0));
        let scores_q = &BLOSUM62_SCORES[q_res.as_usize()];
        let mut sub_lut = [0i32; Residue::COUNT];
        for (aa_idx, slot) in sub_lut.iter_mut().enumerate() {
            *slot = i32::from(scores_q[aa_idx]) + q_bias;
        }

        let mut prev_h_diag = 0i32;
        let mut e_val = 0i32;
        let mut h_left = 0i32;

        for ((&t_res, h_slot), f_slot) in target[..target_len]
            .iter()
            .zip(&mut h_row[1..=target_len])
            .zip(&mut f_row[1..=target_len])
        {
            let h_up = *h_slot;
            let f_curr = select_max_i32(select_max_i32(*f_slot + gap_ext, h_up + gap_first), 0);
            *f_slot = f_curr;

            let e_curr = select_max_i32(select_max_i32(e_val + gap_ext, h_left + gap_first), 0);
            e_val = e_curr;

            let diag = prev_h_diag + sub_lut[t_res.as_usize()];
            prev_h_diag = h_up;

            let h_curr = select_max_i32(select_max_i32(diag, select_max_i32(f_curr, e_curr)), 0);
            *h_slot = h_curr;
            h_left = h_curr;
            if h_curr > best_score {
                best_score = h_curr;
            }
        }
    }
    best_score
}

fn fill_seq_local_sw_trace_scalar(
    query: &[Residue],
    target: &[Residue],
    comp_bias: &[i8],
    scratch: &mut AlignerScratch,
) -> LocalSwPeak {
    let query_len = query.len().min(usize::from(u16::MAX));
    let target_len = target.len().min(usize::from(u16::MAX));
    let stride = target_len + 1;
    let trace_len = (query_len + 1) * stride;

    if scratch.trace.len() < trace_len {
        scratch.trace.resize(trace_len, TRACE_PRED_STOP);
    }
    scratch.h_row.clear();
    scratch.h_row.resize(stride, 0);
    scratch.f_row.clear();
    scratch.f_row.resize(stride, 0);

    let trace = &mut scratch.trace[..trace_len];
    let h_row = &mut scratch.h_row[..stride];
    let f_row = &mut scratch.f_row[..stride];
    trace[..stride].fill(TRACE_PRED_STOP);

    let gap_first = GAP_OPEN + GAP_EXTEND;
    let gap_ext = GAP_EXTEND;
    let mut peak = LocalSwPeak::default();

    for q_idx in 1..=query_len {
        let q0 = q_idx - 1;
        let q_bias = i32::from(comp_bias.get(q0).copied().unwrap_or(0));
        let scores_q = &BLOSUM62_SCORES[query[q0].as_usize()];
        let mut sub_lut = [0i32; Residue::COUNT];
        for (aa_idx, slot) in sub_lut.iter_mut().enumerate() {
            *slot = i32::from(scores_q[aa_idx]) + q_bias;
        }

        h_row[0] = 0;
        f_row[0] = 0;
        let row_trace = &mut trace[q_idx * stride..(q_idx + 1) * stride];
        row_trace[0] = TRACE_PRED_STOP;

        let mut prev_h_diag = 0i32;
        let mut e_val = 0i32;
        let mut h_left = 0i32;

        for (c_idx, (((&t_res, h_slot), f_slot), t_slot)) in target[..target_len]
            .iter()
            .zip(&mut h_row[1..=target_len])
            .zip(&mut f_row[1..=target_len])
            .zip(&mut row_trace[1..=target_len])
            .enumerate()
        {
            let h_up = *h_slot;
            let f_from_m = h_up + gap_first;
            let f_from_f = *f_slot + gap_ext;
            let ext_f = f_from_f >= f_from_m;
            let f_curr = select_max_i32(select_max_i32(f_from_f, f_from_m), 0);
            *f_slot = f_curr;

            let e_from_m = h_left + gap_first;
            let e_from_e = e_val + gap_ext;
            let ext_e = e_from_e >= e_from_m;
            let e_curr = select_max_i32(select_max_i32(e_from_e, e_from_m), 0);
            e_val = e_curr;

            let diag = prev_h_diag + sub_lut[t_res.as_usize()];
            prev_h_diag = h_up;

            let best_gap = select_max_i32(f_curr, e_curr);
            let h_curr = select_max_i32(select_max_i32(diag, best_gap), 0);
            *h_slot = h_curr;
            h_left = h_curr;

            let raw_trace = pack_trace_byte(diag, best_gap, f_curr, e_curr, ext_e, ext_f);
            *t_slot = raw_trace | (u8::from(h_curr <= 0) * TRACE_PRED_STOP);

            if h_curr > peak.score {
                peak.score = h_curr;
                peak.best_i = q_idx;
                peak.best_j = c_idx + 1;
            }
        }
    }
    peak
}

fn fill_seq_local_sw_trace(
    query: &[Residue],
    target: &[Residue],
    comp_bias: &[i8],
    scratch: &mut AlignerScratch,
) -> LocalSwPeak {
    let query_len = query.len().min(usize::from(u16::MAX));
    let target_len = target.len().min(usize::from(u16::MAX));
    if query_len <= MAX_I16_SCORE_ONLY_DP_LEN
        && target_len >= 16
        && populate_seq_simd_rows_i16(&query[..query_len], comp_bias, &mut scratch.simd_rows_i16)
        && let Some(p) = try_fill_local_sw_1d_trace_simd(
            &scratch.simd_rows_i16[..query_len],
            &target[..target_len],
            &mut scratch.h_row_i16,
            &mut scratch.f_row_i16,
            &mut scratch.trace,
        )
    {
        return LocalSwPeak {
            score: p.score,
            best_i: p.best_i,
            best_j: p.best_j,
        };
    }
    fill_seq_local_sw_trace_scalar(query, target, comp_bias, scratch)
}

#[inline]
fn score_pass1_seq_local_sw_with_profile(
    query: &[Residue],
    centroid: &[Residue],
    comp_bias: &[i8],
    pass1_profile: Option<LocalSwPass1Profile<'_>>,
    scratch: &mut AlignerScratch,
) -> i32 {
    let query_len = query.len();
    match pass1_profile {
        Some(LocalSwPass1Profile::I16(s)) if s.query_len() == query_len => {
            if let Some(score) = s.score_target(centroid) {
                return score;
            }
        }
        Some(LocalSwPass1Profile::I32(s32)) if s32.query_len() == query_len => {
            return score_striped_local_sw_i32_simd(
                s32,
                centroid,
                &mut scratch.striped_h_i32,
                &mut scratch.striped_e_i32,
            );
        }
        _ => {}
    }
    score_pass1_seq_local_sw(query, centroid, comp_bias, scratch)
}

/// Aligns `query` against `centroid` via true two-pass Local Smith–Waterman Gotoh BLOSUM62 DP
/// (`(-11, -1)` affine gaps) with optional hoisted Pass-1 striped profile (`INV-DP-SCORE-GATE-1`,
/// `INV-SIMD-DP-I32-LONG-1`) and lossless local `SequenceDelta` reconstruction.
#[must_use]
pub fn align_query_local_sw_centroid(
    query: &[Residue],
    centroid: &[Residue],
    opts: SeqAlignmentOptions<'_>,
    pass1_profile: Option<LocalSwPass1Profile<'_>>,
    scratch: &mut AlignerScratch,
) -> Option<CentroidAlignment> {
    let query_len = query.len().min(usize::from(u16::MAX));
    let centroid_len = centroid.len().min(usize::from(u16::MAX));
    if query_len == 0 || centroid_len == 0 {
        return None;
    }

    let query_slice = &query[..query_len];
    let centroid_slice = &centroid[..centroid_len];

    if opts.precomputed_comp_bias.is_none() {
        if opts.comp_bias == CompositionBiasMode::LocalSlidingWindow20 {
            compute_local_composition_bias(query_slice, &mut scratch.comp_bias);
        } else {
            scratch.comp_bias.clear();
        }
    }
    let ScoringMode::StandardBlosum62 = opts.scoring_mode;
    let effective_min = opts.min_score.max(1);

    if opts.min_score > i32::MIN || pass1_profile.is_some() {
        let pass1_score = if let Some(bias) = opts.precomputed_comp_bias {
            score_pass1_seq_local_sw_with_profile(
                query_slice,
                centroid_slice,
                bias,
                pass1_profile,
                scratch,
            )
        } else {
            let comp_bias = core::mem::take(&mut scratch.comp_bias);
            let s = score_pass1_seq_local_sw_with_profile(
                query_slice,
                centroid_slice,
                &comp_bias,
                pass1_profile,
                scratch,
            );
            scratch.comp_bias = comp_bias;
            s
        };
        if pass1_score < effective_min {
            return None;
        }
    }

    let peak = if let Some(bias) = opts.precomputed_comp_bias {
        fill_seq_local_sw_trace(query_slice, centroid_slice, bias, scratch)
    } else {
        let comp_bias = core::mem::take(&mut scratch.comp_bias);
        let p = fill_seq_local_sw_trace(query_slice, centroid_slice, &comp_bias, scratch);
        scratch.comp_bias = comp_bias;
        p
    };
    if peak.score < effective_min || peak.best_i == 0 || peak.best_j == 0 {
        return None;
    }

    let stride = centroid_len + 1;
    let trace_len = (query_len + 1) * stride;
    let cols = traceback_local_sw_to_cols(
        query_slice,
        centroid_slice,
        &scratch.trace[..trace_len],
        peak,
        stride,
    );
    let aln = finalize_centroid_alignment_from_cols(
        peak.score,
        query_slice,
        centroid_slice,
        cols,
        opts.centroid_entropy_bins,
    );
    (aln.pct_id >= opts.min_pct_id && aln.score >= effective_min).then_some(aln)
}

/// Aligns `query` against `scratch.target_aa` via true two-pass Local Smith–Waterman Gotoh
/// BLOSUM62 DP with optional hoisted Pass-1 striped profile.
#[must_use]
pub fn align_query_local_sw_scratch_target(
    query: &[Residue],
    opts: SeqAlignmentOptions<'_>,
    pass1_profile: Option<LocalSwPass1Profile<'_>>,
    scratch: &mut AlignerScratch,
) -> Option<CentroidAlignment> {
    let target_aa = core::mem::take(&mut scratch.target_aa);
    let res = align_query_local_sw_centroid(query, &target_aa, opts, pass1_profile, scratch);
    scratch.target_aa = target_aa;
    res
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
            let (p1_unbiased, _) = score_pass1_seq_with_options_and_profile(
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
            let (p1_hoisted, _) = score_pass1_seq_with_options_and_profile(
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
            let (p1_biased, _) = score_pass1_seq_with_options_and_profile(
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

    fn run_scalar_i32_trace_reference(
        query: &[Residue],
        centroid: &[Residue],
        comp_bias: &[i8],
    ) -> (i32, Vec<u8>, CentroidAlignment) {
        let query_len = query.len();
        let centroid_len = centroid.len();
        let stride = centroid_len + 1;
        let trace_len = (query_len + 1) * stride;
        let mut trace = vec![0u8; trace_len];
        let mut h_row = vec![NEG_INF; stride];
        let mut f_row = vec![NEG_INF; stride];
        init_trace_first_row(&mut h_row, &mut trace, centroid_len);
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
            super::super::step_trace_row_uniform_gaps_scalar_ref(
                centroid,
                TraceRowQuery {
                    scores_q,
                    q_bias,
                    q_gap_open: GAP_OPEN,
                    q_gap_ext: GAP_EXTEND,
                    is_last_q,
                },
                TraceRowState {
                    prev_h_diag,
                    h_row: &mut h_row,
                    f_row: &mut f_row,
                    row_trace,
                },
            );
        }
        let score = h_row[centroid_len].max(0);
        let cols = traceback_affine_dp(query, centroid, &trace, stride);
        let aln =
            super::super::finalize_centroid_alignment_from_cols(score, query, centroid, cols, None);
        (score, trace, aln)
    }

    fn run_simd_i32_trace_matrix(
        query: &[Residue],
        centroid: &[Residue],
        comp_bias: &[i8],
    ) -> (i32, Vec<u8>, CentroidAlignment) {
        let query_len = query.len();
        let centroid_len = centroid.len();
        let stride = centroid_len + 1;
        let trace_len = (query_len + 1) * stride;
        let mut trace = vec![0u8; trace_len];
        let mut h_row = vec![NEG_INF; stride];
        let mut f_row = vec![NEG_INF; stride];
        init_trace_first_row(&mut h_row, &mut trace, centroid_len);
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
            step_trace_row_uniform_gaps(
                centroid,
                TraceRowQuery {
                    scores_q,
                    q_bias,
                    q_gap_open: GAP_OPEN,
                    q_gap_ext: GAP_EXTEND,
                    is_last_q,
                },
                TraceRowState {
                    prev_h_diag,
                    h_row: &mut h_row,
                    f_row: &mut f_row,
                    row_trace,
                },
            );
        }
        let score = h_row[centroid_len].max(0);
        let cols = traceback_affine_dp(query, centroid, &trace, stride);
        let aln =
            super::super::finalize_centroid_alignment_from_cols(score, query, centroid, cols, None);
        (score, trace, aln)
    }

    fn assert_all_pass2_trace_backends_bit_exact(
        query: &[Residue],
        centroid: &[Residue],
        comp_bias: &[i8],
        label: &str,
    ) {
        let (ref_score, ref_trace, ref_aln) =
            run_scalar_i32_trace_reference(query, centroid, comp_bias);
        let (i32_simd_score, i32_simd_trace, i32_simd_aln) =
            run_simd_i32_trace_matrix(query, centroid, comp_bias);
        assert_eq!(i32_simd_score, ref_score, "{label}: i32 SIMD score drift");
        assert_eq!(
            i32_simd_trace, ref_trace,
            "{label}: i32 SIMD trace byte drift"
        );
        assert_eq!(i32_simd_aln, ref_aln, "{label}: i32 SIMD alignment drift");

        let mut scratch = AlignerScratch::new();
        let prod_aln = align_with_trace_into_scratch_with_options(
            query,
            centroid,
            Some(comp_bias),
            &mut scratch,
        );
        assert_eq!(
            prod_aln, ref_aln,
            "{label}: production Pass-2 alignment drift"
        );
        let trace_len = (query.len() + 1) * (centroid.len() + 1);
        assert_eq!(
            &scratch.trace[..trace_len],
            &ref_trace[..],
            "{label}: production Pass-2 trace matrix byte drift"
        );

        if query.len().max(centroid.len()) <= MAX_I16_SCORE_ONLY_DP_LEN {
            let mut rows = Vec::new();
            assert!(populate_seq_simd_rows_i16(query, comp_bias, &mut rows));
            let stride = centroid.len() + 1;
            let mut h_sc = vec![NEG_INF_I16; stride + 16];
            let mut f_sc = vec![NEG_INF_I16; stride + 16];
            let mut tr_sc = vec![0xAAu8; trace_len];
            let mut sc_buf = TraceMatrixI16Scratch {
                h_row: &mut h_sc,
                f_row: &mut f_sc,
                trace: &mut tr_sc,
            };
            let sc_score =
                crate::simd::fill_uniform_i16_trace_matrix_scalar(&rows, centroid, &mut sc_buf);
            assert_eq!(sc_score, ref_score, "{label}: i16 scalar score drift");
            assert_eq!(tr_sc, ref_trace, "{label}: i16 scalar trace byte drift");

            // Also verify Pass-1 -> Pass-2 ReuseScratchSimdRows path produces identical alignment
            let gated = align_query_to_centroid_with_seq_options(
                query,
                centroid,
                SeqAlignmentOptions {
                    min_pct_id: 0,
                    min_score: ref_score,
                    comp_bias: CompositionBiasMode::Disabled,
                    scoring_mode: ScoringMode::StandardBlosum62,
                    centroid_entropy_bins: None,
                    precomputed_comp_bias: Some(comp_bias),
                },
                &mut scratch,
            )
            .expect("exact min_score must pass");
            assert_eq!(
                gated, ref_aln,
                "{label}: Pass-1 -> Pass-2 reused simd_rows_i16 drift"
            );
        }
    }

    #[test]
    fn pass2_trace_simd_bit_exact_across_lengths_and_composition_bias() {
        let mut rng = 0xD1B5_4A32_D192_ED03u64;
        let mut next_res = |alphabet_len: usize| -> Residue {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            Residue::ALL[usize::try_from(rng % (alphabet_len as u64)).expect("fits usize")]
        };

        // 0-length degenerate inputs
        let non_empty = vec![Residue::A; 12];
        assert_eq!(align_query_to_centroid(&[], &non_empty).score, 0);
        assert_eq!(align_query_to_centroid(&non_empty, &[]).score, 0);
        assert_eq!(align_query_to_centroid(&[], &[]).score, 0);

        // Exhaustive block-boundary & asymmetric lengths (1..=1500)
        for &(q_len, c_len) in &[
            (1usize, 1usize),
            (1, 2),
            (2, 1),
            (1, 17),
            (17, 1),
            (3, 4),
            (7, 8),
            (8, 9),
            (15, 15),
            (16, 16),
            (17, 17),
            (31, 33),
            (32, 32),
            (63, 65),
            (64, 64),
            (128, 131),
            (255, 257),
            (384, 385),
            (1_024, 1_024),
            (1_025, 48),
            (48, 1_025),
            (1_500, 96),
            (96, 1_500),
        ] {
            let query: Vec<Residue> = (0..q_len).map(|_| next_res(Residue::COUNT)).collect();
            let mut centroid: Vec<Residue> = (0..c_len).map(|_| next_res(Residue::COUNT)).collect();
            if q_len >= 12 && c_len >= 12 {
                let copy_len = q_len.min(c_len).saturating_sub(4).min(24);
                centroid[3..3 + copy_len].copy_from_slice(&query[2..2 + copy_len]);
            }
            assert_all_pass2_trace_backends_bit_exact(
                &query,
                &centroid,
                &[],
                &format!("rand_unbiased_{q_len}x{c_len}"),
            );
            let mut bias = Vec::new();
            compute_local_composition_bias(&query, &mut bias);
            assert_all_pass2_trace_backends_bit_exact(
                &query,
                &centroid,
                &bias,
                &format!("rand_biased_{q_len}x{c_len}"),
            );
        }
    }

    #[test]
    fn pass2_trace_simd_bit_exact_on_ties_extremes_overflow_guards_and_local_sw() {
        // Edge cases: all-match max BLOSUM62 (+11 W-W at 1024 aa), all-mismatch, poly-X, affine gap ties
        let all_w_1024 = vec![Residue::W; 1_024];
        assert_all_pass2_trace_backends_bit_exact(&all_w_1024, &all_w_1024, &[], "all_w_1024");
        let all_w_64 = vec![Residue::W; 64];
        let all_d_64 = vec![Residue::D; 64];
        assert_all_pass2_trace_backends_bit_exact(&all_w_64, &all_d_64, &[], "all_mismatch_64");
        let poly_x_40 = vec![Residue::X; 40];
        assert_all_pass2_trace_backends_bit_exact(&poly_x_40, &poly_x_40, &[], "poly_x_40");

        // Adversarial affine-gap tie pattern (repeated motif with periodic indels forcing diag==F==E ties)
        let tie_q = parse_aa("AAAACCCCDDDDAAAACCCCDDDDAAAACCCCDDDDAAAA");
        let tie_c = parse_aa("AAAADDDDAAAACCCCDDDDAAAADDDDAAAACCCCDDDD");
        assert_all_pass2_trace_backends_bit_exact(&tie_q, &tie_c, &[], "affine_ties");

        // Closed-form i16 non-saturation guard rejection checks
        let extreme_pos_row = PrecomputedSimdRowI16::from_row(&[100i8; Residue::COUNT], 0, -11, -1);
        assert!(
            !can_use_uniform_i16_trace_simd(&vec![extreme_pos_row; 400], 400),
            "400 * 100 = 40,000 > i16::MAX must reject i16 trace path"
        );
        let pos_gap_row = PrecomputedSimdRowI16::from_row(&BLOSUM62_SCORES[0], 0, 5, -1);
        assert!(
            !can_use_uniform_i16_trace_simd(&[pos_gap_row; 16], 16),
            "positive gap_open must reject i16 trace path"
        );
        let deep_gap_row = PrecomputedSimdRowI16::from_row(&BLOSUM62_SCORES[0], 0, -11, -20);
        assert!(
            !can_use_uniform_i16_trace_simd(&vec![deep_gap_row; 900], 900),
            "gap_ext < -16 must reject i16 trace path"
        );
        assert!(
            !can_use_uniform_i16_trace_simd(
                &vec![PrecomputedSimdRowI16::ZERO; MAX_I16_SCORE_ONLY_DP_LEN + 1],
                32
            ),
            "> 1024 aa must reject i16 trace path"
        );

        // Verify Local SW (joint 1D+3Di) parity remains unaffected alongside Semi-Global Pass-2 SIMD
        let q3: Vec<crate::types::State3Di> = (0..tie_q.len())
            .map(|i| crate::types::State3Di::ALL[i % 20])
            .collect();
        let c3: Vec<crate::types::State3Di> = (0..tie_c.len())
            .map(|i| crate::types::State3Di::ALL[(i + 1) % 20])
            .collect();
        let mut s_scratch = AlignerScratch::new();
        let local_score = super::super::score_joint_1d_3di_into_scratch(
            &tie_q,
            &q3,
            &tie_c,
            &c3,
            1,
            2,
            &mut s_scratch,
        )
        .expect("local score");
        let local_aln = super::super::align_joint_1d_3di_into_scratch(
            &tie_q,
            &q3,
            &tie_c,
            &c3,
            1,
            2,
            &mut s_scratch,
        );
        assert_eq!(local_score.0, local_aln.score);
    }

    #[test]
    fn local_sw_seq_multi_domain_partial_homolog_stops_cleanly_and_preserves_semiglobal() {
        use super::super::StripedLocalSwPssmI16;
        use crate::delta::decode_sequence;

        // Query = [Domain A (40 aa) | Domain B (40 aa)]
        let dom_a = parse_aa("MKWVTFISLLFLFSSAYSRGVFRRDAEHKSEVAHRFKDLG");
        let dom_b = parse_aa("CPQWRTYHNMKDFGLVASTIWYQCPQWRTYHNMKDFGLVA");
        let mut query = dom_a.clone();
        query.extend_from_slice(&dom_b);

        // Target = [Unrelated X (30 aa) | Domain A (40 aa) | Unrelated Y (30 aa)]
        let mut target = vec![Residue::P; 30];
        target.extend_from_slice(&dom_a);
        target.extend_from_slice(&[Residue::E; 30]);

        let striped =
            StripedLocalSwPssmI16::try_new_uniform_blosum62(&query, &[]).expect("striped i16");
        let mut scratch = AlignerScratch::new();
        let aln = align_query_local_sw_centroid(
            &query,
            &target,
            SeqAlignmentOptions {
                min_pct_id: 30,
                min_score: 1,
                comp_bias: CompositionBiasMode::Disabled,
                scoring_mode: ScoringMode::StandardBlosum62,
                centroid_entropy_bins: None,
                precomputed_comp_bias: None,
            },
            Some(LocalSwPass1Profile::I16(&striped)),
            &mut scratch,
        )
        .expect("local SW seq hit");

        let lca = aln.alignment.as_ref().expect("local CIGAR");
        assert_eq!(lca.query_span.start_1based(), 1);
        assert_eq!(lca.query_span.end_1based(), 40);
        assert_eq!(lca.target_span.start_1based(), 31);
        assert_eq!(lca.target_span.end_1based(), 70);
        assert_eq!(lca.cigar, "40M");
        assert_eq!(aln.pct_id_aligned, 100);
        assert_eq!(
            decode_sequence(&query, &aln.query_to_centroid).expect("lossless decode"),
            target
        );

        // Semi-global align_query_to_centroid remains intact for fixed-span callers
        let semi = align_query_to_centroid(&query, &dom_a);
        assert_eq!(
            decode_sequence(&query, &semi.query_to_centroid).expect("semi decode"),
            dom_a
        );
        assert_eq!(semi.pct_id_aligned, 100);
    }

    #[test]
    fn local_sw_seq_cross_tier_parity_bias_long_and_x_guard() {
        use super::super::StripedLocalSwPssmI16;
        use crate::simd::{
            StripedLocalSwProfileI32, score_striped_local_sw_i32_scalar,
            score_striped_local_sw_i32_simd,
        };

        let mut scratch = AlignerScratch::new();
        for &(q_len, t_len) in &[(5usize, 9usize), (48, 61), (1_060, 88)] {
            let query: Vec<Residue> = (0..q_len).map(|i| Residue::ALL[(i * 7 + 2) % 20]).collect();
            let mut target: Vec<Residue> = (0..t_len)
                .map(|i| Residue::ALL[(i * 17 + 4) % 20])
                .collect();
            let shared = q_len.min(t_len).min(40);
            if shared > 0 {
                let qo = q_len / 3;
                let to = t_len / 4;
                if qo + shared <= q_len && to + shared <= t_len {
                    target[to..to + shared].copy_from_slice(&query[qo..qo + shared]);
                }
            }
            let mut bias = Vec::new();
            compute_local_composition_bias(&query, &mut bias);

            for (mode, active_bias) in [
                (CompositionBiasMode::Disabled, &[][..]),
                (CompositionBiasMode::LocalSlidingWindow20, bias.as_slice()),
            ] {
                let scalar_p1 =
                    score_pass1_seq_local_sw(&query, &target, active_bias, &mut scratch);
                if let Some(s16) =
                    StripedLocalSwPssmI16::try_new_uniform_blosum62(&query, active_bias)
                {
                    assert_eq!(s16.score_target(&target), Some(scalar_p1));
                }
                let s32 = StripedLocalSwProfileI32::try_new_uniform_blosum62(
                    &query,
                    active_bias,
                    GAP_OPEN,
                    GAP_EXTEND,
                )
                .expect("striped i32");
                assert_eq!(
                    score_striped_local_sw_i32_simd(
                        &s32,
                        &target,
                        &mut scratch.striped_h_i32,
                        &mut scratch.striped_e_i32,
                    ),
                    scalar_p1
                );
                assert_eq!(
                    score_striped_local_sw_i32_scalar(
                        &s32,
                        &target,
                        &mut scratch.striped_h_i32,
                        &mut scratch.striped_e_i32,
                    ),
                    scalar_p1
                );
                let aln = align_query_local_sw_centroid(
                    &query,
                    &target,
                    SeqAlignmentOptions {
                        min_pct_id: 0,
                        min_score: 1,
                        comp_bias: mode,
                        scoring_mode: ScoringMode::StandardBlosum62,
                        centroid_entropy_bins: None,
                        precomputed_comp_bias: Some(active_bias),
                    },
                    Some(LocalSwPass1Profile::I32(&s32)),
                    &mut scratch,
                )
                .expect("local SW hit");
                assert_eq!(aln.score, scalar_p1);
            }
        }

        // Residue::X guard (INV-W1A-X-GUARD-3LAYER-2)
        let poly_x = vec![Residue::X; 20];
        assert!(
            align_query_local_sw_centroid(
                &poly_x,
                &poly_x,
                SeqAlignmentOptions {
                    min_pct_id: 0,
                    min_score: 1,
                    comp_bias: CompositionBiasMode::Disabled,
                    scoring_mode: ScoringMode::StandardBlosum62,
                    centroid_entropy_bins: None,
                    precomputed_comp_bias: None,
                },
                None,
                &mut scratch,
            )
            .is_none()
        );
    }
}
