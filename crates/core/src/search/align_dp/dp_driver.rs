//! Unified Zero-Cost DP Driver Layer (`pvault_core::search::align_dp::dp_driver`).
//!
//! Consolidates the 8 mirrored Pass-1/Pass-2 Gotoh semi-global and Local Smith-Waterman drivers
//! shared by single-sequence BLOSUM62 (`seq_dp`) and profile (`pssm_dp`) alignment via static
//! monomorphization over [`QueryDpRows`].

use super::joint_3di_dp::LocalSwPeak;
use super::pssm_dp::QueryPssmProfile;
use super::{
    AlignerScratch, CentroidAlignment, GAP_EXTEND_I16, GAP_OPEN_I16, LocalSwPass1Profile, NEG_INF,
    ScoreOnlyRowState, TRACE_EXTEND_F, TRACE_PRED_DELETE_FROM_QUERY, TRACE_PRED_STOP,
    TraceRowQuery, TraceRowState, finalize_centroid_alignment_from_cols, init_score_only_first_row,
    init_score_only_first_row_i16, init_trace_first_row, pack_trace_byte,
    step_pass1_row_score_only_uniform, step_trace_row_uniform_gaps, traceback_affine_dp,
    traceback_local_sw_to_cols,
};
use crate::blosum::BLOSUM62_SCORES;
use crate::simd::{
    MAX_I16_SCORE_ONLY_DP_LEN, NEG_INF_I16, PrecomputedSimdRowI16, StripedProfileI32,
    TraceMatrixI16Scratch, can_use_uniform_i16_trace_simd, fill_uniform_i16_trace_matrix_simd,
    score_striped_i32_simd, score_striped_local_sw_i32_simd, score_striped_pssm_i16_simd,
    score_uniform_i16_matrix_simd, score_uniform_i32_matrix_simd, select_max_i32,
    try_fill_local_sw_1d_trace_simd,
};
use crate::types::{EntropyBin, Residue};

/// Controls whether Pass-2 `i16` traceback can reuse [`AlignerScratch::simd_rows_i16`]
/// already populated by Pass-1 `score_pass1_uniform_i16`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum PrecomputedRowReuse {
    BuildFromQuery,
    ReuseScratchSimdRows,
}

/// Controls whether [`align_local_sw_centroid`] runs the Pass-1 score-only gate before Pass-2 trace.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Pass1GateMode {
    /// Always run Pass-1 score-only gating (used for PSSM queries with cached striped profiles).
    Always,
    /// Run Pass-1 gating only when `min_score > i32::MIN` or a hoisted profile is provided.
    WhenThresholdOrProfile,
}

/// Cohesive parameter bundle for [`align_local_sw_centroid`].
#[derive(Copy, Clone, Debug)]
pub(super) struct LocalSwCentroidDriverSpec<'a> {
    pub(super) min_score: i32,
    pub(super) min_pct_id: u8,
    pub(super) comp_bias: &'a [i8],
    pub(super) centroid_entropy_bins: Option<&'a [EntropyBin]>,
    pub(super) pass1_profile: Option<LocalSwPass1Profile<'a>>,
    pub(super) gate_mode: Pass1GateMode,
}

/// Zero-cost borrowed query view implementing [`QueryDpRows`] for 1D BLOSUM62 sequence queries.
#[derive(Copy, Clone, Debug)]
pub(super) struct SeqQueryView<'a>(pub(super) &'a [Residue]);

#[inline]
fn matches_pssm_local_bias(comp_bias: &[i8], pssm: &QueryPssmProfile) -> bool {
    let cached = pssm.local_comp_bias();
    core::ptr::eq(comp_bias, cached) || comp_bias == cached
}

/// Zero-cost static-dispatch query row provider unifying single-sequence BLOSUM62 (`SeqQueryView`)
/// and position-specific profile (`&QueryPssmProfile`) DP drivers.
pub(super) trait QueryDpRows {
    /// Whether Pass-2 semi-global traceback attempts the `i16` full-matrix SIMD fast path.
    const USE_I16_TRACE_FAST_PATH: bool;

    /// Whether Local-SW Pass-2 traceback populates `scratch.simd_rows_i16` on the fly when no
    /// cached rows are available.
    const BUILD_SCRATCH_ROWS_FOR_LOCAL_SW_TRACE: bool;

    /// Total number of query positions.
    fn query_len(&self) -> usize;

    /// 26-entry substitution score row for query position `q_idx`.
    fn row_scores(&self, q_idx: usize) -> &[i8; Residue::COUNT];

    /// Affine `(gap_open, gap_ext)` penalties for query position `q_idx`.
    fn row_gap_penalty(&self, q_idx: usize) -> (i16, i16);

    /// Returns precomputed `PrecomputedSimdRowI16` rows matching `comp_bias` and `query_len`, if cached.
    fn cached_simd_rows_i16(
        &self,
        comp_bias: &[i8],
        query_len: usize,
    ) -> Option<&[PrecomputedSimdRowI16]>;

    /// Attempts a cached striped `i16` semi-global score when supported.
    fn try_score_striped_i16(
        &self,
        centroid: &[Residue],
        comp_bias: &[i8],
        query_len: usize,
    ) -> Option<i32>;

    /// Attempts a striped `i32` semi-global score using either an external or cached profile.
    fn try_score_striped_i32(
        &self,
        centroid: &[Residue],
        comp_bias: &[i8],
        external_striped: Option<&StripedProfileI32>,
        query_len: usize,
        scratch: &mut AlignerScratch,
    ) -> Option<i32>;

    /// Attempts a cached or externally hoisted Local-SW Pass-1 score.
    fn try_score_local_sw_cached(
        &self,
        target: &[Residue],
        comp_bias: &[i8],
        external_profile: Option<LocalSwPass1Profile<'_>>,
        query_len: usize,
        scratch: &mut AlignerScratch,
    ) -> Option<i32>;
}

impl QueryDpRows for SeqQueryView<'_> {
    const USE_I16_TRACE_FAST_PATH: bool = true;
    const BUILD_SCRATCH_ROWS_FOR_LOCAL_SW_TRACE: bool = true;

    #[inline]
    fn query_len(&self) -> usize {
        self.0.len()
    }

    #[inline]
    fn row_scores(&self, q_idx: usize) -> &[i8; Residue::COUNT] {
        &BLOSUM62_SCORES[self.0[q_idx].as_usize()]
    }

    #[inline]
    fn row_gap_penalty(&self, _q_idx: usize) -> (i16, i16) {
        (GAP_OPEN_I16, GAP_EXTEND_I16)
    }

    #[inline]
    fn cached_simd_rows_i16(
        &self,
        _comp_bias: &[i8],
        _query_len: usize,
    ) -> Option<&[PrecomputedSimdRowI16]> {
        None
    }

    #[inline]
    fn try_score_striped_i16(
        &self,
        _centroid: &[Residue],
        _comp_bias: &[i8],
        _query_len: usize,
    ) -> Option<i32> {
        None
    }

    #[inline]
    fn try_score_striped_i32(
        &self,
        centroid: &[Residue],
        comp_bias: &[i8],
        external_striped: Option<&StripedProfileI32>,
        query_len: usize,
        scratch: &mut AlignerScratch,
    ) -> Option<i32> {
        if let Some(profile) = external_striped
            && profile.query_len() == query_len
        {
            return Some(score_striped_i32_simd(
                profile,
                centroid,
                &mut scratch.striped_h_i32,
                &mut scratch.striped_e_i32,
            ));
        }

        if query_len > MAX_I16_SCORE_ONLY_DP_LEN
            && centroid.len() >= 64
            && let Some(profile) = StripedProfileI32::try_new_uniform_blosum62(
                self.0,
                comp_bias,
                i32::from(GAP_OPEN_I16),
                i32::from(GAP_EXTEND_I16),
            )
        {
            return Some(score_striped_i32_simd(
                &profile,
                centroid,
                &mut scratch.striped_h_i32,
                &mut scratch.striped_e_i32,
            ));
        }

        None
    }

    #[inline]
    fn try_score_local_sw_cached(
        &self,
        target: &[Residue],
        _comp_bias: &[i8],
        external_profile: Option<LocalSwPass1Profile<'_>>,
        query_len: usize,
        scratch: &mut AlignerScratch,
    ) -> Option<i32> {
        match external_profile {
            Some(LocalSwPass1Profile::I16(s)) if s.query_len() == query_len => {
                s.score_target(target)
            }
            Some(LocalSwPass1Profile::I32(s32)) if s32.query_len() == query_len => {
                Some(score_striped_local_sw_i32_simd(
                    s32,
                    target,
                    &mut scratch.striped_h_i32,
                    &mut scratch.striped_e_i32,
                ))
            }
            _ => None,
        }
    }
}

impl QueryDpRows for &QueryPssmProfile {
    const USE_I16_TRACE_FAST_PATH: bool = false;
    const BUILD_SCRATCH_ROWS_FOR_LOCAL_SW_TRACE: bool = false;

    #[inline]
    fn query_len(&self) -> usize {
        self.len()
    }

    #[inline]
    fn row_scores(&self, q_idx: usize) -> &[i8; Residue::COUNT] {
        self.row(q_idx)
    }

    #[inline]
    fn row_gap_penalty(&self, q_idx: usize) -> (i16, i16) {
        let cg = self.col_gap_penalty(q_idx);
        (i16::from(cg.gap_open), i16::from(cg.gap_ext))
    }

    #[inline]
    fn cached_simd_rows_i16(
        &self,
        comp_bias: &[i8],
        query_len: usize,
    ) -> Option<&[PrecomputedSimdRowI16]> {
        if comp_bias.is_empty() && self.simd_rows_unbiased().len() == self.len() {
            return Some(&self.simd_rows_unbiased()[..query_len]);
        }
        if matches_pssm_local_bias(comp_bias, self)
            && self.simd_rows_local_bias().len() == self.len()
        {
            return Some(&self.simd_rows_local_bias()[..query_len]);
        }
        None
    }

    #[inline]
    fn try_score_striped_i16(
        &self,
        centroid: &[Residue],
        comp_bias: &[i8],
        query_len: usize,
    ) -> Option<i32> {
        if comp_bias.is_empty()
            && let Some(striped) = self.striped_unbiased()
            && striped.query_len() == query_len
        {
            return Some(score_striped_pssm_i16_simd(striped, centroid));
        }
        if matches_pssm_local_bias(comp_bias, self)
            && let Some(striped) = self.striped_local_bias()
            && striped.query_len() == query_len
        {
            return Some(score_striped_pssm_i16_simd(striped, centroid));
        }
        None
    }

    #[inline]
    fn try_score_striped_i32(
        &self,
        centroid: &[Residue],
        comp_bias: &[i8],
        _external_striped: Option<&StripedProfileI32>,
        query_len: usize,
        scratch: &mut AlignerScratch,
    ) -> Option<i32> {
        let is_unbiased = comp_bias.is_empty();
        let is_local_bias = !is_unbiased && matches_pssm_local_bias(comp_bias, self);

        if is_unbiased
            && let Some(striped) = self.striped_i32_unbiased()
            && striped.query_len() == query_len
        {
            return Some(score_striped_i32_simd(
                striped,
                centroid,
                &mut scratch.striped_h_i32,
                &mut scratch.striped_e_i32,
            ));
        }
        if is_local_bias
            && let Some(striped) = self.striped_i32_local_bias()
            && striped.query_len() == query_len
        {
            return Some(score_striped_i32_simd(
                striped,
                centroid,
                &mut scratch.striped_h_i32,
                &mut scratch.striped_e_i32,
            ));
        }
        None
    }

    #[inline]
    fn try_score_local_sw_cached(
        &self,
        target: &[Residue],
        comp_bias: &[i8],
        _external_profile: Option<LocalSwPass1Profile<'_>>,
        query_len: usize,
        scratch: &mut AlignerScratch,
    ) -> Option<i32> {
        let is_unbiased = comp_bias.is_empty();
        let is_local_bias = !is_unbiased && matches_pssm_local_bias(comp_bias, self);

        if is_unbiased {
            if let Some(s) = self.striped_local_sw_unbiased()
                && s.query_len() == query_len
                && let Some(score) = s.score_target(target)
            {
                return Some(score);
            }
            if let Some(s32) = self.striped_local_sw_i32_unbiased()
                && s32.query_len() == query_len
            {
                return Some(score_striped_local_sw_i32_simd(
                    s32,
                    target,
                    &mut scratch.striped_h_i32,
                    &mut scratch.striped_e_i32,
                ));
            }
        } else if is_local_bias {
            if let Some(s) = self.striped_local_sw_local_bias()
                && s.query_len() == query_len
                && let Some(score) = s.score_target(target)
            {
                return Some(score);
            }
            if let Some(s32) = self.striped_local_sw_i32_local_bias()
                && s32.query_len() == query_len
            {
                return Some(score_striped_local_sw_i32_simd(
                    s32,
                    target,
                    &mut scratch.striped_h_i32,
                    &mut scratch.striped_e_i32,
                ));
            }
        }
        None
    }
}

#[inline]
pub(super) fn populate_simd_rows_i16<Q: QueryDpRows>(
    rows: &Q,
    comp_bias: &[i8],
    query_len: usize,
    out_rows: &mut Vec<PrecomputedSimdRowI16>,
) -> bool {
    out_rows.clear();
    out_rows.reserve(query_len);
    for q_idx in 0..query_len {
        let q_bias = comp_bias.get(q_idx).copied().unwrap_or(0);
        let (gap_open, gap_ext) = rows.row_gap_penalty(q_idx);
        let Some(row) =
            PrecomputedSimdRowI16::try_from_row(rows.row_scores(q_idx), q_bias, gap_open, gap_ext)
        else {
            return false;
        };
        out_rows.push(row);
    }
    true
}

#[inline]
pub(super) fn score_pass1_uniform_i16<Q: QueryDpRows>(
    rows: &Q,
    centroid: &[Residue],
    precomputed_comp_bias: Option<&[i8]>,
    scratch: &mut AlignerScratch,
) -> Option<(i32, PrecomputedRowReuse)> {
    let query_len = rows.query_len();
    let centroid_len = centroid.len();
    let stride = centroid_len + 1;
    let padded_stride = stride + 16;
    let comp_bias: &[i8] = precomputed_comp_bias.unwrap_or(&scratch.comp_bias);

    if let Some(cached_rows) = rows.cached_simd_rows_i16(comp_bias, query_len) {
        scratch.h_row_i16.clear();
        scratch.h_row_i16.resize(padded_stride, NEG_INF_I16);
        scratch.f_row_i16.clear();
        scratch.f_row_i16.resize(padded_stride, NEG_INF_I16);
        let h_row = &mut scratch.h_row_i16[..padded_stride];
        let f_row = &mut scratch.f_row_i16[..padded_stride];
        init_score_only_first_row_i16(&mut h_row[..stride], centroid_len);
        return Some((
            score_uniform_i16_matrix_simd(cached_rows, centroid, h_row, f_row),
            PrecomputedRowReuse::BuildFromQuery,
        ));
    }

    if let Some(score) = rows.try_score_striped_i16(centroid, comp_bias, query_len) {
        return Some((score, PrecomputedRowReuse::BuildFromQuery));
    }

    if !populate_simd_rows_i16(rows, comp_bias, query_len, &mut scratch.simd_rows_i16) {
        return None;
    }

    scratch.h_row_i16.clear();
    scratch.h_row_i16.resize(padded_stride, NEG_INF_I16);
    scratch.f_row_i16.clear();
    scratch.f_row_i16.resize(padded_stride, NEG_INF_I16);
    let h_row = &mut scratch.h_row_i16[..padded_stride];
    let f_row = &mut scratch.f_row_i16[..padded_stride];
    init_score_only_first_row_i16(&mut h_row[..stride], centroid_len);

    Some((
        score_uniform_i16_matrix_simd(&scratch.simd_rows_i16[..query_len], centroid, h_row, f_row),
        PrecomputedRowReuse::ReuseScratchSimdRows,
    ))
}

#[inline]
pub(super) fn score_pass1_uniform_i32<Q: QueryDpRows>(
    rows: &Q,
    centroid: &[Residue],
    precomputed_comp_bias: Option<&[i8]>,
    external_striped: Option<&StripedProfileI32>,
    scratch: &mut AlignerScratch,
) -> Option<i32> {
    let query_len = rows.query_len();
    let centroid_len = centroid.len();
    let striped_score = if let Some(bias) = precomputed_comp_bias {
        rows.try_score_striped_i32(centroid, bias, external_striped, query_len, scratch)
    } else {
        let comp_bias = core::mem::take(&mut scratch.comp_bias);
        let s =
            rows.try_score_striped_i32(centroid, &comp_bias, external_striped, query_len, scratch);
        scratch.comp_bias = comp_bias;
        s
    };
    if let Some(score) = striped_score {
        return Some(score);
    }

    let stride = centroid_len + 1;
    let padded_stride = stride + 8;
    scratch.h_row.clear();
    scratch.h_row.resize(padded_stride, NEG_INF);
    scratch.f_row.clear();
    scratch.f_row.resize(padded_stride, NEG_INF);

    let comp_bias: &[i8] = precomputed_comp_bias.unwrap_or(&scratch.comp_bias);
    if let Some(cached_rows) = rows.cached_simd_rows_i16(comp_bias, query_len) {
        let h_row = &mut scratch.h_row[..padded_stride];
        let f_row = &mut scratch.f_row[..padded_stride];
        init_score_only_first_row(&mut h_row[..stride], centroid_len);
        return Some(score_uniform_i32_matrix_simd(
            cached_rows,
            centroid,
            h_row,
            f_row,
        ));
    }

    if !populate_simd_rows_i16(rows, comp_bias, query_len, &mut scratch.simd_rows_i16) {
        return None;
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
pub(super) fn score_pass1_with_options<Q: QueryDpRows>(
    rows: &Q,
    centroid: &[Residue],
    precomputed_comp_bias: Option<&[i8]>,
    external_striped: Option<&StripedProfileI32>,
    scratch: &mut AlignerScratch,
) -> (i32, PrecomputedRowReuse) {
    let query_len = rows.query_len();
    let centroid_len = centroid.len();
    if query_len.max(centroid_len) <= MAX_I16_SCORE_ONLY_DP_LEN
        && let Some((score, reuse)) =
            score_pass1_uniform_i16(rows, centroid, precomputed_comp_bias, scratch)
    {
        return (score, reuse);
    }
    if let Some(score) = score_pass1_uniform_i32(
        rows,
        centroid,
        precomputed_comp_bias,
        external_striped,
        scratch,
    ) {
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

    for q_idx in 0..query_len {
        let is_last_q = q_idx + 1 == query_len;
        let q_bias = comp_bias.get(q_idx).copied().unwrap_or(0);
        let (gap_open, gap_ext) = rows.row_gap_penalty(q_idx);
        let prev_h_diag = h_row[0];

        h_row[0] = if is_last_q { NEG_INF } else { 0 };
        f_row[0] = NEG_INF;

        let row_q = TraceRowQuery {
            scores_q: rows.row_scores(q_idx),
            q_bias,
            q_gap_open: i32::from(gap_open),
            q_gap_ext: i32::from(gap_ext),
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
fn try_fill_trace_uniform_i16<Q: QueryDpRows>(
    rows: &Q,
    centroid: &[Residue],
    precomputed_comp_bias: Option<&[i8]>,
    row_reuse: PrecomputedRowReuse,
    scratch: &mut AlignerScratch,
) -> Option<i32> {
    let query_len = rows.query_len();
    let centroid_len = centroid.len();
    if query_len.max(centroid_len) > MAX_I16_SCORE_ONLY_DP_LEN {
        return None;
    }

    if row_reuse == PrecomputedRowReuse::BuildFromQuery || scratch.simd_rows_i16.len() != query_len
    {
        let comp_bias: &[i8] = precomputed_comp_bias.unwrap_or(&scratch.comp_bias);
        if !populate_simd_rows_i16(rows, comp_bias, query_len, &mut scratch.simd_rows_i16) {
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
pub(super) fn align_with_trace_into_scratch_with_options<Q: QueryDpRows>(
    query: &[Residue],
    rows: &Q,
    centroid: &[Residue],
    precomputed_comp_bias: Option<&[i8]>,
    row_reuse: PrecomputedRowReuse,
    scratch: &mut AlignerScratch,
) -> CentroidAlignment {
    let query_len = query.len();
    let centroid_len = centroid.len();
    let stride = centroid_len + 1;
    let trace_len = (query_len + 1) * stride;

    if Q::USE_I16_TRACE_FAST_PATH
        && let Some(score) =
            try_fill_trace_uniform_i16(rows, centroid, precomputed_comp_bias, row_reuse, scratch)
    {
        let cols = traceback_affine_dp(query, centroid, &scratch.trace[..trace_len], stride);
        return finalize_centroid_alignment_from_cols(score, query, centroid, cols, None);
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
        let q0 = q_idx - 1;
        let q_bias = comp_bias.get(q0).copied().unwrap_or(0);
        let (gap_open, gap_ext) = rows.row_gap_penalty(q0);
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
            scores_q: rows.row_scores(q0),
            q_bias,
            q_gap_open: i32::from(gap_open),
            q_gap_ext: i32::from(gap_ext),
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
    finalize_centroid_alignment_from_cols(score, query, centroid, cols, None)
}

/// Score-only 1D-row Pass-1 Local Smith-Waterman Gotoh DP (`i32`, zero 2D trace allocation).
#[inline]
pub(super) fn score_pass1_local_sw<Q: QueryDpRows>(
    rows: &Q,
    target: &[Residue],
    comp_bias: &[i8],
    scratch: &mut AlignerScratch,
) -> i32 {
    let query_len = rows.query_len().min(usize::from(u16::MAX));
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
    let mut best_score = 0i32;

    for q_idx in 0..query_len {
        let q_bias = i32::from(comp_bias.get(q_idx).copied().unwrap_or(0));
        let scores_q = rows.row_scores(q_idx);
        let mut sub_lut = [0i32; Residue::COUNT];
        for (aa_idx, slot) in sub_lut.iter_mut().enumerate() {
            *slot = i32::from(scores_q[aa_idx]) + q_bias;
        }
        let (gap_open, gap_ext_i16) = rows.row_gap_penalty(q_idx);
        let gap_first = i32::from(gap_open) + i32::from(gap_ext_i16);
        let gap_ext = i32::from(gap_ext_i16);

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

/// Scalar `i32` Local Smith-Waterman Gotoh traceback matrix fill.
pub(super) fn fill_local_sw_trace_scalar<Q: QueryDpRows>(
    rows: &Q,
    target: &[Residue],
    comp_bias: &[i8],
    scratch: &mut AlignerScratch,
) -> LocalSwPeak {
    let query_len = rows.query_len().min(usize::from(u16::MAX));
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

    let mut peak = LocalSwPeak::default();
    for q_idx in 1..=query_len {
        let q0 = q_idx - 1;
        let q_bias = i32::from(comp_bias.get(q0).copied().unwrap_or(0));
        let scores_q = rows.row_scores(q0);
        let mut sub_lut = [0i32; Residue::COUNT];
        for (aa_idx, slot) in sub_lut.iter_mut().enumerate() {
            *slot = i32::from(scores_q[aa_idx]) + q_bias;
        }
        let (gap_open, gap_ext_i16) = rows.row_gap_penalty(q0);
        let gap_first = i32::from(gap_open) + i32::from(gap_ext_i16);
        let gap_ext = i32::from(gap_ext_i16);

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

/// Cross-ISA SIMD-accelerated Local Smith-Waterman Gotoh traceback matrix fill with exact `i32`
/// scalar fallback.
pub(super) fn fill_local_sw_trace<Q: QueryDpRows>(
    rows: &Q,
    target: &[Residue],
    comp_bias: &[i8],
    scratch: &mut AlignerScratch,
) -> LocalSwPeak {
    let query_len = rows.query_len().min(usize::from(u16::MAX));
    let target_len = target.len().min(usize::from(u16::MAX));

    if let Some(cached_rows) = rows.cached_simd_rows_i16(comp_bias, query_len)
        && let Some(p) = try_fill_local_sw_1d_trace_simd(
            cached_rows,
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

    if Q::BUILD_SCRATCH_ROWS_FOR_LOCAL_SW_TRACE
        && query_len <= MAX_I16_SCORE_ONLY_DP_LEN
        && target_len >= 8
        && populate_simd_rows_i16(rows, comp_bias, query_len, &mut scratch.simd_rows_i16)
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

    fill_local_sw_trace_scalar(rows, target, comp_bias, scratch)
}

/// Two-pass Local Smith-Waterman Gotoh centroid aligner unified across sequence and PSSM queries.
#[inline]
pub(super) fn align_local_sw_centroid<Q: QueryDpRows>(
    query: &[Residue],
    rows: &Q,
    centroid: &[Residue],
    spec: LocalSwCentroidDriverSpec<'_>,
    scratch: &mut AlignerScratch,
) -> Option<CentroidAlignment> {
    let query_len = query.len().min(usize::from(u16::MAX));
    let centroid_len = centroid.len().min(usize::from(u16::MAX));
    if query_len == 0 || centroid_len == 0 {
        return None;
    }

    let query_slice = &query[..query_len];
    let centroid_slice = &centroid[..centroid_len];
    let effective_min = spec.min_score.max(1);

    let should_run_pass1 = match spec.gate_mode {
        Pass1GateMode::Always => true,
        Pass1GateMode::WhenThresholdOrProfile => {
            spec.min_score > i32::MIN || spec.pass1_profile.is_some()
        }
    };
    if should_run_pass1 {
        let pass1_score = rows
            .try_score_local_sw_cached(
                centroid_slice,
                spec.comp_bias,
                spec.pass1_profile,
                query_len,
                scratch,
            )
            .unwrap_or_else(|| score_pass1_local_sw(rows, centroid_slice, spec.comp_bias, scratch));
        if pass1_score < effective_min {
            return None;
        }
    }

    let peak = fill_local_sw_trace(rows, centroid_slice, spec.comp_bias, scratch);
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
        spec.centroid_entropy_bins,
    );
    (aln.pct_id >= spec.min_pct_id && aln.score >= effective_min).then_some(aln)
}
