//! Joint $1\text{D}\ (\text{BLOSUM62}) + 3\text{Di}\ (\text{Foldseek } 21\times 21)$ Gotoh Affine-Gap Aligner
//! (`pvault_core::search::align_dp::joint_3di_dp`).

use super::{
    AlignerScratch, DpTraceState, GAP_EXTEND, GAP_OPEN, NEG_INF, TRACE_EXTEND_E, TRACE_EXTEND_F,
    TRACE_PRED_DELETE_FROM_QUERY, TRACE_PRED_MATCH_OR_SUB, TRACE_PREDECESSOR_MASK,
    init_trace_first_row, pack_trace_byte,
};
use crate::blosum::{BLOSUM62_SCORES, FOLDSEEK_3DI_SCORES};
use crate::types::{Residue, State3Di};
use core::fmt::Write as _;

/// Signed Gotoh alignment score returned by [`score_joint_1d_3di_into_scratch`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct JointDpScore(pub i32);

/// Computes the exact signed semi-global/global Gotoh alignment score
/// `S_joint(i, j) = w_1d * BLOSUM62(q_i, t_j) + w_3di * MAT3DI(s_q[i], s_t[j])`
/// using only the 1D row buffers `scratch.h_row` and `scratch.f_row` (`O(|T|)` space, zero
/// `scratch.trace` allocations or writes).
///
/// Mathematically guaranteed to produce `JointDpScore(score)` identical to
/// `align_joint_1d_3di_into_scratch(...).score` for all non-empty inputs.
#[must_use]
pub fn score_joint_1d_3di_into_scratch(
    query_aa: &[Residue],
    query_3di: &[State3Di],
    target_aa: &[Residue],
    target_3di: &[State3Di],
    w_1d: i32,
    w_3di: i32,
    scratch: &mut AlignerScratch,
) -> Option<JointDpScore> {
    score_joint_1d_3di_with_scores_into_scratch(
        query_aa,
        query_3di,
        target_aa,
        target_3di,
        w_1d,
        w_3di,
        &FOLDSEEK_3DI_SCORES,
        scratch,
    )
}

/// Computes the exact signed semi-global/global Gotoh alignment score using an explicit
/// $21 \times 21$ `scores_3di` log-odds matrix.
#[must_use]
#[expect(
    clippy::too_many_arguments,
    reason = "Explicit scores_3di parameter avoids heap allocation during VQ-VAE model selection"
)]
pub fn score_joint_1d_3di_with_scores_into_scratch(
    query_aa: &[Residue],
    query_3di: &[State3Di],
    target_aa: &[Residue],
    target_3di: &[State3Di],
    w_1d: i32,
    w_3di: i32,
    scores_3di: &[[i8; 21]; 21],
    scratch: &mut AlignerScratch,
) -> Option<JointDpScore> {
    let query_len = query_3di.len().min(usize::from(u16::MAX));
    let target_len = target_3di.len().min(usize::from(u16::MAX));
    if query_len == 0 || target_len == 0 {
        return None;
    }

    let use_1d = w_1d != 0 && query_aa.len() >= query_len && target_aa.len() >= target_len;
    let stride = target_len + 1;

    scratch.h_row.clear();
    scratch.h_row.resize(stride, NEG_INF);
    scratch.f_row.clear();
    scratch.f_row.resize(stride, NEG_INF);

    let h_row = &mut scratch.h_row[..stride];
    let f_row = &mut scratch.f_row[..stride];
    let free_query_overhang = query_len > target_len;

    h_row[0] = 0;
    for (t_idx, h_slot) in h_row.iter_mut().enumerate().skip(1) {
        let t_i32 = i32::try_from(t_idx).unwrap_or(i32::MAX);
        *h_slot = if free_query_overhang {
            GAP_OPEN + (t_i32 - 1) * GAP_EXTEND
        } else {
            t_i32 * GAP_EXTEND
        };
    }

    for q_idx in 1..=query_len {
        let is_last_q = q_idx == query_len;
        let scores_3di_q = &scores_3di[query_3di[q_idx - 1].as_usize()];
        let scores_1d_q = use_1d.then(|| &BLOSUM62_SCORES[query_aa[q_idx - 1].as_usize()]);

        let mut scores_3di_lut = [0i32; 21];
        for (st_idx, slot) in scores_3di_lut.iter_mut().enumerate() {
            *slot = i32::from(scores_3di_q[st_idx]) * w_3di;
        }
        let scores_1d_lut = scores_1d_q.map(|s1d| {
            let mut lut = [0i32; Residue::COUNT];
            for (aa_idx, slot) in lut.iter_mut().enumerate() {
                *slot = i32::from(s1d[aa_idx]) * w_1d;
            }
            lut
        });

        let prev_h_diag = h_row[0];
        h_row[0] = if free_query_overhang {
            0
        } else {
            i32::try_from(q_idx).unwrap_or(i32::MAX) * GAP_EXTEND
        };
        f_row[0] = NEG_INF;

        step_joint_score_row(
            target_aa,
            target_3di,
            target_len,
            &scores_3di_lut,
            scores_1d_lut.as_ref(),
            is_last_q,
            free_query_overhang,
            prev_h_diag,
            h_row,
            f_row,
        );
    }

    Some(JointDpScore(h_row[target_len]))
}

#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "Hot-path joint 1D+3Di DP row kernel operates directly on borrowed scratch slices"
)]
fn step_joint_score_row(
    target_aa: &[Residue],
    target_3di: &[State3Di],
    target_len: usize,
    scores_3di_lut: &[i32; 21],
    scores_1d_lut: Option<&[i32; Residue::COUNT]>,
    is_last_q: bool,
    free_query_overhang: bool,
    mut prev_h_diag: i32,
    h_row: &mut [i32],
    f_row: &mut [i32],
) {
    let e_open = if is_last_q && !free_query_overhang {
        GAP_EXTEND
    } else {
        GAP_OPEN
    };

    let mut e_val = NEG_INF;
    let mut h_left = h_row[0];
    let inner_len = target_len.saturating_sub(1);
    assert!(h_row.len() > target_len && f_row.len() > target_len && target_3di.len() >= target_len);

    if let Some(s1d_lut) = scores_1d_lut {
        assert!(target_aa.len() >= target_len);
        for c_idx in 0..inner_len {
            let col = c_idx + 1;
            let sub_score =
                scores_3di_lut[target_3di[c_idx].as_usize()] + s1d_lut[target_aa[c_idx].as_usize()];
            let h_up = h_row[col];
            let f_curr = (f_row[col] + GAP_EXTEND).max(h_up + GAP_OPEN);
            f_row[col] = f_curr;

            let e_curr = (e_val + GAP_EXTEND).max(h_left + e_open);
            e_val = e_curr;

            let diag = prev_h_diag + sub_score;
            prev_h_diag = h_up;

            let h_curr = diag.max(f_curr).max(e_curr);
            h_row[col] = h_curr;
            h_left = h_curr;
        }
    } else {
        for (c_idx, &t_st) in target_3di[..inner_len].iter().enumerate() {
            let col = c_idx + 1;
            let sub_score = scores_3di_lut[t_st.as_usize()];
            let h_up = h_row[col];
            let f_curr = (f_row[col] + GAP_EXTEND).max(h_up + GAP_OPEN);
            f_row[col] = f_curr;

            let e_curr = (e_val + GAP_EXTEND).max(h_left + e_open);
            e_val = e_curr;

            let diag = prev_h_diag + sub_score;
            prev_h_diag = h_up;

            let h_curr = diag.max(f_curr).max(e_curr);
            h_row[col] = h_curr;
            h_left = h_curr;
        }
    }

    let t_idx = target_len;
    let mut sub_score = scores_3di_lut[target_3di[t_idx - 1].as_usize()];
    if let Some(s1d_lut) = scores_1d_lut {
        sub_score += s1d_lut[target_aa[t_idx - 1].as_usize()];
    }
    let (f_open_last, f_ext_last) = if free_query_overhang {
        (0, 0)
    } else {
        (GAP_EXTEND, GAP_EXTEND)
    };
    let f_curr = (f_row[t_idx] + f_ext_last).max(h_row[t_idx] + f_open_last);
    f_row[t_idx] = f_curr;

    let e_curr = (e_val + GAP_EXTEND).max(h_left + e_open);
    let diag = prev_h_diag + sub_score;
    h_row[t_idx] = diag.max(f_curr).max(e_curr);
}

/// Scores `(query_aa, query_3di)` against the unpacked target sequences stored in
/// `(scratch.target_aa, scratch.target_3di)` without cloning or reallocating.
#[must_use]
pub fn score_joint_1d_3di_scratch_targets(
    query_aa: &[Residue],
    query_3di: &[State3Di],
    w_1d: i32,
    w_3di: i32,
    scratch: &mut AlignerScratch,
) -> Option<JointDpScore> {
    let target_aa = core::mem::take(&mut scratch.target_aa);
    let target_3di = core::mem::take(&mut scratch.target_3di);
    let res = score_joint_1d_3di_into_scratch(
        query_aa,
        query_3di,
        &target_aa,
        &target_3di,
        w_1d,
        w_3di,
        scratch,
    );
    scratch.target_aa = target_aa;
    scratch.target_3di = target_3di;
    res
}

/// Aligns `(query_aa, query_3di)` against the unpacked target sequences stored in
/// `(scratch.target_aa, scratch.target_3di)` without cloning or reallocating.
#[must_use]
pub fn align_joint_1d_3di_scratch_targets(
    query_aa: &[Residue],
    query_3di: &[State3Di],
    w_1d: i32,
    w_3di: i32,
    scratch: &mut AlignerScratch,
) -> Joint3DiAlignment {
    let target_aa = core::mem::take(&mut scratch.target_aa);
    let target_3di = core::mem::take(&mut scratch.target_3di);
    let res = align_joint_1d_3di_into_scratch(
        query_aa,
        query_3di,
        &target_aa,
        &target_3di,
        w_1d,
        w_3di,
        scratch,
    );
    scratch.target_aa = target_aa;
    scratch.target_3di = target_3di;
    res
}

/// Result of joint $1\text{D}\ (\text{BLOSUM62}) + 3\text{Di}\ (\text{Foldseek } 21\times 21)$ affine-gap alignment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Joint3DiAlignment {
    pub score: i32,
    pub pct_id_1d: u8,
    pub pct_id_3di: u8,
    pub cov_query: u8,
    pub cov_target: u8,
    pub query_start: u16,
    pub query_end: u16,
    pub target_start: u16,
    pub target_end: u16,
    pub cigar: String,
    /// 0-based `(query_idx, target_idx)` paired residue indices across all aligned (`MatchOrSub`) columns,
    /// ready for Stage 3 Kabsch `TM-score` and `lDDT` evaluation.
    pub aligned_pairs: Vec<(u16, u16)>,
}

/// Aligns `(query_aa, query_3di)` against `(target_aa, target_3di)` using a dual-modal substitution score
/// `S_joint(i, j) = w_1d * BLOSUM62(q_i, t_j) + w_3di * MAT3DI(s_q[i], s_t[j])`
/// inside reusable [`AlignerScratch`] buffers.
#[must_use]
pub fn align_joint_1d_3di_into_scratch(
    query_aa: &[Residue],
    query_3di: &[State3Di],
    target_aa: &[Residue],
    target_3di: &[State3Di],
    w_1d: i32,
    w_3di: i32,
    scratch: &mut AlignerScratch,
) -> Joint3DiAlignment {
    let query_len = query_3di.len().min(usize::from(u16::MAX));
    let target_len = target_3di.len().min(usize::from(u16::MAX));
    if query_len == 0 || target_len == 0 {
        return Joint3DiAlignment {
            score: 0,
            pct_id_1d: 0,
            pct_id_3di: 0,
            cov_query: 0,
            cov_target: 0,
            query_start: 0,
            query_end: 0,
            target_start: 0,
            target_end: 0,
            cigar: String::new(),
            aligned_pairs: Vec::new(),
        };
    }

    let use_1d = w_1d != 0 && query_aa.len() >= query_len && target_aa.len() >= target_len;
    let stride = target_len + 1;
    let trace_len = (query_len + 1) * stride;

    let score = fill_joint_1d_3di_dp_trace(
        query_aa, query_3di, target_aa, target_3di, query_len, target_len, use_1d, w_1d, w_3di,
        scratch,
    );

    let (aligned_pairs, cigar) =
        traceback_joint_1d_3di(&scratch.trace[..trace_len], query_len, target_len, stride);

    let aligned_cols = aligned_pairs.len();
    let mut matches_1d = 0usize;
    let mut matches_3di = 0usize;
    let mut comparable_3di_cols = 0usize;
    for &(q_p, t_p) in &aligned_pairs {
        let q_u = usize::from(q_p);
        let t_u = usize::from(t_p);
        let q_s = query_3di[q_u];
        let t_s = target_3di[t_u];
        if q_s != State3Di::Unknown || t_s != State3Di::Unknown {
            comparable_3di_cols += 1;
            if q_s == t_s {
                matches_3di += 1;
            }
        }
        if use_1d && query_aa[q_u] == target_aa[t_u] {
            matches_1d += 1;
        }
    }

    let raw_pct_1d = if use_1d {
        (matches_1d * 100)
            .checked_div(aligned_cols)
            .map_or(0, |v| u8::try_from(v.min(100)).unwrap_or(100))
    } else {
        0
    };
    let pct_id_3di = if w_3di > 0 && comparable_3di_cols > 0 {
        (matches_3di * 100)
            .checked_div(comparable_3di_cols)
            .map_or(0, |v| u8::try_from(v.min(100)).unwrap_or(100))
    } else {
        raw_pct_1d
    };
    let pct_id_1d = if use_1d { raw_pct_1d } else { pct_id_3di };
    let cov_query = (aligned_cols * 100)
        .checked_div(query_len)
        .map_or(0, |v| u8::try_from(v.min(100)).unwrap_or(100));
    let cov_target = (aligned_cols * 100)
        .checked_div(target_len)
        .map_or(0, |v| u8::try_from(v.min(100)).unwrap_or(100));

    let (query_start, query_end, target_start, target_end) =
        if let (Some(&(fq, ft)), Some(&(lq, lt))) = (aligned_pairs.first(), aligned_pairs.last()) {
            (
                fq.saturating_add(1),
                lq.saturating_add(1),
                ft.saturating_add(1),
                lt.saturating_add(1),
            )
        } else {
            (0, 0, 0, 0)
        };

    Joint3DiAlignment {
        score,
        pct_id_1d,
        pct_id_3di,
        cov_query,
        cov_target,
        query_start,
        query_end,
        target_start,
        target_end,
        cigar,
        aligned_pairs,
    }
}

#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "Internal Gotoh forward DP pass parameterized over bounded query/target slices and scratch workspace"
)]
fn fill_joint_1d_3di_dp_trace(
    query_aa: &[Residue],
    query_3di: &[State3Di],
    target_aa: &[Residue],
    target_3di: &[State3Di],
    query_len: usize,
    target_len: usize,
    use_1d: bool,
    w_1d: i32,
    w_3di: i32,
    scratch: &mut AlignerScratch,
) -> i32 {
    let stride = target_len + 1;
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
    let free_query_overhang = query_len > target_len;

    init_trace_first_row(h_row, trace, target_len, free_query_overhang);

    for q_idx in 1..=query_len {
        let is_last_q = q_idx == query_len;
        let scores_3di_q = &FOLDSEEK_3DI_SCORES[query_3di[q_idx - 1].as_usize()];
        let scores_1d_q = use_1d.then(|| &BLOSUM62_SCORES[query_aa[q_idx - 1].as_usize()]);

        let mut scores_3di_lut = [0i32; 21];
        for (st_idx, slot) in scores_3di_lut.iter_mut().enumerate() {
            *slot = i32::from(scores_3di_q[st_idx]) * w_3di;
        }
        let scores_1d_lut = scores_1d_q.map(|s1d| {
            let mut lut = [0i32; Residue::COUNT];
            for (aa_idx, slot) in lut.iter_mut().enumerate() {
                *slot = i32::from(s1d[aa_idx]) * w_1d;
            }
            lut
        });

        let prev_h_diag = h_row[0];
        h_row[0] = if free_query_overhang {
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

        step_joint_trace_row(
            target_aa,
            target_3di,
            target_len,
            &scores_3di_lut,
            scores_1d_lut.as_ref(),
            is_last_q,
            free_query_overhang,
            prev_h_diag,
            h_row,
            f_row,
            row_trace,
        );
    }

    h_row[target_len]
}

#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "Inlined single-cell Gotoh trace update shared by 1D+3Di and 3Di-only row loops"
)]
fn step_joint_trace_cell(
    sub_score: i32,
    f_open: i32,
    f_ext: i32,
    e_open: i32,
    prev_h_diag: &mut i32,
    e_val: &mut i32,
    h_left: &mut i32,
    h_slot: &mut i32,
    f_slot: &mut i32,
    t_slot: &mut u8,
) {
    let h_up = *h_slot;
    let f_from_m = h_up + f_open;
    let f_from_f = *f_slot + f_ext;
    let ext_f = f_from_f >= f_from_m;
    let f_curr = f_from_f.max(f_from_m);
    *f_slot = f_curr;

    let e_from_m = *h_left + e_open;
    let e_from_e = *e_val + GAP_EXTEND;
    let ext_e = e_from_e >= e_from_m;
    let e_curr = e_from_e.max(e_from_m);
    *e_val = e_curr;

    let diag = *prev_h_diag + sub_score;
    *prev_h_diag = h_up;

    let best_gap = f_curr.max(e_curr);
    let h_curr = diag.max(best_gap);
    *h_slot = h_curr;
    *h_left = h_curr;

    *t_slot = pack_trace_byte(diag, best_gap, f_curr, e_curr, ext_e, ext_f);
}

#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "Hot-path joint 1D+3Di DP trace row kernel operates directly on borrowed scratch slices"
)]
fn step_joint_trace_row(
    target_aa: &[Residue],
    target_3di: &[State3Di],
    target_len: usize,
    scores_3di_lut: &[i32; 21],
    scores_1d_lut: Option<&[i32; Residue::COUNT]>,
    is_last_q: bool,
    free_query_overhang: bool,
    mut prev_h_diag: i32,
    h_row: &mut [i32],
    f_row: &mut [i32],
    row_trace: &mut [u8],
) {
    let inner_len = target_len.saturating_sub(1);
    let e_open = if is_last_q && !free_query_overhang {
        GAP_EXTEND
    } else {
        GAP_OPEN
    };
    let mut e_val = NEG_INF;
    let mut h_left = h_row[0];

    if let Some(s1d_lut) = scores_1d_lut {
        for ((((&t_st, &t_aa), h_slot), f_slot), t_slot) in target_3di[..inner_len]
            .iter()
            .zip(&target_aa[..inner_len])
            .zip(&mut h_row[1..=inner_len])
            .zip(&mut f_row[1..=inner_len])
            .zip(&mut row_trace[1..=inner_len])
        {
            let sub_score = scores_3di_lut[t_st.as_usize()] + s1d_lut[t_aa.as_usize()];
            step_joint_trace_cell(
                sub_score,
                GAP_OPEN,
                GAP_EXTEND,
                e_open,
                &mut prev_h_diag,
                &mut e_val,
                &mut h_left,
                h_slot,
                f_slot,
                t_slot,
            );
        }
    } else {
        for (((&t_st, h_slot), f_slot), t_slot) in target_3di[..inner_len]
            .iter()
            .zip(&mut h_row[1..=inner_len])
            .zip(&mut f_row[1..=inner_len])
            .zip(&mut row_trace[1..=inner_len])
        {
            let sub_score = scores_3di_lut[t_st.as_usize()];
            step_joint_trace_cell(
                sub_score,
                GAP_OPEN,
                GAP_EXTEND,
                e_open,
                &mut prev_h_diag,
                &mut e_val,
                &mut h_left,
                h_slot,
                f_slot,
                t_slot,
            );
        }
    }

    let t_idx = target_len;
    let mut sub_score = scores_3di_lut[target_3di[t_idx - 1].as_usize()];
    if let Some(s1d_lut) = scores_1d_lut {
        sub_score += s1d_lut[target_aa[t_idx - 1].as_usize()];
    }
    let (f_open_last, f_ext_last) = if free_query_overhang {
        (0, 0)
    } else {
        (GAP_EXTEND, GAP_EXTEND)
    };
    step_joint_trace_cell(
        sub_score,
        f_open_last,
        f_ext_last,
        e_open,
        &mut prev_h_diag,
        &mut e_val,
        &mut h_left,
        &mut h_row[t_idx],
        &mut f_row[t_idx],
        &mut row_trace[t_idx],
    );
}

#[inline]
fn traceback_joint_1d_3di(
    trace: &[u8],
    query_len: usize,
    target_len: usize,
    stride: usize,
) -> (Vec<(u16, u16)>, String) {
    let mut i = query_len;
    let mut j = target_len;
    let mut state = DpTraceState::MatchOrSub;
    let mut aligned_pairs = Vec::with_capacity(query_len.min(target_len));
    let mut ops_rev: Vec<char> = Vec::with_capacity(query_len + target_len);

    while i > 0 || j > 0 {
        if i == 0 {
            j -= 1;
            ops_rev.push('I');
            continue;
        }
        if j == 0 {
            i -= 1;
            ops_rev.push('D');
            continue;
        }
        let t = trace[i * stride + j];
        match state {
            DpTraceState::MatchOrSub => match t & TRACE_PREDECESSOR_MASK {
                TRACE_PRED_MATCH_OR_SUB => {
                    i -= 1;
                    j -= 1;
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "query_len and target_len are capped at u16::MAX, so i and j fit in u16"
                    )]
                    aligned_pairs.push((i as u16, j as u16));
                    ops_rev.push('M');
                }
                TRACE_PRED_DELETE_FROM_QUERY => state = DpTraceState::DeleteFromQuery,
                _ => state = DpTraceState::InsertInCentroid,
            },
            DpTraceState::DeleteFromQuery => {
                let stay_f = (t & TRACE_EXTEND_F) != 0;
                i -= 1;
                ops_rev.push('D');
                if !stay_f {
                    state = DpTraceState::MatchOrSub;
                }
            }
            DpTraceState::InsertInCentroid => {
                let stay_e = (t & TRACE_EXTEND_E) != 0;
                j -= 1;
                ops_rev.push('I');
                if !stay_e {
                    state = DpTraceState::MatchOrSub;
                }
            }
        }
    }

    aligned_pairs.reverse();

    let mut cigar = String::new();
    let mut pending_op: Option<(char, u32)> = None;
    for &op_c in ops_rev.iter().rev() {
        if let Some((prev_c, prev_n)) = &mut pending_op {
            if *prev_c == op_c {
                *prev_n = prev_n.saturating_add(1);
                continue;
            }
            let _ = write!(cigar, "{prev_n}{prev_c}");
        }
        pending_op = Some((op_c, 1));
    }
    if let Some((prev_c, prev_n)) = pending_op {
        let _ = write!(cigar, "{prev_n}{prev_c}");
    }

    (aligned_pairs, cigar)
}
