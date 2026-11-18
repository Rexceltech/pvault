//! Joint $1\text{D}\ (\text{BLOSUM62}) + 3\text{Di}\ (\text{Foldseek } 21\times 21)$ Gotoh Affine-Gap Aligner
//! (`pvault_core::search::align_dp::joint_3di_dp`).

use super::{
    AlignerScratch, DpTraceState, GAP_EXTEND, GAP_OPEN, LocalCigarAlignment, NEG_INF, OverhangMode,
    TRACE_EXTEND_E, TRACE_EXTEND_F, TRACE_PRED_DELETE_FROM_QUERY, TRACE_PRED_INSERT_IN_CENTROID,
    TRACE_PRED_MATCH_OR_SUB, TRACE_PREDECESSOR_MASK, TraceRowState, pack_trace_byte,
};
use crate::blosum::{BLOSUM62_SCORES, FOLDSEEK_3DI_SCORES};
use crate::types::{Construct, ModelAtom, Residue, Span1, State3Di};
use core::fmt::Write as _;
use core::num::NonZeroU32;

/// Signed Gotoh alignment score returned by [`score_joint_1d_3di_into_scratch`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct JointDpScore(pub i32);

/// Dual-modal weighting and $21 \times 21$ 3Di log-odds matrix parameters for joint 1D+3Di DP.
#[derive(Copy, Clone, Debug)]
pub struct JointScoringWeights<'a> {
    pub w_1d: i32,
    pub w_3di: i32,
    pub scores_3di: &'a [[i8; 21]; 21],
}

impl JointScoringWeights<'_> {
    #[inline]
    const fn weight_sum(self) -> i32 {
        let sum = self.w_1d.saturating_add(self.w_3di);
        if sum > 1 { sum } else { 1 }
    }
}

/// Bounded target sequence slices (`0..len`) for a joint 1D+3Di DP evaluation.
#[derive(Copy, Clone)]
struct JointTargetSlice<'a> {
    aa: &'a [Residue],
    states_3di: &'a [State3Di],
    len: usize,
}

/// Pre-scaled row substitution lookup tables, scaled affine gap penalties, and terminal overhang flags for a joint 1D+3Di DP row.
struct JointRowScoringLut {
    scores_3di_lut: [i32; 21],
    scores_1d_lut: Option<[i32; Residue::COUNT]>,
    gap_open: i32,
    gap_extend: i32,
    is_last_q: bool,
    overhang: OverhangMode,
}

impl JointRowScoringLut {
    #[inline]
    fn new(
        q_aa: Option<Residue>,
        q_3di: State3Di,
        weights: JointScoringWeights<'_>,
        is_last_q: bool,
        overhang: OverhangMode,
    ) -> Self {
        let weight_sum = weights.weight_sum();
        let gap_open = GAP_OPEN * weight_sum;
        let gap_extend = GAP_EXTEND * weight_sum;
        let scores_3di_q = &weights.scores_3di[q_3di.as_usize()];
        let mut scores_3di_lut = [0i32; 21];
        for (st_idx, slot) in scores_3di_lut.iter_mut().enumerate() {
            *slot = i32::from(scores_3di_q[st_idx]) * weights.w_3di;
        }
        let scores_1d_lut = q_aa.map(|aa| {
            let s1d = &BLOSUM62_SCORES[aa.as_usize()];
            let mut lut = [0i32; Residue::COUNT];
            for (aa_idx, slot) in lut.iter_mut().enumerate() {
                *slot = i32::from(s1d[aa_idx]) * weights.w_1d;
            }
            lut
        });
        Self {
            scores_3di_lut,
            scores_1d_lut,
            gap_open,
            gap_extend,
            is_last_q,
            overhang,
        }
    }
}

/// Register-resident horizontal Gotoh DP carry state across columns of a single row.
#[derive(Copy, Clone)]
struct GotohRowCarry {
    prev_h_diag: i32,
    e_val: i32,
    h_left: i32,
}

/// Gap open/extend penalties active at a specific Gotoh DP cell.
#[derive(Copy, Clone)]
struct GotohCellGapParams {
    f_open: i32,
    f_ext: i32,
    e_open: i32,
    e_ext: i32,
}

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
        JointScoringWeights {
            w_1d,
            w_3di,
            scores_3di: &FOLDSEEK_3DI_SCORES,
        },
        scratch,
    )
}

/// Computes the exact signed semi-global/global Gotoh alignment score using an explicit
/// $21 \times 21$ `scores_3di` log-odds matrix.
#[must_use]
pub fn score_joint_1d_3di_with_scores_into_scratch(
    query_aa: &[Residue],
    query_3di: &[State3Di],
    target_aa: &[Residue],
    target_3di: &[State3Di],
    weights: JointScoringWeights<'_>,
    scratch: &mut AlignerScratch,
) -> Option<JointDpScore> {
    let query_len = query_3di.len().min(usize::from(u16::MAX));
    let target_len = target_3di.len().min(usize::from(u16::MAX));
    if query_len == 0 || target_len == 0 {
        return None;
    }

    let use_1d = weights.w_1d != 0 && query_aa.len() >= query_len && target_aa.len() >= target_len;
    let stride = target_len + 1;

    scratch.h_row.clear();
    scratch.h_row.resize(stride, NEG_INF);
    scratch.f_row.clear();
    scratch.f_row.resize(stride, NEG_INF);

    let h_row = &mut scratch.h_row[..stride];
    let f_row = &mut scratch.f_row[..stride];
    let overhang = OverhangMode::for_lengths(query_len, target_len);
    let target = JointTargetSlice {
        aa: target_aa,
        states_3di: target_3di,
        len: target_len,
    };

    let weight_sum = weights.weight_sum();
    let gap_open = GAP_OPEN * weight_sum;
    let gap_extend = GAP_EXTEND * weight_sum;

    if overhang.free_target_overhang() {
        h_row[..=target_len].fill(0);
    } else {
        h_row[0] = 0;
        for (t_idx, h_slot) in h_row.iter_mut().enumerate().skip(1) {
            let t_i32 = i32::try_from(t_idx).unwrap_or(i32::MAX);
            *h_slot = if overhang.free_query_overhang() {
                gap_open + (t_i32 - 1) * gap_extend
            } else {
                t_i32 * gap_extend
            };
        }
    }

    for q_idx in 1..=query_len {
        let is_last_q = q_idx == query_len;
        let row_lut = JointRowScoringLut::new(
            use_1d.then(|| query_aa[q_idx - 1]),
            query_3di[q_idx - 1],
            weights,
            is_last_q,
            overhang,
        );

        let prev_h_diag = h_row[0];
        h_row[0] = if overhang.free_query_overhang() {
            0
        } else {
            i32::try_from(q_idx).unwrap_or(i32::MAX) * gap_extend
        };
        f_row[0] = NEG_INF;

        step_joint_score_row(target, &row_lut, prev_h_diag, h_row, f_row);
    }

    Some(JointDpScore(h_row[target_len]))
}

#[inline]
fn step_joint_score_row(
    target: JointTargetSlice<'_>,
    lut: &JointRowScoringLut,
    prev_h_diag: i32,
    h_row: &mut [i32],
    f_row: &mut [i32],
) {
    if lut.gap_open == GAP_OPEN * 3 && lut.gap_extend == GAP_EXTEND * 3 {
        step_joint_score_row_impl::<3>(target, lut, prev_h_diag, h_row, f_row);
    } else if lut.gap_open == GAP_OPEN && lut.gap_extend == GAP_EXTEND {
        step_joint_score_row_impl::<1>(target, lut, prev_h_diag, h_row, f_row);
    } else {
        step_joint_score_row_impl::<0>(target, lut, prev_h_diag, h_row, f_row);
    }
}

#[inline]
fn step_joint_score_row_impl<const W: i32>(
    target: JointTargetSlice<'_>,
    lut: &JointRowScoringLut,
    mut prev_h_diag: i32,
    h_row: &mut [i32],
    f_row: &mut [i32],
) {
    let target_len = target.len;
    let gap_open = if W > 0 { GAP_OPEN * W } else { lut.gap_open };
    let gap_extend = if W > 0 {
        GAP_EXTEND * W
    } else {
        lut.gap_extend
    };
    let (e_open, e_ext) = if lut.is_last_q {
        if lut.overhang.free_target_overhang() {
            (0, 0)
        } else if lut.overhang.free_query_overhang() {
            (gap_open, gap_extend)
        } else {
            (gap_extend, gap_extend)
        }
    } else {
        (gap_open, gap_extend)
    };

    let mut e_val = NEG_INF;
    let mut h_left = h_row[0];
    let inner_len = target_len.saturating_sub(1);
    assert!(
        h_row.len() > target_len
            && f_row.len() > target_len
            && target.states_3di.len() >= target_len
    );

    if let Some(s1d_lut) = &lut.scores_1d_lut {
        assert!(target.aa.len() >= target_len);
        for c_idx in 0..inner_len {
            let col = c_idx + 1;
            let sub_score = lut.scores_3di_lut[target.states_3di[c_idx].as_usize()]
                + s1d_lut[target.aa[c_idx].as_usize()];
            let h_up = h_row[col];
            let f_curr = (f_row[col] + gap_extend).max(h_up + gap_open);
            f_row[col] = f_curr;

            let e_curr = (e_val + e_ext).max(h_left + e_open);
            e_val = e_curr;

            let diag = prev_h_diag + sub_score;
            prev_h_diag = h_up;

            let h_curr = diag.max(f_curr).max(e_curr);
            h_row[col] = h_curr;
            h_left = h_curr;
        }
    } else {
        for (c_idx, &t_st) in target.states_3di[..inner_len].iter().enumerate() {
            let col = c_idx + 1;
            let sub_score = lut.scores_3di_lut[t_st.as_usize()];
            let h_up = h_row[col];
            let f_curr = (f_row[col] + gap_extend).max(h_up + gap_open);
            f_row[col] = f_curr;

            let e_curr = (e_val + e_ext).max(h_left + e_open);
            e_val = e_curr;

            let diag = prev_h_diag + sub_score;
            prev_h_diag = h_up;

            let h_curr = diag.max(f_curr).max(e_curr);
            h_row[col] = h_curr;
            h_left = h_curr;
        }
    }

    let t_idx = target_len;
    let mut sub_score = lut.scores_3di_lut[target.states_3di[t_idx - 1].as_usize()];
    if let Some(s1d_lut) = &lut.scores_1d_lut {
        sub_score += s1d_lut[target.aa[t_idx - 1].as_usize()];
    }
    let (f_open_last, f_ext_last) = if lut.overhang.free_query_overhang() {
        (0, 0)
    } else {
        (gap_extend, gap_extend)
    };
    let f_curr = (f_row[t_idx] + f_ext_last).max(h_row[t_idx] + f_open_last);
    f_row[t_idx] = f_curr;

    let e_curr = (e_val + e_ext).max(h_left + e_open);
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
    /// Overhang-clipped MMseqs2-polarity alignment (`None` iff `aligned_pairs.is_empty()`).
    pub alignment: Option<LocalCigarAlignment<Construct, ModelAtom>>,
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
            alignment: None,
            aligned_pairs: Vec::new(),
        };
    }

    let use_1d = w_1d != 0 && query_aa.len() >= query_len && target_aa.len() >= target_len;
    let stride = target_len + 1;
    let trace_len = (query_len + 1) * stride;
    let target = JointTargetSlice {
        aa: target_aa,
        states_3di: target_3di,
        len: target_len,
    };
    let weights = JointScoringWeights {
        w_1d,
        w_3di,
        scores_3di: &FOLDSEEK_3DI_SCORES,
    };

    let score = fill_joint_1d_3di_dp_trace(
        query_aa, query_3di, query_len, target, use_1d, weights, scratch,
    );

    let (aligned_pairs, clipped_cigar) =
        traceback_joint_1d_3di(&scratch.trace[..trace_len], query_len, target_len, stride);

    let aligned_cols = aligned_pairs.len();
    let has_1d_seqs = query_aa.len() >= query_len && target_aa.len() >= target_len;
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
        if has_1d_seqs && query_aa[q_u] == target_aa[t_u] {
            matches_1d += 1;
        }
    }

    let raw_pct_1d = if has_1d_seqs {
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
    let pct_id_1d = if use_1d || has_1d_seqs {
        raw_pct_1d
    } else {
        pct_id_3di
    };
    let cov_query = (aligned_cols * 100)
        .checked_div(query_len)
        .map_or(0, |v| u8::try_from(v.min(100)).unwrap_or(100));
    let cov_target = (aligned_cols * 100)
        .checked_div(target_len)
        .map_or(0, |v| u8::try_from(v.min(100)).unwrap_or(100));

    let alignment = build_joint_local_cigar_alignment(
        &aligned_pairs,
        clipped_cigar,
        matches_1d,
        aligned_cols.saturating_sub(matches_1d),
    );

    Joint3DiAlignment {
        score,
        pct_id_1d,
        pct_id_3di,
        cov_query,
        cov_target,
        alignment,
        aligned_pairs,
    }
}

struct ClippedCigarSummary {
    cigar: String,
    aln_len: u32,
    gap_opens: u16,
}

#[inline]
fn build_joint_local_cigar_alignment(
    aligned_pairs: &[(u16, u16)],
    clipped: Option<ClippedCigarSummary>,
    matches_1d: usize,
    mismatches_1d: usize,
) -> Option<LocalCigarAlignment<Construct, ModelAtom>> {
    let (&(fq, ft), &(lq, lt)) = (aligned_pairs.first()?, aligned_pairs.last()?);
    let summary = clipped?;
    Some(LocalCigarAlignment {
        query_span: Span1::from_raw_1based(fq.checked_add(1)?, lq.checked_add(1)?)?,
        target_span: Span1::from_raw_1based(ft.checked_add(1)?, lt.checked_add(1)?)?,
        aln_len: NonZeroU32::new(summary.aln_len)?,
        matches_1d: u16::try_from(matches_1d).unwrap_or(u16::MAX),
        mismatches_1d: u16::try_from(mismatches_1d).unwrap_or(u16::MAX),
        gap_opens: summary.gap_opens,
        cigar: summary.cigar,
    })
}

#[inline]
fn fill_joint_1d_3di_dp_trace(
    query_aa: &[Residue],
    query_3di: &[State3Di],
    query_len: usize,
    target: JointTargetSlice<'_>,
    use_1d: bool,
    weights: JointScoringWeights<'_>,
    scratch: &mut AlignerScratch,
) -> i32 {
    let target_len = target.len;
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
    let overhang = OverhangMode::for_lengths(query_len, target_len);
    let weight_sum = weights.weight_sum();
    let gap_open = GAP_OPEN * weight_sum;
    let gap_extend = GAP_EXTEND * weight_sum;

    init_joint_trace_first_row(h_row, trace, target_len, overhang, gap_open, gap_extend);

    for q_idx in 1..=query_len {
        let is_last_q = q_idx == query_len;
        let row_lut = JointRowScoringLut::new(
            use_1d.then(|| query_aa[q_idx - 1]),
            query_3di[q_idx - 1],
            weights,
            is_last_q,
            overhang,
        );

        let prev_h_diag = h_row[0];
        h_row[0] = if overhang.free_query_overhang() {
            0
        } else {
            i32::try_from(q_idx).unwrap_or(i32::MAX) * gap_extend
        };
        f_row[0] = NEG_INF;
        let row_trace = &mut trace[q_idx * stride..(q_idx + 1) * stride];
        row_trace[0] = if q_idx > 1 {
            TRACE_PRED_DELETE_FROM_QUERY | TRACE_EXTEND_F
        } else {
            TRACE_PRED_DELETE_FROM_QUERY
        };

        let mut row_state = TraceRowState {
            prev_h_diag,
            h_row,
            f_row,
            row_trace,
        };
        step_joint_trace_row(target, &row_lut, &mut row_state);
    }

    h_row[target_len]
}

#[inline]
fn init_joint_trace_first_row(
    h_row: &mut [i32],
    trace: &mut [u8],
    target_len: usize,
    overhang: OverhangMode,
    gap_open: i32,
    gap_extend: i32,
) {
    h_row[0] = 0;
    trace[0] = 0;
    for c_idx in 1..=target_len {
        let c_i32 = i32::try_from(c_idx).unwrap_or(i32::MAX);
        h_row[c_idx] = if overhang.free_target_overhang() {
            0
        } else if overhang.free_query_overhang() {
            gap_open + (c_i32 - 1) * gap_extend
        } else {
            c_i32 * gap_extend
        };
        trace[c_idx] = if c_idx > 1 {
            TRACE_PRED_INSERT_IN_CENTROID | TRACE_EXTEND_E
        } else {
            TRACE_PRED_INSERT_IN_CENTROID
        };
    }
}

#[inline]
fn step_joint_trace_cell(
    sub_score: i32,
    gaps: GotohCellGapParams,
    carry: GotohRowCarry,
    h_slot: &mut i32,
    f_slot: &mut i32,
    t_slot: &mut u8,
) -> GotohRowCarry {
    let h_up = *h_slot;
    let f_from_m = h_up + gaps.f_open;
    let f_from_f = *f_slot + gaps.f_ext;
    let ext_f = f_from_f >= f_from_m;
    let f_curr = f_from_f.max(f_from_m);
    *f_slot = f_curr;

    let e_from_m = carry.h_left + gaps.e_open;
    let e_from_e = carry.e_val + gaps.e_ext;
    let ext_e = e_from_e >= e_from_m;
    let e_curr = e_from_e.max(e_from_m);

    let diag = carry.prev_h_diag + sub_score;
    let best_gap = f_curr.max(e_curr);
    let h_curr = diag.max(best_gap);
    *h_slot = h_curr;

    *t_slot = pack_trace_byte(diag, best_gap, f_curr, e_curr, ext_e, ext_f);

    GotohRowCarry {
        prev_h_diag: h_up,
        e_val: e_curr,
        h_left: h_curr,
    }
}

#[inline]
fn step_joint_trace_row(
    target: JointTargetSlice<'_>,
    lut: &JointRowScoringLut,
    state: &mut TraceRowState<'_>,
) {
    if lut.gap_open == GAP_OPEN * 3 && lut.gap_extend == GAP_EXTEND * 3 {
        step_joint_trace_row_impl::<3>(target, lut, state);
    } else if lut.gap_open == GAP_OPEN && lut.gap_extend == GAP_EXTEND {
        step_joint_trace_row_impl::<1>(target, lut, state);
    } else {
        step_joint_trace_row_impl::<0>(target, lut, state);
    }
}

#[inline]
fn step_joint_trace_row_impl<const W: i32>(
    target: JointTargetSlice<'_>,
    lut: &JointRowScoringLut,
    state: &mut TraceRowState<'_>,
) {
    let target_len = target.len;
    let inner_len = target_len.saturating_sub(1);
    let gap_open = if W > 0 { GAP_OPEN * W } else { lut.gap_open };
    let gap_extend = if W > 0 {
        GAP_EXTEND * W
    } else {
        lut.gap_extend
    };
    let (e_open, e_ext) = if lut.is_last_q {
        if lut.overhang.free_target_overhang() {
            (0, 0)
        } else if lut.overhang.free_query_overhang() {
            (gap_open, gap_extend)
        } else {
            (gap_extend, gap_extend)
        }
    } else {
        (gap_open, gap_extend)
    };
    let inner_gaps = GotohCellGapParams {
        f_open: gap_open,
        f_ext: gap_extend,
        e_open,
        e_ext,
    };
    let mut carry = GotohRowCarry {
        prev_h_diag: state.prev_h_diag,
        e_val: NEG_INF,
        h_left: state.h_row[0],
    };

    if let Some(s1d_lut) = &lut.scores_1d_lut {
        for ((((&t_st, &t_aa), h_slot), f_slot), t_slot) in target.states_3di[..inner_len]
            .iter()
            .zip(&target.aa[..inner_len])
            .zip(&mut state.h_row[1..=inner_len])
            .zip(&mut state.f_row[1..=inner_len])
            .zip(&mut state.row_trace[1..=inner_len])
        {
            let sub_score = lut.scores_3di_lut[t_st.as_usize()] + s1d_lut[t_aa.as_usize()];
            carry = step_joint_trace_cell(sub_score, inner_gaps, carry, h_slot, f_slot, t_slot);
        }
    } else {
        for (((&t_st, h_slot), f_slot), t_slot) in target.states_3di[..inner_len]
            .iter()
            .zip(&mut state.h_row[1..=inner_len])
            .zip(&mut state.f_row[1..=inner_len])
            .zip(&mut state.row_trace[1..=inner_len])
        {
            let sub_score = lut.scores_3di_lut[t_st.as_usize()];
            carry = step_joint_trace_cell(sub_score, inner_gaps, carry, h_slot, f_slot, t_slot);
        }
    }

    let t_idx = target_len;
    let mut sub_score = lut.scores_3di_lut[target.states_3di[t_idx - 1].as_usize()];
    if let Some(s1d_lut) = &lut.scores_1d_lut {
        sub_score += s1d_lut[target.aa[t_idx - 1].as_usize()];
    }
    let (f_open_last, f_ext_last) = if lut.overhang.free_query_overhang() {
        (0, 0)
    } else {
        (gap_extend, gap_extend)
    };
    let last_gaps = GotohCellGapParams {
        f_open: f_open_last,
        f_ext: f_ext_last,
        e_open,
        e_ext,
    };
    let _ = step_joint_trace_cell(
        sub_score,
        last_gaps,
        carry,
        &mut state.h_row[t_idx],
        &mut state.f_row[t_idx],
        &mut state.row_trace[t_idx],
    );
}

#[inline]
fn traceback_joint_1d_3di(
    trace: &[u8],
    query_len: usize,
    target_len: usize,
    stride: usize,
) -> (Vec<(u16, u16)>, Option<ClippedCigarSummary>) {
    let mut i = query_len;
    let mut j = target_len;
    let mut state = DpTraceState::MatchOrSub;
    let mut aligned_pairs = Vec::with_capacity(query_len.min(target_len));
    let mut runs_rev: Vec<(char, u32)> = Vec::with_capacity(32);

    let mut push_run_rev = |op_c: char| {
        if let Some((prev_c, prev_n)) = runs_rev.last_mut()
            && *prev_c == op_c
        {
            *prev_n = prev_n.saturating_add(1);
            return;
        }
        runs_rev.push((op_c, 1));
    };

    while i > 0 || j > 0 {
        if i == 0 {
            j -= 1;
            // Consumes target residue while query is at 0 => MMseqs2 'D'.
            push_run_rev('D');
            continue;
        }
        if j == 0 {
            i -= 1;
            // Consumes query residue while target is at 0 => MMseqs2 'I'.
            push_run_rev('I');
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
                    push_run_rev('M');
                }
                TRACE_PRED_DELETE_FROM_QUERY => state = DpTraceState::DeleteFromQuery,
                _ => state = DpTraceState::InsertInCentroid,
            },
            DpTraceState::DeleteFromQuery => {
                let stay_f = (t & TRACE_EXTEND_F) != 0;
                i -= 1;
                // Consumes query residue without advancing target => MMseqs2 'I'.
                push_run_rev('I');
                if !stay_f {
                    state = DpTraceState::MatchOrSub;
                }
            }
            DpTraceState::InsertInCentroid => {
                let stay_e = (t & TRACE_EXTEND_E) != 0;
                j -= 1;
                // Consumes target residue without advancing query => MMseqs2 'D'.
                push_run_rev('D');
                if !stay_e {
                    state = DpTraceState::MatchOrSub;
                }
            }
        }
    }

    aligned_pairs.reverse();
    runs_rev.reverse();

    let Some(first_m) = runs_rev.iter().position(|&(c, _)| c == 'M') else {
        return (aligned_pairs, None);
    };
    let Some(last_m) = runs_rev.iter().rposition(|&(c, _)| c == 'M') else {
        return (aligned_pairs, None);
    };
    let clipped_runs = &runs_rev[first_m..=last_m];
    let mut cigar = String::with_capacity(clipped_runs.len() * 4);
    let mut aln_len = 0u32;
    let mut gap_opens = 0u16;
    for &(op_c, count) in clipped_runs {
        aln_len = aln_len.saturating_add(count);
        if matches!(op_c, 'I' | 'D') {
            gap_opens = gap_opens.saturating_add(1);
        }
        let _ = write!(cigar, "{count}{op_c}");
    }

    (
        aligned_pairs,
        Some(ClippedCigarSummary {
            cigar,
            aln_len,
            gap_opens,
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::{
        AlignerScratch, JointDpScore, align_joint_1d_3di_into_scratch,
        score_joint_1d_3di_into_scratch,
    };
    use crate::types::{Residue, State3Di};

    #[test]
    fn scaling_joint_1d_3di_weights_scales_score_proportionally_and_preserves_alignment_path() {
        // Query and target with an internal 3-residue deletion and 2-residue insertion so gap open/extend are active
        let q_aa: Vec<Residue> = "MKWVTFISLLFLFSSAYSRGVFRRDAEHK"
            .bytes()
            .filter_map(Residue::from_ascii)
            .collect();
        let t_aa: Vec<Residue> = "MKWVTFISLLFSSAYGGSRGVFRRDAEHK"
            .bytes()
            .filter_map(Residue::from_ascii)
            .collect();
        let q_3di: Vec<State3Di> = (0..q_aa.len())
            .map(|i| State3Di::from_u8(u8::try_from(i % 20).expect("fits")).expect("valid 3Di"))
            .collect();
        let t_3di: Vec<State3Di> = (0..t_aa.len())
            .map(|i| {
                State3Di::from_u8(u8::try_from((i + 1) % 20).expect("fits")).expect("valid 3Di")
            })
            .collect();

        let mut scratch = AlignerScratch::new();
        let aln_1_0 =
            align_joint_1d_3di_into_scratch(&q_aa, &q_3di, &t_aa, &t_3di, 1, 0, &mut scratch);
        let aln_2_0 =
            align_joint_1d_3di_into_scratch(&q_aa, &q_3di, &t_aa, &t_3di, 2, 0, &mut scratch);
        let sc_1_0 =
            score_joint_1d_3di_into_scratch(&q_aa, &q_3di, &t_aa, &t_3di, 1, 0, &mut scratch);
        let sc_2_0 =
            score_joint_1d_3di_into_scratch(&q_aa, &q_3di, &t_aa, &t_3di, 2, 0, &mut scratch);

        assert_eq!(sc_1_0, Some(JointDpScore(aln_1_0.score)));
        assert_eq!(sc_2_0, Some(JointDpScore(aln_2_0.score)));
        assert_eq!(aln_2_0.score, aln_1_0.score * 2);
        assert_eq!(aln_2_0.alignment, aln_1_0.alignment);
        assert_eq!(aln_2_0.aligned_pairs, aln_1_0.aligned_pairs);

        let aln_1_2 =
            align_joint_1d_3di_into_scratch(&q_aa, &q_3di, &t_aa, &t_3di, 1, 2, &mut scratch);
        let aln_2_4 =
            align_joint_1d_3di_into_scratch(&q_aa, &q_3di, &t_aa, &t_3di, 2, 4, &mut scratch);
        let sc_1_2 =
            score_joint_1d_3di_into_scratch(&q_aa, &q_3di, &t_aa, &t_3di, 1, 2, &mut scratch);
        let sc_2_4 =
            score_joint_1d_3di_into_scratch(&q_aa, &q_3di, &t_aa, &t_3di, 2, 4, &mut scratch);

        assert_eq!(sc_1_2, Some(JointDpScore(aln_1_2.score)));
        assert_eq!(sc_2_4, Some(JointDpScore(aln_2_4.score)));
        assert_eq!(aln_2_4.score, aln_1_2.score * 2);
        assert_eq!(aln_2_4.alignment, aln_1_2.alignment);
        assert_eq!(aln_2_4.aligned_pairs, aln_1_2.aligned_pairs);
    }
}
