//! Bit-Identical Dual-Regime Gotoh Alignment Fast Paths (`INV-BATCH-EVAL-FASTPATH-1`):
//!
//! 1. **Regime 1 — Direct `(Q, C)` Corridor-Locked Prefix/Suffix Trim**:
//!    For canonical `AA_20` pairs sharing identical N- and/or C-terminal flanks, solves a reduced
//!    boundary-aware interior Gotoh DP and certifies via an $O(W \cdot K_{\max})$ 1-sided
//!    off-diagonal deficit lower bound that every non-locked path is strictly suboptimal
//!    ($\underline{\Delta} > D_{\text{budget}}$), guaranteeing bit-identical scores and
//!    `traceback_affine_dp` tie-breaking.
//! 2. **Regime 2 — Parent-Hoisted Forward Prefix Checkpoint + Exact Reverse Suffix Bridge**:
//!    Precomputes bounded (`<= 8.5 MiB`) flat 1D forward/reverse Gotoh checkpoints for a fixed
//!    `(parent, centroid)` pair so localized variants skip identical prefix rows by exact
//!    induction and skip identical suffix rows whenever the dual-sided strict bridge check
//!    (covering `c in 0..=M`, open-`F` in `1..M`, and free C-overhang `F` at `c == M`) passes.

use super::{
    AlignerScratch, CentroidAlignment, DpTraceState, GAP_EXTEND, GAP_OPEN, NEG_INF, TRACE_EXTEND_E,
    TRACE_EXTEND_F, TRACE_PRED_DELETE_FROM_QUERY, TRACE_PRED_INSERT_IN_CENTROID,
    TRACE_PRED_MATCH_OR_SUB, TRACE_PREDECESSOR_MASK, TraceRowQuery, TraceRowState,
    finalize_centroid_alignment_from_cols, init_trace_first_row, pack_trace_byte,
    step_trace_row_uniform_gaps, traceback_affine_dp,
};
use crate::blosum::BLOSUM62_SCORES;
use crate::delta::AlignedCol;
use crate::simd::select_max_i32;
use crate::types::Residue;

/// Minimum locked flank residues beyond the buffer corridor required to invoke Regime 1.
const MIN_LOCK_FLANK: usize = 16;
/// Maximum off-diagonal corridor width `K_max = D_budget / 4` checked by Regime-1 certification.
const MAX_CORRIDOR_K: usize = 256;
/// Maximum `parent_len * centroid_len` matrix cell budget for [`ParentGotohCheckpointCache`]
/// (`<= 8.5 MiB` total across flat 1D checkpoint and trace slabs).
pub const MAX_PARENT_DP_CACHE_CELLS: usize = 4_200_000;

/// Boundary gap-penalty mode for an interior Gotoh subproblem (`1 byte`, niche-compatible).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum DpBoundaryMode {
    /// Four-terminus free overhang boundary (`INV-DP-SYMMETRIC-OVERHANG-1`).
    FreeOverhang = 1,
    /// Paid affine global boundary (`GAP_OPEN = -11`, `GAP_EXTEND = -1`) at a locked interior seam.
    PaidGlobal = 2,
}

const _: () = assert!(core::mem::size_of::<Option<DpBoundaryMode>>() == 1);

/// Locked prefix/suffix bounds and boundary modes for a Regime-1 trimmed interior Gotoh solve.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) struct TrimmedGotohBounds {
    pub(super) left_lock: usize,
    pub(super) right_lock: usize,
    pub(super) left_mode: DpBoundaryMode,
    pub(super) right_mode: DpBoundaryMode,
}

/// Outcome of the Regime-1 off-diagonal corridor-locking certificate.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum CorridorCertificateResult {
    Certified = 1,
    UnprovenFallback = 2,
}

const _: () = assert!(core::mem::size_of::<Option<CorridorCertificateResult>>() == 1);

/// Returns the exact common prefix length of `a` and `b`.
#[inline]
#[must_use]
pub(crate) fn common_prefix_len(a: &[Residue], b: &[Residue]) -> usize {
    a.iter().zip(b.iter()).take_while(|&(x, y)| x == y).count()
}

/// Returns the exact common suffix length of `a` and `b`.
#[inline]
#[must_use]
pub(crate) fn common_suffix_len(a: &[Residue], b: &[Residue]) -> usize {
    a.iter()
        .rev()
        .zip(b.iter().rev())
        .take_while(|&(x, y)| x == y)
        .count()
}

#[inline]
#[must_use]
fn blosum_self_i32(r: Residue) -> i32 {
    let idx = r.as_usize();
    i32::from(BLOSUM62_SCORES[idx][idx])
}

#[inline]
#[must_use]
fn blosum_d2_i32(a: Residue, b: Residue) -> i32 {
    let ai = a.as_usize();
    let bi = b.as_usize();
    i32::from(BLOSUM62_SCORES[ai][ai]) + i32::from(BLOSUM62_SCORES[bi][bi])
        - 2 * i32::from(BLOSUM62_SCORES[ai][bi])
}

/// Evaluates one DP trace row where the right boundary (`c == centroid.len()` and `q == query.len()`)
/// uses paid global affine gap penalties rather than free C-terminal overhangs.
#[inline]
fn step_trace_row_paid_right(
    centroid: &[Residue],
    q: TraceRowQuery<'_>,
    mut state: TraceRowState<'_>,
) {
    let centroid_len = centroid.len();
    let mut sub_lut = [0i32; Residue::COUNT];
    for (aa_idx, slot) in sub_lut.iter_mut().enumerate() {
        *slot = i32::from(q.scores_q[aa_idx]);
    }
    let f_first = q.q_gap_open + q.q_gap_ext;
    let e_open = f_first;
    let e_ext = q.q_gap_ext;

    let mut e_val = NEG_INF;
    let mut h_left = state.h_row[0];
    for (((&c_res, h_slot), f_slot), t_slot) in centroid[..centroid_len]
        .iter()
        .zip(&mut state.h_row[1..=centroid_len])
        .zip(&mut state.f_row[1..=centroid_len])
        .zip(&mut state.row_trace[1..=centroid_len])
    {
        let sub_score = sub_lut[c_res.as_usize()];
        let h_up = *h_slot;
        let f_from_m = h_up + f_first;
        let f_from_f = *f_slot + q.q_gap_ext;
        let ext_f = f_from_f >= f_from_m;
        let f_curr = select_max_i32(f_from_f, f_from_m);
        *f_slot = f_curr;

        let e_from_m = h_left + e_open;
        let e_from_e = e_val + e_ext;
        let ext_e = e_from_e >= e_from_m;
        let e_curr = select_max_i32(e_from_e, e_from_m);
        e_val = e_curr;

        let diag = state.prev_h_diag + sub_score;
        state.prev_h_diag = h_up;

        let best_gap = select_max_i32(f_curr, e_curr);
        let h_curr = select_max_i32(diag, best_gap);
        *h_slot = h_curr;
        h_left = h_curr;

        *t_slot = pack_trace_byte(diag, best_gap, f_curr, e_curr, ext_e, ext_f);
    }
}

/// Fills `scratch.trace` for `(query, centroid)` under explicit `(left_mode, right_mode)` boundary
/// gap policies, returning the raw unclamped terminal score `H[query.len()][centroid.len()]`.
fn fill_trace_matrix_with_boundaries(
    query: &[Residue],
    centroid: &[Residue],
    left_mode: DpBoundaryMode,
    right_mode: DpBoundaryMode,
    scratch: &mut AlignerScratch,
) -> i32 {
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

    match left_mode {
        DpBoundaryMode::FreeOverhang => match right_mode {
            DpBoundaryMode::FreeOverhang => init_trace_first_row(h_row, trace, centroid_len),
            DpBoundaryMode::PaidGlobal => {
                // Neither (0, m_in) nor (n_in, 0) lies at the true (0, M)/(N, 0) terminus.
                h_row.fill(0);
                trace[0] = 0;
                if centroid_len >= 1 {
                    trace[1] = TRACE_PRED_INSERT_IN_CENTROID;
                    if centroid_len >= 2 {
                        trace[2..=centroid_len]
                            .fill(TRACE_PRED_INSERT_IN_CENTROID | TRACE_EXTEND_E);
                    }
                }
            }
        },
        DpBoundaryMode::PaidGlobal => {
            h_row[0] = 0;
            trace[0] = 0;
            for (c, slot) in h_row.iter_mut().enumerate().skip(1) {
                let c_i32 = i32::try_from(c).unwrap_or(i32::MAX / 2);
                *slot = GAP_OPEN
                    .saturating_add(c_i32.saturating_mul(GAP_EXTEND))
                    .max(NEG_INF);
            }
            if centroid_len >= 1 {
                trace[1] = TRACE_PRED_INSERT_IN_CENTROID;
                if centroid_len >= 2 {
                    trace[2..=centroid_len].fill(TRACE_PRED_INSERT_IN_CENTROID | TRACE_EXTEND_E);
                }
            }
        }
    }

    for q_idx in 1..=query_len {
        let is_last_q = q_idx == query_len;
        let scores_q = &BLOSUM62_SCORES[query[q_idx - 1].as_usize()];
        let prev_h_diag = h_row[0];
        h_row[0] = match left_mode {
            DpBoundaryMode::FreeOverhang => {
                if right_mode == DpBoundaryMode::FreeOverhang && is_last_q {
                    NEG_INF
                } else {
                    0
                }
            }
            DpBoundaryMode::PaidGlobal => {
                let q_i32 = i32::try_from(q_idx).unwrap_or(i32::MAX / 2);
                GAP_OPEN
                    .saturating_add(q_i32.saturating_mul(GAP_EXTEND))
                    .max(NEG_INF)
            }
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
            q_bias: 0,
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
        match right_mode {
            DpBoundaryMode::FreeOverhang => step_trace_row_uniform_gaps(centroid, row_q, row_state),
            DpBoundaryMode::PaidGlobal => step_trace_row_paid_right(centroid, row_q, row_state),
        }
    }

    h_row[centroid_len]
}

/// Computes the Regime-1 1-sided off-diagonal corridor-locking certificate across an identical
/// canonical flank (`flank_len` residues, locked up to `lock_len` with buffer `lock_len..flank_len`).
///
/// When `reverse == true`, reads `flank` backwards from `flank[flank.len() - 1]` down to `0`
/// without allocating a reversed copy.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "k_max <= MAX_CORRIDOR_K (256) and capped deficit <= d_budget + 1 <= 1028 fit cleanly in i32"
)]
fn certify_identical_flank_corridor(
    flank: &[Residue],
    lock_len: usize,
    reverse: bool,
    d_budget: i64,
    h_buf: &mut Vec<i32>,
    f_buf: &mut Vec<i32>,
) -> CorridorCertificateResult {
    let flank_len = flank.len();
    if d_budget <= 0 || lock_len == 0 || lock_len >= flank_len {
        return CorridorCertificateResult::UnprovenFallback;
    }
    let Ok(k_max) = usize::try_from(d_budget / 4) else {
        return CorridorCertificateResult::UnprovenFallback;
    };
    if k_max == 0 || k_max > MAX_CORRIDOR_K || lock_len < k_max {
        return CorridorCertificateResult::UnprovenFallback;
    }
    let cap = (d_budget + 1) as i32;
    let budget_i32 = d_budget as i32;

    h_buf.clear();
    h_buf.resize(k_max + 1, cap);
    f_buf.clear();
    f_buf.resize(k_max + 1, cap);
    for k in 1..=k_max {
        let k_i32 = k as i32;
        h_buf[k] = (4 * k_i32).min(cap);
        f_buf[k] = (4 * k_i32 + 24).min(cap);
    }

    let flank_at = |idx: usize| -> Residue {
        if reverse {
            flank[flank_len - 1 - idx]
        } else {
            flank[idx]
        }
    };

    let mut row_min = 0i32;
    for q in (lock_len + 1)..=flank_len {
        let res_q = flank_at(q - 1);
        let b_qq = blosum_self_i32(res_q);
        let mut h_left = cap;
        let mut e_val = cap;
        row_min = cap;

        // Sweep k descending (= c = q - k ascending): h_buf[k - 1] & f_buf[k - 1] still hold row q - 1.
        for k in (1..=k_max).rev() {
            let res_c = flank_at(q - k - 1);
            let b_cc = blosum_self_i32(res_c);
            let diag = h_buf[k]
                .saturating_add(blosum_d2_i32(res_q, res_c))
                .min(cap);

            let f_curr = if k >= 2 {
                let f_ext = f_buf[k - 1].saturating_add(b_qq + 2);
                let f_open = h_buf[k - 1].saturating_add(b_qq + 24);
                f_ext.min(f_open).min(cap)
            } else {
                cap
            };

            let e_ext = e_val.saturating_add(b_cc + 2);
            let e_open = h_left.saturating_add(b_cc + 24);
            let e_curr = e_ext.min(e_open).min(cap);
            e_val = e_curr;

            let h_curr = diag.min(f_curr).min(e_curr).min(cap);
            h_buf[k] = h_curr;
            f_buf[k] = f_curr;
            h_left = h_curr;
            if h_curr < row_min {
                row_min = h_curr;
            }
        }

        if row_min > budget_i32 {
            return CorridorCertificateResult::Certified;
        }
    }

    if row_min > budget_i32 {
        CorridorCertificateResult::Certified
    } else {
        CorridorCertificateResult::UnprovenFallback
    }
}

/// Computes candidate Regime-1 [`TrimmedGotohBounds`] for canonical `AA_20` sequences `(query, centroid)`.
fn plan_regime1_bounds(
    query: &[Residue],
    centroid: &[Residue],
) -> Option<(TrimmedGotohBounds, usize, usize)> {
    let n = query.len();
    let m = centroid.len();
    if n == 0 || m == 0 || query == centroid {
        return None;
    }
    let p = common_prefix_len(query, centroid);
    let s = common_suffix_len(&query[p..], &centroid[p..]);
    let l_mid = n.max(m).saturating_sub(p + s);
    let buf_w = (l_mid + 24).clamp(24, 48);

    let left_lock = if p < n && p < m && p >= MIN_LOCK_FLANK + buf_w {
        p - buf_w
    } else {
        0
    };
    let right_lock = if s < n && s < m && s >= MIN_LOCK_FLANK + buf_w {
        s - buf_w
    } else {
        0
    };
    if left_lock == 0 && right_lock == 0 {
        return None;
    }
    if left_lock + right_lock >= n.min(m) {
        return None;
    }
    // Regime 1 requires canonical AA_20 everywhere so B[a,a] >= 4 and d_2(a,b) >= 0 hold globally.
    if !query.iter().copied().all(Residue::is_canonical)
        || !centroid.iter().copied().all(Residue::is_canonical)
    {
        return None;
    }

    let bounds = TrimmedGotohBounds {
        left_lock,
        right_lock,
        left_mode: if left_lock > 0 {
            DpBoundaryMode::PaidGlobal
        } else {
            DpBoundaryMode::FreeOverhang
        },
        right_mode: if right_lock > 0 {
            DpBoundaryMode::PaidGlobal
        } else {
            DpBoundaryMode::FreeOverhang
        },
    };
    Some((bounds, p, s))
}

/// Attempts a Regime-1 certified trimmed Gotoh fill in `scratch.trace`, returning
/// `Some((bounds, full_score))` when the corridor certificate proves 100% bit-identity with full DP.
fn try_fill_regime1_certified(
    query: &[Residue],
    centroid: &[Residue],
    scratch: &mut AlignerScratch,
) -> Option<(TrimmedGotohBounds, i32)> {
    let (bounds, p, s) = plan_regime1_bounds(query, centroid)?;
    let n = query.len();
    let m = centroid.len();
    let q_in = &query[bounds.left_lock..(n - bounds.right_lock)];
    let c_in = &centroid[bounds.left_lock..(m - bounds.right_lock)];

    let s_in =
        fill_trace_matrix_with_boundaries(q_in, c_in, bounds.left_mode, bounds.right_mode, scratch);
    if s_in <= NEG_INF / 2 {
        return None;
    }

    let t_in: i64 = q_in
        .iter()
        .map(|&r| i64::from(blosum_self_i32(r)))
        .sum::<i64>()
        + c_in
            .iter()
            .map(|&r| i64::from(blosum_self_i32(r)))
            .sum::<i64>();
    let d_budget = t_in - 2 * i64::from(s_in);
    if d_budget <= 0 || d_budget > i64::try_from(MAX_CORRIDOR_K * 4 + 3).ok()? {
        return None;
    }

    let mut corr_h = core::mem::take(&mut scratch.corridor_h);
    let mut corr_f = core::mem::take(&mut scratch.corridor_f);
    let left_ok = if bounds.left_lock > 0 {
        certify_identical_flank_corridor(
            &query[..p],
            bounds.left_lock,
            false,
            d_budget,
            &mut corr_h,
            &mut corr_f,
        ) == CorridorCertificateResult::Certified
    } else {
        true
    };
    let right_ok = if left_ok && bounds.right_lock > 0 {
        certify_identical_flank_corridor(
            &query[(n - s)..],
            bounds.right_lock,
            true,
            d_budget,
            &mut corr_h,
            &mut corr_f,
        ) == CorridorCertificateResult::Certified
    } else {
        left_ok
    };
    scratch.corridor_h = corr_h;
    scratch.corridor_f = corr_f;

    if !right_ok {
        return None;
    }

    let locked_score: i32 = query[..bounds.left_lock]
        .iter()
        .chain(query[(n - bounds.right_lock)..].iter())
        .map(|&r| blosum_self_i32(r))
        .sum();
    Some((bounds, (locked_score + s_in).max(0)))
}

/// Attempts Regime-1 bit-identical trimmed Gotoh alignment returning a full [`CentroidAlignment`].
pub(super) fn try_align_query_to_centroid_regime1(
    query: &[Residue],
    centroid: &[Residue],
    scratch: &mut AlignerScratch,
) -> Option<CentroidAlignment> {
    let (bounds, full_score) = try_fill_regime1_certified(query, centroid, scratch)?;
    let n = query.len();
    let m = centroid.len();
    let q_in = &query[bounds.left_lock..(n - bounds.right_lock)];
    let c_in = &centroid[bounds.left_lock..(m - bounds.right_lock)];
    let stride = c_in.len() + 1;
    let trace_len = (q_in.len() + 1) * stride;
    let mid_cols = traceback_affine_dp(q_in, c_in, &scratch.trace[..trace_len], stride);

    let mut cols = Vec::with_capacity(bounds.left_lock + mid_cols.len() + bounds.right_lock);
    for &aa in &query[..bounds.left_lock] {
        cols.push(AlignedCol::MatchOrSub {
            ref_aa: aa,
            target_aa: aa,
        });
    }
    cols.extend(mid_cols);
    for &aa in &query[(n - bounds.right_lock)..] {
        cols.push(AlignedCol::MatchOrSub {
            ref_aa: aa,
            target_aa: aa,
        });
    }
    Some(finalize_centroid_alignment_from_cols(
        full_score, query, centroid, cols, None,
    ))
}

/// Traces a single-table Gotoh `trace` slice directly into forward-order `(q_idx, c_idx)` pairs
/// (shifted by `(q_offset, c_offset)`) without allocating `AlignedCol`, `SequenceDelta`, or `String`.
/// Pairs whose coordinates exceed `u16::MAX` are omitted cleanly (matching `build_via_gotoh_alignment`).
fn trace_pairs_from_single_table(
    query_len: usize,
    centroid_len: usize,
    q_offset: usize,
    c_offset: usize,
    trace: &[u8],
    stride: usize,
    out_pairs: &mut Vec<(u16, u16)>,
) {
    let start_len = out_pairs.len();
    let mut row_i = query_len;
    let mut col_j = centroid_len;
    let mut state = DpTraceState::MatchOrSub;

    while row_i > 0 && col_j > 0 {
        let cell = trace[row_i * stride + col_j];
        match state {
            DpTraceState::MatchOrSub => match cell & TRACE_PREDECESSOR_MASK {
                TRACE_PRED_MATCH_OR_SUB => {
                    row_i -= 1;
                    col_j -= 1;
                    if let (Ok(q_u16), Ok(c_u16)) = (
                        u16::try_from(q_offset + row_i),
                        u16::try_from(c_offset + col_j),
                    ) {
                        out_pairs.push((q_u16, c_u16));
                    }
                }
                TRACE_PRED_DELETE_FROM_QUERY => state = DpTraceState::DeleteFromQuery,
                _ => state = DpTraceState::InsertInCentroid,
            },
            DpTraceState::DeleteFromQuery => {
                let stay_f = (cell & TRACE_EXTEND_F) != 0;
                row_i -= 1;
                if !stay_f {
                    state = DpTraceState::MatchOrSub;
                }
            }
            DpTraceState::InsertInCentroid => {
                let stay_e = (cell & TRACE_EXTEND_E) != 0;
                col_j -= 1;
                if !stay_e {
                    state = DpTraceState::MatchOrSub;
                }
            }
        }
    }

    out_pairs[start_len..].reverse();
}

/// Traces across a Regime-2 split trace matrix (`mid_trace` covering rows `p_snap + 1 ..= q_end`,
/// backed by `parent_fwd_trace` for rows `0..=p_snap`) starting at `(q_end, start_col)` in
/// `MatchOrSub`, appending forward-order `(q_idx, c_idx)` pairs to `out_pairs`.
#[expect(
    clippy::cast_possible_truncation,
    reason = "Callers enforce query/centroid lengths <= u16::MAX (65,535)"
)]
fn trace_pairs_from_split_tables(
    p_snap: usize,
    q_end: usize,
    start_col: usize,
    mid_trace: &[u8],
    parent_fwd_trace: &[u8],
    stride: usize,
    out_pairs: &mut Vec<(u16, u16)>,
) {
    let start_len = out_pairs.len();
    let mut i = q_end;
    let mut j = start_col;
    let mut state = DpTraceState::MatchOrSub;

    while i > 0 && j > 0 {
        let t = if i > p_snap {
            mid_trace[(i - p_snap - 1) * stride + j]
        } else {
            parent_fwd_trace[i * stride + j]
        };
        match state {
            DpTraceState::MatchOrSub => match t & TRACE_PREDECESSOR_MASK {
                TRACE_PRED_MATCH_OR_SUB => {
                    i -= 1;
                    j -= 1;
                    out_pairs.push((i as u16, j as u16));
                }
                TRACE_PRED_DELETE_FROM_QUERY => state = DpTraceState::DeleteFromQuery,
                _ => state = DpTraceState::InsertInCentroid,
            },
            DpTraceState::DeleteFromQuery => {
                let stay_f = (t & TRACE_EXTEND_F) != 0;
                i -= 1;
                if !stay_f {
                    state = DpTraceState::MatchOrSub;
                }
            }
            DpTraceState::InsertInCentroid => {
                let stay_e = (t & TRACE_EXTEND_E) != 0;
                j -= 1;
                if !stay_e {
                    state = DpTraceState::MatchOrSub;
                }
            }
        }
    }

    out_pairs[start_len..].reverse();
}

/// Certified reverse suffix bridge metadata for one checkpoint row of [`ParentGotohCheckpointCache`].
#[derive(Copy, Clone, Debug)]
struct ParentSuffixBridge {
    /// Centroid column `c < M` where `(parent, centroid)` strictly crosses in `MatchOrSub`.
    bridge_col: u16,
    /// Exact suffix alignment score from `(L_P - r, bridge_col)` to `(L_P, M)`.
    suffix_score: i32,
    /// Start index inside `parent_aligned_pairs` for pairs belonging to `p_idx >= L_P - r`.
    suffix_start_pair_idx: u32,
}

/// Hoisted read-only forward/reverse Gotoh checkpoint cache for a fixed `(parent, centroid)` pair
/// (`<= 8.5 MiB` flat 1D slabs, `Send + Sync`, `INV-BATCH-EVAL-FASTPATH-1`).
#[derive(Clone, Debug)]
pub struct ParentGotohCheckpointCache {
    parent_residues: Vec<Residue>,
    centroid_len: usize,
    checkpoint_stride: usize,
    fwd_h_checkpoints: Vec<i32>,
    fwd_f_checkpoints: Vec<i32>,
    rev_h_checkpoints: Vec<i32>,
    rev_f_checkpoints: Vec<i32>,
    fwd_trace: Vec<u8>,
    parent_suffix_bridges: Vec<Option<ParentSuffixBridge>>,
    parent_aligned_pairs: Vec<(u16, u16)>,
}

/// Verifies the dual-sided strict reverse suffix bridge inequality at a split row `(h_row, f_row)`
/// against `(rev_h, rev_f)` for `bridge_col < m` (`INV-BATCH-EVAL-FASTPATH-1`).
#[inline]
fn verify_strict_suffix_bridge(
    h_row: &[i32],
    f_row: &[i32],
    rev_h: &[i32],
    rev_f: &[i32],
    m: usize,
    bridge_col: usize,
    cand_score: i64,
) -> bool {
    if bridge_col >= m {
        return false;
    }
    for c in 0..=m {
        if c != bridge_col {
            let h_bridge = i64::from(h_row[c]) + i64::from(rev_h[m - c]);
            if h_bridge >= cand_score {
                return false;
            }
        }
    }
    for c in 1..m {
        let f_bridge = i64::from(f_row[c]) + i64::from(rev_f[m - c]) - i64::from(GAP_OPEN);
        if f_bridge >= cand_score {
            return false;
        }
    }
    // Defense in depth at c == M (free C-overhang F continuation uses rev_h[0] == 0, never rev_f[0] == NEG_INF).
    let f_end_bridge = i64::from(f_row[m]) + i64::from(rev_h[0]);
    f_end_bridge < cand_score
}

/// Candidate parent crossing observed at one reverse checkpoint row during forward traceback.
#[derive(Copy, Clone, Debug)]
struct ParentCrossing {
    bridge_col: u16,
    suffix_pair_count: usize,
}

/// Forward-order parent aligned pairs and candidate checkpoint crossings.
struct ParentTraceSummary {
    aligned_pairs: Vec<(u16, u16)>,
    crossings: Vec<Option<ParentCrossing>>,
}

/// Traces `(parent, centroid)` once to extract canonical forward-order aligned pairs and, for every
/// reverse checkpoint row `r = k * stride_ckpt` (`0 < r < parent_len`), the [`ParentCrossing`]
/// if the traceback entered row `parent_len - r` in `MatchOrSub` at `bridge_col < centroid_len`.
#[expect(
    clippy::cast_possible_truncation,
    reason = "ParentGotohCheckpointCache enforces parent_len <= u16::MAX and centroid_len <= u16::MAX"
)]
fn trace_parent_pairs_and_crossings(
    parent_len: usize,
    centroid_len: usize,
    stride_ckpt: usize,
    num_rev_ckpts: usize,
    fwd_trace: &[u8],
) -> ParentTraceSummary {
    let row_stride = centroid_len + 1;
    let mut pairs_rev: Vec<(u16, u16)> = Vec::with_capacity(parent_len.min(centroid_len));
    let mut crossings: Vec<Option<ParentCrossing>> = vec![None; num_rev_ckpts];
    let mut row_i = parent_len;
    let mut col_j = centroid_len;
    let mut state = DpTraceState::MatchOrSub;

    while row_i > 0 || col_j > 0 {
        if state == DpTraceState::MatchOrSub && row_i > 0 && row_i < parent_len {
            let suffix_rows = parent_len - row_i;
            if suffix_rows.is_multiple_of(stride_ckpt) {
                let ckpt_idx = suffix_rows / stride_ckpt;
                if ckpt_idx < num_rev_ckpts && crossings[ckpt_idx].is_none() && col_j < centroid_len
                {
                    crossings[ckpt_idx] = Some(ParentCrossing {
                        bridge_col: col_j as u16,
                        suffix_pair_count: pairs_rev.len(),
                    });
                }
            }
        }
        if row_i == 0 {
            col_j -= 1;
            continue;
        }
        if col_j == 0 {
            row_i -= 1;
            continue;
        }
        let cell = fwd_trace[row_i * row_stride + col_j];
        match state {
            DpTraceState::MatchOrSub => match cell & TRACE_PREDECESSOR_MASK {
                TRACE_PRED_MATCH_OR_SUB => {
                    row_i -= 1;
                    col_j -= 1;
                    pairs_rev.push((row_i as u16, col_j as u16));
                }
                TRACE_PRED_DELETE_FROM_QUERY => state = DpTraceState::DeleteFromQuery,
                _ => state = DpTraceState::InsertInCentroid,
            },
            DpTraceState::DeleteFromQuery => {
                let stay_f = (cell & TRACE_EXTEND_F) != 0;
                row_i -= 1;
                if !stay_f {
                    state = DpTraceState::MatchOrSub;
                }
            }
            DpTraceState::InsertInCentroid => {
                let stay_e = (cell & TRACE_EXTEND_E) != 0;
                col_j -= 1;
                if !stay_e {
                    state = DpTraceState::MatchOrSub;
                }
            }
        }
    }

    pairs_rev.reverse();
    ParentTraceSummary {
        aligned_pairs: pairs_rev,
        crossings,
    }
}

/// Bundled parent forward-pass state passed into [`run_reverse_parent_checkpoints_and_bridges`].
struct ReverseParentBridgeInput<'a> {
    parent: &'a [Residue],
    centroid: &'a [Residue],
    stride_ckpt: usize,
    parent_total_score: i32,
    total_pairs: usize,
    crossings: &'a [Option<ParentCrossing>],
    tmp_bridge_fwd_h: &'a [i32],
    tmp_bridge_fwd_f: &'a [i32],
}

/// Runs the reverse `(rev(parent), rev(centroid))` score-only DP pass, recording checkpoint rows
/// `r = k * stride_ckpt` into `rev_h_checkpoints` / `rev_f_checkpoints` and certifying
/// `parent_suffix_bridges` against the parent's own forward rows at `q_p = l_p - r`.
#[expect(
    clippy::cast_possible_truncation,
    reason = "total_pairs <= min(l_p, m) <= u16::MAX fits cleanly in u32"
)]
fn run_reverse_parent_checkpoints_and_bridges(
    input: &ReverseParentBridgeInput<'_>,
) -> (Vec<i32>, Vec<i32>, Vec<Option<ParentSuffixBridge>>) {
    let l_p = input.parent.len();
    let m = input.centroid.len();
    let stride_ckpt = input.stride_ckpt;
    let row_stride = m + 1;
    let num_ckpts = l_p / stride_ckpt + 1;

    let mut rev_h_checkpoints = vec![NEG_INF; num_ckpts * row_stride];
    let mut rev_f_checkpoints = vec![NEG_INF; num_ckpts * row_stride];
    let mut bridges = vec![None; num_ckpts];

    let mut h_row = vec![0i32; row_stride];
    h_row[m] = NEG_INF;
    let mut f_row = vec![NEG_INF; row_stride];
    rev_h_checkpoints[..row_stride].copy_from_slice(&h_row);
    rev_f_checkpoints[..row_stride].copy_from_slice(&f_row);

    let f_first = GAP_OPEN + GAP_EXTEND;

    for r in 1..=l_p {
        let is_last_r = r == l_p;
        let scores_q = &BLOSUM62_SCORES[input.parent[l_p - r].as_usize()];
        let (e_open, e_ext) = if is_last_r {
            (0, 0)
        } else {
            (f_first, GAP_EXTEND)
        };
        let mut prev_h_diag = h_row[0];
        h_row[0] = if is_last_r { NEG_INF } else { 0 };
        f_row[0] = NEG_INF;
        let mut h_left = h_row[0];
        let mut e_val = NEG_INF;

        for c in 1..m {
            let sub_score = i32::from(scores_q[input.centroid[m - c].as_usize()]);
            let h_up = h_row[c];
            let f_curr = select_max_i32(f_row[c] + GAP_EXTEND, h_up + f_first);
            f_row[c] = f_curr;

            let e_curr = select_max_i32(e_val + e_ext, h_left + e_open);
            e_val = e_curr;

            let diag = prev_h_diag + sub_score;
            prev_h_diag = h_up;
            let h_curr = select_max_i32(diag, select_max_i32(f_curr, e_curr));
            h_row[c] = h_curr;
            h_left = h_curr;
        }
        // Final column c == m (free C-overhang of rev(parent) == free N-overhang of parent).
        let sub_last = i32::from(scores_q[input.centroid[0].as_usize()]);
        let h_up = h_row[m];
        let f_curr = select_max_i32(f_row[m], h_up);
        f_row[m] = f_curr;
        let e_curr = select_max_i32(e_val + e_ext, h_left + e_open);
        let diag = prev_h_diag + sub_last;
        h_row[m] = select_max_i32(diag, select_max_i32(f_curr, e_curr));

        if r.is_multiple_of(stride_ckpt) && r < l_p {
            let k = r / stride_ckpt;
            let off = k * row_stride;
            rev_h_checkpoints[off..off + row_stride].copy_from_slice(&h_row);
            rev_f_checkpoints[off..off + row_stride].copy_from_slice(&f_row);

            if let Some(crossing) = input.crossings[k] {
                let b_col = usize::from(crossing.bridge_col);
                let pf_h = &input.tmp_bridge_fwd_h[off..off + row_stride];
                let pf_f = &input.tmp_bridge_fwd_f[off..off + row_stride];
                let cand_score = i64::from(input.parent_total_score);
                if verify_strict_suffix_bridge(pf_h, pf_f, &h_row, &f_row, m, b_col, cand_score) {
                    let suffix_score = input.parent_total_score - pf_h[b_col];
                    let suffix_start_pair_idx =
                        input.total_pairs.saturating_sub(crossing.suffix_pair_count) as u32;
                    bridges[k] = Some(ParentSuffixBridge {
                        bridge_col: crossing.bridge_col,
                        suffix_score,
                        suffix_start_pair_idx,
                    });
                }
            }
        }
    }

    (rev_h_checkpoints, rev_f_checkpoints, bridges)
}

/// Runs forward DP rows `start_q..=end_q` for `query` against `centroid`, writing trace rows
/// relative to `p_snap` into `scratch.trace`.
fn run_parent_resume_rows(
    query: &[Residue],
    centroid: &[Residue],
    p_snap: usize,
    row_range: core::ops::RangeInclusive<usize>,
    scratch: &mut AlignerScratch,
) {
    let n = query.len();
    let row_stride = centroid.len() + 1;
    let trace_needed = (n - p_snap) * row_stride;
    let h_row = &mut scratch.h_row[..row_stride];
    let f_row = &mut scratch.f_row[..row_stride];
    let trace = &mut scratch.trace[..trace_needed];
    for q_idx in row_range {
        let is_last_q = q_idx == n;
        let scores_q = &BLOSUM62_SCORES[query[q_idx - 1].as_usize()];
        let prev_h_diag = h_row[0];
        h_row[0] = if is_last_q { NEG_INF } else { 0 };
        f_row[0] = NEG_INF;
        let local_row = q_idx - p_snap - 1;
        let row_trace = &mut trace[local_row * row_stride..(local_row + 1) * row_stride];
        row_trace[0] = if q_idx > 1 {
            TRACE_PRED_DELETE_FROM_QUERY | TRACE_EXTEND_F
        } else {
            TRACE_PRED_DELETE_FROM_QUERY
        };
        step_trace_row_uniform_gaps(
            centroid,
            TraceRowQuery {
                scores_q,
                q_bias: 0,
                q_gap_open: GAP_OPEN,
                q_gap_ext: GAP_EXTEND,
                is_last_q,
            },
            TraceRowState {
                prev_h_diag,
                h_row,
                f_row,
                row_trace,
            },
        );
    }
}

impl ParentGotohCheckpointCache {
    /// Builds a bounded (`<= 8.5 MiB`) forward/reverse Gotoh checkpoint cache for `(parent, centroid)`.
    ///
    /// Returns `None` if either sequence is empty, exceeds `u16::MAX`, or `L_P * M > MAX_PARENT_DP_CACHE_CELLS`.
    #[must_use]
    pub fn build(parent: &[Residue], centroid: &[Residue]) -> Option<Self> {
        let l_p = parent.len();
        let m = centroid.len();
        if l_p == 0
            || m == 0
            || u16::try_from(l_p).is_err()
            || u16::try_from(m).is_err()
            || l_p.saturating_mul(m) > MAX_PARENT_DP_CACHE_CELLS
        {
            return None;
        }
        let cells = l_p * m;
        let checkpoint_stride = if cells <= 1_048_576 {
            8
        } else if cells <= 2_097_152 {
            16
        } else {
            32
        };
        let row_stride = m + 1;
        let num_ckpts = l_p / checkpoint_stride + 1;
        let mut fwd_trace = vec![0u8; (l_p + 1) * row_stride];
        let mut fwd_h_checkpoints = vec![NEG_INF; num_ckpts * row_stride];
        let mut fwd_f_checkpoints = vec![NEG_INF; num_ckpts * row_stride];
        let mut tmp_bridge_fwd_h = vec![NEG_INF; num_ckpts * row_stride];
        let mut tmp_bridge_fwd_f = vec![NEG_INF; num_ckpts * row_stride];

        let mut h_row = vec![NEG_INF; row_stride];
        let mut f_row = vec![NEG_INF; row_stride];
        init_trace_first_row(&mut h_row, &mut fwd_trace, m);
        fwd_h_checkpoints[..row_stride].copy_from_slice(&h_row);
        fwd_f_checkpoints[..row_stride].copy_from_slice(&f_row);

        for q_idx in 1..=l_p {
            let is_last_q = q_idx == l_p;
            let scores_q = &BLOSUM62_SCORES[parent[q_idx - 1].as_usize()];
            let prev_h_diag = h_row[0];
            h_row[0] = if is_last_q { NEG_INF } else { 0 };
            f_row[0] = NEG_INF;
            let row_trace = &mut fwd_trace[q_idx * row_stride..(q_idx + 1) * row_stride];
            row_trace[0] = if q_idx > 1 {
                TRACE_PRED_DELETE_FROM_QUERY | TRACE_EXTEND_F
            } else {
                TRACE_PRED_DELETE_FROM_QUERY
            };
            step_trace_row_uniform_gaps(
                centroid,
                TraceRowQuery {
                    scores_q,
                    q_bias: 0,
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
            if q_idx.is_multiple_of(checkpoint_stride) && q_idx < l_p {
                let off = (q_idx / checkpoint_stride) * row_stride;
                fwd_h_checkpoints[off..off + row_stride].copy_from_slice(&h_row);
                fwd_f_checkpoints[off..off + row_stride].copy_from_slice(&f_row);
            }
            if q_idx < l_p && (l_p - q_idx).is_multiple_of(checkpoint_stride) {
                let off = ((l_p - q_idx) / checkpoint_stride) * row_stride;
                tmp_bridge_fwd_h[off..off + row_stride].copy_from_slice(&h_row);
                tmp_bridge_fwd_f[off..off + row_stride].copy_from_slice(&f_row);
            }
        }
        let parent_total_score = h_row[m];

        let ParentTraceSummary {
            aligned_pairs: parent_aligned_pairs,
            crossings,
        } = trace_parent_pairs_and_crossings(l_p, m, checkpoint_stride, num_ckpts, &fwd_trace);
        let (rev_h_checkpoints, rev_f_checkpoints, parent_suffix_bridges) =
            run_reverse_parent_checkpoints_and_bridges(&ReverseParentBridgeInput {
                parent,
                centroid,
                stride_ckpt: checkpoint_stride,
                parent_total_score,
                total_pairs: parent_aligned_pairs.len(),
                crossings: &crossings,
                tmp_bridge_fwd_h: &tmp_bridge_fwd_h,
                tmp_bridge_fwd_f: &tmp_bridge_fwd_f,
            });

        Some(Self {
            parent_residues: parent.to_vec(),
            centroid_len: m,
            checkpoint_stride,
            fwd_h_checkpoints,
            fwd_f_checkpoints,
            rev_h_checkpoints,
            rev_f_checkpoints,
            fwd_trace,
            parent_suffix_bridges,
            parent_aligned_pairs,
        })
    }

    /// Returns the cached parent sequence slice.
    #[inline]
    #[must_use]
    pub fn parent_residues(&self) -> &[Residue] {
        &self.parent_residues
    }

    /// Emits bit-identical forward-order `(q_idx, c_idx)` aligned pairs for `(query, centroid)`
    /// using prefix row-checkpoint reuse and exact reverse suffix bridge certification.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Callers enforce query.len() <= u16::MAX and centroid.len() <= u16::MAX"
    )]
    pub fn align_pairs_into(
        &self,
        query: &[Residue],
        centroid: &[Residue],
        scratch: &mut AlignerScratch,
        out_pairs: &mut Vec<(u16, u16)>,
    ) -> bool {
        let n = query.len();
        let m = centroid.len();
        let l_p = self.parent_residues.len();
        if n == 0 || m == 0 || m != self.centroid_len || u16::try_from(n).is_err() {
            return false;
        }
        if query == self.parent_residues.as_slice() {
            out_pairs.clear();
            out_pairs.extend_from_slice(&self.parent_aligned_pairs);
            return true;
        }

        let p_w = common_prefix_len(query, &self.parent_residues);
        let s_w = common_suffix_len(&query[p_w..], &self.parent_residues[p_w..]);
        let ckpt = self.checkpoint_stride;
        let max_p_snap = p_w.min(n.saturating_sub(1)).min(l_p.saturating_sub(1));
        let p_snap = (max_p_snap / ckpt) * ckpt;

        let max_s_snap = s_w
            .min(n.saturating_sub(p_snap + 1))
            .min(l_p.saturating_sub(1));
        let s_snap = (max_s_snap / ckpt) * ckpt;
        if p_snap == 0 && s_snap == 0 {
            return false;
        }

        let row_stride = m + 1;
        let trace_needed = (n - p_snap) * row_stride;
        if scratch.trace.len() < trace_needed {
            scratch.trace.resize(trace_needed, 0u8);
        }
        scratch.h_row.clear();
        scratch.h_row.resize(row_stride, NEG_INF);
        scratch.f_row.clear();
        scratch.f_row.resize(row_stride, NEG_INF);

        let p_ckpt_off = (p_snap / ckpt) * row_stride;
        scratch
            .h_row
            .copy_from_slice(&self.fwd_h_checkpoints[p_ckpt_off..p_ckpt_off + row_stride]);
        scratch
            .f_row
            .copy_from_slice(&self.fwd_f_checkpoints[p_ckpt_off..p_ckpt_off + row_stride]);

        let q_end = n - s_snap;
        let bridge_opt = if s_snap > 0 {
            self.parent_suffix_bridges
                .get(s_snap / ckpt)
                .copied()
                .flatten()
        } else {
            None
        };
        let first_stop = if bridge_opt.is_some() { q_end } else { n };

        run_parent_resume_rows(query, centroid, p_snap, (p_snap + 1)..=first_stop, scratch);

        if let Some(bridge) = bridge_opt {
            let b_col = usize::from(bridge.bridge_col);
            let s_ckpt_off = (s_snap / ckpt) * row_stride;
            let rev_h = &self.rev_h_checkpoints[s_ckpt_off..s_ckpt_off + row_stride];
            let rev_f = &self.rev_f_checkpoints[s_ckpt_off..s_ckpt_off + row_stride];
            let cand_score = i64::from(scratch.h_row[b_col]) + i64::from(bridge.suffix_score);
            if verify_strict_suffix_bridge(
                &scratch.h_row[..row_stride],
                &scratch.f_row[..row_stride],
                rev_h,
                rev_f,
                m,
                b_col,
                cand_score,
            ) {
                out_pairs.clear();
                trace_pairs_from_split_tables(
                    p_snap,
                    q_end,
                    b_col,
                    &scratch.trace[..trace_needed],
                    &self.fwd_trace,
                    row_stride,
                    out_pairs,
                );
                let parent_suffix_start = l_p - s_snap;
                let pair_start = bridge.suffix_start_pair_idx as usize;
                for &(p_idx, c_col) in &self.parent_aligned_pairs[pair_start..] {
                    let q_idx = q_end + (usize::from(p_idx) - parent_suffix_start);
                    out_pairs.push((q_idx as u16, c_col));
                }
                return true;
            }
            // Bridge did not strictly separate: continue forward DP seamlessly with zero wasted work.
            run_parent_resume_rows(query, centroid, p_snap, (first_stop + 1)..=n, scratch);
        }

        out_pairs.clear();
        trace_pairs_from_split_tables(
            p_snap,
            n,
            m,
            &scratch.trace[..trace_needed],
            &self.fwd_trace,
            row_stride,
            out_pairs,
        );
        true
    }
}

/// Emits bit-identical forward-order `(q_idx, c_idx)` aligned pairs for `(query, centroid)` into
/// `out_pairs` using Regime 1 (direct corridor-locked trim), Regime 2 (`parent_cache`), or full
/// Gotoh DP into `scratch` with zero `AlignedCol`/`SequenceDelta`/`String` allocations.
pub fn align_query_to_centroid_pairs_into(
    query: &[Residue],
    centroid: &[Residue],
    parent_cache: Option<&ParentGotohCheckpointCache>,
    scratch: &mut AlignerScratch,
    out_pairs: &mut Vec<(u16, u16)>,
) {
    out_pairs.clear();
    let n = query.len();
    let m = centroid.len();
    if n == 0 || m == 0 {
        return;
    }

    if u16::try_from(n).is_ok()
        && u16::try_from(m).is_ok()
        && let Some((bounds, _)) = try_fill_regime1_certified(query, centroid, scratch)
    {
        for i in 0..bounds.left_lock {
            if let Ok(i_u16) = u16::try_from(i) {
                out_pairs.push((i_u16, i_u16));
            }
        }
        let q_in_len = n - bounds.left_lock - bounds.right_lock;
        let c_in_len = m - bounds.left_lock - bounds.right_lock;
        let stride = c_in_len + 1;
        let trace_len = (q_in_len + 1) * stride;
        trace_pairs_from_single_table(
            q_in_len,
            c_in_len,
            bounds.left_lock,
            bounds.left_lock,
            &scratch.trace[..trace_len],
            stride,
            out_pairs,
        );
        for off in 0..bounds.right_lock {
            if let (Ok(q_u16), Ok(c_u16)) = (
                u16::try_from(n - bounds.right_lock + off),
                u16::try_from(m - bounds.right_lock + off),
            ) {
                out_pairs.push((q_u16, c_u16));
            }
        }
        return;
    }

    if let Some(cache) = parent_cache
        && cache.align_pairs_into(query, centroid, scratch, out_pairs)
    {
        return;
    }

    let _ = fill_trace_matrix_with_boundaries(
        query,
        centroid,
        DpBoundaryMode::FreeOverhang,
        DpBoundaryMode::FreeOverhang,
        scratch,
    );
    let stride = m + 1;
    let trace_len = (n + 1) * stride;
    trace_pairs_from_single_table(n, m, 0, 0, &scratch.trace[..trace_len], stride, out_pairs);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::align_dp::seq_dp::align_with_trace_untrimmed_reference;
    use proptest::prelude::*;

    fn parse_aa(s: &str) -> Vec<Residue> {
        s.bytes()
            .map(|b| Residue::from_ascii(b).expect("valid aa"))
            .collect()
    }

    fn pairs_from_centroid_alignment(aln: &CentroidAlignment) -> Vec<(u16, u16)> {
        let mut pairs = Vec::new();
        let mut q_pos = aln.query_to_centroid.start_pos;
        let mut c_pos = 0u16;
        for op in &aln.query_to_centroid.ops {
            match op {
                crate::types::DeltaOp::Match { len } => {
                    for _ in 0..len.get() {
                        pairs.push((q_pos, c_pos));
                        q_pos += 1;
                        c_pos += 1;
                    }
                }
                crate::types::DeltaOp::Substitute { ranks } => {
                    for _ in 0..ranks.len() {
                        pairs.push((q_pos, c_pos));
                        q_pos += 1;
                        c_pos += 1;
                    }
                }
                crate::types::DeltaOp::Insert { residues } => {
                    c_pos += u16::try_from(residues.len()).expect("fits u16");
                }
                crate::types::DeltaOp::Delete { len } => {
                    q_pos += len.get();
                }
            }
        }
        pairs
    }

    #[test]
    fn regime1_rejects_periodic_homopolymer_and_matches_full_gotoh_bit_for_bit() {
        // Counterexample 1: Poly-A with single G insertion — free N-overhang shift beats internal gap!
        let mut q1 = vec![Residue::A; 100];
        q1.push(Residue::G);
        q1.extend(core::iter::repeat_n(Residue::A, 100));
        let c1 = vec![Residue::A; 200];

        let mut scratch = AlignerScratch::new();
        let ref1 = align_with_trace_untrimmed_reference(&q1, &c1, &mut scratch);
        let fast1 = super::super::align_query_to_centroid(&q1, &c1);
        assert_eq!(fast1, ref1);

        // Counterexample 2: Homopolymer seam tie (AAAA vs AAA) — leftmost gap tie-breaker preserved.
        let mut q2 = parse_aa("MKVLWALLVTFLAGCQAKVEQAVETEPEPELRQQTEWQSGQRWELALGRFWDYLRWVQTL");
        q2.extend(core::iter::repeat_n(Residue::A, 8));
        q2.extend_from_slice(&parse_aa(
            "SEQVQEELLSSQVTQELRALMDETMKELKAYKSELEEQLTPVAEETRARLSKELQAAQAR",
        ));
        let mut c2 = q2.clone();
        c2.remove(63);
        let ref2 = align_with_trace_untrimmed_reference(&q2, &c2, &mut scratch);
        let fast2 = super::super::align_query_to_centroid(&q2, &c2);
        assert_eq!(fast2, ref2);
    }

    #[test]
    fn regime2_handles_c_terminal_free_overhang_f_eq_h_tie_trap_gaax_aaax() {
        // Exact Plan-Review R1 counterexample: C="AA", P="GAAX", Q="AAAX" with s_snap=1, c==M.
        let c = parse_aa("AA");
        let p = parse_aa("GAAX");
        let q = parse_aa("AAAX");
        let mut scratch = AlignerScratch::new();
        let ref_aln = align_with_trace_untrimmed_reference(&q, &c, &mut scratch);
        let ref_pairs = pairs_from_centroid_alignment(&ref_aln);

        let cache = ParentGotohCheckpointCache::build(&p, &c).expect("cache");
        let mut got_pairs = Vec::new();
        align_query_to_centroid_pairs_into(&q, &c, Some(&cache), &mut scratch, &mut got_pairs);
        assert_eq!(got_pairs, ref_pairs);

        // Also exercise stride-aligned C-overhang tie with longer suffix >= 8 so s_snap >= 8 activates!
        let c_long = parse_aa("ACDEFGHIKLMNPQRSTVWYAA");
        let mut p_long = parse_aa("ACDEFGHIKLMNPQRSTVWYGAA");
        p_long.extend(core::iter::repeat_n(Residue::X, 16));
        let mut q_long = parse_aa("ACDEFGHIKLMNPQRSTVWYAAA");
        q_long.extend(core::iter::repeat_n(Residue::X, 16));
        let ref_long = align_with_trace_untrimmed_reference(&q_long, &c_long, &mut scratch);
        let cache_long = ParentGotohCheckpointCache::build(&p_long, &c_long).expect("cache_long");
        align_query_to_centroid_pairs_into(
            &q_long,
            &c_long,
            Some(&cache_long),
            &mut scratch,
            &mut got_pairs,
        );
        assert_eq!(got_pairs, pairs_from_centroid_alignment(&ref_long));
    }

    #[test]
    fn regime2_parent_cache_dimension_bounds_and_n_only_edit_parity() {
        // Rectangular u16::MAX + 1 bound must return None cleanly without truncation or panic.
        let tiny = [Residue::A; 4];
        let huge = vec![Residue::A; usize::from(u16::MAX) + 1];
        assert!(ParentGotohCheckpointCache::build(&huge, &tiny).is_none());
        assert!(ParentGotohCheckpointCache::build(&tiny, &huge).is_none());

        // B1LPA6-style N-terminal-only edit (p_w == 0, s_w == 160) on divergent parent vs centroid.
        let mut rng = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = || -> usize {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            usize::try_from(rng % 20).expect("mod 20")
        };
        let centroid: Vec<Residue> = (0..220).map(|_| Residue::ALL[next()]).collect();
        let mut parent = centroid.clone();
        for i in (0..220).step_by(5) {
            parent[i] = Residue::ALL[(parent[i].as_usize() + 3) % 20];
        }
        parent.remove(90);
        parent.insert(150, Residue::W);

        let mut variant = Vec::new();
        for _ in 0..18 {
            variant.push(Residue::ALL[next()]);
        }
        variant.extend_from_slice(&parent[15..]);

        let cache = ParentGotohCheckpointCache::build(&parent, &centroid).expect("cache");
        let mut scratch = AlignerScratch::new();
        let ref_aln = align_with_trace_untrimmed_reference(&variant, &centroid, &mut scratch);
        let mut got_pairs = Vec::new();
        align_query_to_centroid_pairs_into(
            &variant,
            &centroid,
            Some(&cache),
            &mut scratch,
            &mut got_pairs,
        );
        assert_eq!(got_pairs, pairs_from_centroid_alignment(&ref_aln));
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(96))]

        #[test]
        fn prop_regime1_trimmed_gotoh_matches_full_gotoh_bit_for_bit(
            base_idxs in proptest::collection::vec(0usize..20, 60..140),
            edit_pos_frac in 0usize..100,
            del_len in 0usize..12,
            ins_idxs in proptest::collection::vec(0usize..20, 0..12),
            sub_count in 0usize..6,
            homopolymer_len in 0usize..10,
            add_x in any::<bool>(),
        ) {
            let mut centroid: Vec<Residue> = base_idxs.into_iter().map(|i| Residue::ALL[i]).collect();
            let pos = (edit_pos_frac * centroid.len()) / 100;
            if homopolymer_len > 0 && pos < centroid.len() {
                for off in 0..homopolymer_len.min(centroid.len() - pos) {
                    centroid[pos + off] = Residue::A;
                }
            }
            let end_del = (pos + del_len).min(centroid.len());
            let mut query = Vec::with_capacity(centroid.len() + ins_idxs.len());
            query.extend_from_slice(&centroid[..pos]);
            for i in ins_idxs {
                query.push(Residue::ALL[i]);
            }
            query.extend_from_slice(&centroid[end_del..]);
            for k in 0..sub_count {
                if !query.is_empty() {
                    let idx = (pos + k * 3) % query.len();
                    query[idx] = Residue::ALL[(query[idx].as_usize() + 7) % 20];
                }
            }
            if add_x && !query.is_empty() {
                let mid = query.len() / 2;
                query[mid] = Residue::X;
            }

            let mut scratch = AlignerScratch::new();
            let ref_aln = align_with_trace_untrimmed_reference(&query, &centroid, &mut scratch);
            let fast_aln = super::super::align_query_to_centroid(&query, &centroid);
            prop_assert_eq!(fast_aln, ref_aln.clone());

            let mut pairs = Vec::new();
            align_query_to_centroid_pairs_into(&query, &centroid, None, &mut scratch, &mut pairs);
            prop_assert_eq!(pairs, pairs_from_centroid_alignment(&ref_aln));
        }

        #[test]
        fn prop_regime2_parent_hoisted_matches_full_gotoh_bit_for_bit(
            cent_idxs in proptest::collection::vec(0usize..26, 24..96),
            parent_muts in proptest::collection::vec((0usize..96, 0usize..26), 0..16),
            parent_del in 0usize..4,
            edit_start_frac in 0usize..100,
            var_del in 0usize..10,
            var_ins in proptest::collection::vec(0usize..26, 0..10),
        ) {
            let centroid: Vec<Residue> = cent_idxs.into_iter().map(|i| Residue::ALL[i]).collect();
            let mut parent = centroid.clone();
            for (pos, aa) in parent_muts {
                if !parent.is_empty() {
                    let idx = pos % parent.len();
                    parent[idx] = Residue::ALL[aa];
                }
            }
            if parent.len() > parent_del + 4 && parent_del > 0 {
                let d_at = parent.len() / 3;
                parent.drain(d_at..(d_at + parent_del).min(parent.len()));
            }
            let e_pos = (edit_start_frac * parent.len()) / 100;
            let e_end = (e_pos + var_del).min(parent.len());
            let mut variant = Vec::with_capacity(parent.len() + var_ins.len());
            variant.extend_from_slice(&parent[..e_pos]);
            for aa in var_ins {
                variant.push(Residue::ALL[aa]);
            }
            variant.extend_from_slice(&parent[e_end..]);

            let mut scratch = AlignerScratch::new();
            let ref_aln = align_with_trace_untrimmed_reference(&variant, &centroid, &mut scratch);
            let cache = ParentGotohCheckpointCache::build(&parent, &centroid);
            let mut got_pairs = Vec::new();
            align_query_to_centroid_pairs_into(
                &variant,
                &centroid,
                cache.as_ref(),
                &mut scratch,
                &mut got_pairs,
            );
            prop_assert_eq!(got_pairs, pairs_from_centroid_alignment(&ref_aln));
        }
    }
}
