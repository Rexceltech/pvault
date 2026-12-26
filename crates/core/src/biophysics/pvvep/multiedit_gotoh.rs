//! Banded Global Affine-Gap Gotoh Edit Decomposer & Exact Multi-Edit Potts `UnifiedMdi`
//! Dispatcher (`pvault_core::biophysics::pvvep::multiedit_gotoh`, `INV-V83-MULTIEDIT-GOTOH-1`).
//!
//! Decomposes arbitrary WT-to-mutant protein sequence edits into strictly ascending, pairwise
//! disjoint atomic edits `(M substitutions, D deletions, I insertions)` with:
//! - Exact `O(L)` `0 ULP` zero-allocation fast-paths for WT identity, pure single deletions,
//!   pure single insertions, and provably gap-free substitution blocks (`k_mm <= 3`).
//! - Stack-first 1D contiguous banded 3-state affine-gap Gotoh DP (`C_sub = 2, C_open = 2,
//!   C_ext = 1`, `1 B/cell`, `<= 8192 B` stack buffer, `16 MiB` hard ceiling) with adaptive
//!   band doubling certified by non-strict `best_cost >= 2*C_open + (|m-n| + 2*(r+1))*C_ext`.
//! - Exact Potts `M × M − M × D + D × D` Hamiltonian algebra paired with pairwise-disjoint
//!   interval-bounded Durbin (1998) Profile-HMM Forward register-shift marginalization.

use super::indel_scoring::{
    IndelSpan, Met1OverhangGuard, RegisterShiftWindow, UnifiedMdiEvalBackend, ascii_to_aa_u8,
    score_unified_mdi_deletion_bounded_nats, score_unified_mdi_dispatch,
    score_unified_mdi_insertion_bounded_nats,
};
use super::types::NUM_AA_CHANNELS;

/// Substitution mismatch edit cost (`C_sub = 2 == 2 * C_ext`, proving unrelated substitution blocks
/// of arbitrary length can never spuriously split into `del(k) + ins(k)`).
pub(super) const GOTOH_C_SUB: i32 = 2;

/// Affine gap-open edit cost (`C_open = 2 > 0`, proving `D <-> I` transitions are strictly
/// suboptimal and every deletion/insertion pair is separated by `>= 1` `Match/Sub` column).
pub(super) const GOTOH_C_OPEN: i32 = 2;

/// Affine gap-extend edit cost per deleted/inserted residue (`C_ext = 1`).
pub(super) const GOTOH_C_EXT: i32 = 1;

/// Sentinel infinity cost bounded well below `i32::MAX` to eliminate addition overflow.
const GOTOH_INF: i32 = i32::MAX / 4;

/// Initial corridor half-width around `[min(0, n - m), max(0, n - m)]`.
const GOTOH_INIT_RADIUS: usize = 32;

/// Stack-allocated traceback budget (`8 KiB`, covering all `L <= 72` Tsuboyama assays unbanded
/// and all 28-aa `CAPSD_AAV2S` loops with `0 B` heap allocation).
const GOTOH_STACK_TRACE_BYTES: usize = 8192;

/// Stack-allocated rolling DP row width (`128` columns -> `3 KiB` stack across 6 `i32` rows).
const GOTOH_STACK_ROW_LEN: usize = 128;

/// Hard memory ceiling (`16 MiB`) for Gotoh traceback slabs on pathological extreme inputs.
const MAX_GOTOH_TRACE_BYTES: usize = 16 * 1024 * 1024;

// Traceback byte encoding (1 byte/cell):
// - bits 0..2: predecessor of M (0 = M, 1 = D, 2 = I)
// - bit 2: predecessor of D (0 = M open, 1 = D extend)
// - bit 3: predecessor of I (0 = M open, 1 = I extend)
const TB_M_MASK: u8 = 0b0011;
const TB_M_FROM_M: u8 = 0;
const TB_M_FROM_D: u8 = 1;
const TB_M_FROM_I: u8 = 2;
const TB_D_EXT: u8 = 0b0100;
const TB_I_EXT: u8 = 0b1000;

/// Pairwise-disjoint WT coordinate interval `[lo, hi]` constraining Durbin register-shift
/// marginalization and pure-overhang repeat sliding for an individual indel event.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) struct IndelShiftBounds {
    pub(super) lo: usize,
    pub(super) hi: usize,
}

impl IndelShiftBounds {
    /// Returns [`Met1OverhangGuard::Allowed`] iff no edit barrier precedes WT site `0`, preserving
    /// intact-Met1 (`del2-k` with `wt[0] == M`) N-terminal overhang eligibility.
    #[inline]
    #[must_use]
    pub(super) const fn met1_guard(self) -> Met1OverhangGuard {
        if self.lo == 0 {
            Met1OverhangGuard::Allowed
        } else {
            Met1OverhangGuard::Blocked
        }
    }
}

/// Zero-copy slice range referencing a contiguous inserted residue run inside `mut_ascii`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) struct InsertedRun {
    pub(super) wt_pos: usize,
    pub(super) mut_start: usize,
    pub(super) mut_end: usize,
}

impl InsertedRun {
    #[inline]
    #[must_use]
    pub(super) const fn len(self) -> usize {
        self.mut_end - self.mut_start
    }
}

#[derive(Copy, Clone, Debug)]
struct TrimWindow {
    ds0: usize,
    de0: usize,
    ins_start: usize,
    ins_end: usize,
}

impl TrimWindow {
    #[inline]
    const fn wt_len(self) -> usize {
        self.de0 - self.ds0
    }

    #[inline]
    const fn mut_len(self) -> usize {
        self.ins_end - self.ins_start
    }
}

/// Closed atomic edit decomposition between `wt_aa_u8` and `mut_ascii`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum SequenceEditDecomposition {
    Identity,
    PureSingleIndel {
        span: IndelSpan,
        ins_range: (usize, usize),
    },
    SubstitutionsOnly {
        subs: Vec<(usize, u8)>,
    },
    SingleIndelWithSubs {
        trim_span: IndelSpan,
        ins_range: (usize, usize),
        single_del: Option<IndelSpan>,
        single_ins: Option<InsertedRun>,
        subs: Vec<(usize, u8)>,
    },
    MultiEdit {
        subs: Vec<(usize, u8)>,
        dels: Vec<IndelSpan>,
        inss: Vec<InsertedRun>,
    },
    /// Fallback triggered only when pathological extreme mutant length exceeds
    /// `MAX_GOTOH_TRACE_BYTES` even at minimum band width.
    BudgetFallback {
        trim_span: IndelSpan,
        ins_range: (usize, usize),
    },
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum GotohState {
    Match,
    Delete,
    Insert,
}

#[derive(Copy, Clone, Debug)]
struct GotohBand {
    d_lo: isize,
    d_hi: isize,
    stride: usize,
    unbanded: bool,
}

impl GotohBand {
    fn new(m: usize, n: usize, radius: usize) -> Self {
        let diff_nm = n.cast_signed() - m.cast_signed();
        let rad = radius.cast_signed();
        let d_lo = diff_nm.min(0).saturating_sub(rad);
        let d_hi = diff_nm.max(0).saturating_add(rad);
        let raw_width = d_hi.saturating_sub(d_lo).saturating_add(1);
        let full_n = n + 1;
        if raw_width <= 0 || raw_width.cast_unsigned() >= full_n {
            Self {
                d_lo: 0,
                d_hi: n.cast_signed(),
                stride: full_n,
                unbanded: true,
            }
        } else {
            Self {
                d_lo,
                d_hi,
                stride: raw_width.cast_unsigned(),
                unbanded: false,
            }
        }
    }

    #[inline]
    fn row_bounds(self, i: usize, n: usize) -> (usize, usize) {
        if self.unbanded {
            return (0, n);
        }
        let ii = i.cast_signed();
        let j_lo = ii.saturating_add(self.d_lo).max(0).cast_unsigned();
        let j_hi = ii
            .saturating_add(self.d_hi)
            .min(n.cast_signed())
            .max(0)
            .cast_unsigned();
        (j_lo, j_hi)
    }

    #[inline]
    fn col(self, i: usize, j: usize) -> usize {
        if self.unbanded {
            j
        } else {
            j.cast_signed()
                .wrapping_sub(i.cast_signed().wrapping_add(self.d_lo))
                .cast_unsigned()
        }
    }

    #[inline]
    fn diag_prev_col(self, col: usize) -> Option<usize> {
        if self.unbanded {
            col.checked_sub(1)
        } else {
            Some(col)
        }
    }

    #[inline]
    fn vert_prev_col(self, col: usize) -> Option<usize> {
        if self.unbanded {
            Some(col)
        } else {
            let c = col + 1;
            (c < self.stride).then_some(c)
        }
    }
}

struct RollingGotohRows {
    stack: [i32; GOTOH_STACK_ROW_LEN * 6],
    heap: Vec<i32>,
    stride: usize,
}

impl RollingGotohRows {
    fn new(stride: usize) -> Self {
        if stride <= GOTOH_STACK_ROW_LEN {
            Self {
                stack: [GOTOH_INF; GOTOH_STACK_ROW_LEN * 6],
                heap: Vec::new(),
                stride,
            }
        } else {
            Self {
                stack: [GOTOH_INF; GOTOH_STACK_ROW_LEN * 6],
                heap: vec![GOTOH_INF; stride * 6],
                stride,
            }
        }
    }

    #[inline]
    fn split_prev_curr(&mut self) -> (&mut [i32], &mut [i32]) {
        let half = self.stride * 3;
        if self.heap.is_empty() {
            self.stack[..half * 2].split_at_mut(half)
        } else {
            self.heap.split_at_mut(half)
        }
    }
}

struct TraceSlab {
    stack: [u8; GOTOH_STACK_TRACE_BYTES],
    stack_len: usize,
    heap: Vec<u8>,
}

impl TraceSlab {
    fn new(len: usize) -> Self {
        if len <= GOTOH_STACK_TRACE_BYTES {
            Self {
                stack: [0u8; GOTOH_STACK_TRACE_BYTES],
                stack_len: len,
                heap: Vec::new(),
            }
        } else {
            Self {
                stack: [0u8; GOTOH_STACK_TRACE_BYTES],
                stack_len: 0,
                heap: vec![0u8; len],
            }
        }
    }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        if self.heap.is_empty() {
            &self.stack[..self.stack_len]
        } else {
            self.heap.as_slice()
        }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.heap.is_empty() {
            &mut self.stack[..self.stack_len]
        } else {
            self.heap.as_mut_slice()
        }
    }
}

struct GotohRowStepCtx<'a> {
    i: usize,
    wt_i: u8,
    mut_win: &'a [u8],
    band: GotohBand,
}

fn fill_gotoh_row(
    ctx: &GotohRowStepCtx<'_>,
    prev_buf: &[i32],
    curr_buf: &mut [i32],
    tb_row: &mut [u8],
) {
    let stride = ctx.band.stride;
    curr_buf.fill(GOTOH_INF);
    let (pm, prest) = prev_buf.split_at(stride);
    let (pd, pi) = prest.split_at(stride);
    let (cm, crest) = curr_buf.split_at_mut(stride);
    let (cd, ci) = crest.split_at_mut(stride);

    let (j_lo, j_hi) = ctx.band.row_bounds(ctx.i, ctx.mut_win.len());
    for j in j_lo..=j_hi {
        let col = ctx.band.col(ctx.i, j);
        let mut tb_cell = 0u8;

        if j == 0 {
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_possible_wrap,
                reason = "i <= m <= MAX_VEP_SEQ_LEN (4096) fits losslessly in i32"
            )]
            let ii = ctx.i as i32;
            cd[col] = GOTOH_C_OPEN + ii * GOTOH_C_EXT;
            if ctx.i > 1 {
                tb_cell |= TB_D_EXT;
            }
            tb_row[col] = tb_cell;
            continue;
        }

        // State M[i, j]: tie-break M > D > I.
        if let Some(dcol) = ctx.band.diag_prev_col(col) {
            let mut best_prev = pm[dcol];
            let mut from_bits = TB_M_FROM_M;
            if pd[dcol] < best_prev {
                best_prev = pd[dcol];
                from_bits = TB_M_FROM_D;
            }
            if pi[dcol] < best_prev {
                best_prev = pi[dcol];
                from_bits = TB_M_FROM_I;
            }
            if best_prev < GOTOH_INF {
                let sub_cost = if ctx.wt_i == ascii_to_aa_u8(ctx.mut_win[j - 1]) {
                    0
                } else {
                    GOTOH_C_SUB
                };
                cm[col] = best_prev + sub_cost;
                tb_cell |= from_bits;
            }
        }

        // State D[i, j]: extend D beats open from M on tie.
        if let Some(vcol) = ctx.band.vert_prev_col(col) {
            let ext_cost = if pd[vcol] < GOTOH_INF {
                pd[vcol] + GOTOH_C_EXT
            } else {
                GOTOH_INF
            };
            let open_cost = if pm[vcol] < GOTOH_INF {
                pm[vcol] + GOTOH_C_OPEN + GOTOH_C_EXT
            } else {
                GOTOH_INF
            };
            if open_cost < ext_cost {
                cd[col] = open_cost;
            } else if ext_cost < GOTOH_INF {
                cd[col] = ext_cost;
                tb_cell |= TB_D_EXT;
            }
        }

        // State I[i, j]: extend I beats open from M on tie.
        if col > 0 {
            let hcol = col - 1;
            let ext_cost = if ci[hcol] < GOTOH_INF {
                ci[hcol] + GOTOH_C_EXT
            } else {
                GOTOH_INF
            };
            let open_cost = if cm[hcol] < GOTOH_INF {
                cm[hcol] + GOTOH_C_OPEN + GOTOH_C_EXT
            } else {
                GOTOH_INF
            };
            if open_cost < ext_cost {
                ci[col] = open_cost;
            } else if ext_cost < GOTOH_INF {
                ci[col] = ext_cost;
                tb_cell |= TB_I_EXT;
            }
        }

        tb_row[col] = tb_cell;
    }
}

/// Runs a single pass of banded 3-state affine-gap Gotoh DP on `wt_win` (len `m`) vs `mut_win`
/// (len `n`), returning `(best_cost, end_state, trace_slab)`.
fn run_banded_gotoh_pass(
    wt_win: &[u8],
    mut_win: &[u8],
    band: GotohBand,
) -> (i32, GotohState, TraceSlab) {
    let m = wt_win.len();
    let n = mut_win.len();
    let stride = band.stride;
    let mut trace = TraceSlab::new((m + 1) * stride);
    let tb = trace.as_mut_slice();
    let mut rows = RollingGotohRows::new(stride);
    let mut prev_is_first = true;

    // Initialize row 0: M[0, 0] = 0; I[0, j] = C_open + j * C_ext for j >= 1.
    {
        let (buf_a, _) = rows.split_prev_curr();
        let (pm, rest) = buf_a.split_at_mut(stride);
        let (_, pi) = rest.split_at_mut(stride);
        let (j_lo0, j_hi0) = band.row_bounds(0, n);
        for j in j_lo0..=j_hi0 {
            let col = band.col(0, j);
            if j == 0 {
                pm[col] = 0;
            } else {
                #[expect(
                    clippy::cast_possible_truncation,
                    clippy::cast_possible_wrap,
                    reason = "j <= n <= MAX_GOTOH_TRACE_BYTES fits losslessly in i32"
                )]
                let jj = j as i32;
                pi[col] = GOTOH_C_OPEN + jj * GOTOH_C_EXT;
                if j > 1 {
                    tb[col] |= TB_I_EXT;
                }
            }
        }
    }

    for (idx, &wt_i) in wt_win.iter().enumerate() {
        let i = idx + 1;
        let (buf_a, buf_b) = rows.split_prev_curr();
        let (prev_buf, curr_buf) = if prev_is_first {
            (buf_a, buf_b)
        } else {
            (buf_b, buf_a)
        };
        let step_ctx = GotohRowStepCtx {
            i,
            wt_i,
            mut_win,
            band,
        };
        fill_gotoh_row(
            &step_ctx,
            prev_buf,
            curr_buf,
            &mut tb[i * stride..(i + 1) * stride],
        );
        prev_is_first = !prev_is_first;
    }

    let (buf_a, buf_b) = rows.split_prev_curr();
    let final_buf = if prev_is_first { buf_a } else { buf_b };
    let end_col = band.col(m, n);
    let end_m = final_buf[end_col];
    let end_d = final_buf[stride + end_col];
    let end_i = final_buf[2 * stride + end_col];
    let mut best_cost = end_m;
    let mut end_state = GotohState::Match;
    if end_d < best_cost {
        best_cost = end_d;
        end_state = GotohState::Delete;
    }
    if end_i < best_cost {
        best_cost = end_i;
        end_state = GotohState::Insert;
    }
    (best_cost, end_state, trace)
}

fn collect_traceback_ops(
    win: TrimWindow,
    band: GotohBand,
    end_state: GotohState,
    trace: &TraceSlab,
) -> Vec<GotohState> {
    let m = win.wt_len();
    let n = win.mut_len();
    let tb = trace.as_slice();
    let stride = band.stride;

    let mut rev_ops: Vec<GotohState> = Vec::with_capacity(m + n);
    let mut i = m;
    let mut j = n;
    let mut state = end_state;
    while i > 0 || j > 0 {
        let cell = tb[i * stride + band.col(i, j)];
        rev_ops.push(state);
        match state {
            GotohState::Match => {
                let prev = match cell & TB_M_MASK {
                    TB_M_FROM_D => GotohState::Delete,
                    TB_M_FROM_I => GotohState::Insert,
                    _ => GotohState::Match,
                };
                i -= 1;
                j -= 1;
                state = prev;
            }
            GotohState::Delete => {
                let prev = if (cell & TB_D_EXT) != 0 {
                    GotohState::Delete
                } else {
                    GotohState::Match
                };
                i -= 1;
                state = prev;
            }
            GotohState::Insert => {
                let prev = if (cell & TB_I_EXT) != 0 {
                    GotohState::Insert
                } else {
                    GotohState::Match
                };
                j -= 1;
                state = prev;
            }
        }
    }
    rev_ops
}

/// Reconstructs strictly ascending `(subs, dels, inss)` from a completed Gotoh traceback slab.
fn traceback_gotoh_edits(
    wt_aa_u8: &[u8],
    mut_ascii: &[u8],
    win: TrimWindow,
    band: GotohBand,
    end_state: GotohState,
    trace: &TraceSlab,
) -> (Vec<(usize, u8)>, Vec<IndelSpan>, Vec<InsertedRun>) {
    let seq_len = wt_aa_u8.len();
    let rev_ops = collect_traceback_ops(win, band, end_state, trace);

    let mut subs: Vec<(usize, u8)> = Vec::new();
    let mut dels: Vec<IndelSpan> = Vec::new();
    let mut inss: Vec<InsertedRun> = Vec::new();
    let mut cur_i = 0usize;
    let mut cur_j = 0usize;
    let mut open_del: Option<usize> = None;
    let mut open_ins: Option<(usize, usize)> = None;

    for op in rev_ops.into_iter().rev() {
        match op {
            GotohState::Match => {
                if let Some(d_start) = open_del.take() {
                    dels.push(IndelSpan::new_clamped(
                        win.ds0 + d_start,
                        win.ds0 + cur_i,
                        seq_len,
                    ));
                }
                if let Some((i_wt, i_start)) = open_ins.take() {
                    inss.push(InsertedRun {
                        wt_pos: win.ds0 + i_wt,
                        mut_start: win.ins_start + i_start,
                        mut_end: win.ins_start + cur_j,
                    });
                }
                let wt_pos = win.ds0 + cur_i;
                let wt_aa = wt_aa_u8[wt_pos];
                let alt_aa = ascii_to_aa_u8(mut_ascii[win.ins_start + cur_j]);
                if usize::from(wt_aa) < NUM_AA_CHANNELS
                    && usize::from(alt_aa) < NUM_AA_CHANNELS
                    && wt_aa != alt_aa
                {
                    subs.push((wt_pos, alt_aa));
                }
                cur_i += 1;
                cur_j += 1;
            }
            GotohState::Delete => {
                if let Some((i_wt, i_start)) = open_ins.take() {
                    inss.push(InsertedRun {
                        wt_pos: win.ds0 + i_wt,
                        mut_start: win.ins_start + i_start,
                        mut_end: win.ins_start + cur_j,
                    });
                }
                open_del.get_or_insert(cur_i);
                cur_i += 1;
            }
            GotohState::Insert => {
                if let Some(d_start) = open_del.take() {
                    dels.push(IndelSpan::new_clamped(
                        win.ds0 + d_start,
                        win.ds0 + cur_i,
                        seq_len,
                    ));
                }
                open_ins.get_or_insert((cur_i, cur_j));
                cur_j += 1;
            }
        }
    }
    if let Some(d_start) = open_del.take() {
        dels.push(IndelSpan::new_clamped(
            win.ds0 + d_start,
            win.ds0 + cur_i,
            seq_len,
        ));
    }
    if let Some((i_wt, i_start)) = open_ins.take() {
        inss.push(InsertedRun {
            wt_pos: win.ds0 + i_wt,
            mut_start: win.ins_start + i_start,
            mut_end: win.ins_start + cur_j,
        });
    }
    (subs, dels, inss)
}

fn trim_wt_mut_window(wt_aa_u8: &[u8], mut_ascii: &[u8]) -> TrimWindow {
    let seq_len = wt_aa_u8.len();
    let mut_len = mut_ascii.len();
    let min_len = seq_len.min(mut_len);
    let mut prefix = 0usize;
    while prefix < min_len && wt_aa_u8[prefix] == ascii_to_aa_u8(mut_ascii[prefix]) {
        prefix += 1;
    }
    let max_suffix = (seq_len - prefix).min(mut_len - prefix);
    let mut suffix = 0usize;
    while suffix < max_suffix
        && wt_aa_u8[seq_len - 1 - suffix] == ascii_to_aa_u8(mut_ascii[mut_len - 1 - suffix])
    {
        suffix += 1;
    }
    let ds0 = prefix.min(seq_len);
    let de0 = seq_len.saturating_sub(suffix).max(ds0).min(seq_len);
    let ins_start = prefix;
    let ins_end = mut_len.saturating_sub(suffix).max(ins_start);
    TrimWindow {
        ds0,
        de0,
        ins_start,
        ins_end,
    }
}

/// Exact FP-2 fast-path: `k_mm <= 3` on a maximally trimmed equal-length window is provably
/// gap-free (`k_mm * C_sub <= 6 == 2 * (C_open + C_ext)` and terminal `M > D > I` tie-break).
fn try_fast_gap_free_subs(
    wt_aa_u8: &[u8],
    mut_ascii: &[u8],
    win: TrimWindow,
) -> Option<Vec<(usize, u8)>> {
    let m = win.wt_len();
    if m != win.mut_len() {
        return None;
    }
    let mut k_mm = 0usize;
    for t in 0..m {
        if wt_aa_u8[win.ds0 + t] != ascii_to_aa_u8(mut_ascii[win.ins_start + t]) {
            k_mm += 1;
            if k_mm > 3 {
                return None;
            }
        }
    }
    let mut subs = Vec::with_capacity(k_mm);
    for t in 0..m {
        let wt = wt_aa_u8[win.ds0 + t];
        let alt = ascii_to_aa_u8(mut_ascii[win.ins_start + t]);
        if usize::from(wt) < NUM_AA_CHANNELS && usize::from(alt) < NUM_AA_CHANNELS && wt != alt {
            subs.push((win.ds0 + t, alt));
        }
    }
    Some(subs)
}

/// Decomposes `(wt_aa_u8, mut_ascii)` into canonical atomic edits using `O(L)` fast-paths
/// followed by adaptive banded global affine-gap Gotoh DP (`INV-V83-MULTIEDIT-GOTOH-1`).
#[must_use]
pub(super) fn decompose_sequence_edits(
    wt_aa_u8: &[u8],
    mut_ascii: &[u8],
) -> SequenceEditDecomposition {
    let seq_len = wt_aa_u8.len();
    let win = trim_wt_mut_window(wt_aa_u8, mut_ascii);
    let m = win.wt_len();
    let n = win.mut_len();
    let trim_span = IndelSpan::new_clamped(win.ds0, win.de0, seq_len);
    let ins_range = (win.ins_start, win.ins_end);

    if m == 0 && n == 0 {
        return SequenceEditDecomposition::Identity;
    }
    if m == 0 || n == 0 {
        return SequenceEditDecomposition::PureSingleIndel {
            span: trim_span,
            ins_range,
        };
    }
    if let Some(subs) = try_fast_gap_free_subs(wt_aa_u8, mut_ascii, win) {
        return SequenceEditDecomposition::SubstitutionsOnly { subs };
    }

    let delta_len = m.abs_diff(n);
    let min_stride = (delta_len + 1).min(n + 1);
    let Some(min_bytes) = (m + 1).checked_mul(min_stride) else {
        return SequenceEditDecomposition::BudgetFallback {
            trim_span,
            ins_range,
        };
    };
    if min_bytes > MAX_GOTOH_TRACE_BYTES {
        return SequenceEditDecomposition::BudgetFallback {
            trim_span,
            ins_range,
        };
    }

    let max_stride = MAX_GOTOH_TRACE_BYTES / (m + 1);
    let max_radius = max_stride.saturating_sub(delta_len + 1) / 2;
    let wt_win = &wt_aa_u8[win.ds0..win.de0];
    let mut_win = &mut_ascii[win.ins_start..win.ins_end];

    let mut radius = GOTOH_INIT_RADIUS.min(max_radius);
    let (final_band, final_end_state, final_trace) = loop {
        let band = GotohBand::new(m, n, radius);
        let (best_cost, end_state, trace) = run_banded_gotoh_pass(wt_win, mut_win, band);
        if band.unbanded {
            break (band, end_state, trace);
        }
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "delta_len and radius bounded by MAX_GOTOH_TRACE_BYTES so 2*(radius+1)+delta_len fits in i32"
        )]
        let cert_bound =
            2 * GOTOH_C_OPEN + (delta_len as i32 + 2 * (radius as i32 + 1)) * GOTOH_C_EXT;
        if best_cost < cert_bound || radius >= max_radius {
            break (band, end_state, trace);
        }
        radius = radius.saturating_mul(2).min(max_radius);
    };

    let (subs, dels, inss) = traceback_gotoh_edits(
        wt_aa_u8,
        mut_ascii,
        win,
        final_band,
        final_end_state,
        &final_trace,
    );

    if dels.is_empty() && inss.is_empty() {
        SequenceEditDecomposition::SubstitutionsOnly { subs }
    } else if dels.len() == 1 && inss.is_empty() {
        SequenceEditDecomposition::SingleIndelWithSubs {
            trim_span,
            ins_range,
            single_del: Some(dels[0]),
            single_ins: None,
            subs,
        }
    } else if dels.is_empty() && inss.len() == 1 {
        SequenceEditDecomposition::SingleIndelWithSubs {
            trim_span,
            ins_range,
            single_del: None,
            single_ins: Some(inss[0]),
            subs,
        }
    } else {
        SequenceEditDecomposition::MultiEdit { subs, dels, inss }
    }
}

#[derive(Copy, Clone, Debug)]
struct OrderedIndelEvent {
    start: usize,
    end: usize,
    is_del: bool,
    idx: usize,
}

fn merge_ordered_indel_events(dels: &[IndelSpan], inss: &[InsertedRun]) -> Vec<OrderedIndelEvent> {
    let mut events = Vec::with_capacity(dels.len() + inss.len());
    let mut di = 0usize;
    let mut ii = 0usize;
    while di < dels.len() && ii < inss.len() {
        if dels[di].start() <= inss[ii].wt_pos {
            events.push(OrderedIndelEvent {
                start: dels[di].start(),
                end: dels[di].end(),
                is_del: true,
                idx: di,
            });
            di += 1;
        } else {
            events.push(OrderedIndelEvent {
                start: inss[ii].wt_pos,
                end: inss[ii].wt_pos,
                is_del: false,
                idx: ii,
            });
            ii += 1;
        }
    }
    while di < dels.len() {
        events.push(OrderedIndelEvent {
            start: dels[di].start(),
            end: dels[di].end(),
            is_del: true,
            idx: di,
        });
        di += 1;
    }
    while ii < inss.len() {
        events.push(OrderedIndelEvent {
            start: inss[ii].wt_pos,
            end: inss[ii].wt_pos,
            is_del: false,
            idx: ii,
        });
        ii += 1;
    }
    events
}

/// Computes strictly pairwise-disjoint [`IndelShiftBounds`] for every deletion and insertion in a
/// multi-edit decomposition (`INV-V83-EXACT-POTTS-MULTIEDIT-3`).
fn compute_indel_shift_bounds(
    seq_len: usize,
    subs: &[(usize, u8)],
    dels: &[IndelSpan],
    inss: &[InsertedRun],
) -> (Vec<IndelShiftBounds>, Vec<IndelShiftBounds>) {
    let events = merge_ordered_indel_events(dels, inss);
    let mut del_bounds = vec![IndelShiftBounds { lo: 0, hi: seq_len }; dels.len()];
    let mut ins_bounds = vec![IndelShiftBounds { lo: 0, hi: seq_len }; inss.len()];

    for (r, ev) in events.iter().enumerate() {
        let mut lo = 0usize;
        let mut hi = seq_len;

        if r > 0 {
            let prev_end = events[r - 1].end;
            if prev_end < ev.start {
                let mid = prev_end + (ev.start - prev_end) / 2;
                lo = lo.max(mid + 1);
            } else {
                lo = lo.max(ev.start);
            }
        }
        if r + 1 < events.len() {
            let next_start = events[r + 1].start;
            if ev.end < next_start {
                let mid = ev.end + (next_start - ev.end) / 2;
                hi = hi.min(mid);
            } else {
                hi = hi.min(ev.end);
            }
        }

        let left_sub_idx = subs.partition_point(|&(p, _)| p < ev.start);
        if left_sub_idx > 0 {
            lo = lo.max(subs[left_sub_idx - 1].0 + 1);
        }
        let right_sub_idx = subs.partition_point(|&(p, _)| p < ev.end);
        if right_sub_idx < subs.len() {
            hi = hi.min(subs[right_sub_idx].0);
        }

        let bounds = IndelShiftBounds {
            lo: lo.min(ev.start),
            hi: hi.max(ev.end),
        };
        if ev.is_del {
            del_bounds[ev.idx] = bounds;
        } else {
            ins_bounds[ev.idx] = bounds;
        }
    }

    (del_bounds, ins_bounds)
}

#[derive(Copy, Clone)]
pub(super) struct MultiEditParts<'a> {
    pub(super) subs: &'a [(usize, u8)],
    pub(super) dels: &'a [IndelSpan],
    pub(super) inss: &'a [InsertedRun],
}

/// Evaluates exact `M × M − M × D + D × D` Potts Hamiltonian + disjoint interval-bounded
/// `UnifiedMdi` deletion and insertion marginals over `parts` in calibrated `T = 1.0`
/// physical nats (`INV-V83-EXACT-POTTS-MULTIEDIT-3`).
pub(super) fn score_multiedit_unified_mdi_nats<B: UnifiedMdiEvalBackend>(
    views: &B,
    wt_aa_u8: &[u8],
    mut_ascii: &[u8],
    parts: MultiEditParts<'_>,
    window: RegisterShiftWindow,
) -> f64 {
    let seq_len = wt_aa_u8.len();
    let (del_bounds, ins_bounds) =
        compute_indel_shift_bounds(seq_len, parts.subs, parts.dels, parts.inss);
    let exempt_end = views.min_del_shift_start();

    let mut total = views.eval_subs_nats(parts.subs);
    let mut eff_potts_dels: Vec<IndelSpan> = Vec::with_capacity(parts.dels.len());

    for (&raw_del, &bounds) in parts.dels.iter().zip(del_bounds.iter()) {
        if let Some(eff_potts) = views.effective_potts_del_span(raw_del, bounds) {
            eff_potts_dels.push(eff_potts);
        }
        let cropped_del = if exempt_end > 0 && raw_del.start() < exempt_end {
            if raw_del.end() <= exempt_end {
                continue;
            }
            IndelSpan::new_clamped(exempt_end, raw_del.end(), seq_len)
        } else {
            raw_del
        };
        let eff_bounds = IndelShiftBounds {
            lo: bounds.lo.max(exempt_end),
            hi: bounds.hi,
        };
        total += score_unified_mdi_deletion_bounded_nats(
            views,
            wt_aa_u8,
            cropped_del,
            eff_bounds,
            bounds.met1_guard(),
            window,
        );
    }

    if !parts.subs.is_empty() {
        for &eff_del in &eff_potts_dels {
            total -= views.eval_md_coupling_nats(eff_del, parts.subs);
        }
    }
    if eff_potts_dels.len() >= 2 {
        total += views.eval_cross_dd_nats(&eff_potts_dels);
    }

    for (&ins_run, &bounds) in parts.inss.iter().zip(ins_bounds.iter()) {
        if ins_run.len() == 0 || ins_run.wt_pos == 0 || ins_run.wt_pos >= seq_len {
            continue;
        }
        let ins_slice = &mut_ascii[ins_run.mut_start..ins_run.mut_end];
        total += score_unified_mdi_insertion_bounded_nats(
            views,
            wt_aa_u8,
            ins_run.wt_pos,
            ins_slice,
            bounds,
            window,
        );
    }

    total
}

/// Shared SSOT sequence-level dispatcher over a precomputed [`SequenceEditDecomposition`]
/// shared by both live [`super::pvvep08_fusion::Pvvep08FusedOutput`] and decoded `PVVL01`
/// [`super::landscape_wire::PvvlLandscapeView`] backends (`INV-V83-ZERO-COPY-SSOT-4`).
pub(super) fn score_decomposed_sequence_edit_dispatch<B: UnifiedMdiEvalBackend>(
    views: &B,
    wt_aa_u8: &[u8],
    mut_ascii: &[u8],
    decomp: &SequenceEditDecomposition,
    window: RegisterShiftWindow,
) -> f64 {
    let seq_len = wt_aa_u8.len();
    match decomp {
        SequenceEditDecomposition::Identity => 0.0,
        SequenceEditDecomposition::SubstitutionsOnly { subs } => views.eval_subs_nats(subs),
        SequenceEditDecomposition::PureSingleIndel { span, ins_range } => {
            let ins_slice = &mut_ascii[ins_range.0..ins_range.1];
            if span.is_empty()
                && (ins_slice.is_empty() || span.start() == 0 || span.start() >= seq_len)
            {
                return 0.0;
            }
            let exempt_end = views.min_del_shift_start();
            let eff_span = if ins_slice.is_empty() && exempt_end > 0 && span.start() < exempt_end {
                if span.end() <= exempt_end {
                    return 0.0;
                }
                IndelSpan::new_clamped(exempt_end, span.end(), seq_len)
            } else {
                *span
            };
            score_unified_mdi_dispatch(views, wt_aa_u8, eff_span, ins_slice, window)
        }
        SequenceEditDecomposition::SingleIndelWithSubs {
            trim_span,
            ins_range,
            single_del,
            single_ins,
            subs,
        } => {
            let use_multiedit = if single_del.is_some() {
                views.has_audit_indel_policy()
            } else if let Some(ins_run) = single_ins {
                ins_run.wt_pos == 0 || ins_run.wt_pos >= seq_len
            } else {
                false
            };
            if use_multiedit {
                let mut del_arr = [IndelSpan::new_clamped(0, 0, 0); 1];
                let dels = if let Some(d) = single_del {
                    del_arr[0] = *d;
                    &del_arr[..1]
                } else {
                    &[][..]
                };
                let mut ins_arr = [InsertedRun {
                    wt_pos: 0,
                    mut_start: 0,
                    mut_end: 0,
                }; 1];
                let inss = if let Some(ins) = single_ins {
                    ins_arr[0] = *ins;
                    &ins_arr[..1]
                } else {
                    &[][..]
                };
                score_multiedit_unified_mdi_nats(
                    views,
                    wt_aa_u8,
                    mut_ascii,
                    MultiEditParts { subs, dels, inss },
                    window,
                )
            } else {
                let ins_slice = &mut_ascii[ins_range.0..ins_range.1];
                score_unified_mdi_dispatch(views, wt_aa_u8, *trim_span, ins_slice, window)
            }
        }
        SequenceEditDecomposition::MultiEdit { subs, dels, inss } => {
            score_multiedit_unified_mdi_nats(
                views,
                wt_aa_u8,
                mut_ascii,
                MultiEditParts { subs, dels, inss },
                window,
            )
        }
        SequenceEditDecomposition::BudgetFallback {
            trim_span,
            ins_range,
        } => {
            let ins_slice = &mut_ascii[ins_range.0..ins_range.1];
            score_unified_mdi_dispatch(views, wt_aa_u8, *trim_span, ins_slice, window)
        }
    }
}
