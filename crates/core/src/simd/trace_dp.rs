//! Cross-ISA SIMD (`AVX2`, `SSE2`, `aarch64 NEON`, `wasm32 simd128`) Pass-2 Affine-Gap Gotoh
//! Traceback DP Kernels (`pvault_core::simd::trace_dp`, `INV-SIMD-PASS2-TRACE-EXACT-1`).
//!
//! Provides two complementary bit-exact traceback tiers:
//! 1. **Full-Matrix 16-Bit `i16` Traceback** (`fill_uniform_i16_trace_matrix_simd`): 16-lane
//!    2-row register-pipelined `AVX2`, 8-lane `SSE2`, 8-lane `aarch64 NEON`, and 8-lane
//!    `wasm32 simd128` for `query_len.max(centroid_len) <= MAX_I16_SCORE_ONLY_DP_LEN` (`1,024`)
//!    guarded by closed-form `i64` non-saturation bounds (`can_use_uniform_i16_trace_simd`,
//!    `INV-SIMD-PASS2-TRACE-I16-BOUNDS-2`).
//! 2. **Row-Level 32-Bit `i32` Traceback** (`step_trace_row_uniform_i32_simd`): 8-lane `AVX2`,
//!    4-lane `SSE2`, 4-lane `aarch64 NEON`, and 4-lane `wasm32 simd128` with exact scalar tail
//!    and fallback for `> 1,024 aa` sequences, PSSM traceback, and extreme custom weights.

#[cfg(any(
    all(target_arch = "x86_64", target_feature = "avx2"),
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
use super::residue_slice_as_u8;
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
use super::striped_dp::kogge_stone_e_scan_i16_neon;
use super::striped_dp::{
    MAX_I16_SCORE_ONLY_DP_LEN, NEG_INF_I16, PrecomputedSimdRowI16, select_max_i16, select_max_i32,
};
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
use super::striped_dp::{kogge_stone_e_scan_avx2, kogge_stone_e_scan_i16_avx2};
use crate::types::Residue;

/// Packed direction trace bitflags per DP matrix cell `(q_idx, c_idx)`.
///
/// - Bits `0..2` (`TRACE_PREDECESSOR_MASK = 0b0011`): `H` predecessor state
///   (`0 = MatchOrSub`, `1 = DeleteFromQuery`, `2 = InsertInCentroid`, `3 = Stop`).
/// - Bit `2` (`TRACE_EXTEND_E = 0b0100`): `E` came from extending `E` (`1`) vs opening from `H` (`0`).
/// - Bit `3` (`TRACE_EXTEND_F = 0b1000`): `F` came from extending `F` (`1`) vs opening from `H` (`0`).
pub(crate) const TRACE_PRED_MATCH_OR_SUB: u8 = 0;
pub(crate) const TRACE_PRED_DELETE_FROM_QUERY: u8 = 1;
pub(crate) const TRACE_PRED_INSERT_IN_CENTROID: u8 = 2;
pub(crate) const TRACE_PRED_STOP: u8 = 3;
pub(crate) const TRACE_PREDECESSOR_MASK: u8 = 0b0011;
pub(crate) const TRACE_EXTEND_E: u8 = 1 << 2;
pub(crate) const TRACE_EXTEND_F: u8 = 1 << 3;

/// Cohesive row parameters for a 32-bit `i32` vectorized Pass-2 uniform-gap Gotoh traceback sweep
/// (`INV-SIMD-PASS2-TRACE-EXACT-1`).
#[derive(Copy, Clone, Debug)]
pub struct TraceRowSimdParams<'a> {
    pub scores_q: &'a [i8; Residue::COUNT],
    pub q_bias: i8,
    pub gap_open: i32,
    pub gap_ext: i32,
    pub e_open: i32,
    pub e_ext: i32,
    pub neg_inf: i32,
}

/// Mutable 32-bit `i32` row carry scalars and slice views for a Pass-2 uniform-gap Gotoh
/// traceback sweep (`INV-SIMD-PASS2-TRACE-EXACT-1`).
#[derive(Debug)]
pub struct TraceRowSimdState<'a> {
    pub prev_h_diag: i32,
    pub e_val: i32,
    pub h_left: i32,
    pub h_row: &'a mut [i32],
    pub f_row: &'a mut [i32],
    pub row_trace: &'a mut [u8],
}

/// Mutable scratch views for full-matrix 16-bit `i16` Pass-2 uniform-gap Gotoh traceback
/// (`INV-SIMD-PASS2-TRACE-I16-BOUNDS-2`).
#[derive(Debug)]
pub struct TraceMatrixI16Scratch<'a> {
    pub h_row: &'a mut [i16],
    pub f_row: &'a mut [i16],
    pub trace: &'a mut [u8],
}

macro_rules! pack_trace_byte_body {
    ($diag:expr, $best_gap:expr, $f_curr:expr, $e_curr:expr, $ext_e:expr, $ext_f:expr) => {{
        let is_gap = ($diag < $best_gap) as u8;
        let is_ins = ($f_curr < $e_curr) as u8;
        let pred = is_gap + (is_gap & is_ins);
        pred | (($ext_e as u8) << 2) | (($ext_f as u8) << 3)
    }};
}

/// Branchlessly encodes the Gotoh `H` predecessor state (`0 = MatchOrSub`, `1 = DeleteFromQuery`,
/// `2 = InsertInCentroid`) and `(ext_e, ext_f)` trace bitflags into a single `u8`.
#[inline]
#[must_use]
pub(crate) const fn pack_trace_byte_i32(
    diag: i32,
    best_gap: i32,
    f_curr: i32,
    e_curr: i32,
    ext_e: bool,
    ext_f: bool,
) -> u8 {
    pack_trace_byte_body!(diag, best_gap, f_curr, e_curr, ext_e, ext_f)
}

/// Branchlessly encodes 16-bit Gotoh `H` predecessor and `(ext_e, ext_f)` trace bitflags into a
/// single `u8` using the shared `pack_trace_byte_body!` SSOT without `i16 -> i32` widening.
#[inline]
#[must_use]
pub(crate) const fn pack_trace_byte_i16(
    diag: i16,
    best_gap: i16,
    f_curr: i16,
    e_curr: i16,
    ext_e: bool,
    ext_f: bool,
) -> u8 {
    pack_trace_byte_body!(diag, best_gap, f_curr, e_curr, ext_e, ext_f)
}

/// Verifies closed-form `i64` non-saturation and sentinel headroom preconditions required for
/// 16-bit `i16` full-matrix Pass-2 traceback to match exact `i32` scalar traceback byte-for-byte
/// (`INV-SIMD-PASS2-TRACE-I16-BOUNDS-2`).
#[inline]
#[must_use]
pub fn can_use_uniform_i16_trace_simd(rows: &[PrecomputedSimdRowI16], centroid_len: usize) -> bool {
    let q_len = rows.len();
    if q_len == 0
        || centroid_len == 0
        || q_len > MAX_I16_SCORE_ONLY_DP_LEN
        || centroid_len > MAX_I16_SCORE_ONLY_DP_LEN
    {
        return false;
    }
    let mut max_pos_sub = 0i64;
    let mut min_neg_sub = 0i64;
    let mut min_gap_first = 0i64;
    let mut min_gap_ext = 0i64;

    for row in rows {
        if row.gap_open > 0 || row.gap_ext > 0 || row.gap_ext < -16 {
            return false;
        }
        let gap_first = i64::from(row.gap_open) + i64::from(row.gap_ext);
        if gap_first < -128 {
            return false;
        }
        if gap_first < min_gap_first {
            min_gap_first = gap_first;
        }
        if i64::from(row.gap_ext) < min_gap_ext {
            min_gap_ext = i64::from(row.gap_ext);
        }
        for &v in &row.lut_lo {
            let vi = i64::from(v);
            if vi > max_pos_sub {
                max_pos_sub = vi;
            }
            if vi < min_neg_sub {
                min_neg_sub = vi;
            }
        }
        for &v in &row.lut_hi[..10] {
            let vi = i64::from(v);
            if vi > max_pos_sub {
                max_pos_sub = vi;
            }
            if vi < min_neg_sub {
                min_neg_sub = vi;
            }
        }
    }

    let Ok(min_dim) = i64::try_from(q_len.min(centroid_len)) else {
        return false;
    };
    let Ok(max_dim) = i64::try_from(q_len.max(centroid_len)) else {
        return false;
    };
    let max_h = min_dim.saturating_mul(max_pos_sub);
    if max_h.saturating_add(max_pos_sub) > i64::from(i16::MAX) {
        return false;
    }

    let min_reachable = min_neg_sub
        .min(0)
        .saturating_add(min_gap_first)
        .saturating_add(max_dim.saturating_mul(min_gap_ext));
    let min_operand = min_reachable.saturating_add(min_gap_first.min(min_neg_sub));
    if min_operand <= i64::from(NEG_INF_I16) {
        return false;
    }

    let sentinel_floor = i64::from(NEG_INF_I16)
        .saturating_add(8i64.saturating_mul(min_gap_ext))
        .saturating_add(min_gap_first);
    sentinel_floor > i64::from(i16::MIN)
}

#[inline]
fn init_trace_matrix_first_row_i16(scratch: &mut TraceMatrixI16Scratch<'_>, centroid_len: usize) {
    scratch.h_row[..centroid_len].fill(0);
    scratch.h_row[centroid_len..].fill(NEG_INF_I16);
    scratch.f_row.fill(NEG_INF_I16);
    scratch.trace[0] = 0;
    if centroid_len >= 1 {
        scratch.trace[1] = TRACE_PRED_INSERT_IN_CENTROID;
        if centroid_len >= 2 {
            scratch.trace[2..=centroid_len].fill(TRACE_PRED_INSERT_IN_CENTROID | TRACE_EXTEND_E);
        }
    }
}

#[inline]
const fn col0_trace_byte(row_1b: usize) -> u8 {
    if row_1b > 1 {
        TRACE_PRED_DELETE_FROM_QUERY | TRACE_EXTEND_F
    } else {
        TRACE_PRED_DELETE_FROM_QUERY
    }
}

/// Exact branchless scalar `i32` reference implementation for evaluating the
/// `0..centroid_inner.len()` interior columns (`1..=centroid_inner.len()`) of a Pass-2
/// uniform-gap Gotoh traceback row (`INV-SIMD-PASS2-TRACE-EXACT-1`).
#[inline]
pub fn step_trace_row_uniform_i32_scalar(
    centroid_inner: &[Residue],
    params: TraceRowSimdParams<'_>,
    state: &mut TraceRowSimdState<'_>,
) {
    let inner_len = centroid_inner
        .len()
        .min(state.h_row.len().saturating_sub(1))
        .min(state.f_row.len().saturating_sub(1))
        .min(state.row_trace.len().saturating_sub(1));
    if inner_len == 0 {
        return;
    }
    let q_bias_i32 = i32::from(params.q_bias);
    let mut sub_lut = [0i32; Residue::COUNT];
    for (aa_idx, slot) in sub_lut.iter_mut().enumerate() {
        *slot = i32::from(params.scores_q[aa_idx]) + q_bias_i32;
    }
    let f_first = params.gap_open.saturating_add(params.gap_ext);
    let e_first = params.e_open.saturating_add(params.e_ext);
    let mut prev_h_diag = state.prev_h_diag;
    let mut e_val = state.e_val;
    let mut h_left = state.h_left;

    for (((&c_res, h_slot), f_slot), t_slot) in centroid_inner[..inner_len]
        .iter()
        .zip(&mut state.h_row[1..=inner_len])
        .zip(&mut state.f_row[1..=inner_len])
        .zip(&mut state.row_trace[1..=inner_len])
    {
        let sub_score = sub_lut[c_res.as_usize()];
        let h_up = *h_slot;
        let f_from_m = h_up + f_first;
        let f_from_f = *f_slot + params.gap_ext;
        let ext_f = f_from_f >= f_from_m;
        let f_curr = select_max_i32(f_from_f, f_from_m);
        *f_slot = f_curr;

        let e_from_m = h_left + e_first;
        let e_from_e = e_val + params.e_ext;
        let ext_e = e_from_e >= e_from_m;
        let e_curr = select_max_i32(e_from_e, e_from_m);
        e_val = e_curr;

        let diag = prev_h_diag + sub_score;
        prev_h_diag = h_up;

        let best_gap = select_max_i32(f_curr, e_curr);
        let h_curr = select_max_i32(diag, best_gap);
        *h_slot = h_curr;
        h_left = h_curr;

        *t_slot = pack_trace_byte_i32(diag, best_gap, f_curr, e_curr, ext_e, ext_f);
    }

    state.prev_h_diag = prev_h_diag;
    state.e_val = e_val;
    state.h_left = h_left;
}

#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
impl TraceRowSimdState<'_> {
    #[inline]
    fn step_scalar_tail(
        &mut self,
        c: usize,
        inner_len: usize,
        centroid_inner: &[Residue],
        params: TraceRowSimdParams<'_>,
    ) {
        if c < inner_len {
            let mut tail_state = TraceRowSimdState {
                prev_h_diag: self.prev_h_diag,
                e_val: self.e_val,
                h_left: self.h_left,
                h_row: &mut self.h_row[c..=inner_len],
                f_row: &mut self.f_row[c..=inner_len],
                row_trace: &mut self.row_trace[c..=inner_len],
            };
            step_trace_row_uniform_i32_scalar(
                &centroid_inner[c..inner_len],
                params,
                &mut tail_state,
            );
            self.prev_h_diag = tail_state.prev_h_diag;
            self.e_val = tail_state.e_val;
            self.h_left = tail_state.h_left;
        }
    }
}

#[inline]
const fn can_use_i32_trace_row_simd(params: &TraceRowSimdParams<'_>) -> bool {
    params.gap_open <= 0
        && params.gap_ext <= 0
        && params.e_open <= 0
        && params.e_ext <= 0
        && params.gap_open >= -100_000
        && params.gap_ext >= -100_000
        && params.e_open >= -100_000
        && params.e_ext >= -100_000
}

/// Evaluates the `0..centroid_inner.len()` interior columns (`1..=centroid_inner.len()`) of a
/// 32-bit `i32` Pass-2 uniform-gap Gotoh traceback row using `AVX2` (8-lane `i32`), `SSE2`
/// (4-lane `i32`), `aarch64 NEON` (4-lane `i32`), `wasm32 simd128` (4-lane `i32`), or
/// [`step_trace_row_uniform_i32_scalar`] (`INV-SIMD-PASS2-TRACE-EXACT-1`).
#[inline]
pub fn step_trace_row_uniform_i32_simd(
    centroid_inner: &[Residue],
    params: TraceRowSimdParams<'_>,
    state: &mut TraceRowSimdState<'_>,
) {
    if !can_use_i32_trace_row_simd(&params) {
        step_trace_row_uniform_i32_scalar(centroid_inner, params, state);
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        step_trace_row_uniform_i32_avx2(centroid_inner, params, state);
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    {
        step_trace_row_uniform_i32_sse2(centroid_inner, params, state);
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        step_trace_row_uniform_i32_neon(centroid_inner, params, state);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        step_trace_row_uniform_i32_wasm_simd128(centroid_inner, params, state);
    }
    #[cfg(not(any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        step_trace_row_uniform_i32_scalar(centroid_inner, params, state);
    }
}

/// Exact branchless scalar `i16` reference implementation for full-matrix Pass-2 uniform-gap
/// Gotoh traceback (`INV-SIMD-PASS2-TRACE-EXACT-1`).
#[inline]
pub fn fill_uniform_i16_trace_matrix_scalar(
    rows: &[PrecomputedSimdRowI16],
    centroid: &[Residue],
    scratch: &mut TraceMatrixI16Scratch<'_>,
) -> i32 {
    let query_len = rows.len();
    let centroid_len = centroid.len();
    if query_len == 0 || centroid_len == 0 {
        return 0;
    }
    let stride = centroid_len + 1;
    init_trace_matrix_first_row_i16(scratch, centroid_len);
    let inner_len = centroid_len - 1;

    for (q_idx, row) in rows.iter().enumerate() {
        let row_1b = q_idx + 1;
        let is_last_q = row_1b == query_len;
        let (e_open, e_ext) = if is_last_q {
            (0i16, 0i16)
        } else {
            (row.gap_open, row.gap_ext)
        };
        let f_first = row.gap_open.saturating_add(row.gap_ext);
        let e_first = e_open.saturating_add(e_ext);

        let mut prev_h_diag = scratch.h_row[0];
        scratch.h_row[0] = if is_last_q { NEG_INF_I16 } else { 0 };
        scratch.f_row[0] = NEG_INF_I16;

        let row_trace = &mut scratch.trace[row_1b * stride..(row_1b + 1) * stride];
        row_trace[0] = col0_trace_byte(row_1b);

        let mut e_val = NEG_INF_I16;
        let mut h_left = scratch.h_row[0];

        for (((&c_res, h_slot), f_slot), t_slot) in centroid[..inner_len]
            .iter()
            .zip(&mut scratch.h_row[1..=inner_len])
            .zip(&mut scratch.f_row[1..=inner_len])
            .zip(&mut row_trace[1..=inner_len])
        {
            let sub_score = i16::from(row.sub_score_i8(c_res.as_usize()));
            let h_up = *h_slot;
            let f_from_m = h_up.saturating_add(f_first);
            let f_from_f = (*f_slot).saturating_add(row.gap_ext);
            let ext_f = f_from_f >= f_from_m;
            let f_curr = select_max_i16(f_from_f, f_from_m);
            *f_slot = f_curr;

            let e_from_m = h_left.saturating_add(e_first);
            let e_from_e = e_val.saturating_add(e_ext);
            let ext_e = e_from_e >= e_from_m;
            let e_curr = select_max_i16(e_from_e, e_from_m);
            e_val = e_curr;

            let diag = prev_h_diag.saturating_add(sub_score);
            prev_h_diag = h_up;

            let best_gap = select_max_i16(f_curr, e_curr);
            let h_curr = select_max_i16(diag, best_gap);
            *h_slot = h_curr;
            h_left = h_curr;

            *t_slot = pack_trace_byte_i16(diag, best_gap, f_curr, e_curr, ext_e, ext_f);
        }

        let sub_score = i16::from(row.sub_score_i8(centroid[inner_len].as_usize()));
        let h_up = scratch.h_row[centroid_len];
        let f_from_m = h_up;
        let f_from_f = scratch.f_row[centroid_len];
        let ext_f = f_from_f >= f_from_m;
        let f_curr = select_max_i16(f_from_f, f_from_m);
        scratch.f_row[centroid_len] = f_curr;

        let e_from_m = h_left.saturating_add(e_first);
        let e_from_e = e_val.saturating_add(e_ext);
        let ext_e = e_from_e >= e_from_m;
        let e_curr = select_max_i16(e_from_e, e_from_m);

        let diag = prev_h_diag.saturating_add(sub_score);
        let best_gap = select_max_i16(f_curr, e_curr);
        scratch.h_row[centroid_len] = select_max_i16(diag, best_gap);
        row_trace[centroid_len] = pack_trace_byte_i16(diag, best_gap, f_curr, e_curr, ext_e, ext_f);
    }

    i32::from(scratch.h_row[centroid_len]).max(0)
}

/// Evaluates the full `rows.len() × centroid.len()` 16-bit `i16` Pass-2 uniform-gap Gotoh
/// traceback matrix using 2-row register-pipelined 16-lane `AVX2`, 8-lane `SSE2`, 8-lane
/// `aarch64 NEON`, 8-lane `wasm32 simd128`, or [`fill_uniform_i16_trace_matrix_scalar`]
/// (`INV-SIMD-PASS2-TRACE-EXACT-1`, `INV-SIMD-PASS2-TRACE-I16-BOUNDS-2`).
#[inline]
pub fn fill_uniform_i16_trace_matrix_simd(
    rows: &[PrecomputedSimdRowI16],
    centroid: &[Residue],
    scratch: &mut TraceMatrixI16Scratch<'_>,
) -> i32 {
    let query_len = rows.len();
    let centroid_len = centroid.len();
    let stride = centroid_len + 1;
    let trace_needed = (query_len + 1).saturating_mul(stride);
    if query_len == 0 || centroid_len == 0 || scratch.trace.len() < trace_needed {
        return 0;
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        if centroid_len <= MAX_I16_SCORE_ONLY_DP_LEN
            && scratch.h_row.len() >= centroid_len + 17
            && scratch.f_row.len() >= centroid_len + 17
        {
            // SAFETY: `target_feature = "avx2"` is enabled and all slice length preconditions are verified above.
            return unsafe { fill_uniform_i16_trace_matrix_avx2(rows, centroid, scratch) };
        }
        fill_uniform_i16_trace_matrix_scalar(rows, centroid, scratch)
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    {
        if centroid_len <= MAX_I16_SCORE_ONLY_DP_LEN
            && scratch.h_row.len() >= centroid_len + 9
            && scratch.f_row.len() >= centroid_len + 9
        {
            // SAFETY: `SSE2` is guaranteed on `x86_64` and all slice length preconditions are verified above.
            return unsafe { fill_uniform_i16_trace_matrix_sse2(rows, centroid, scratch) };
        }
        fill_uniform_i16_trace_matrix_scalar(rows, centroid, scratch)
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if centroid_len <= MAX_I16_SCORE_ONLY_DP_LEN
            && scratch.h_row.len() >= centroid_len + 9
            && scratch.f_row.len() >= centroid_len + 9
        {
            // SAFETY: `neon` is enabled on `aarch64` and all slice length preconditions are verified above.
            return unsafe { fill_uniform_i16_trace_matrix_neon(rows, centroid, scratch) };
        }
        fill_uniform_i16_trace_matrix_scalar(rows, centroid, scratch)
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if centroid_len <= MAX_I16_SCORE_ONLY_DP_LEN
            && scratch.h_row.len() >= centroid_len + 9
            && scratch.f_row.len() >= centroid_len + 9
        {
            // SAFETY: `target_feature = "simd128"` is enabled and all slice length preconditions are verified above.
            return unsafe { fill_uniform_i16_trace_matrix_wasm_simd128(rows, centroid, scratch) };
        }
        fill_uniform_i16_trace_matrix_scalar(rows, centroid, scratch)
    }
    #[cfg(not(any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        fill_uniform_i16_trace_matrix_scalar(rows, centroid, scratch)
    }
}

// ============================================================================
// x86_64 AVX2 Kernels (8-lane i32 row + 16-lane i16 2-row pipelined matrix)
// ============================================================================

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
struct Avx2TraceRowI32Consts {
    lut_lo: core::arch::x86_64::__m128i,
    lut_hi: core::arch::x86_64::__m128i,
    v16: core::arch::x86_64::__m128i,
    v_f_open: core::arch::x86_64::__m256i,
    v_f_ext: core::arch::x86_64::__m256i,
    v_e_open: core::arch::x86_64::__m256i,
    v_e_ext: core::arch::x86_64::__m256i,
    v_2e_ext: core::arch::x86_64::__m256i,
    v_4e_ext: core::arch::x86_64::__m256i,
    v_neg_inf: core::arch::x86_64::__m256i,
    v_zero: core::arch::x86_64::__m256i,
    v_one: core::arch::x86_64::__m256i,
    v_four: core::arch::x86_64::__m256i,
    v_eight: core::arch::x86_64::__m256i,
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
impl Avx2TraceRowI32Consts {
    #[target_feature(enable = "avx2")]
    #[inline]
    #[expect(
        clippy::cast_ptr_alignment,
        reason = "_mm_loadu_si128 supports arbitrary unaligned byte addresses"
    )]
    unsafe fn try_new(params: TraceRowSimdParams<'_>) -> Option<Self> {
        use core::arch::x86_64::{
            __m128i, _mm_add_epi8, _mm_adds_epi8, _mm_and_si128, _mm_cmpeq_epi8, _mm_loadu_si128,
            _mm_movemask_epi8, _mm_set1_epi8, _mm_srli_si128, _mm256_set1_epi32,
            _mm256_setzero_si256,
        };
        const _: () = assert!(Residue::COUNT == 26);
        let scores_ptr = params.scores_q.as_ptr();
        // SAFETY: `scores_q` has 26 initialized `i8` bytes, so unaligned 16-byte loads at offsets 0 and 10 are in-bounds.
        unsafe {
            let lut_lo_raw = _mm_loadu_si128(scores_ptr.cast::<__m128i>());
            let lut_hi_raw =
                _mm_srli_si128::<6>(_mm_loadu_si128(scores_ptr.add(10).cast::<__m128i>()));
            let v_bias8 = _mm_set1_epi8(params.q_bias);
            let lut_lo = _mm_add_epi8(lut_lo_raw, v_bias8);
            let lut_hi = _mm_add_epi8(lut_hi_raw, v_bias8);
            let ok_lo = _mm_cmpeq_epi8(lut_lo, _mm_adds_epi8(lut_lo_raw, v_bias8));
            let ok_hi = _mm_cmpeq_epi8(lut_hi, _mm_adds_epi8(lut_hi_raw, v_bias8));
            if _mm_movemask_epi8(_mm_and_si128(ok_lo, ok_hi)) != 0xFFFF {
                return None;
            }
            Some(Self {
                lut_lo,
                lut_hi,
                v16: _mm_set1_epi8(16),
                v_f_open: _mm256_set1_epi32(params.gap_open.saturating_add(params.gap_ext)),
                v_f_ext: _mm256_set1_epi32(params.gap_ext),
                v_e_open: _mm256_set1_epi32(params.e_open.saturating_add(params.e_ext)),
                v_e_ext: _mm256_set1_epi32(params.e_ext),
                v_2e_ext: _mm256_set1_epi32(params.e_ext.saturating_mul(2)),
                v_4e_ext: _mm256_set1_epi32(params.e_ext.saturating_mul(4)),
                v_neg_inf: _mm256_set1_epi32(params.neg_inf),
                v_zero: _mm256_setzero_si256(),
                v_one: _mm256_set1_epi32(1),
                v_four: _mm256_set1_epi32(4),
                v_eight: _mm256_set1_epi32(8),
            })
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
struct Avx2TraceRowI32Carry {
    prev_h_up: core::arch::x86_64::__m256i,
    e_prev: core::arch::x86_64::__m256i,
    last_e_vec: core::arch::x86_64::__m256i,
    last_h_vec: core::arch::x86_64::__m256i,
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
#[inline]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "_mm_loadl_epi64, _mm_storel_epi64, _mm256_loadu_si256, and _mm256_storeu_si256 support arbitrary unaligned byte addresses"
)]
unsafe fn step_avx2_trace_i32_block8(
    c_ptr: *const u8,
    h_ptr_col: *mut i32,
    f_ptr_col: *mut i32,
    t_ptr_col: *mut u8,
    carry: &mut Avx2TraceRowI32Carry,
    consts: &Avx2TraceRowI32Consts,
) {
    use core::arch::x86_64::{
        __m128i, __m256i, _mm_blendv_epi8, _mm_loadl_epi64, _mm_packus_epi16, _mm_shuffle_epi8,
        _mm_storel_epi64, _mm_sub_epi8, _mm256_add_epi32, _mm256_alignr_epi8, _mm256_and_si256,
        _mm256_andnot_si256, _mm256_castsi256_si128, _mm256_cmpgt_epi32, _mm256_cvtepi8_epi32,
        _mm256_loadu_si256, _mm256_max_epi32, _mm256_or_si256, _mm256_packus_epi32,
        _mm256_permute2x128_si256, _mm256_permute4x64_epi64, _mm256_storeu_si256,
    };

    // SAFETY: Caller guarantees `target_feature = "avx2"`, `c_ptr` and `t_ptr_col` have >= 8 bytes,
    // and `h_ptr_col`/`f_ptr_col` each have >= 8 `i32` elements.
    unsafe {
        let h_up = _mm256_loadu_si256(h_ptr_col.cast::<__m256i>());
        let h_diag = _mm256_alignr_epi8::<12>(
            h_up,
            _mm256_permute2x128_si256::<0x21>(carry.prev_h_up, h_up),
        );
        carry.prev_h_up = h_up;

        let c_bytes = _mm_loadl_epi64(c_ptr.cast::<__m128i>());
        let idx_hi = _mm_sub_epi8(c_bytes, consts.v16);
        let sub_i8 = _mm_blendv_epi8(
            _mm_shuffle_epi8(consts.lut_hi, idx_hi),
            _mm_shuffle_epi8(consts.lut_lo, c_bytes),
            idx_hi,
        );
        let v_sub = _mm256_cvtepi8_epi32(sub_i8);

        let f_prev = _mm256_loadu_si256(f_ptr_col.cast::<__m256i>());
        let f_from_f = _mm256_add_epi32(f_prev, consts.v_f_ext);
        let f_from_m = _mm256_add_epi32(h_up, consts.v_f_open);
        let f_curr = _mm256_max_epi32(f_from_f, f_from_m);
        _mm256_storeu_si256(f_ptr_col.cast::<__m256i>(), f_curr);

        let diag = _mm256_add_epi32(h_diag, v_sub);
        let v_curr = _mm256_max_epi32(diag, f_curr);
        let v_open = _mm256_add_epi32(v_curr, consts.v_e_open);
        let e_vec = kogge_stone_e_scan_avx2(
            v_open,
            carry.e_prev,
            consts.v_e_ext,
            consts.v_2e_ext,
            consts.v_4e_ext,
            consts.v_neg_inf,
        );
        let h_curr = _mm256_max_epi32(v_curr, e_vec);
        _mm256_storeu_si256(h_ptr_col.cast::<__m256i>(), h_curr);

        let e_left = _mm256_alignr_epi8::<12>(
            e_vec,
            _mm256_permute2x128_si256::<0x21>(carry.last_e_vec, e_vec),
        );
        let h_left = _mm256_alignr_epi8::<12>(
            h_curr,
            _mm256_permute2x128_si256::<0x21>(carry.last_h_vec, h_curr),
        );
        let e_from_e = _mm256_add_epi32(e_left, consts.v_e_ext);
        let e_from_m = _mm256_add_epi32(h_left, consts.v_e_open);

        let best_gap = _mm256_max_epi32(f_curr, e_vec);
        let is_gap = _mm256_cmpgt_epi32(best_gap, diag);
        let is_ins = _mm256_cmpgt_epi32(e_vec, f_curr);
        let pred = _mm256_add_epi32(
            _mm256_and_si256(is_gap, consts.v_one),
            _mm256_and_si256(_mm256_and_si256(is_gap, is_ins), consts.v_one),
        );
        let ext_e = _mm256_andnot_si256(_mm256_cmpgt_epi32(e_from_m, e_from_e), consts.v_four);
        let ext_f = _mm256_andnot_si256(_mm256_cmpgt_epi32(f_from_m, f_from_f), consts.v_eight);
        let trace_i32 = _mm256_or_si256(pred, _mm256_or_si256(ext_e, ext_f));

        let p16 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(trace_i32, consts.v_zero));
        let lo128 = _mm256_castsi256_si128(p16);
        let p8 = _mm_packus_epi16(lo128, lo128);
        _mm_storel_epi64(t_ptr_col.cast::<__m128i>(), p8);

        carry.last_e_vec = e_vec;
        carry.last_h_vec = h_curr;
        carry.e_prev = _mm256_max_epi32(
            _mm256_add_epi32(e_vec, consts.v_e_ext),
            _mm256_add_epi32(h_curr, consts.v_e_open),
        );
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
fn step_trace_row_uniform_i32_avx2(
    centroid_inner: &[Residue],
    params: TraceRowSimdParams<'_>,
    state: &mut TraceRowSimdState<'_>,
) {
    use core::arch::x86_64::{_mm256_extract_epi32, _mm256_set1_epi32};

    let inner_len = centroid_inner
        .len()
        .min(state.h_row.len().saturating_sub(1))
        .min(state.f_row.len().saturating_sub(1))
        .min(state.row_trace.len().saturating_sub(1));
    if inner_len == 0 {
        return;
    }

    let mut c = 0usize;
    if inner_len >= 8 {
        let simd_end = inner_len & !7;
        let c_u8 = residue_slice_as_u8(&centroid_inner[..inner_len]);
        let c_ptr = c_u8.as_ptr();
        let h_ptr = state.h_row.as_mut_ptr();
        let f_ptr = state.f_row.as_mut_ptr();
        let t_ptr = state.row_trace.as_mut_ptr();

        // SAFETY: `target_feature = "avx2"` is enabled; `c + 8 <= simd_end <= inner_len` and
        // `inner_len <= min(h_row.len()-1, f_row.len()-1, row_trace.len()-1)` ensure all loads/stores are in-bounds.
        unsafe {
            if let Some(consts) = Avx2TraceRowI32Consts::try_new(params) {
                let e_first = params.e_open.saturating_add(params.e_ext);
                let e_in0 = select_max_i32(state.e_val + params.e_ext, state.h_left + e_first);
                let mut carry = Avx2TraceRowI32Carry {
                    prev_h_up: _mm256_set1_epi32(state.prev_h_diag),
                    e_prev: _mm256_set1_epi32(e_in0),
                    last_e_vec: _mm256_set1_epi32(state.e_val),
                    last_h_vec: _mm256_set1_epi32(state.h_left),
                };

                while c < simd_end {
                    step_avx2_trace_i32_block8(
                        c_ptr.add(c),
                        h_ptr.add(c + 1),
                        f_ptr.add(c + 1),
                        t_ptr.add(c + 1),
                        &mut carry,
                        &consts,
                    );
                    c += 8;
                }

                state.prev_h_diag = _mm256_extract_epi32::<7>(carry.prev_h_up);
                state.e_val = _mm256_extract_epi32::<7>(carry.last_e_vec);
                state.h_left = _mm256_extract_epi32::<7>(carry.last_h_vec);
            }
        }
    }

    state.step_scalar_tail(c, inner_len, centroid_inner, params);
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[derive(Copy, Clone)]
struct Avx2TracePreparedRowI16 {
    lut_lo: core::arch::x86_64::__m128i,
    lut_hi: core::arch::x86_64::__m128i,
    v_f_open: core::arch::x86_64::__m256i,
    v_f_ext: core::arch::x86_64::__m256i,
    v_e_open: core::arch::x86_64::__m256i,
    v_e_ext: core::arch::x86_64::__m256i,
    v_2e_ext: core::arch::x86_64::__m256i,
    v_4e_ext: core::arch::x86_64::__m256i,
    v_8e_ext: core::arch::x86_64::__m256i,
    v_neg_inf: core::arch::x86_64::__m256i,
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
struct Avx2TraceCarryI16 {
    prev_h_up: core::arch::x86_64::__m256i,
    e_prev: core::arch::x86_64::__m256i,
    last_e_vec: core::arch::x86_64::__m256i,
    last_h_vec: core::arch::x86_64::__m256i,
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
impl Avx2TracePreparedRowI16 {
    #[target_feature(enable = "avx2")]
    #[inline]
    #[expect(
        clippy::cast_ptr_alignment,
        reason = "_mm_loadu_si128 supports arbitrary unaligned byte addresses"
    )]
    unsafe fn from_precomputed(row: &PrecomputedSimdRowI16, e_open: i16, e_ext: i16) -> Self {
        use core::arch::x86_64::{__m128i, _mm_loadu_si128, _mm256_set1_epi16};
        // SAFETY: `row.lut_lo` and `row.lut_hi` are `[i8; 16]` arrays.
        unsafe {
            Self {
                lut_lo: _mm_loadu_si128(row.lut_lo.as_ptr().cast::<__m128i>()),
                lut_hi: _mm_loadu_si128(row.lut_hi.as_ptr().cast::<__m128i>()),
                v_f_open: _mm256_set1_epi16(row.gap_open.saturating_add(row.gap_ext)),
                v_f_ext: _mm256_set1_epi16(row.gap_ext),
                v_e_open: _mm256_set1_epi16(e_open.saturating_add(e_ext)),
                v_e_ext: _mm256_set1_epi16(e_ext),
                v_2e_ext: _mm256_set1_epi16(e_ext.saturating_mul(2)),
                v_4e_ext: _mm256_set1_epi16(e_ext.saturating_mul(4)),
                v_8e_ext: _mm256_set1_epi16(e_ext.saturating_mul(8)),
                v_neg_inf: _mm256_set1_epi16(NEG_INF_I16),
            }
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn with_tail_f_zero(self, v_last_mask: core::arch::x86_64::__m256i) -> Self {
        use core::arch::x86_64::_mm256_andnot_si256;
        // Blend `v_f_open` and `v_f_ext` to `0` at `last_lane` (`col = centroid_len`).
        Self {
            v_f_open: _mm256_andnot_si256(v_last_mask, self.v_f_open),
            v_f_ext: _mm256_andnot_si256(v_last_mask, self.v_f_ext),
            ..self
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn eval_trace_block(
        &self,
        c_bytes: core::arch::x86_64::__m128i,
        idx_hi: core::arch::x86_64::__m128i,
        h_up: core::arch::x86_64::__m256i,
        f_prev: core::arch::x86_64::__m256i,
        carry: &mut Avx2TraceCarryI16,
    ) -> (
        core::arch::x86_64::__m256i,
        core::arch::x86_64::__m256i,
        core::arch::x86_64::__m128i,
    ) {
        use core::arch::x86_64::{
            _mm_blendv_epi8, _mm_shuffle_epi8, _mm256_add_epi16, _mm256_adds_epi16,
            _mm256_alignr_epi8, _mm256_and_si256, _mm256_andnot_si256, _mm256_castsi256_si128,
            _mm256_cmpgt_epi16, _mm256_cvtepi8_epi16, _mm256_max_epi16, _mm256_or_si256,
            _mm256_packus_epi16, _mm256_permute2x128_si256, _mm256_permute4x64_epi64,
            _mm256_set1_epi16, _mm256_setzero_si256,
        };
        // SAFETY: `target_feature = "avx2"` is enabled; all operations are pure register SIMD.
        unsafe {
            let h_diag = _mm256_alignr_epi8::<14>(
                h_up,
                _mm256_permute2x128_si256::<0x21>(carry.prev_h_up, h_up),
            );
            carry.prev_h_up = h_up;

            let sub_i8 = _mm_blendv_epi8(
                _mm_shuffle_epi8(self.lut_hi, idx_hi),
                _mm_shuffle_epi8(self.lut_lo, c_bytes),
                idx_hi,
            );
            let v_sub = _mm256_cvtepi8_epi16(sub_i8);

            let f_from_f = _mm256_adds_epi16(f_prev, self.v_f_ext);
            let f_from_m = _mm256_adds_epi16(h_up, self.v_f_open);
            let f_curr = _mm256_max_epi16(f_from_f, f_from_m);

            let diag = _mm256_adds_epi16(h_diag, v_sub);
            let v_curr = _mm256_max_epi16(diag, f_curr);
            let v_open = _mm256_adds_epi16(v_curr, self.v_e_open);
            let e_vec = kogge_stone_e_scan_i16_avx2(
                v_open,
                carry.e_prev,
                self.v_e_ext,
                self.v_2e_ext,
                self.v_4e_ext,
                self.v_8e_ext,
                self.v_neg_inf,
            );
            let h_curr = _mm256_max_epi16(v_curr, e_vec);

            let e_left = _mm256_alignr_epi8::<14>(
                e_vec,
                _mm256_permute2x128_si256::<0x21>(carry.last_e_vec, e_vec),
            );
            let h_left = _mm256_alignr_epi8::<14>(
                h_curr,
                _mm256_permute2x128_si256::<0x21>(carry.last_h_vec, h_curr),
            );
            let e_from_e = _mm256_adds_epi16(e_left, self.v_e_ext);
            let e_from_m = _mm256_adds_epi16(h_left, self.v_e_open);

            let best_gap = _mm256_max_epi16(f_curr, e_vec);
            let is_gap = _mm256_cmpgt_epi16(best_gap, diag);
            let is_ins = _mm256_cmpgt_epi16(e_vec, f_curr);
            let v_one = _mm256_set1_epi16(1);
            let pred = _mm256_add_epi16(
                _mm256_and_si256(is_gap, v_one),
                _mm256_and_si256(_mm256_and_si256(is_gap, is_ins), v_one),
            );
            let ext_e =
                _mm256_andnot_si256(_mm256_cmpgt_epi16(e_from_m, e_from_e), _mm256_set1_epi16(4));
            let ext_f =
                _mm256_andnot_si256(_mm256_cmpgt_epi16(f_from_m, f_from_f), _mm256_set1_epi16(8));
            let trace_i16 = _mm256_or_si256(pred, _mm256_or_si256(ext_e, ext_f));
            let packed = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(
                trace_i16,
                _mm256_setzero_si256(),
            ));

            carry.last_e_vec = e_vec;
            carry.last_h_vec = h_curr;
            carry.e_prev = _mm256_max_epi16(
                _mm256_adds_epi16(e_vec, self.v_e_ext),
                _mm256_adds_epi16(h_curr, self.v_e_open),
            );
            (f_curr, h_curr, _mm256_castsi256_si128(packed))
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
#[inline]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "_mm_storeu_si128 supports arbitrary unaligned byte addresses"
)]
unsafe fn store_avx2_trace_tail16(dst: *mut u8, trace_16: core::arch::x86_64::__m128i, rem: usize) {
    use core::arch::x86_64::{__m128i, _mm_storeu_si128};
    // SAFETY: Caller guarantees `rem in 0..16`, `dst` has >= 16 bytes when `rem == 0` and >= `rem` bytes otherwise.
    unsafe {
        if rem == 0 {
            _mm_storeu_si128(dst.cast::<__m128i>(), trace_16);
        } else {
            let mut tmp = [0u8; 16];
            _mm_storeu_si128(tmp.as_mut_ptr().cast::<__m128i>(), trace_16);
            core::ptr::copy_nonoverlapping(tmp.as_ptr(), dst, rem);
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
struct Avx2TraceMatrixCtx<'a> {
    c_chunks: &'a [(core::arch::x86_64::__m128i, core::arch::x86_64::__m128i)],
    v_last_mask: core::arch::x86_64::__m256i,
    rem: usize,
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
impl Avx2TraceMatrixCtx<'_> {
    #[target_feature(enable = "avx2")]
    #[inline]
    #[expect(
        clippy::cast_ptr_alignment,
        reason = "_mm_storeu_si128, _mm256_loadu_si256, and _mm256_storeu_si256 support arbitrary unaligned byte addresses"
    )]
    unsafe fn step_two_interior_rows(
        &self,
        row0: &PrecomputedSimdRowI16,
        row1: &PrecomputedSimdRowI16,
        h_ptr: *mut i16,
        f_ptr: *mut i16,
        t_ptr0: *mut u8,
        t_ptr1: *mut u8,
    ) {
        use core::arch::x86_64::{
            __m128i, __m256i, _mm_storeu_si128, _mm256_loadu_si256, _mm256_set1_epi16,
            _mm256_storeu_si256,
        };
        let num_blocks = self.c_chunks.len();
        // SAFETY: Caller guarantees `h_ptr`/`f_ptr` have `>= centroid_len + 17` `i16` elements and
        // `t_ptr0`/`t_ptr1` each have `centroid_len + 1` writable bytes.
        unsafe {
            let r0 = Avx2TracePreparedRowI16::from_precomputed(row0, row0.gap_open, row0.gap_ext);
            let r1 = Avx2TracePreparedRowI16::from_precomputed(row1, row1.gap_open, row1.gap_ext);
            let r0_tail = r0.with_tail_f_zero(self.v_last_mask);
            let r1_tail = r1.with_tail_f_zero(self.v_last_mask);

            let h0_init = *h_ptr;
            *h_ptr = 0;
            *f_ptr = NEG_INF_I16;

            let e_in0 = select_max_i16(
                NEG_INF_I16.saturating_add(row0.gap_ext),
                row0.gap_open.saturating_add(row0.gap_ext),
            );
            let e_in1 = select_max_i16(
                NEG_INF_I16.saturating_add(row1.gap_ext),
                row1.gap_open.saturating_add(row1.gap_ext),
            );
            let v_neg = _mm256_set1_epi16(NEG_INF_I16);
            let v_zero = _mm256_set1_epi16(0);
            let mut carry0 = Avx2TraceCarryI16 {
                prev_h_up: _mm256_set1_epi16(h0_init),
                e_prev: _mm256_set1_epi16(e_in0),
                last_e_vec: v_neg,
                last_h_vec: v_zero,
            };
            let mut carry1 = Avx2TraceCarryI16 {
                prev_h_up: v_zero,
                e_prev: _mm256_set1_epi16(e_in1),
                last_e_vec: v_neg,
                last_h_vec: v_zero,
            };

            for (b, &(c_bytes, idx_hi)) in self.c_chunks.iter().enumerate().take(num_blocks - 1) {
                let col_offset = b * 16 + 1;
                let h_up0 = _mm256_loadu_si256(h_ptr.add(col_offset).cast::<__m256i>());
                let f_prev0 = _mm256_loadu_si256(f_ptr.add(col_offset).cast::<__m256i>());
                let (f_curr0, h_curr0, tr0) =
                    r0.eval_trace_block(c_bytes, idx_hi, h_up0, f_prev0, &mut carry0);
                _mm_storeu_si128(t_ptr0.add(col_offset).cast::<__m128i>(), tr0);
                let (f_curr1, h_curr1, tr1) =
                    r1.eval_trace_block(c_bytes, idx_hi, h_curr0, f_curr0, &mut carry1);
                _mm_storeu_si128(t_ptr1.add(col_offset).cast::<__m128i>(), tr1);
                _mm256_storeu_si256(f_ptr.add(col_offset).cast::<__m256i>(), f_curr1);
                _mm256_storeu_si256(h_ptr.add(col_offset).cast::<__m256i>(), h_curr1);
            }

            let last_b = num_blocks - 1;
            let (c_bytes, idx_hi) = self.c_chunks[last_b];
            let col_offset = last_b * 16 + 1;
            let h_up0 = _mm256_loadu_si256(h_ptr.add(col_offset).cast::<__m256i>());
            let f_prev0 = _mm256_loadu_si256(f_ptr.add(col_offset).cast::<__m256i>());
            let (f_curr0, h_curr0, tr0) =
                r0_tail.eval_trace_block(c_bytes, idx_hi, h_up0, f_prev0, &mut carry0);
            store_avx2_trace_tail16(t_ptr0.add(col_offset), tr0, self.rem);
            let (f_curr1, h_curr1, tr1) =
                r1_tail.eval_trace_block(c_bytes, idx_hi, h_curr0, f_curr0, &mut carry1);
            store_avx2_trace_tail16(t_ptr1.add(col_offset), tr1, self.rem);
            _mm256_storeu_si256(f_ptr.add(col_offset).cast::<__m256i>(), f_curr1);
            _mm256_storeu_si256(h_ptr.add(col_offset).cast::<__m256i>(), h_curr1);
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    #[expect(
        clippy::cast_ptr_alignment,
        reason = "_mm_storeu_si128, _mm256_loadu_si256, and _mm256_storeu_si256 support arbitrary unaligned byte addresses"
    )]
    unsafe fn step_single_row(
        &self,
        row: &PrecomputedSimdRowI16,
        is_last_q: bool,
        h_ptr: *mut i16,
        f_ptr: *mut i16,
        t_ptr: *mut u8,
    ) {
        use core::arch::x86_64::{
            __m128i, __m256i, _mm_storeu_si128, _mm256_loadu_si256, _mm256_set1_epi16,
            _mm256_storeu_si256,
        };
        let num_blocks = self.c_chunks.len();
        let (h0, e_open, e_ext) = if is_last_q {
            (NEG_INF_I16, 0i16, 0i16)
        } else {
            (0i16, row.gap_open, row.gap_ext)
        };
        // SAFETY: Caller guarantees `h_ptr`/`f_ptr` have `>= centroid_len + 17` `i16` elements and
        // `t_ptr` has `centroid_len + 1` writable bytes.
        unsafe {
            let r = Avx2TracePreparedRowI16::from_precomputed(row, e_open, e_ext);
            let r_tail = r.with_tail_f_zero(self.v_last_mask);
            let prev_h_diag = *h_ptr;
            *h_ptr = h0;
            *f_ptr = NEG_INF_I16;

            let e_in0 = select_max_i16(
                NEG_INF_I16.saturating_add(e_ext),
                h0.saturating_add(e_open.saturating_add(e_ext)),
            );
            let mut carry = Avx2TraceCarryI16 {
                prev_h_up: _mm256_set1_epi16(prev_h_diag),
                e_prev: _mm256_set1_epi16(e_in0),
                last_e_vec: _mm256_set1_epi16(NEG_INF_I16),
                last_h_vec: _mm256_set1_epi16(h0),
            };

            for (b, &(c_bytes, idx_hi)) in self.c_chunks.iter().enumerate().take(num_blocks - 1) {
                let col_offset = b * 16 + 1;
                let h_up = _mm256_loadu_si256(h_ptr.add(col_offset).cast::<__m256i>());
                let f_prev = _mm256_loadu_si256(f_ptr.add(col_offset).cast::<__m256i>());
                let (f_curr, h_curr, tr) =
                    r.eval_trace_block(c_bytes, idx_hi, h_up, f_prev, &mut carry);
                _mm_storeu_si128(t_ptr.add(col_offset).cast::<__m128i>(), tr);
                _mm256_storeu_si256(f_ptr.add(col_offset).cast::<__m256i>(), f_curr);
                _mm256_storeu_si256(h_ptr.add(col_offset).cast::<__m256i>(), h_curr);
            }

            let last_b = num_blocks - 1;
            let (c_bytes, idx_hi) = self.c_chunks[last_b];
            let col_offset = last_b * 16 + 1;
            let h_up = _mm256_loadu_si256(h_ptr.add(col_offset).cast::<__m256i>());
            let f_prev = _mm256_loadu_si256(f_ptr.add(col_offset).cast::<__m256i>());
            let (f_curr, h_curr, tr) =
                r_tail.eval_trace_block(c_bytes, idx_hi, h_up, f_prev, &mut carry);
            store_avx2_trace_tail16(t_ptr.add(col_offset), tr, self.rem);
            _mm256_storeu_si256(f_ptr.add(col_offset).cast::<__m256i>(), f_curr);
            _mm256_storeu_si256(h_ptr.add(col_offset).cast::<__m256i>(), h_curr);
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
#[inline]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "_mm_loadu_si128 supports arbitrary unaligned byte addresses"
)]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "last_lane is masked by & 15 (0..=15) which fits strictly in i16"
)]
unsafe fn fill_uniform_i16_trace_matrix_avx2(
    rows: &[PrecomputedSimdRowI16],
    centroid: &[Residue],
    scratch: &mut TraceMatrixI16Scratch<'_>,
) -> i32 {
    use core::arch::x86_64::{
        __m128i, _mm_loadu_si128, _mm_set1_epi8, _mm_setzero_si128, _mm_sub_epi8,
        _mm256_cmpeq_epi16, _mm256_set1_epi16, _mm256_setr_epi16,
    };

    const MAX_BLOCKS: usize = MAX_I16_SCORE_ONLY_DP_LEN / 16;

    let query_len = rows.len();
    let centroid_len = centroid.len();
    let stride = centroid_len + 1;
    init_trace_matrix_first_row_i16(scratch, centroid_len);

    let num_blocks = centroid_len.div_ceil(16);
    let full_blocks = centroid_len / 16;
    let rem = centroid_len & 15;
    let c_u8 = residue_slice_as_u8(centroid);
    let c_ptr = c_u8.as_ptr();

    // SAFETY: Caller verified `centroid_len <= MAX_I16_SCORE_ONLY_DP_LEN`, `h_row`/`f_row` have
    // `>= centroid_len + 17` elements, and `trace` has `>= (query_len + 1) * stride` bytes.
    unsafe {
        let z128 = _mm_setzero_si128();
        let v16 = _mm_set1_epi8(16);
        let mut c_chunks = [(z128, z128); MAX_BLOCKS];
        for (b, slot) in c_chunks.iter_mut().enumerate().take(full_blocks) {
            let c_bytes = _mm_loadu_si128(c_ptr.add(b * 16).cast::<__m128i>());
            *slot = (c_bytes, _mm_sub_epi8(c_bytes, v16));
        }
        if rem != 0 {
            let mut tail_c = [0u8; 16];
            tail_c[..rem].copy_from_slice(&c_u8[full_blocks * 16..]);
            let c_bytes = _mm_loadu_si128(tail_c.as_ptr().cast::<__m128i>());
            c_chunks[full_blocks] = (c_bytes, _mm_sub_epi8(c_bytes, v16));
        }

        let last_lane = ((centroid_len - 1) & 15) as i16;
        let v_lanes = _mm256_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        let v_last_mask = _mm256_cmpeq_epi16(v_lanes, _mm256_set1_epi16(last_lane));
        let ctx = Avx2TraceMatrixCtx {
            c_chunks: &c_chunks[..num_blocks],
            v_last_mask,
            rem,
        };

        let h_ptr = scratch.h_row.as_mut_ptr();
        let f_ptr = scratch.f_row.as_mut_ptr();
        let trace_ptr = scratch.trace.as_mut_ptr();
        let interior_len = query_len - 1;
        let mut q_idx = 0usize;

        while q_idx + 2 <= interior_len {
            let r0_1b = q_idx + 1;
            let r1_1b = q_idx + 2;
            let t0 = trace_ptr.add(r0_1b * stride);
            let t1 = trace_ptr.add(r1_1b * stride);
            *t0 = col0_trace_byte(r0_1b);
            *t1 = col0_trace_byte(r1_1b);
            ctx.step_two_interior_rows(&rows[q_idx], &rows[q_idx + 1], h_ptr, f_ptr, t0, t1);
            q_idx += 2;
        }

        while q_idx < query_len {
            let row_1b = q_idx + 1;
            let is_last_q = row_1b == query_len;
            let t_row = trace_ptr.add(row_1b * stride);
            *t_row = col0_trace_byte(row_1b);
            ctx.step_single_row(&rows[q_idx], is_last_q, h_ptr, f_ptr, t_row);
            q_idx += 1;
        }
    }

    i32::from(scratch.h_row[centroid_len]).max(0)
}

// ============================================================================
// x86_64 Baseline SSE2 Kernels (4-lane i32 row + 8-lane i16 matrix)
// ============================================================================

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[inline]
unsafe fn max_epi32_sse2(
    a: core::arch::x86_64::__m128i,
    b: core::arch::x86_64::__m128i,
) -> core::arch::x86_64::__m128i {
    use core::arch::x86_64::{_mm_and_si128, _mm_andnot_si128, _mm_cmpgt_epi32, _mm_or_si128};
    // SAFETY: `SSE2` is guaranteed enabled on all `x86_64` targets.
    unsafe {
        let m = _mm_cmpgt_epi32(a, b);
        _mm_or_si128(_mm_and_si128(m, a), _mm_andnot_si128(m, b))
    }
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[inline]
unsafe fn kogge_stone_e_scan_i32_sse2(
    v_open: core::arch::x86_64::__m128i,
    v_e_prev: core::arch::x86_64::__m128i,
    v_e_ext: core::arch::x86_64::__m128i,
    v_2e_ext: core::arch::x86_64::__m128i,
    v_neg_inf: core::arch::x86_64::__m128i,
) -> core::arch::x86_64::__m128i {
    use core::arch::x86_64::{_mm_add_epi32, _mm_or_si128, _mm_slli_si128, _mm_srli_si128};
    // SAFETY: `SSE2` is guaranteed enabled on all `x86_64` targets.
    unsafe {
        let a = _mm_or_si128(_mm_slli_si128::<4>(v_open), _mm_srli_si128::<12>(v_e_prev));
        let t1 = _mm_or_si128(
            _mm_slli_si128::<4>(_mm_add_epi32(a, v_e_ext)),
            _mm_srli_si128::<12>(v_neg_inf),
        );
        let s1 = max_epi32_sse2(a, t1);
        let t2 = _mm_or_si128(
            _mm_slli_si128::<8>(_mm_add_epi32(s1, v_2e_ext)),
            _mm_srli_si128::<8>(v_neg_inf),
        );
        max_epi32_sse2(s1, t2)
    }
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
struct Sse2TraceI32Consts {
    f_open: core::arch::x86_64::__m128i,
    f_ext: core::arch::x86_64::__m128i,
    e_open: core::arch::x86_64::__m128i,
    e_ext: core::arch::x86_64::__m128i,
    two_e_ext: core::arch::x86_64::__m128i,
    neg_inf: core::arch::x86_64::__m128i,
    zero: core::arch::x86_64::__m128i,
    one: core::arch::x86_64::__m128i,
    four: core::arch::x86_64::__m128i,
    eight: core::arch::x86_64::__m128i,
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
struct Sse2TraceCarry {
    prev_h_up: core::arch::x86_64::__m128i,
    e_prev: core::arch::x86_64::__m128i,
    last_e: core::arch::x86_64::__m128i,
    last_h: core::arch::x86_64::__m128i,
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[inline]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "_mm_loadu_si128 and _mm_storeu_si128 support arbitrary unaligned byte addresses"
)]
unsafe fn step_sse2_trace_i32_block4(
    v_sub: core::arch::x86_64::__m128i,
    h_ptr_col: *mut i32,
    f_ptr_col: *mut i32,
    t_ptr_col: *mut u8,
    carry: &mut Sse2TraceCarry,
    consts: &Sse2TraceI32Consts,
) {
    use core::arch::x86_64::{
        __m128i, _mm_add_epi32, _mm_and_si128, _mm_andnot_si128, _mm_cmpgt_epi32,
        _mm_cvtsi128_si32, _mm_loadu_si128, _mm_or_si128, _mm_packs_epi32, _mm_packus_epi16,
        _mm_slli_si128, _mm_srli_si128, _mm_storeu_si128,
    };
    // SAFETY: Caller guarantees `h_ptr_col`/`f_ptr_col` have >= 4 `i32`s and `t_ptr_col` has >= 4 bytes.
    unsafe {
        let h_up = _mm_loadu_si128(h_ptr_col.cast::<__m128i>());
        let h_diag = _mm_or_si128(
            _mm_slli_si128::<4>(h_up),
            _mm_srli_si128::<12>(carry.prev_h_up),
        );
        carry.prev_h_up = h_up;

        let f_prev = _mm_loadu_si128(f_ptr_col.cast::<__m128i>());
        let f_from_f = _mm_add_epi32(f_prev, consts.f_ext);
        let f_from_m = _mm_add_epi32(h_up, consts.f_open);
        let f_curr = max_epi32_sse2(f_from_f, f_from_m);
        _mm_storeu_si128(f_ptr_col.cast::<__m128i>(), f_curr);

        let diag = _mm_add_epi32(h_diag, v_sub);
        let v_curr = max_epi32_sse2(diag, f_curr);
        let e_vec = kogge_stone_e_scan_i32_sse2(
            _mm_add_epi32(v_curr, consts.e_open),
            carry.e_prev,
            consts.e_ext,
            consts.two_e_ext,
            consts.neg_inf,
        );
        let h_curr = max_epi32_sse2(v_curr, e_vec);
        _mm_storeu_si128(h_ptr_col.cast::<__m128i>(), h_curr);

        let e_left = _mm_or_si128(
            _mm_slli_si128::<4>(e_vec),
            _mm_srli_si128::<12>(carry.last_e),
        );
        let h_left = _mm_or_si128(
            _mm_slli_si128::<4>(h_curr),
            _mm_srli_si128::<12>(carry.last_h),
        );
        let e_from_e = _mm_add_epi32(e_left, consts.e_ext);
        let e_from_m = _mm_add_epi32(h_left, consts.e_open);

        let best_gap = max_epi32_sse2(f_curr, e_vec);
        let is_gap = _mm_cmpgt_epi32(best_gap, diag);
        let is_ins = _mm_cmpgt_epi32(e_vec, f_curr);
        let pred = _mm_add_epi32(
            _mm_and_si128(is_gap, consts.one),
            _mm_and_si128(_mm_and_si128(is_gap, is_ins), consts.one),
        );
        let ext_e = _mm_andnot_si128(_mm_cmpgt_epi32(e_from_m, e_from_e), consts.four);
        let ext_f = _mm_andnot_si128(_mm_cmpgt_epi32(f_from_m, f_from_f), consts.eight);
        let tr = _mm_or_si128(pred, _mm_or_si128(ext_e, ext_f));

        let p8 = _mm_packus_epi16(_mm_packs_epi32(tr, consts.zero), consts.zero);
        let bytes = _mm_cvtsi128_si32(p8).to_ne_bytes();
        core::ptr::copy_nonoverlapping(bytes.as_ptr(), t_ptr_col, 4);

        carry.last_e = e_vec;
        carry.last_h = h_curr;
        carry.e_prev = max_epi32_sse2(
            _mm_add_epi32(e_vec, consts.e_ext),
            _mm_add_epi32(h_curr, consts.e_open),
        );
    }
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[inline]
fn step_trace_row_uniform_i32_sse2(
    centroid_inner: &[Residue],
    params: TraceRowSimdParams<'_>,
    state: &mut TraceRowSimdState<'_>,
) {
    use core::arch::x86_64::{
        _mm_cvtsi128_si32, _mm_set1_epi32, _mm_setr_epi32, _mm_setzero_si128, _mm_srli_si128,
    };

    let inner_len = centroid_inner
        .len()
        .min(state.h_row.len().saturating_sub(1))
        .min(state.f_row.len().saturating_sub(1))
        .min(state.row_trace.len().saturating_sub(1));
    if inner_len == 0 {
        return;
    }

    let q_bias_i32 = i32::from(params.q_bias);
    let mut sub_lut = [0i32; Residue::COUNT];
    for (aa_idx, slot) in sub_lut.iter_mut().enumerate() {
        *slot = i32::from(params.scores_q[aa_idx]) + q_bias_i32;
    }

    let mut c = 0usize;
    if inner_len >= 4 {
        let simd_end = inner_len & !3;
        let h_ptr = state.h_row.as_mut_ptr();
        let f_ptr = state.f_row.as_mut_ptr();
        let t_ptr = state.row_trace.as_mut_ptr();

        // SAFETY: `SSE2` is enabled on `x86_64`; `c + 4 <= simd_end <= inner_len` guarantees in-bounds access.
        unsafe {
            let e_first = params.e_open.saturating_add(params.e_ext);
            let consts = Sse2TraceI32Consts {
                f_open: _mm_set1_epi32(params.gap_open.saturating_add(params.gap_ext)),
                f_ext: _mm_set1_epi32(params.gap_ext),
                e_open: _mm_set1_epi32(e_first),
                e_ext: _mm_set1_epi32(params.e_ext),
                two_e_ext: _mm_set1_epi32(params.e_ext.saturating_mul(2)),
                neg_inf: _mm_set1_epi32(params.neg_inf),
                zero: _mm_setzero_si128(),
                one: _mm_set1_epi32(1),
                four: _mm_set1_epi32(4),
                eight: _mm_set1_epi32(8),
            };
            let e_in0 = select_max_i32(state.e_val + params.e_ext, state.h_left + e_first);
            let mut carry = Sse2TraceCarry {
                prev_h_up: _mm_set1_epi32(state.prev_h_diag),
                e_prev: _mm_set1_epi32(e_in0),
                last_e: _mm_set1_epi32(state.e_val),
                last_h: _mm_set1_epi32(state.h_left),
            };
            while c < simd_end {
                let v_sub = _mm_setr_epi32(
                    sub_lut[centroid_inner[c].as_usize()],
                    sub_lut[centroid_inner[c + 1].as_usize()],
                    sub_lut[centroid_inner[c + 2].as_usize()],
                    sub_lut[centroid_inner[c + 3].as_usize()],
                );
                step_sse2_trace_i32_block4(
                    v_sub,
                    h_ptr.add(c + 1),
                    f_ptr.add(c + 1),
                    t_ptr.add(c + 1),
                    &mut carry,
                    &consts,
                );
                c += 4;
            }
            state.prev_h_diag = _mm_cvtsi128_si32(_mm_srli_si128::<12>(carry.prev_h_up));
            state.e_val = _mm_cvtsi128_si32(_mm_srli_si128::<12>(carry.last_e));
            state.h_left = _mm_cvtsi128_si32(_mm_srli_si128::<12>(carry.last_h));
        }
    }

    state.step_scalar_tail(c, inner_len, centroid_inner, params);
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[inline]
unsafe fn kogge_stone_e_scan_i16_sse2(
    v_open: core::arch::x86_64::__m128i,
    v_e_prev: core::arch::x86_64::__m128i,
    v_e_ext: core::arch::x86_64::__m128i,
    v_2e_ext: core::arch::x86_64::__m128i,
    v_4e_ext: core::arch::x86_64::__m128i,
    v_neg_inf: core::arch::x86_64::__m128i,
) -> core::arch::x86_64::__m128i {
    use core::arch::x86_64::{
        _mm_adds_epi16, _mm_max_epi16, _mm_or_si128, _mm_slli_si128, _mm_srli_si128,
    };
    // SAFETY: `SSE2` is guaranteed enabled on all `x86_64` targets.
    unsafe {
        let a = _mm_or_si128(_mm_slli_si128::<2>(v_open), _mm_srli_si128::<14>(v_e_prev));
        let t1 = _mm_or_si128(
            _mm_slli_si128::<2>(_mm_adds_epi16(a, v_e_ext)),
            _mm_srli_si128::<14>(v_neg_inf),
        );
        let s1 = _mm_max_epi16(a, t1);
        let t2 = _mm_or_si128(
            _mm_slli_si128::<4>(_mm_adds_epi16(s1, v_2e_ext)),
            _mm_srli_si128::<12>(v_neg_inf),
        );
        let s2 = _mm_max_epi16(s1, t2);
        let t4 = _mm_or_si128(
            _mm_slli_si128::<8>(_mm_adds_epi16(s2, v_4e_ext)),
            _mm_srli_si128::<8>(v_neg_inf),
        );
        _mm_max_epi16(s2, t4)
    }
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
struct Sse2TraceI16RowConsts {
    f_open: core::arch::x86_64::__m128i,
    f_ext: core::arch::x86_64::__m128i,
    e_open: core::arch::x86_64::__m128i,
    e_ext: core::arch::x86_64::__m128i,
    two_e_ext: core::arch::x86_64::__m128i,
    four_e_ext: core::arch::x86_64::__m128i,
    neg_inf: core::arch::x86_64::__m128i,
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[inline]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "_mm_loadu_si128 and _mm_storeu_si128 support arbitrary unaligned byte addresses"
)]
unsafe fn eval_sse2_trace_i16_block8(
    v_sub: core::arch::x86_64::__m128i,
    h_ptr_col: *mut i16,
    f_ptr_col: *mut i16,
    carry: &mut Sse2TraceCarry,
    consts: &Sse2TraceI16RowConsts,
) -> core::arch::x86_64::__m128i {
    use core::arch::x86_64::{
        __m128i, _mm_add_epi16, _mm_adds_epi16, _mm_and_si128, _mm_andnot_si128, _mm_cmpgt_epi16,
        _mm_loadu_si128, _mm_max_epi16, _mm_or_si128, _mm_packus_epi16, _mm_set1_epi16,
        _mm_setzero_si128, _mm_slli_si128, _mm_srli_si128, _mm_storeu_si128,
    };
    // SAFETY: Caller guarantees `h_ptr_col`/`f_ptr_col` each have >= 8 writable `i16` elements.
    unsafe {
        let h_up = _mm_loadu_si128(h_ptr_col.cast::<__m128i>());
        let h_diag = _mm_or_si128(
            _mm_slli_si128::<2>(h_up),
            _mm_srli_si128::<14>(carry.prev_h_up),
        );
        carry.prev_h_up = h_up;

        let f_prev = _mm_loadu_si128(f_ptr_col.cast::<__m128i>());
        let f_from_f = _mm_adds_epi16(f_prev, consts.f_ext);
        let f_from_m = _mm_adds_epi16(h_up, consts.f_open);
        let f_curr = _mm_max_epi16(f_from_f, f_from_m);
        _mm_storeu_si128(f_ptr_col.cast::<__m128i>(), f_curr);

        let diag = _mm_adds_epi16(h_diag, v_sub);
        let v_curr = _mm_max_epi16(diag, f_curr);
        let e_vec = kogge_stone_e_scan_i16_sse2(
            _mm_adds_epi16(v_curr, consts.e_open),
            carry.e_prev,
            consts.e_ext,
            consts.two_e_ext,
            consts.four_e_ext,
            consts.neg_inf,
        );
        let h_curr = _mm_max_epi16(v_curr, e_vec);
        _mm_storeu_si128(h_ptr_col.cast::<__m128i>(), h_curr);

        let e_left = _mm_or_si128(
            _mm_slli_si128::<2>(e_vec),
            _mm_srli_si128::<14>(carry.last_e),
        );
        let h_left = _mm_or_si128(
            _mm_slli_si128::<2>(h_curr),
            _mm_srli_si128::<14>(carry.last_h),
        );
        let e_from_e = _mm_adds_epi16(e_left, consts.e_ext);
        let e_from_m = _mm_adds_epi16(h_left, consts.e_open);

        let best_gap = _mm_max_epi16(f_curr, e_vec);
        let is_gap = _mm_cmpgt_epi16(best_gap, diag);
        let is_ins = _mm_cmpgt_epi16(e_vec, f_curr);
        let v_one = _mm_set1_epi16(1);
        let pred = _mm_add_epi16(
            _mm_and_si128(is_gap, v_one),
            _mm_and_si128(_mm_and_si128(is_gap, is_ins), v_one),
        );
        let ext_e = _mm_andnot_si128(_mm_cmpgt_epi16(e_from_m, e_from_e), _mm_set1_epi16(4));
        let ext_f = _mm_andnot_si128(_mm_cmpgt_epi16(f_from_m, f_from_f), _mm_set1_epi16(8));
        let packed = _mm_packus_epi16(
            _mm_or_si128(pred, _mm_or_si128(ext_e, ext_f)),
            _mm_setzero_si128(),
        );

        carry.last_e = e_vec;
        carry.last_h = h_curr;
        carry.e_prev = _mm_max_epi16(
            _mm_adds_epi16(e_vec, consts.e_ext),
            _mm_adds_epi16(h_curr, consts.e_open),
        );
        packed
    }
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[inline]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "_mm_loadu_si128 and _mm_storel_epi64 support arbitrary unaligned byte addresses"
)]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "last_lane is masked by & 7 (0..=7) which fits strictly in i16"
)]
unsafe fn fill_uniform_i16_trace_matrix_sse2(
    rows: &[PrecomputedSimdRowI16],
    centroid: &[Residue],
    scratch: &mut TraceMatrixI16Scratch<'_>,
) -> i32 {
    use core::arch::x86_64::{
        __m128i, _mm_andnot_si128, _mm_cmpeq_epi16, _mm_loadu_si128, _mm_set1_epi16,
        _mm_setr_epi16, _mm_storel_epi64,
    };

    let query_len = rows.len();
    let centroid_len = centroid.len();
    let stride = centroid_len + 1;
    init_trace_matrix_first_row_i16(scratch, centroid_len);

    let num_blocks = centroid_len.div_ceil(8);
    let rem = centroid_len & 7;
    let last_lane = ((centroid_len - 1) & 7) as i16;

    // SAFETY: `SSE2` is guaranteed on `x86_64`; caller verified `h_row`/`f_row` have `>= centroid_len + 9`
    // elements and `trace` has `>= (query_len + 1) * stride` bytes.
    unsafe {
        let v_last_mask = _mm_cmpeq_epi16(
            _mm_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7),
            _mm_set1_epi16(last_lane),
        );
        let v_neg_inf = _mm_set1_epi16(NEG_INF_I16);
        let h_ptr = scratch.h_row.as_mut_ptr();
        let f_ptr = scratch.f_row.as_mut_ptr();
        let trace_ptr = scratch.trace.as_mut_ptr();

        for (q_idx, row) in rows.iter().enumerate() {
            let row_1b = q_idx + 1;
            let (h0, e_open, e_ext) = if row_1b == query_len {
                (NEG_INF_I16, 0i16, 0i16)
            } else {
                (0i16, row.gap_open, row.gap_ext)
            };
            let base_consts = Sse2TraceI16RowConsts {
                f_open: _mm_set1_epi16(row.gap_open.saturating_add(row.gap_ext)),
                f_ext: _mm_set1_epi16(row.gap_ext),
                e_open: _mm_set1_epi16(e_open.saturating_add(e_ext)),
                e_ext: _mm_set1_epi16(e_ext),
                two_e_ext: _mm_set1_epi16(e_ext.saturating_mul(2)),
                four_e_ext: _mm_set1_epi16(e_ext.saturating_mul(4)),
                neg_inf: v_neg_inf,
            };
            let tail_consts = Sse2TraceI16RowConsts {
                f_open: _mm_andnot_si128(v_last_mask, base_consts.f_open),
                f_ext: _mm_andnot_si128(v_last_mask, base_consts.f_ext),
                ..base_consts
            };

            let prev_h_diag = *h_ptr;
            *h_ptr = h0;
            *f_ptr = NEG_INF_I16;
            let t_row = trace_ptr.add(row_1b * stride);
            *t_row = col0_trace_byte(row_1b);

            let e_in0 = select_max_i16(
                NEG_INF_I16.saturating_add(e_ext),
                h0.saturating_add(e_open.saturating_add(e_ext)),
            );
            let mut carry = Sse2TraceCarry {
                prev_h_up: _mm_set1_epi16(prev_h_diag),
                e_prev: _mm_set1_epi16(e_in0),
                last_e: v_neg_inf,
                last_h: _mm_set1_epi16(h0),
            };

            for b in 0..num_blocks {
                let col_offset = b * 8 + 1;
                let is_last_b = b + 1 == num_blocks;
                let mut sub_arr = [0i16; 8];
                let block_start = b * 8;
                let valid = (centroid_len - block_start).min(8);
                for k in 0..valid {
                    sub_arr[k] = i16::from(row.sub_score_i8(centroid[block_start + k].as_usize()));
                }
                let v_sub = _mm_loadu_si128(sub_arr.as_ptr().cast::<__m128i>());
                let packed = eval_sse2_trace_i16_block8(
                    v_sub,
                    h_ptr.add(col_offset),
                    f_ptr.add(col_offset),
                    &mut carry,
                    if is_last_b {
                        &tail_consts
                    } else {
                        &base_consts
                    },
                );
                if !is_last_b || rem == 0 {
                    _mm_storel_epi64(t_row.add(col_offset).cast::<__m128i>(), packed);
                } else {
                    let mut tmp = [0u8; 8];
                    _mm_storel_epi64(tmp.as_mut_ptr().cast::<__m128i>(), packed);
                    core::ptr::copy_nonoverlapping(tmp.as_ptr(), t_row.add(col_offset), rem);
                }
            }
        }
    }

    i32::from(scratch.h_row[centroid_len]).max(0)
}

// ============================================================================
// aarch64 NEON Kernels (4-lane i32 row + 8-lane i16 matrix)
// ============================================================================

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
struct NeonTraceI32Consts {
    e_first: i32,
    e_ext: i32,
    v_f_open: core::arch::aarch64::int32x4_t,
    v_f_ext: core::arch::aarch64::int32x4_t,
    v_e_open: core::arch::aarch64::int32x4_t,
    v_e_ext: core::arch::aarch64::int32x4_t,
    v_2e_ext: core::arch::aarch64::int32x4_t,
    v_neg_inf: core::arch::aarch64::int32x4_t,
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
struct ScalarCarryI32 {
    prev_h_diag: i32,
    e_val: i32,
    h_left: i32,
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
unsafe fn step_neon_trace_i32_block4(
    v_sub: core::arch::aarch64::int32x4_t,
    h_ptr_c: *mut i32,
    f_ptr_col: *mut i32,
    t_ptr_col: *mut u8,
    carry: &mut ScalarCarryI32,
    consts: &NeonTraceI32Consts,
) {
    use core::arch::aarch64::{
        vaddq_s32, vaddq_u32, vandq_u32, vbicq_u32, vcgtq_s32, vcombine_u16, vdupq_n_s32,
        vdupq_n_u32, vextq_s32, vgetq_lane_s32, vld1q_s32, vmaxq_s32, vmovn_u16, vmovn_u32,
        vorrq_u32, vsetq_lane_s32, vst1_u8, vst1q_s32,
    };
    // SAFETY: Caller guarantees `h_ptr_c` has >= 5 `i32`s, `f_ptr_col` >= 4 `i32`s, `t_ptr_col` >= 4 bytes.
    unsafe {
        let next_prev_h_diag = *h_ptr_c.add(4);
        let h_diag = vsetq_lane_s32::<0>(carry.prev_h_diag, vld1q_s32(h_ptr_c));
        let h_up = vld1q_s32(h_ptr_c.add(1));
        let f_prev = vld1q_s32(f_ptr_col);

        let f_from_f = vaddq_s32(f_prev, consts.v_f_ext);
        let f_from_m = vaddq_s32(h_up, consts.v_f_open);
        let f_curr = vmaxq_s32(f_from_f, f_from_m);
        vst1q_s32(f_ptr_col, f_curr);

        let diag = vaddq_s32(h_diag, v_sub);
        let v_curr = vmaxq_s32(diag, f_curr);
        let e_in = select_max_i32(carry.e_val + consts.e_ext, carry.h_left + consts.e_first);
        let a = vextq_s32::<3>(vdupq_n_s32(e_in), vaddq_s32(v_curr, consts.v_e_open));
        let s1 = vmaxq_s32(
            a,
            vextq_s32::<3>(consts.v_neg_inf, vaddq_s32(a, consts.v_e_ext)),
        );
        let e_vec = vmaxq_s32(
            s1,
            vextq_s32::<2>(consts.v_neg_inf, vaddq_s32(s1, consts.v_2e_ext)),
        );
        let h_curr = vmaxq_s32(v_curr, e_vec);
        vst1q_s32(h_ptr_c.add(1), h_curr);

        let e_left = vextq_s32::<3>(vdupq_n_s32(carry.e_val), e_vec);
        let h_left_v = vextq_s32::<3>(vdupq_n_s32(carry.h_left), h_curr);
        let e_from_e = vaddq_s32(e_left, consts.v_e_ext);
        let e_from_m = vaddq_s32(h_left_v, consts.v_e_open);

        let best_gap = vmaxq_s32(f_curr, e_vec);
        let is_gap = vcgtq_s32(best_gap, diag);
        let is_ins = vcgtq_s32(e_vec, f_curr);
        let v_one = vdupq_n_u32(1);
        let pred = vaddq_u32(
            vandq_u32(is_gap, v_one),
            vandq_u32(vandq_u32(is_gap, is_ins), v_one),
        );
        let ext_e = vbicq_u32(vdupq_n_u32(4), vcgtq_s32(e_from_m, e_from_e));
        let ext_f = vbicq_u32(vdupq_n_u32(8), vcgtq_s32(f_from_m, f_from_f));
        let p16 = vmovn_u32(vorrq_u32(pred, vorrq_u32(ext_e, ext_f)));
        let p8 = vmovn_u16(vcombine_u16(p16, p16));
        let mut tmp = [0u8; 8];
        vst1_u8(tmp.as_mut_ptr(), p8);
        core::ptr::copy_nonoverlapping(tmp.as_ptr(), t_ptr_col, 4);

        carry.e_val = vgetq_lane_s32::<3>(e_vec);
        carry.h_left = vgetq_lane_s32::<3>(h_curr);
        carry.prev_h_diag = next_prev_h_diag;
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
fn step_trace_row_uniform_i32_neon(
    centroid_inner: &[Residue],
    params: TraceRowSimdParams<'_>,
    state: &mut TraceRowSimdState<'_>,
) {
    use core::arch::aarch64::{vdupq_n_s32, vld1q_s32};

    let inner_len = centroid_inner
        .len()
        .min(state.h_row.len().saturating_sub(1))
        .min(state.f_row.len().saturating_sub(1))
        .min(state.row_trace.len().saturating_sub(1));
    if inner_len == 0 {
        return;
    }

    let q_bias_i32 = i32::from(params.q_bias);
    let mut sub_lut = [0i32; Residue::COUNT];
    for (aa_idx, slot) in sub_lut.iter_mut().enumerate() {
        *slot = i32::from(params.scores_q[aa_idx]) + q_bias_i32;
    }

    let mut c = 0usize;
    if inner_len >= 4 {
        let simd_end = inner_len & !3;
        let h_ptr = state.h_row.as_mut_ptr();
        let f_ptr = state.f_row.as_mut_ptr();
        let t_ptr = state.row_trace.as_mut_ptr();
        let e_first = params.e_open.saturating_add(params.e_ext);

        // SAFETY: `neon` is enabled on `aarch64`; `c + 4 <= simd_end <= inner_len` guarantees in-bounds access.
        unsafe {
            let consts = NeonTraceI32Consts {
                e_first,
                e_ext: params.e_ext,
                v_f_open: vdupq_n_s32(params.gap_open.saturating_add(params.gap_ext)),
                v_f_ext: vdupq_n_s32(params.gap_ext),
                v_e_open: vdupq_n_s32(e_first),
                v_e_ext: vdupq_n_s32(params.e_ext),
                v_2e_ext: vdupq_n_s32(params.e_ext.saturating_mul(2)),
                v_neg_inf: vdupq_n_s32(params.neg_inf),
            };
            let mut carry = ScalarCarryI32 {
                prev_h_diag: state.prev_h_diag,
                e_val: state.e_val,
                h_left: state.h_left,
            };
            while c < simd_end {
                let sub_arr = [
                    sub_lut[centroid_inner[c].as_usize()],
                    sub_lut[centroid_inner[c + 1].as_usize()],
                    sub_lut[centroid_inner[c + 2].as_usize()],
                    sub_lut[centroid_inner[c + 3].as_usize()],
                ];
                step_neon_trace_i32_block4(
                    vld1q_s32(sub_arr.as_ptr()),
                    h_ptr.add(c),
                    f_ptr.add(c + 1),
                    t_ptr.add(c + 1),
                    &mut carry,
                    &consts,
                );
                c += 4;
            }
            state.prev_h_diag = carry.prev_h_diag;
            state.e_val = carry.e_val;
            state.h_left = carry.h_left;
        }
    }

    state.step_scalar_tail(c, inner_len, centroid_inner, params);
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
struct NeonTraceI16RowConsts {
    e_first: i16,
    e_ext: i16,
    v_f_open: core::arch::aarch64::int16x8_t,
    v_f_ext: core::arch::aarch64::int16x8_t,
    v_e_open: core::arch::aarch64::int16x8_t,
    v_e_ext: core::arch::aarch64::int16x8_t,
    v_2e_ext: core::arch::aarch64::int16x8_t,
    v_4e_ext: core::arch::aarch64::int16x8_t,
    v_neg_inf: core::arch::aarch64::int16x8_t,
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
struct ScalarCarryI16 {
    prev_h_diag: i16,
    e_val: i16,
    h_left: i16,
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
unsafe fn eval_neon_trace_i16_block8(
    v_sub: core::arch::aarch64::int16x8_t,
    h_ptr_c: *mut i16,
    f_ptr_col: *mut i16,
    carry: &mut ScalarCarryI16,
    consts: &NeonTraceI16RowConsts,
) -> core::arch::aarch64::uint8x8_t {
    use core::arch::aarch64::{
        vaddq_u16, vandq_u16, vbicq_u16, vcgtq_s16, vdupq_n_s16, vdupq_n_u16, vextq_s16,
        vgetq_lane_s16, vld1q_s16, vmaxq_s16, vmovn_u16, vorrq_u16, vqaddq_s16, vsetq_lane_s16,
        vst1q_s16,
    };
    // SAFETY: Caller guarantees `h_ptr_c` has >= 9 `i16`s and `f_ptr_col` has >= 8 `i16`s.
    unsafe {
        let next_prev_h_diag = *h_ptr_c.add(8);
        let h_diag = vsetq_lane_s16::<0>(carry.prev_h_diag, vld1q_s16(h_ptr_c));
        let h_up = vld1q_s16(h_ptr_c.add(1));
        let f_prev = vld1q_s16(f_ptr_col);

        let f_from_f = vqaddq_s16(f_prev, consts.v_f_ext);
        let f_from_m = vqaddq_s16(h_up, consts.v_f_open);
        let f_curr = vmaxq_s16(f_from_f, f_from_m);
        vst1q_s16(f_ptr_col, f_curr);

        let diag = vqaddq_s16(h_diag, v_sub);
        let v_curr = vmaxq_s16(diag, f_curr);
        let e_in = select_max_i16(
            carry.e_val.saturating_add(consts.e_ext),
            carry.h_left.saturating_add(consts.e_first),
        );
        let e_vec = kogge_stone_e_scan_i16_neon(
            vqaddq_s16(v_curr, consts.v_e_open),
            e_in,
            consts.v_e_ext,
            consts.v_2e_ext,
            consts.v_4e_ext,
            consts.v_neg_inf,
        );
        let h_curr = vmaxq_s16(v_curr, e_vec);
        vst1q_s16(h_ptr_c.add(1), h_curr);

        let e_left = vextq_s16::<7>(vdupq_n_s16(carry.e_val), e_vec);
        let h_left_v = vextq_s16::<7>(vdupq_n_s16(carry.h_left), h_curr);
        let e_from_e = vqaddq_s16(e_left, consts.v_e_ext);
        let e_from_m = vqaddq_s16(h_left_v, consts.v_e_open);

        let best_gap = vmaxq_s16(f_curr, e_vec);
        let is_gap = vcgtq_s16(best_gap, diag);
        let is_ins = vcgtq_s16(e_vec, f_curr);
        let v_one = vdupq_n_u16(1);
        let pred = vaddq_u16(
            vandq_u16(is_gap, v_one),
            vandq_u16(vandq_u16(is_gap, is_ins), v_one),
        );
        let ext_e = vbicq_u16(vdupq_n_u16(4), vcgtq_s16(e_from_m, e_from_e));
        let ext_f = vbicq_u16(vdupq_n_u16(8), vcgtq_s16(f_from_m, f_from_f));

        carry.e_val = vgetq_lane_s16::<7>(e_vec);
        carry.h_left = vgetq_lane_s16::<7>(h_curr);
        carry.prev_h_diag = next_prev_h_diag;
        vmovn_u16(vorrq_u16(pred, vorrq_u16(ext_e, ext_f)))
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "last_lane is masked by & 7 (0..=7) which fits strictly in i16"
)]
unsafe fn fill_uniform_i16_trace_matrix_neon(
    rows: &[PrecomputedSimdRowI16],
    centroid: &[Residue],
    scratch: &mut TraceMatrixI16Scratch<'_>,
) -> i32 {
    use core::arch::aarch64::{
        uint8x16x2_t, vbslq_s16, vceqq_s16, vdup_n_u8, vdupq_n_s16, vld1_u8, vld1q_s16, vld1q_u8,
        vmovl_s8, vqtbl2_u8, vreinterpret_s8_u8, vst1_u8,
    };

    const MAX_BLOCKS: usize = MAX_I16_SCORE_ONLY_DP_LEN / 8;
    const LANE_IDS: [i16; 8] = [0, 1, 2, 3, 4, 5, 6, 7];

    let query_len = rows.len();
    let centroid_len = centroid.len();
    let stride = centroid_len + 1;
    init_trace_matrix_first_row_i16(scratch, centroid_len);

    let num_blocks = centroid_len.div_ceil(8);
    let full_blocks = centroid_len / 8;
    let rem = centroid_len & 7;
    let c_u8 = residue_slice_as_u8(centroid);
    let c_ptr = c_u8.as_ptr();

    // SAFETY: `neon` is enabled on `aarch64`; caller verified `centroid_len <= 1024`,
    // `h_row`/`f_row` have `>= centroid_len + 9` elements, and `trace` has `>= (query_len + 1) * stride` bytes.
    unsafe {
        let mut c_chunks = [vdup_n_u8(0); MAX_BLOCKS];
        for (b, slot) in c_chunks.iter_mut().enumerate().take(full_blocks) {
            *slot = vld1_u8(c_ptr.add(b * 8));
        }
        if rem != 0 {
            let mut tail_c = [0u8; 8];
            tail_c[..rem].copy_from_slice(&c_u8[full_blocks * 8..]);
            c_chunks[full_blocks] = vld1_u8(tail_c.as_ptr());
        }

        let last_lane = ((centroid_len - 1) & 7) as i16;
        let v_last_mask = vceqq_s16(vld1q_s16(LANE_IDS.as_ptr()), vdupq_n_s16(last_lane));
        let v_zero = vdupq_n_s16(0);
        let v_neg_inf = vdupq_n_s16(NEG_INF_I16);
        let h_ptr = scratch.h_row.as_mut_ptr();
        let f_ptr = scratch.f_row.as_mut_ptr();
        let trace_ptr = scratch.trace.as_mut_ptr();

        for (q_idx, row) in rows.iter().enumerate() {
            let row_1b = q_idx + 1;
            let (h0, e_open, e_ext) = if row_1b == query_len {
                (NEG_INF_I16, 0i16, 0i16)
            } else {
                (0i16, row.gap_open, row.gap_ext)
            };
            let lut_tbl = uint8x16x2_t(
                vld1q_u8(row.lut_lo.as_ptr().cast::<u8>()),
                vld1q_u8(row.lut_hi.as_ptr().cast::<u8>()),
            );
            let e_first = e_open.saturating_add(e_ext);
            let base_consts = NeonTraceI16RowConsts {
                e_first,
                e_ext,
                v_f_open: vdupq_n_s16(row.gap_open.saturating_add(row.gap_ext)),
                v_f_ext: vdupq_n_s16(row.gap_ext),
                v_e_open: vdupq_n_s16(e_first),
                v_e_ext: vdupq_n_s16(e_ext),
                v_2e_ext: vdupq_n_s16(e_ext.saturating_mul(2)),
                v_4e_ext: vdupq_n_s16(e_ext.saturating_mul(4)),
                v_neg_inf,
            };
            let tail_consts = NeonTraceI16RowConsts {
                v_f_open: vbslq_s16(v_last_mask, v_zero, base_consts.v_f_open),
                v_f_ext: vbslq_s16(v_last_mask, v_zero, base_consts.v_f_ext),
                ..base_consts
            };

            let prev_h_diag = *h_ptr;
            *h_ptr = h0;
            *f_ptr = NEG_INF_I16;
            let t_row = trace_ptr.add(row_1b * stride);
            *t_row = col0_trace_byte(row_1b);
            let mut carry = ScalarCarryI16 {
                prev_h_diag,
                e_val: NEG_INF_I16,
                h_left: h0,
            };

            for (b, &c_bytes) in c_chunks.iter().enumerate().take(num_blocks) {
                let col_offset = b * 8;
                let is_last_b = b + 1 == num_blocks;
                let v_sub = vmovl_s8(vreinterpret_s8_u8(vqtbl2_u8(lut_tbl, c_bytes)));
                let packed = eval_neon_trace_i16_block8(
                    v_sub,
                    h_ptr.add(col_offset),
                    f_ptr.add(col_offset + 1),
                    &mut carry,
                    if is_last_b {
                        &tail_consts
                    } else {
                        &base_consts
                    },
                );
                if !is_last_b || rem == 0 {
                    vst1_u8(t_row.add(col_offset + 1), packed);
                } else {
                    let mut tmp = [0u8; 8];
                    vst1_u8(tmp.as_mut_ptr(), packed);
                    core::ptr::copy_nonoverlapping(tmp.as_ptr(), t_row.add(col_offset + 1), rem);
                }
            }
        }
    }

    i32::from(scratch.h_row[centroid_len]).max(0)
}

// ============================================================================
// wasm32 simd128 Kernels (4-lane i32 row + 8-lane i16 matrix)
// ============================================================================

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
struct WasmTraceI32Consts {
    e_first: i32,
    e_ext: i32,
    v_f_open: core::arch::wasm32::v128,
    v_f_ext: core::arch::wasm32::v128,
    v_e_open: core::arch::wasm32::v128,
    v_e_ext: core::arch::wasm32::v128,
    v_2e_ext: core::arch::wasm32::v128,
    v_neg_inf: core::arch::wasm32::v128,
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
struct WasmCarryI32 {
    prev_h_diag: i32,
    e_val: i32,
    h_left: i32,
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "v128_load and v128_store support arbitrary unaligned byte addresses"
)]
unsafe fn step_wasm_trace_i32_block4(
    v_sub: core::arch::wasm32::v128,
    h_ptr_c: *mut i32,
    f_ptr_col: *mut i32,
    t_ptr_col: *mut u8,
    carry: &mut WasmCarryI32,
    consts: &WasmTraceI32Consts,
) {
    use core::arch::wasm32::{
        i32x4_add, i32x4_extract_lane, i32x4_gt, i32x4_max, i32x4_replace_lane, i32x4_shuffle,
        i32x4_splat, u8x16_narrow_i16x8, u16x8_narrow_i32x4, u32x4_extract_lane, v128, v128_and,
        v128_andnot, v128_load, v128_or, v128_store,
    };
    // SAFETY: Caller guarantees `h_ptr_c` has >= 5 `i32`s, `f_ptr_col` >= 4 `i32`s, `t_ptr_col` >= 4 bytes.
    unsafe {
        let next_prev_h_diag = *h_ptr_c.add(4);
        let h_diag = i32x4_replace_lane::<0>(v128_load(h_ptr_c.cast::<v128>()), carry.prev_h_diag);
        let h_up = v128_load(h_ptr_c.add(1).cast::<v128>());
        let f_prev = v128_load(f_ptr_col.cast::<v128>());

        let f_from_f = i32x4_add(f_prev, consts.v_f_ext);
        let f_from_m = i32x4_add(h_up, consts.v_f_open);
        let f_curr = i32x4_max(f_from_f, f_from_m);
        v128_store(f_ptr_col.cast::<v128>(), f_curr);

        let diag = i32x4_add(h_diag, v_sub);
        let v_curr = i32x4_max(diag, f_curr);
        let e_in = select_max_i32(carry.e_val + consts.e_ext, carry.h_left + consts.e_first);
        let v_open = i32x4_add(v_curr, consts.v_e_open);
        let a = i32x4_replace_lane::<0>(i32x4_shuffle::<0, 0, 1, 2>(v_open, v_open), e_in);
        let s1 = i32x4_max(
            a,
            i32x4_shuffle::<0, 4, 5, 6>(consts.v_neg_inf, i32x4_add(a, consts.v_e_ext)),
        );
        let e_vec = i32x4_max(
            s1,
            i32x4_shuffle::<0, 1, 4, 5>(consts.v_neg_inf, i32x4_add(s1, consts.v_2e_ext)),
        );
        let h_curr = i32x4_max(v_curr, e_vec);
        v128_store(h_ptr_c.add(1).cast::<v128>(), h_curr);

        let e_left =
            i32x4_replace_lane::<0>(i32x4_shuffle::<0, 0, 1, 2>(e_vec, e_vec), carry.e_val);
        let h_left_v =
            i32x4_replace_lane::<0>(i32x4_shuffle::<0, 0, 1, 2>(h_curr, h_curr), carry.h_left);
        let best_gap = i32x4_max(f_curr, e_vec);
        let is_gap = i32x4_gt(best_gap, diag);
        let is_ins = i32x4_gt(e_vec, f_curr);
        let v_one = i32x4_splat(1);
        let pred = i32x4_add(
            v128_and(is_gap, v_one),
            v128_and(v128_and(is_gap, is_ins), v_one),
        );
        let ext_e = v128_andnot(
            i32x4_splat(4),
            i32x4_gt(
                i32x4_add(h_left_v, consts.v_e_open),
                i32x4_add(e_left, consts.v_e_ext),
            ),
        );
        let ext_f = v128_andnot(i32x4_splat(8), i32x4_gt(f_from_m, f_from_f));
        let v_zero = i32x4_splat(0);
        let tr_i32 = v128_or(pred, v128_or(ext_e, ext_f));
        let p8 = u8x16_narrow_i16x8(u16x8_narrow_i32x4(tr_i32, v_zero), v_zero);
        let bytes = u32x4_extract_lane::<0>(p8).to_ne_bytes();
        core::ptr::copy_nonoverlapping(bytes.as_ptr(), t_ptr_col, 4);

        carry.e_val = i32x4_extract_lane::<3>(e_vec);
        carry.h_left = i32x4_extract_lane::<3>(h_curr);
        carry.prev_h_diag = next_prev_h_diag;
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn step_trace_row_uniform_i32_wasm_simd128(
    centroid_inner: &[Residue],
    params: TraceRowSimdParams<'_>,
    state: &mut TraceRowSimdState<'_>,
) {
    use core::arch::wasm32::{i32x4, i32x4_splat};

    let inner_len = centroid_inner
        .len()
        .min(state.h_row.len().saturating_sub(1))
        .min(state.f_row.len().saturating_sub(1))
        .min(state.row_trace.len().saturating_sub(1));
    if inner_len == 0 {
        return;
    }

    let q_bias_i32 = i32::from(params.q_bias);
    let mut sub_lut = [0i32; Residue::COUNT];
    for (aa_idx, slot) in sub_lut.iter_mut().enumerate() {
        *slot = i32::from(params.scores_q[aa_idx]) + q_bias_i32;
    }

    let mut c = 0usize;
    if inner_len >= 4 {
        let simd_end = inner_len & !3;
        let h_ptr = state.h_row.as_mut_ptr();
        let f_ptr = state.f_row.as_mut_ptr();
        let t_ptr = state.row_trace.as_mut_ptr();
        let e_first = params.e_open.saturating_add(params.e_ext);
        let consts = WasmTraceI32Consts {
            e_first,
            e_ext: params.e_ext,
            v_f_open: i32x4_splat(params.gap_open.saturating_add(params.gap_ext)),
            v_f_ext: i32x4_splat(params.gap_ext),
            v_e_open: i32x4_splat(e_first),
            v_e_ext: i32x4_splat(params.e_ext),
            v_2e_ext: i32x4_splat(params.e_ext.saturating_mul(2)),
            v_neg_inf: i32x4_splat(params.neg_inf),
        };
        let mut carry = WasmCarryI32 {
            prev_h_diag: state.prev_h_diag,
            e_val: state.e_val,
            h_left: state.h_left,
        };

        while c < simd_end {
            let v_sub = i32x4(
                sub_lut[centroid_inner[c].as_usize()],
                sub_lut[centroid_inner[c + 1].as_usize()],
                sub_lut[centroid_inner[c + 2].as_usize()],
                sub_lut[centroid_inner[c + 3].as_usize()],
            );
            // SAFETY: `c + 4 <= simd_end <= inner_len` guarantees in-bounds access.
            unsafe {
                step_wasm_trace_i32_block4(
                    v_sub,
                    h_ptr.add(c),
                    f_ptr.add(c + 1),
                    t_ptr.add(c + 1),
                    &mut carry,
                    &consts,
                );
            }
            c += 4;
        }
        state.prev_h_diag = carry.prev_h_diag;
        state.e_val = carry.e_val;
        state.h_left = carry.h_left;
    }

    state.step_scalar_tail(c, inner_len, centroid_inner, params);
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
struct WasmTraceI16RowConsts {
    e_first: i16,
    e_ext: i16,
    v_f_open: core::arch::wasm32::v128,
    v_f_ext: core::arch::wasm32::v128,
    v_e_open: core::arch::wasm32::v128,
    v_e_ext: core::arch::wasm32::v128,
    v_2e_ext: core::arch::wasm32::v128,
    v_4e_ext: core::arch::wasm32::v128,
    v_neg_inf: core::arch::wasm32::v128,
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
struct WasmCarryI16 {
    prev_h_diag: i16,
    e_val: i16,
    h_left: i16,
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "v128_load and v128_store support arbitrary unaligned byte addresses"
)]
unsafe fn eval_wasm_trace_i16_block8(
    v_sub: core::arch::wasm32::v128,
    h_ptr_c: *mut i16,
    f_ptr_col: *mut i16,
    carry: &mut WasmCarryI16,
    consts: &WasmTraceI16RowConsts,
) -> [u8; 8] {
    use core::arch::wasm32::{
        i16x8_add, i16x8_add_sat, i16x8_extract_lane, i16x8_gt, i16x8_max, i16x8_replace_lane,
        i16x8_shuffle, i16x8_splat, u8x16_narrow_i16x8, u64x2_extract_lane, v128, v128_and,
        v128_andnot, v128_load, v128_or, v128_store,
    };
    // SAFETY: Caller guarantees `h_ptr_c` has >= 9 `i16`s and `f_ptr_col` has >= 8 `i16`s.
    unsafe {
        let next_prev_h_diag = *h_ptr_c.add(8);
        let h_diag = i16x8_replace_lane::<0>(v128_load(h_ptr_c.cast::<v128>()), carry.prev_h_diag);
        let h_up = v128_load(h_ptr_c.add(1).cast::<v128>());
        let f_prev = v128_load(f_ptr_col.cast::<v128>());

        let f_from_f = i16x8_add_sat(f_prev, consts.v_f_ext);
        let f_from_m = i16x8_add_sat(h_up, consts.v_f_open);
        let f_curr = i16x8_max(f_from_f, f_from_m);
        v128_store(f_ptr_col.cast::<v128>(), f_curr);

        let diag = i16x8_add_sat(h_diag, v_sub);
        let v_curr = i16x8_max(diag, f_curr);
        let e_in = select_max_i16(
            carry.e_val.saturating_add(consts.e_ext),
            carry.h_left.saturating_add(consts.e_first),
        );
        let v_open = i16x8_add_sat(v_curr, consts.v_e_open);
        let a = i16x8_replace_lane::<0>(
            i16x8_shuffle::<0, 0, 1, 2, 3, 4, 5, 6>(v_open, v_open),
            e_in,
        );
        let s1 = i16x8_max(
            a,
            i16x8_shuffle::<0, 8, 9, 10, 11, 12, 13, 14>(
                consts.v_neg_inf,
                i16x8_add_sat(a, consts.v_e_ext),
            ),
        );
        let s2 = i16x8_max(
            s1,
            i16x8_shuffle::<0, 1, 8, 9, 10, 11, 12, 13>(
                consts.v_neg_inf,
                i16x8_add_sat(s1, consts.v_2e_ext),
            ),
        );
        let e_vec = i16x8_max(
            s2,
            i16x8_shuffle::<0, 1, 2, 3, 8, 9, 10, 11>(
                consts.v_neg_inf,
                i16x8_add_sat(s2, consts.v_4e_ext),
            ),
        );
        let h_curr = i16x8_max(v_curr, e_vec);
        v128_store(h_ptr_c.add(1).cast::<v128>(), h_curr);

        let e_left = i16x8_replace_lane::<0>(
            i16x8_shuffle::<0, 0, 1, 2, 3, 4, 5, 6>(e_vec, e_vec),
            carry.e_val,
        );
        let h_left_v = i16x8_replace_lane::<0>(
            i16x8_shuffle::<0, 0, 1, 2, 3, 4, 5, 6>(h_curr, h_curr),
            carry.h_left,
        );
        let best_gap = i16x8_max(f_curr, e_vec);
        let is_gap = i16x8_gt(best_gap, diag);
        let is_ins = i16x8_gt(e_vec, f_curr);
        let v_one = i16x8_splat(1);
        let pred = i16x8_add(
            v128_and(is_gap, v_one),
            v128_and(v128_and(is_gap, is_ins), v_one),
        );
        let ext_e = v128_andnot(
            i16x8_splat(4),
            i16x8_gt(
                i16x8_add_sat(h_left_v, consts.v_e_open),
                i16x8_add_sat(e_left, consts.v_e_ext),
            ),
        );
        let ext_f = v128_andnot(i16x8_splat(8), i16x8_gt(f_from_m, f_from_f));
        let packed = u8x16_narrow_i16x8(v128_or(pred, v128_or(ext_e, ext_f)), i16x8_splat(0));

        carry.e_val = i16x8_extract_lane::<7>(e_vec);
        carry.h_left = i16x8_extract_lane::<7>(h_curr);
        carry.prev_h_diag = next_prev_h_diag;
        u64x2_extract_lane::<0>(packed).to_ne_bytes()
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
struct WasmTraceMatrixI16Ctx<'a> {
    c_chunks: &'a [(core::arch::wasm32::v128, core::arch::wasm32::v128)],
    v_last_mask: core::arch::wasm32::v128,
    rem: usize,
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
impl WasmTraceMatrixI16Ctx<'_> {
    #[inline]
    #[expect(
        clippy::cast_ptr_alignment,
        reason = "v128_load supports arbitrary unaligned byte addresses"
    )]
    unsafe fn step_row(
        &self,
        row: &PrecomputedSimdRowI16,
        is_last_q: bool,
        h_ptr: *mut i16,
        f_ptr: *mut i16,
        t_row: *mut u8,
    ) {
        use core::arch::wasm32::{
            i8x16_swizzle, i16x8_extend_low_i8x16, i16x8_splat, v128, v128_andnot, v128_load,
            v128_or,
        };

        let num_blocks = self.c_chunks.len();
        let (h0, e_open, e_ext) = if is_last_q {
            (NEG_INF_I16, 0i16, 0i16)
        } else {
            (0i16, row.gap_open, row.gap_ext)
        };
        let e_first = e_open.saturating_add(e_ext);
        let base_consts = WasmTraceI16RowConsts {
            e_first,
            e_ext,
            v_f_open: i16x8_splat(row.gap_open.saturating_add(row.gap_ext)),
            v_f_ext: i16x8_splat(row.gap_ext),
            v_e_open: i16x8_splat(e_first),
            v_e_ext: i16x8_splat(e_ext),
            v_2e_ext: i16x8_splat(e_ext.saturating_mul(2)),
            v_4e_ext: i16x8_splat(e_ext.saturating_mul(4)),
            v_neg_inf: i16x8_splat(NEG_INF_I16),
        };
        let tail_consts = WasmTraceI16RowConsts {
            v_f_open: v128_andnot(base_consts.v_f_open, self.v_last_mask),
            v_f_ext: v128_andnot(base_consts.v_f_ext, self.v_last_mask),
            ..base_consts
        };

        // SAFETY: Caller guarantees `h_ptr`/`f_ptr` have `>= centroid_len + 9` `i16` elements
        // and `t_row` has `centroid_len + 1` writable bytes.
        unsafe {
            let lut_lo = v128_load(row.lut_lo.as_ptr().cast::<v128>());
            let lut_hi = v128_load(row.lut_hi.as_ptr().cast::<v128>());
            let prev_h_diag = *h_ptr;
            *h_ptr = h0;
            *f_ptr = NEG_INF_I16;
            let mut carry = WasmCarryI16 {
                prev_h_diag,
                e_val: NEG_INF_I16,
                h_left: h0,
            };

            for (b, &(c_bytes, idx_hi)) in self.c_chunks.iter().enumerate().take(num_blocks) {
                let col_offset = b * 8;
                let is_last_b = b + 1 == num_blocks;
                let v_sub = i16x8_extend_low_i8x16(v128_or(
                    i8x16_swizzle(lut_lo, c_bytes),
                    i8x16_swizzle(lut_hi, idx_hi),
                ));
                let bytes = eval_wasm_trace_i16_block8(
                    v_sub,
                    h_ptr.add(col_offset),
                    f_ptr.add(col_offset + 1),
                    &mut carry,
                    if is_last_b {
                        &tail_consts
                    } else {
                        &base_consts
                    },
                );
                let copy_len = if is_last_b && self.rem != 0 {
                    self.rem
                } else {
                    8
                };
                core::ptr::copy_nonoverlapping(bytes.as_ptr(), t_row.add(col_offset + 1), copy_len);
            }
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "v128_load64_zero supports arbitrary unaligned byte addresses"
)]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "last_lane is masked by & 7 (0..=7) which fits strictly in i16"
)]
unsafe fn fill_uniform_i16_trace_matrix_wasm_simd128(
    rows: &[PrecomputedSimdRowI16],
    centroid: &[Residue],
    scratch: &mut TraceMatrixI16Scratch<'_>,
) -> i32 {
    use core::arch::wasm32::{
        i8x16_splat, i8x16_sub, i16x8, i16x8_eq, i16x8_splat, v128_load64_zero,
    };

    const MAX_BLOCKS: usize = MAX_I16_SCORE_ONLY_DP_LEN / 8;

    let query_len = rows.len();
    let centroid_len = centroid.len();
    let stride = centroid_len + 1;
    init_trace_matrix_first_row_i16(scratch, centroid_len);

    let num_blocks = centroid_len.div_ceil(8);
    let full_blocks = centroid_len / 8;
    let rem = centroid_len & 7;
    let c_u8 = residue_slice_as_u8(centroid);
    let c_ptr = c_u8.as_ptr();

    // SAFETY: Caller verified `centroid_len <= 1024`, `h_row`/`f_row` have `>= centroid_len + 9`
    // elements, and `trace` has `>= (query_len + 1) * stride` bytes.
    unsafe {
        let v_zero = i16x8_splat(0);
        let v16 = i8x16_splat(16);
        let mut c_chunks = [(v_zero, v_zero); MAX_BLOCKS];
        for (b, slot) in c_chunks.iter_mut().enumerate().take(full_blocks) {
            let c_bytes = v128_load64_zero(c_ptr.add(b * 8).cast::<u64>());
            *slot = (c_bytes, i8x16_sub(c_bytes, v16));
        }
        if rem != 0 {
            let mut tail_c = [0u8; 8];
            tail_c[..rem].copy_from_slice(&c_u8[full_blocks * 8..]);
            let c_bytes = v128_load64_zero(tail_c.as_ptr().cast::<u64>());
            c_chunks[full_blocks] = (c_bytes, i8x16_sub(c_bytes, v16));
        }

        let last_lane = ((centroid_len - 1) & 7) as i16;
        let ctx = WasmTraceMatrixI16Ctx {
            c_chunks: &c_chunks[..num_blocks],
            v_last_mask: i16x8_eq(i16x8(0, 1, 2, 3, 4, 5, 6, 7), i16x8_splat(last_lane)),
            rem,
        };
        let h_ptr = scratch.h_row.as_mut_ptr();
        let f_ptr = scratch.f_row.as_mut_ptr();
        let trace_ptr = scratch.trace.as_mut_ptr();

        for (q_idx, row) in rows.iter().enumerate() {
            let row_1b = q_idx + 1;
            let t_row = trace_ptr.add(row_1b * stride);
            *t_row = col0_trace_byte(row_1b);
            ctx.step_row(row, row_1b == query_len, h_ptr, f_ptr, t_row);
        }
    }

    i32::from(scratch.h_row[centroid_len]).max(0)
}
