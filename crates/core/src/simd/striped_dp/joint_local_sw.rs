//! Cross-ISA SIMD (`AVX2` 16-lane `i16`, `aarch64 NEON` 8-lane `i16`, `wasm32 simd128` 8-lane `i16`,
//! exact `i32` fallback) Score-Only Local Smith-Waterman Joint `1D (BLOSUM62) + 3Di` Kernel
//! (`INV-JOINT-LOCAL-SW-SIMD-PARITY-1`).

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
use super::kogge_stone_e_scan_i16_neon;
use super::{PrecomputedSimdRowI16, select_max_i32};
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
use super::{horizontal_max_i16_avx2, kogge_stone_e_scan_i16_avx2};
use crate::blosum::BLOSUM62_SCORES;
#[cfg(any(
    all(target_arch = "x86_64", target_feature = "avx2"),
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
use crate::simd::trace_dp::{TRACE_PRED_STOP, pack_trace_byte_i16};
#[cfg(any(
    all(target_arch = "x86_64", target_feature = "avx2"),
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
use crate::simd::{residue_slice_as_u8, state3di_slice_as_u8};
use crate::types::{Residue, State3Di};

/// Cohesive parameter bundle for score-only Local Smith-Waterman joint `1D + 3Di` evaluation
/// (`INV-JOINT-LOCAL-SW-SIMD-PARITY-1`, `INV-3DI-LOCAL-COMP-BIAS-SIMD-2`).
#[derive(Copy, Clone, Debug)]
pub struct JointLocalSwSimdParams<'a> {
    pub query_aa: &'a [Residue],
    pub query_3di: &'a [State3Di],
    pub target_aa: &'a [Residue],
    pub target_3di: &'a [State3Di],
    pub w_1d: i32,
    pub w_3di: i32,
    pub scores_3di: &'a [[i8; 21]; 21],
    pub gap_first: i32,
    pub gap_extend: i32,
    /// Optional per-query-row 1D local composition bias (`<= 0`, applied across all `Residue::COUNT` columns).
    pub query_1d_bias: &'a [i8],
    /// Optional per-query-row 3Di local composition bias (`<= 0`, applied across canonical states `0..20`).
    pub query_3di_bias: &'a [i8],
}

/// Peak Local Smith-Waterman score and 1-based `(best_i, best_j)` endpoint (`(0, 0)` when `score == 0`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct JointLocalSwPeak {
    pub score: i32,
    pub best_i: usize,
    pub best_j: usize,
}

/// Reusable `i16` and `i32` row scratch slices passed into [`score_local_sw_joint_1d_3di_simd`].
pub struct JointLocalSwScratch<'a> {
    pub h_row_i16: &'a mut Vec<i16>,
    pub f_row_i16: &'a mut Vec<i16>,
    pub h_row_i32: &'a mut Vec<i32>,
    pub f_row_i32: &'a mut Vec<i32>,
}

/// Verifies all exact mathematical sign and overflow preconditions in `i64`/`u64` required for
/// 16-lane `i16` AVX2 / 8-lane `i16` `wasm32 simd128` Local SW to match unbounded `i32` Local SW
/// bit-for-bit (`INV-JOINT-LOCAL-SW-SIMD-PARITY-1`).
#[inline]
#[must_use]
pub fn can_use_joint_local_sw_i16_simd(
    q_len: usize,
    t_len: usize,
    use_1d: bool,
    params: &JointLocalSwSimdParams<'_>,
) -> bool {
    if params.w_1d < 0
        || params.w_3di < 0
        || params.gap_first >= 0
        || params.gap_extend > 0
        || params.gap_first > params.gap_extend
    {
        return false;
    }
    if params.gap_first < -16_384 || params.gap_extend < -2_048 {
        return false;
    }

    let mut min_3di = 0i8;
    let mut max_3di = 0i8;
    for row in params.scores_3di {
        for &v in row {
            if v < min_3di {
                min_3di = v;
            }
            if v > max_3di {
                max_3di = v;
            }
        }
    }

    let (min_b3, max_b3) = params
        .query_3di_bias
        .iter()
        .take(q_len)
        .fold((0i8, 0i8), |(lo, hi), &b| (lo.min(b), hi.max(b)));
    let w3 = i64::from(params.w_3di);
    let min_3di_scaled = w3 * (i64::from(min_3di) + i64::from(min_b3));
    let max_3di_scaled = w3 * (i64::from(max_3di) + i64::from(max_b3));
    let min_3di_unbiased = w3 * i64::from(min_3di);
    let max_3di_unbiased = w3 * i64::from(max_3di);
    if min_3di_scaled.min(min_3di_unbiased) < i64::from(i8::MIN)
        || max_3di_scaled.max(max_3di_unbiased) > i64::from(i8::MAX)
    {
        return false;
    }

    let mut max_pos_cell = max_3di_scaled.max(max_3di_unbiased).max(0).cast_unsigned();
    if use_1d {
        let (min_b1, max_b1) = params
            .query_1d_bias
            .iter()
            .take(q_len)
            .fold((0i8, 0i8), |(lo, hi), &b| (lo.min(b), hi.max(b)));
        let w1 = i64::from(params.w_1d);
        let min_1d_scaled = w1 * (-4 + i64::from(min_b1));
        let max_1d_scaled = w1 * (11 + i64::from(max_b1));
        let min_1d_unbiased = w1 * -4;
        let max_1d_unbiased = w1 * 11;
        if min_1d_scaled.min(min_1d_unbiased) < i64::from(i8::MIN)
            || max_1d_scaled.max(max_1d_unbiased) > i64::from(i8::MAX)
        {
            return false;
        }
        max_pos_cell =
            max_pos_cell.saturating_add(max_1d_scaled.max(max_1d_unbiased).max(0).cast_unsigned());
    }

    if max_pos_cell > 16_383 {
        return false;
    }
    let min_dim = (q_len.min(t_len)) as u64;
    min_dim
        .checked_mul(max_pos_cell)
        .is_some_and(|bound| i16::try_from(bound).is_ok())
}

/// Evaluates the exact score-only Local Smith-Waterman maximum score $\max_{i,j} H[i, j] \ge 0$
/// for joint `1D (BLOSUM62) + 3Di` scoring using `AVX2` 16-lane `i16`, `wasm32 simd128` 8-lane
/// `i16`, or exact branchless `i32` fallback (`INV-JOINT-LOCAL-SW-SIMD-PARITY-1`).
#[must_use]
pub fn score_local_sw_joint_1d_3di_simd(
    params: &JointLocalSwSimdParams<'_>,
    scratch: &mut JointLocalSwScratch<'_>,
) -> i32 {
    let q_len = params.query_3di.len().min(usize::from(u16::MAX));
    let t_len = params.target_3di.len().min(usize::from(u16::MAX));
    if q_len == 0 || t_len == 0 {
        return 0;
    }
    let use_1d =
        params.w_1d != 0 && params.query_aa.len() >= q_len && params.target_aa.len() >= t_len;

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    if t_len >= 16 && can_use_joint_local_sw_i16_simd(q_len, t_len, use_1d, params) {
        return score_local_sw_joint_i16_avx2(
            params,
            q_len,
            t_len,
            use_1d,
            scratch.h_row_i16,
            scratch.f_row_i16,
        );
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if t_len >= 8 && can_use_joint_local_sw_i16_simd(q_len, t_len, use_1d, params) {
        return score_local_sw_joint_i16_neon(
            params,
            q_len,
            t_len,
            use_1d,
            scratch.h_row_i16,
            scratch.f_row_i16,
        );
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if t_len >= 8 && can_use_joint_local_sw_i16_simd(q_len, t_len, use_1d, params) {
        return score_local_sw_joint_i16_wasm_simd128(
            params,
            q_len,
            t_len,
            use_1d,
            scratch.h_row_i16,
            scratch.f_row_i16,
        );
    }

    score_local_sw_joint_i32_scalar(
        params,
        q_len,
        t_len,
        use_1d,
        scratch.h_row_i32,
        scratch.f_row_i32,
    )
}

#[derive(Copy, Clone)]
struct ScalarLocalSwRowCfg {
    t_len: usize,
    use_1d: bool,
    non_pos_gaps: bool,
    init_f: i32,
}

#[inline]
fn step_local_sw_i32_row(
    params: &JointLocalSwSimdParams<'_>,
    q_idx: usize,
    cfg: ScalarLocalSwRowCfg,
    h_row: &mut [i32],
    f_row: &mut [i32],
) -> i32 {
    let mut s3_lut = [0i32; 21];
    let row_3di = &params.scores_3di[params.query_3di[q_idx].as_usize()];
    let b3 = i32::from(params.query_3di_bias.get(q_idx).copied().unwrap_or(0));
    for (idx, slot) in s3_lut.iter_mut().enumerate() {
        let biased = if idx < 20 {
            i32::from(row_3di[idx]).saturating_add(b3)
        } else {
            i32::from(row_3di[idx])
        };
        *slot = biased.saturating_mul(params.w_3di);
    }
    let mut s1_lut = [0i32; Residue::COUNT];
    if cfg.use_1d {
        let row_1d = &BLOSUM62_SCORES[params.query_aa[q_idx].as_usize()];
        let b1 = i32::from(params.query_1d_bias.get(q_idx).copied().unwrap_or(0));
        for (idx, slot) in s1_lut.iter_mut().enumerate() {
            *slot = i32::from(row_1d[idx])
                .saturating_add(b1)
                .saturating_mul(params.w_1d);
        }
    }

    let mut prev_h_diag = 0i32;
    let mut e_val = cfg.init_f;
    let mut h_left = 0i32;
    let mut row_best = 0i32;

    for c_idx in 0..cfg.t_len {
        let col = c_idx + 1;
        let sub_3di = s3_lut[params.target_3di[c_idx].as_usize()];
        let sub = if cfg.use_1d {
            sub_3di.saturating_add(s1_lut[params.target_aa[c_idx].as_usize()])
        } else {
            sub_3di
        };
        let h_up = h_row[col];
        let f_raw = select_max_i32(
            f_row[col].saturating_add(params.gap_extend),
            h_up.saturating_add(params.gap_first),
        );
        let f_curr = if cfg.non_pos_gaps {
            select_max_i32(f_raw, 0)
        } else {
            f_raw
        };
        f_row[col] = f_curr;

        let e_raw = select_max_i32(
            e_val.saturating_add(params.gap_extend),
            h_left.saturating_add(params.gap_first),
        );
        let e_curr = if cfg.non_pos_gaps {
            select_max_i32(e_raw, 0)
        } else {
            e_raw
        };
        e_val = e_curr;

        let diag = prev_h_diag.saturating_add(sub);
        prev_h_diag = h_up;

        let v_curr = select_max_i32(select_max_i32(diag, f_curr), e_curr);
        let h_curr = select_max_i32(v_curr, 0);
        h_row[col] = h_curr;
        h_left = h_curr;
        row_best = select_max_i32(row_best, h_curr);
    }
    row_best
}

/// Exact branchless scalar `i32` reference Local Smith-Waterman scorer supporting arbitrary
/// weights, custom `scores_3di` matrices, and lengths up to `MAX_SEQ_LEN = 65,535`.
#[must_use]
pub fn score_local_sw_joint_i32_scalar(
    params: &JointLocalSwSimdParams<'_>,
    q_len: usize,
    t_len: usize,
    use_1d: bool,
    h_row_buf: &mut Vec<i32>,
    f_row_buf: &mut Vec<i32>,
) -> i32 {
    let stride = t_len + 1;
    let non_pos_gaps = params.gap_first < 0 && params.gap_extend <= 0;
    let init_f = if non_pos_gaps { 0 } else { -1_000_000_000 };
    h_row_buf.clear();
    h_row_buf.resize(stride, 0);
    f_row_buf.clear();
    f_row_buf.resize(stride, init_f);

    let cfg = ScalarLocalSwRowCfg {
        t_len,
        use_1d,
        non_pos_gaps,
        init_f,
    };
    let h_row = &mut h_row_buf[..stride];
    let f_row = &mut f_row_buf[..stride];
    let mut best = 0i32;

    for q_idx in 0..q_len {
        let row_best = step_local_sw_i32_row(params, q_idx, cfg, h_row, f_row);
        best = select_max_i32(best, row_best);
    }

    best
}

#[cfg(any(
    all(target_arch = "x86_64", target_feature = "avx2"),
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "can_use_joint_local_sw_i16_simd already verified every biased scaled entry fits in i8"
)]
fn build_row_luts_i8(
    params: &JointLocalSwSimdParams<'_>,
    q_idx: usize,
    use_1d: bool,
) -> ([i8; 32], [i8; 32]) {
    let mut lut_3di = [0i8; 32];
    let row_3 = &params.scores_3di[params.query_3di[q_idx].as_usize()];
    let b3 = i32::from(params.query_3di_bias.get(q_idx).copied().unwrap_or(0));
    for (idx, &v) in row_3.iter().enumerate() {
        let biased = if idx < 20 {
            i32::from(v) + b3
        } else {
            i32::from(v)
        };
        lut_3di[idx] = (biased * params.w_3di) as i8;
    }
    let mut lut_1d = [0i8; 32];
    if use_1d {
        let row_1 = &BLOSUM62_SCORES[params.query_aa[q_idx].as_usize()];
        let b1 = i32::from(params.query_1d_bias.get(q_idx).copied().unwrap_or(0));
        for (idx, &v) in row_1.iter().enumerate() {
            lut_1d[idx] = ((i32::from(v) + b1) * params.w_1d) as i8;
        }
    }
    (lut_3di, lut_1d)
}

#[cfg(any(
    all(target_arch = "x86_64", target_feature = "avx2"),
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
struct LocalSwTailState<'a> {
    c_start: usize,
    t_len: usize,
    use_1d: bool,
    gap_first: i16,
    gap_extend: i16,
    prev_h_diag: i16,
    e_val: i16,
    h_left: i16,
    lut_3di: &'a [i8; 32],
    lut_1d: &'a [i8; 32],
    target_3di: &'a [State3Di],
    target_aa: &'a [Residue],
    h_row: &'a mut [i16],
    f_row: &'a mut [i16],
}

#[cfg(any(
    all(target_arch = "x86_64", target_feature = "avx2"),
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[inline]
fn step_local_sw_i16_scalar_tail(st: &mut LocalSwTailState<'_>, best: &mut i16) {
    for c_idx in st.c_start..st.t_len {
        let col = c_idx + 1;
        let mut sub = i16::from(st.lut_3di[st.target_3di[c_idx].as_usize()]);
        if st.use_1d {
            sub = sub.saturating_add(i16::from(st.lut_1d[st.target_aa[c_idx].as_usize()]));
        }
        let h_up = st.h_row[col];
        let f_curr = st.f_row[col]
            .saturating_add(st.gap_extend)
            .max(h_up.saturating_add(st.gap_first))
            .max(0);
        st.f_row[col] = f_curr;

        let e_curr = st
            .e_val
            .saturating_add(st.gap_extend)
            .max(st.h_left.saturating_add(st.gap_first))
            .max(0);
        st.e_val = e_curr;

        let diag = st.prev_h_diag.saturating_add(sub);
        st.prev_h_diag = h_up;

        let h_curr = diag.max(f_curr).max(e_curr).max(0);
        st.h_row[col] = h_curr;
        st.h_left = h_curr;
        if h_curr > *best {
            *best = h_curr;
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
struct Avx2LocalSwRowConsts {
    lut3_lo: core::arch::x86_64::__m128i,
    lut3_hi: core::arch::x86_64::__m128i,
    lut1_lo: core::arch::x86_64::__m128i,
    lut1_hi: core::arch::x86_64::__m128i,
    v16: core::arch::x86_64::__m128i,
    v_gap_first: core::arch::x86_64::__m256i,
    v_gap_ext: core::arch::x86_64::__m256i,
    v_2gap_ext: core::arch::x86_64::__m256i,
    v_4gap_ext: core::arch::x86_64::__m256i,
    v_8gap_ext: core::arch::x86_64::__m256i,
    v_zero: core::arch::x86_64::__m256i,
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
impl Avx2LocalSwRowConsts {
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn new_with_gaps(gap_first: i16, gap_extend: i16) -> Self {
        use core::arch::x86_64::{_mm_set1_epi8, _mm256_set1_epi16, _mm256_setzero_si256};
        // SAFETY: Caller guarantees `target_feature = "avx2"`.
        Self {
            lut3_lo: _mm_set1_epi8(0),
            lut3_hi: _mm_set1_epi8(0),
            lut1_lo: _mm_set1_epi8(0),
            lut1_hi: _mm_set1_epi8(0),
            v16: _mm_set1_epi8(16),
            v_gap_first: _mm256_set1_epi16(gap_first),
            v_gap_ext: _mm256_set1_epi16(gap_extend),
            v_2gap_ext: _mm256_set1_epi16(gap_extend.saturating_mul(2)),
            v_4gap_ext: _mm256_set1_epi16(gap_extend.saturating_mul(4)),
            v_8gap_ext: _mm256_set1_epi16(gap_extend.saturating_mul(8)),
            v_zero: _mm256_setzero_si256(),
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn set_gaps(&mut self, gap_first: i16, gap_extend: i16) {
        use core::arch::x86_64::_mm256_set1_epi16;
        // SAFETY: Caller guarantees `target_feature = "avx2"`.
        self.v_gap_first = _mm256_set1_epi16(gap_first);
        self.v_gap_ext = _mm256_set1_epi16(gap_extend);
        self.v_2gap_ext = _mm256_set1_epi16(gap_extend.saturating_mul(2));
        self.v_4gap_ext = _mm256_set1_epi16(gap_extend.saturating_mul(4));
        self.v_8gap_ext = _mm256_set1_epi16(gap_extend.saturating_mul(8));
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    #[expect(
        clippy::cast_ptr_alignment,
        reason = "_mm_loadu_si128 supports arbitrary unaligned byte addresses"
    )]
    unsafe fn load_row_luts(&mut self, lut_3di: &[i8; 32], lut_1d: &[i8; 32]) {
        use core::arch::x86_64::{__m128i, _mm_loadu_si128};
        // SAFETY: Caller guarantees `target_feature = "avx2"` and both arrays have 32 bytes.
        unsafe {
            self.lut3_lo = _mm_loadu_si128(lut_3di.as_ptr().cast::<__m128i>());
            self.lut3_hi = _mm_loadu_si128(lut_3di.as_ptr().add(16).cast::<__m128i>());
            self.lut1_lo = _mm_loadu_si128(lut_1d.as_ptr().cast::<__m128i>());
            self.lut1_hi = _mm_loadu_si128(lut_1d.as_ptr().add(16).cast::<__m128i>());
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[derive(Copy, Clone)]
struct Avx2TargetPtrs {
    t3_ptr: *const u8,
    t1_ptr: *const u8,
    use_1d: bool,
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
struct Avx2LocalSwCarry {
    prev_h_up: core::arch::x86_64::__m256i,
    e_prev: core::arch::x86_64::__m256i,
    max_h: core::arch::x86_64::__m256i,
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
#[inline]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "_mm_loadu_si128 and _mm256_loadu_si256/_mm256_storeu_si256 support arbitrary unaligned byte addresses"
)]
unsafe fn step_avx2_local_sw_block16(
    ptrs: Avx2TargetPtrs,
    h_ptr_col: *mut i16,
    f_ptr_col: *mut i16,
    carry: &mut Avx2LocalSwCarry,
    consts: &Avx2LocalSwRowConsts,
) -> (core::arch::x86_64::__m256i, core::arch::x86_64::__m256i) {
    use core::arch::x86_64::{
        __m128i, __m256i, _mm_blendv_epi8, _mm_loadu_si128, _mm_shuffle_epi8, _mm_sub_epi8,
        _mm256_adds_epi16, _mm256_alignr_epi8, _mm256_cvtepi8_epi16, _mm256_loadu_si256,
        _mm256_max_epi16, _mm256_permute2x128_si256, _mm256_storeu_si256,
    };

    // SAFETY: Caller guarantees `target_feature = "avx2"`, `t3_ptr` (and `t1_ptr` when `use_1d`)
    // has >= 16 readable bytes, and `h_ptr_col`/`f_ptr_col` each have >= 16 writable `i16` lanes.
    unsafe {
        let h_up = _mm256_loadu_si256(h_ptr_col.cast::<__m256i>());
        let h_diag = _mm256_alignr_epi8::<14>(
            h_up,
            _mm256_permute2x128_si256::<0x21>(carry.prev_h_up, h_up),
        );
        carry.prev_h_up = h_up;

        let t3_bytes = _mm_loadu_si128(ptrs.t3_ptr.cast::<__m128i>());
        let idx3_hi = _mm_sub_epi8(t3_bytes, consts.v16);
        let s3_i8 = _mm_blendv_epi8(
            _mm_shuffle_epi8(consts.lut3_hi, idx3_hi),
            _mm_shuffle_epi8(consts.lut3_lo, t3_bytes),
            idx3_hi,
        );
        let mut v_sub = _mm256_cvtepi8_epi16(s3_i8);
        if ptrs.use_1d {
            let t1_bytes = _mm_loadu_si128(ptrs.t1_ptr.cast::<__m128i>());
            let idx1_hi = _mm_sub_epi8(t1_bytes, consts.v16);
            let s1_i8 = _mm_blendv_epi8(
                _mm_shuffle_epi8(consts.lut1_hi, idx1_hi),
                _mm_shuffle_epi8(consts.lut1_lo, t1_bytes),
                idx1_hi,
            );
            v_sub = _mm256_adds_epi16(v_sub, _mm256_cvtepi8_epi16(s1_i8));
        }

        let f_prev = _mm256_loadu_si256(f_ptr_col.cast::<__m256i>());
        let f_curr = _mm256_max_epi16(
            consts.v_zero,
            _mm256_max_epi16(
                _mm256_adds_epi16(f_prev, consts.v_gap_ext),
                _mm256_adds_epi16(h_up, consts.v_gap_first),
            ),
        );
        _mm256_storeu_si256(f_ptr_col.cast::<__m256i>(), f_curr);

        let diag = _mm256_adds_epi16(h_diag, v_sub);
        let v_curr = _mm256_max_epi16(consts.v_zero, _mm256_max_epi16(diag, f_curr));
        let v_open = _mm256_max_epi16(consts.v_zero, _mm256_adds_epi16(v_curr, consts.v_gap_first));
        let e_vec = kogge_stone_e_scan_i16_avx2(
            v_open,
            carry.e_prev,
            consts.v_gap_ext,
            consts.v_2gap_ext,
            consts.v_4gap_ext,
            consts.v_8gap_ext,
            consts.v_zero,
        );

        let h_curr = _mm256_max_epi16(v_curr, e_vec);
        _mm256_storeu_si256(h_ptr_col.cast::<__m256i>(), h_curr);
        carry.max_h = _mm256_max_epi16(carry.max_h, h_curr);

        carry.e_prev = _mm256_max_epi16(
            consts.v_zero,
            _mm256_max_epi16(
                _mm256_adds_epi16(e_vec, consts.v_gap_ext),
                _mm256_adds_epi16(h_curr, consts.v_gap_first),
            ),
        );
        (e_vec, h_curr)
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "_mm_loadu_si128 supports arbitrary unaligned byte addresses"
)]
#[expect(
    clippy::cast_possible_truncation,
    reason = "can_use_joint_local_sw_i16_simd verified gap_first >= -16384 and gap_extend >= -2048 fit in i16, and _mm256_extract_epi16 returns a 16-bit lane"
)]
fn score_local_sw_joint_i16_avx2(
    params: &JointLocalSwSimdParams<'_>,
    q_len: usize,
    t_len: usize,
    use_1d: bool,
    h_row_buf: &mut Vec<i16>,
    f_row_buf: &mut Vec<i16>,
) -> i32 {
    use core::arch::x86_64::{
        __m128i, _mm_loadu_si128, _mm_set1_epi8, _mm256_extract_epi16, _mm256_set1_epi16,
        _mm256_setzero_si256,
    };

    let stride = t_len + 1;
    h_row_buf.clear();
    h_row_buf.resize(stride, 0);
    f_row_buf.clear();
    f_row_buf.resize(stride, 0);

    let (gap_first, gap_extend) = (params.gap_first as i16, params.gap_extend as i16);
    let simd_end = t_len & !15;
    let t3_ptr = state3di_slice_as_u8(&params.target_3di[..t_len]).as_ptr();
    let t1_ptr = if use_1d {
        residue_slice_as_u8(&params.target_aa[..t_len]).as_ptr()
    } else {
        t3_ptr
    };
    let mut scalar_best = 0i16;

    // SAFETY: `target_feature = "avx2"` is enabled; `h_row_buf` and `f_row_buf` have `t_len + 1`
    // initialized `i16` elements, and `c + 16 <= simd_end <= t_len` guarantees all loads/stores are in-bounds.
    unsafe {
        let v_zero = _mm256_setzero_si256();
        let mut consts = Avx2LocalSwRowConsts {
            lut3_lo: _mm_set1_epi8(0),
            lut3_hi: _mm_set1_epi8(0),
            lut1_lo: _mm_set1_epi8(0),
            lut1_hi: _mm_set1_epi8(0),
            v16: _mm_set1_epi8(16),
            v_gap_first: _mm256_set1_epi16(gap_first),
            v_gap_ext: _mm256_set1_epi16(gap_extend),
            v_2gap_ext: _mm256_set1_epi16(gap_extend * 2),
            v_4gap_ext: _mm256_set1_epi16(gap_extend * 4),
            v_8gap_ext: _mm256_set1_epi16(gap_extend * 8),
            v_zero,
        };
        let mut carry = Avx2LocalSwCarry {
            prev_h_up: v_zero,
            e_prev: v_zero,
            max_h: v_zero,
        };

        for q_idx in 0..q_len {
            let (lut_3di, lut_1d) = build_row_luts_i8(params, q_idx, use_1d);
            consts.lut3_lo = _mm_loadu_si128(lut_3di.as_ptr().cast::<__m128i>());
            consts.lut3_hi = _mm_loadu_si128(lut_3di.as_ptr().add(16).cast::<__m128i>());
            consts.lut1_lo = _mm_loadu_si128(lut_1d.as_ptr().cast::<__m128i>());
            consts.lut1_hi = _mm_loadu_si128(lut_1d.as_ptr().add(16).cast::<__m128i>());

            carry.prev_h_up = v_zero;
            carry.e_prev = v_zero;
            let (h_ptr, f_ptr) = (h_row_buf.as_mut_ptr(), f_row_buf.as_mut_ptr());
            let (mut last_e, mut last_h, mut c) = (v_zero, v_zero, 0usize);
            while c < simd_end {
                let ptrs = Avx2TargetPtrs {
                    t3_ptr: t3_ptr.add(c),
                    t1_ptr: t1_ptr.add(c),
                    use_1d,
                };
                (last_e, last_h) = step_avx2_local_sw_block16(
                    ptrs,
                    h_ptr.add(c + 1),
                    f_ptr.add(c + 1),
                    &mut carry,
                    &consts,
                );
                c += 16;
            }
            if c < t_len {
                let mut tail = LocalSwTailState {
                    c_start: c,
                    t_len,
                    use_1d,
                    gap_first,
                    gap_extend,
                    prev_h_diag: _mm256_extract_epi16::<15>(carry.prev_h_up) as i16,
                    e_val: _mm256_extract_epi16::<15>(last_e) as i16,
                    h_left: _mm256_extract_epi16::<15>(last_h) as i16,
                    lut_3di: &lut_3di,
                    lut_1d: &lut_1d,
                    target_3di: params.target_3di,
                    target_aa: params.target_aa,
                    h_row: &mut h_row_buf[..stride],
                    f_row: &mut f_row_buf[..stride],
                };
                step_local_sw_i16_scalar_tail(&mut tail, &mut scalar_best);
            }
        }
        i32::from(horizontal_max_i16_avx2(carry.max_h).max(scalar_best))
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
struct NeonLocalSwConsts {
    gap_first: i16,
    gap_extend: i16,
    v_zero: core::arch::aarch64::int16x8_t,
    v_gap_first: core::arch::aarch64::int16x8_t,
    v_gap_ext: core::arch::aarch64::int16x8_t,
    v_2gap_ext: core::arch::aarch64::int16x8_t,
    v_4gap_ext: core::arch::aarch64::int16x8_t,
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
struct NeonLocalSwCarry {
    prev_h_diag: i16,
    e_val: i16,
    h_left: i16,
    v_max_h: core::arch::aarch64::int16x8_t,
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
unsafe fn step_neon_local_sw_block8(
    v_sub: core::arch::aarch64::int16x8_t,
    h_ptr_c: *mut i16,
    f_ptr_col: *mut i16,
    carry: &mut NeonLocalSwCarry,
    consts: &NeonLocalSwConsts,
) {
    use core::arch::aarch64::{
        vgetq_lane_s16, vld1q_s16, vmaxq_s16, vqaddq_s16, vsetq_lane_s16, vst1q_s16,
    };

    // SAFETY: `neon` is enabled on `aarch64`; caller guarantees `h_ptr_c` has >= 9 `i16` elements
    // and `f_ptr_col` has >= 8 `i16` elements.
    unsafe {
        let next_prev_h_diag = *h_ptr_c.add(8);
        let h_diag = vsetq_lane_s16::<0>(carry.prev_h_diag, vld1q_s16(h_ptr_c));
        let h_up = vld1q_s16(h_ptr_c.add(1));
        let f_prev = vld1q_s16(f_ptr_col);

        let f_curr = vmaxq_s16(
            consts.v_zero,
            vmaxq_s16(
                vqaddq_s16(f_prev, consts.v_gap_ext),
                vqaddq_s16(h_up, consts.v_gap_first),
            ),
        );
        vst1q_s16(f_ptr_col, f_curr);

        let diag = vqaddq_s16(h_diag, v_sub);
        let v_curr = vmaxq_s16(consts.v_zero, vmaxq_s16(diag, f_curr));
        let e_in = carry
            .e_val
            .saturating_add(consts.gap_extend)
            .max(carry.h_left.saturating_add(consts.gap_first))
            .max(0);
        let v_open = vmaxq_s16(consts.v_zero, vqaddq_s16(v_curr, consts.v_gap_first));
        let e_vec = kogge_stone_e_scan_i16_neon(
            v_open,
            e_in,
            consts.v_gap_ext,
            consts.v_2gap_ext,
            consts.v_4gap_ext,
            consts.v_zero,
        );

        let h_curr = vmaxq_s16(v_curr, e_vec);
        vst1q_s16(h_ptr_c.add(1), h_curr);
        carry.v_max_h = vmaxq_s16(carry.v_max_h, h_curr);
        carry.e_val = vgetq_lane_s16::<7>(e_vec);
        carry.h_left = vgetq_lane_s16::<7>(h_curr);
        carry.prev_h_diag = next_prev_h_diag;
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[expect(
    clippy::cast_possible_truncation,
    reason = "can_use_joint_local_sw_i16_simd verified gap_first >= -16384 and gap_extend >= -2048 fit in i16"
)]
fn score_local_sw_joint_i16_neon(
    params: &JointLocalSwSimdParams<'_>,
    q_len: usize,
    t_len: usize,
    use_1d: bool,
    h_row_buf: &mut Vec<i16>,
    f_row_buf: &mut Vec<i16>,
) -> i32 {
    use core::arch::aarch64::{
        uint8x16x2_t, vdupq_n_s16, vld1_u8, vld1q_u8, vmaxvq_s16, vmovl_s8, vqaddq_s16, vqtbl2_u8,
        vreinterpret_s8_u8,
    };

    let stride = t_len + 1;
    h_row_buf.clear();
    h_row_buf.resize(stride, 0);
    f_row_buf.clear();
    f_row_buf.resize(stride, 0);

    let (gap_first, gap_extend) = (params.gap_first as i16, params.gap_extend as i16);
    let simd_end = t_len & !7;
    let t3_ptr = state3di_slice_as_u8(&params.target_3di[..t_len]).as_ptr();
    let t1_ptr = if use_1d {
        residue_slice_as_u8(&params.target_aa[..t_len]).as_ptr()
    } else {
        t3_ptr
    };
    let mut scalar_best = 0i16;

    // SAFETY: `neon` is enabled on `aarch64`; `h_row_buf` and `f_row_buf` have `t_len + 1`
    // initialized `i16` elements, and `c + 8 <= simd_end <= t_len` guarantees all loads/stores are in-bounds.
    unsafe {
        let v_zero = vdupq_n_s16(0);
        let consts = NeonLocalSwConsts {
            gap_first,
            gap_extend,
            v_zero,
            v_gap_first: vdupq_n_s16(gap_first),
            v_gap_ext: vdupq_n_s16(gap_extend),
            v_2gap_ext: vdupq_n_s16(gap_extend * 2),
            v_4gap_ext: vdupq_n_s16(gap_extend * 4),
        };
        let mut carry = NeonLocalSwCarry {
            prev_h_diag: 0,
            e_val: 0,
            h_left: 0,
            v_max_h: v_zero,
        };

        for q_idx in 0..q_len {
            let (lut_3di, lut_1d) = build_row_luts_i8(params, q_idx, use_1d);
            let lut3_tbl = uint8x16x2_t(
                vld1q_u8(lut_3di.as_ptr().cast::<u8>()),
                vld1q_u8(lut_3di.as_ptr().add(16).cast::<u8>()),
            );
            let lut1_tbl = uint8x16x2_t(
                vld1q_u8(lut_1d.as_ptr().cast::<u8>()),
                vld1q_u8(lut_1d.as_ptr().add(16).cast::<u8>()),
            );

            carry.prev_h_diag = 0;
            carry.e_val = 0;
            carry.h_left = 0;
            let (h_ptr, f_ptr) = (h_row_buf.as_mut_ptr(), f_row_buf.as_mut_ptr());
            let mut c = 0usize;
            while c < simd_end {
                let mut v_sub = vmovl_s8(vreinterpret_s8_u8(vqtbl2_u8(
                    lut3_tbl,
                    vld1_u8(t3_ptr.add(c)),
                )));
                if use_1d {
                    let s1 = vmovl_s8(vreinterpret_s8_u8(vqtbl2_u8(
                        lut1_tbl,
                        vld1_u8(t1_ptr.add(c)),
                    )));
                    v_sub = vqaddq_s16(v_sub, s1);
                }
                step_neon_local_sw_block8(
                    v_sub,
                    h_ptr.add(c),
                    f_ptr.add(c + 1),
                    &mut carry,
                    &consts,
                );
                c += 8;
            }
            if c < t_len {
                let mut tail = LocalSwTailState {
                    c_start: c,
                    t_len,
                    use_1d,
                    gap_first,
                    gap_extend,
                    prev_h_diag: carry.prev_h_diag,
                    e_val: carry.e_val,
                    h_left: carry.h_left,
                    lut_3di: &lut_3di,
                    lut_1d: &lut_1d,
                    target_3di: params.target_3di,
                    target_aa: params.target_aa,
                    h_row: &mut h_row_buf[..stride],
                    f_row: &mut f_row_buf[..stride],
                };
                step_local_sw_i16_scalar_tail(&mut tail, &mut scalar_best);
            }
        }
        i32::from(scalar_best.max(vmaxvq_s16(carry.v_max_h)))
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
struct WasmLocalSwConsts {
    gap_first: i16,
    gap_extend: i16,
    v_zero: core::arch::wasm32::v128,
    v_gap_first: core::arch::wasm32::v128,
    v_gap_ext: core::arch::wasm32::v128,
    v_2gap_ext: core::arch::wasm32::v128,
    v_4gap_ext: core::arch::wasm32::v128,
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
struct WasmLocalSwCarry {
    prev_h_diag: i16,
    e_val: i16,
    h_left: i16,
    v_max_h: core::arch::wasm32::v128,
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn kogge_stone_e_scan_i16_wasm(
    v_open: core::arch::wasm32::v128,
    e_in: i16,
    v_gap_ext: core::arch::wasm32::v128,
    v_2gap_ext: core::arch::wasm32::v128,
    v_4gap_ext: core::arch::wasm32::v128,
    v_zero: core::arch::wasm32::v128,
) -> core::arch::wasm32::v128 {
    use core::arch::wasm32::{i16x8_add_sat, i16x8_max, i16x8_replace_lane, i16x8_shuffle};

    let a = i16x8_replace_lane::<0>(
        i16x8_shuffle::<0, 0, 1, 2, 3, 4, 5, 6>(v_open, v_open),
        e_in,
    );
    let a_ext = i16x8_add_sat(a, v_gap_ext);
    let s1 = i16x8_max(
        a,
        i16x8_shuffle::<0, 8, 9, 10, 11, 12, 13, 14>(v_zero, a_ext),
    );
    let s1_ext2 = i16x8_add_sat(s1, v_2gap_ext);
    let s2 = i16x8_max(
        s1,
        i16x8_shuffle::<0, 1, 8, 9, 10, 11, 12, 13>(v_zero, s1_ext2),
    );
    let s2_ext4 = i16x8_add_sat(s2, v_4gap_ext);
    i16x8_max(
        s2,
        i16x8_shuffle::<0, 1, 2, 3, 8, 9, 10, 11>(v_zero, s2_ext4),
    )
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "v128_load and v128_store support arbitrary unaligned byte addresses"
)]
unsafe fn step_wasm_local_sw_block8(
    v_sub: core::arch::wasm32::v128,
    h_ptr_c: *mut i16,
    f_ptr_col: *mut i16,
    carry: &mut WasmLocalSwCarry,
    consts: &WasmLocalSwConsts,
) {
    use core::arch::wasm32::{
        i16x8_add_sat, i16x8_extract_lane, i16x8_max, i16x8_replace_lane, v128, v128_load,
        v128_store,
    };

    // SAFETY: Caller guarantees `h_ptr_c` has >= 9 `i16` elements and `f_ptr_col` has >= 8 `i16` elements.
    unsafe {
        let next_prev_h_diag = *h_ptr_c.add(8);
        let h_diag_raw = v128_load(h_ptr_c.cast::<v128>());
        let h_diag = i16x8_replace_lane::<0>(h_diag_raw, carry.prev_h_diag);
        let h_up = v128_load(h_ptr_c.add(1).cast::<v128>());
        let f_prev = v128_load(f_ptr_col.cast::<v128>());

        let f_curr = i16x8_max(
            consts.v_zero,
            i16x8_max(
                i16x8_add_sat(f_prev, consts.v_gap_ext),
                i16x8_add_sat(h_up, consts.v_gap_first),
            ),
        );
        v128_store(f_ptr_col.cast::<v128>(), f_curr);

        let diag = i16x8_add_sat(h_diag, v_sub);
        let v_curr = i16x8_max(consts.v_zero, i16x8_max(diag, f_curr));
        let e_in = carry
            .e_val
            .saturating_add(consts.gap_extend)
            .max(carry.h_left.saturating_add(consts.gap_first))
            .max(0);
        let v_open = i16x8_max(consts.v_zero, i16x8_add_sat(v_curr, consts.v_gap_first));
        let e_vec = kogge_stone_e_scan_i16_wasm(
            v_open,
            e_in,
            consts.v_gap_ext,
            consts.v_2gap_ext,
            consts.v_4gap_ext,
            consts.v_zero,
        );

        let h_curr = i16x8_max(v_curr, e_vec);
        v128_store(h_ptr_c.add(1).cast::<v128>(), h_curr);
        carry.v_max_h = i16x8_max(carry.v_max_h, h_curr);
        carry.e_val = i16x8_extract_lane::<7>(e_vec);
        carry.h_left = i16x8_extract_lane::<7>(h_curr);
        carry.prev_h_diag = next_prev_h_diag;
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[expect(
    clippy::cast_possible_truncation,
    reason = "can_use_joint_local_sw_i16_simd verified gap_first >= -16384 and gap_extend >= -2048 fit in i16"
)]
fn score_local_sw_joint_i16_wasm_simd128(
    params: &JointLocalSwSimdParams<'_>,
    q_len: usize,
    t_len: usize,
    use_1d: bool,
    h_row_buf: &mut Vec<i16>,
    f_row_buf: &mut Vec<i16>,
) -> i32 {
    use core::arch::wasm32::{i16x8, i16x8_extract_lane, i16x8_splat};

    let stride = t_len + 1;
    h_row_buf.clear();
    h_row_buf.resize(stride, 0);
    f_row_buf.clear();
    f_row_buf.resize(stride, 0);

    let (gap_first, gap_extend) = (params.gap_first as i16, params.gap_extend as i16);
    let consts = WasmLocalSwConsts {
        gap_first,
        gap_extend,
        v_zero: i16x8_splat(0),
        v_gap_first: i16x8_splat(gap_first),
        v_gap_ext: i16x8_splat(gap_extend),
        v_2gap_ext: i16x8_splat(gap_extend * 2),
        v_4gap_ext: i16x8_splat(gap_extend * 4),
    };
    let mut carry = WasmLocalSwCarry {
        prev_h_diag: 0,
        e_val: 0,
        h_left: 0,
        v_max_h: consts.v_zero,
    };
    let mut scalar_best = 0i16;
    let simd_end = t_len & !7;

    for q_idx in 0..q_len {
        let (lut_3di, lut_1d) = build_row_luts_i8(params, q_idx, use_1d);
        carry.prev_h_diag = 0;
        carry.e_val = 0;
        carry.h_left = 0;
        let (h_ptr, f_ptr) = (h_row_buf.as_mut_ptr(), f_row_buf.as_mut_ptr());
        let mut c = 0usize;

        while c < simd_end {
            let mut sub_arr = [0i16; 8];
            for k in 0..8 {
                let mut s = i16::from(lut_3di[params.target_3di[c + k].as_usize()]);
                if use_1d {
                    s = s.saturating_add(i16::from(lut_1d[params.target_aa[c + k].as_usize()]));
                }
                sub_arr[k] = s;
            }
            let v_sub = i16x8(
                sub_arr[0], sub_arr[1], sub_arr[2], sub_arr[3], sub_arr[4], sub_arr[5], sub_arr[6],
                sub_arr[7],
            );
            // SAFETY: `c + 8 <= simd_end <= t_len` and `h_row_buf`/`f_row_buf` have `t_len + 1` elements.
            unsafe {
                step_wasm_local_sw_block8(
                    v_sub,
                    h_ptr.add(c),
                    f_ptr.add(c + 1),
                    &mut carry,
                    &consts,
                );
            }
            c += 8;
        }
        if c < t_len {
            let mut tail = LocalSwTailState {
                c_start: c,
                t_len,
                use_1d,
                gap_first,
                gap_extend,
                prev_h_diag: carry.prev_h_diag,
                e_val: carry.e_val,
                h_left: carry.h_left,
                lut_3di: &lut_3di,
                lut_1d: &lut_1d,
                target_3di: params.target_3di,
                target_aa: params.target_aa,
                h_row: &mut h_row_buf[..stride],
                f_row: &mut f_row_buf[..stride],
            };
            step_local_sw_i16_scalar_tail(&mut tail, &mut scalar_best);
        }
    }

    let v_max_h = carry.v_max_h;
    let best = scalar_best
        .max(i16x8_extract_lane::<0>(v_max_h))
        .max(i16x8_extract_lane::<1>(v_max_h))
        .max(i16x8_extract_lane::<2>(v_max_h))
        .max(i16x8_extract_lane::<3>(v_max_h))
        .max(i16x8_extract_lane::<4>(v_max_h))
        .max(i16x8_extract_lane::<5>(v_max_h))
        .max(i16x8_extract_lane::<6>(v_max_h))
        .max(i16x8_extract_lane::<7>(v_max_h));
    i32::from(best)
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
struct Avx2LocalSwTraceCarry {
    prev_h_up: core::arch::x86_64::__m256i,
    e_prev: core::arch::x86_64::__m256i,
    last_e_vec: core::arch::x86_64::__m256i,
    last_h_vec: core::arch::x86_64::__m256i,
    row_max_h: core::arch::x86_64::__m256i,
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[derive(Copy, Clone)]
struct Avx2TraceVectors {
    diag: core::arch::x86_64::__m256i,
    f_curr: core::arch::x86_64::__m256i,
    f_from_f: core::arch::x86_64::__m256i,
    f_from_m: core::arch::x86_64::__m256i,
    e_vec: core::arch::x86_64::__m256i,
    h_curr: core::arch::x86_64::__m256i,
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
#[inline]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "_mm_storeu_si128 supports arbitrary unaligned byte addresses"
)]
unsafe fn store_avx2_trace_block16(
    t_ptr_col: *mut u8,
    vecs: Avx2TraceVectors,
    carry: &Avx2LocalSwTraceCarry,
    consts: &Avx2LocalSwRowConsts,
) {
    use core::arch::x86_64::{
        __m128i, _mm_storeu_si128, _mm256_add_epi16, _mm256_adds_epi16, _mm256_alignr_epi8,
        _mm256_and_si256, _mm256_andnot_si256, _mm256_castsi256_si128, _mm256_cmpgt_epi16,
        _mm256_max_epi16, _mm256_or_si256, _mm256_packus_epi16, _mm256_permute2x128_si256,
        _mm256_permute4x64_epi64, _mm256_set1_epi16,
    };

    // SAFETY: Caller guarantees `target_feature = "avx2"` and `t_ptr_col` has >= 16 writable bytes.
    unsafe {
        let e_left = _mm256_alignr_epi8::<14>(
            vecs.e_vec,
            _mm256_permute2x128_si256::<0x21>(carry.last_e_vec, vecs.e_vec),
        );
        let h_left = _mm256_alignr_epi8::<14>(
            vecs.h_curr,
            _mm256_permute2x128_si256::<0x21>(carry.last_h_vec, vecs.h_curr),
        );
        let e_from_e = _mm256_adds_epi16(e_left, consts.v_gap_ext);
        let e_from_m = _mm256_adds_epi16(h_left, consts.v_gap_first);

        let best_gap = _mm256_max_epi16(vecs.f_curr, vecs.e_vec);
        let is_gap = _mm256_cmpgt_epi16(best_gap, vecs.diag);
        let is_ins = _mm256_cmpgt_epi16(vecs.e_vec, vecs.f_curr);
        let v_one = _mm256_set1_epi16(1);
        let pred = _mm256_add_epi16(
            _mm256_and_si256(is_gap, v_one),
            _mm256_and_si256(_mm256_and_si256(is_gap, is_ins), v_one),
        );
        let is_stop = _mm256_andnot_si256(
            _mm256_cmpgt_epi16(vecs.h_curr, consts.v_zero),
            _mm256_set1_epi16(3),
        );
        let ext_e =
            _mm256_andnot_si256(_mm256_cmpgt_epi16(e_from_m, e_from_e), _mm256_set1_epi16(4));
        let ext_f = _mm256_andnot_si256(
            _mm256_cmpgt_epi16(vecs.f_from_m, vecs.f_from_f),
            _mm256_set1_epi16(8),
        );
        let trace_i16 = _mm256_or_si256(
            _mm256_or_si256(pred, is_stop),
            _mm256_or_si256(ext_e, ext_f),
        );
        let packed =
            _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(trace_i16, consts.v_zero));
        _mm_storeu_si128(t_ptr_col.cast::<__m128i>(), _mm256_castsi256_si128(packed));
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
trait Avx2LocalSwSubLoader {
    unsafe fn prepare_row(&mut self, q_idx: usize, consts: &mut Avx2LocalSwRowConsts)
    -> (i16, i16);

    unsafe fn load_sub_block16(
        &self,
        c: usize,
        consts: &Avx2LocalSwRowConsts,
    ) -> core::arch::x86_64::__m256i;

    fn sub_scalar(&self, c_idx: usize) -> i16;
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
struct Avx2JointSubLoader<'a> {
    params: &'a JointLocalSwSimdParams<'a>,
    use_1d: bool,
    t3_ptr: *const u8,
    t1_ptr: *const u8,
    gap_first: i16,
    gap_extend: i16,
    lut_3di: [i8; 32],
    lut_1d: [i8; 32],
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
impl Avx2LocalSwSubLoader for Avx2JointSubLoader<'_> {
    #[inline]
    unsafe fn prepare_row(
        &mut self,
        q_idx: usize,
        consts: &mut Avx2LocalSwRowConsts,
    ) -> (i16, i16) {
        let (lut_3di, lut_1d) = build_row_luts_i8(self.params, q_idx, self.use_1d);
        self.lut_3di = lut_3di;
        self.lut_1d = lut_1d;
        // SAFETY: Caller guarantees `target_feature = "avx2"` and both arrays have 32 bytes.
        unsafe {
            consts.load_row_luts(&self.lut_3di, &self.lut_1d);
        }
        (self.gap_first, self.gap_extend)
    }

    #[expect(
        clippy::cast_ptr_alignment,
        reason = "_mm_loadu_si128 supports arbitrary unaligned byte addresses"
    )]
    #[inline(always)]
    unsafe fn load_sub_block16(
        &self,
        c: usize,
        consts: &Avx2LocalSwRowConsts,
    ) -> core::arch::x86_64::__m256i {
        use core::arch::x86_64::{
            __m128i, _mm_blendv_epi8, _mm_loadu_si128, _mm_shuffle_epi8, _mm_sub_epi8,
            _mm256_adds_epi16, _mm256_cvtepi8_epi16,
        };
        // SAFETY: Caller guarantees `target_feature = "avx2"` and `c + 16 <= t_len` for `t3_ptr`/`t1_ptr`.
        unsafe {
            let t3_bytes = _mm_loadu_si128(self.t3_ptr.add(c).cast::<__m128i>());
            let idx3_hi = _mm_sub_epi8(t3_bytes, consts.v16);
            let s3_i8 = _mm_blendv_epi8(
                _mm_shuffle_epi8(consts.lut3_hi, idx3_hi),
                _mm_shuffle_epi8(consts.lut3_lo, t3_bytes),
                idx3_hi,
            );
            let mut v_sub = _mm256_cvtepi8_epi16(s3_i8);
            if self.use_1d {
                let t1_bytes = _mm_loadu_si128(self.t1_ptr.add(c).cast::<__m128i>());
                let idx1_hi = _mm_sub_epi8(t1_bytes, consts.v16);
                let s1_i8 = _mm_blendv_epi8(
                    _mm_shuffle_epi8(consts.lut1_hi, idx1_hi),
                    _mm_shuffle_epi8(consts.lut1_lo, t1_bytes),
                    idx1_hi,
                );
                v_sub = _mm256_adds_epi16(v_sub, _mm256_cvtepi8_epi16(s1_i8));
            }
            v_sub
        }
    }

    #[inline]
    fn sub_scalar(&self, c_idx: usize) -> i16 {
        let mut sub = i16::from(self.lut_3di[self.params.target_3di[c_idx].as_usize()]);
        if self.use_1d {
            sub = sub.saturating_add(i16::from(
                self.lut_1d[self.params.target_aa[c_idx].as_usize()],
            ));
        }
        sub
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
struct Avx2OneDSubLoader<'a> {
    rows: &'a [PrecomputedSimdRowI16],
    cur_row: &'a PrecomputedSimdRowI16,
    target_aa: &'a [Residue],
    t1_ptr: *const u8,
    cur_gap_first: i16,
    cur_gap_ext: i16,
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
impl Avx2LocalSwSubLoader for Avx2OneDSubLoader<'_> {
    #[inline]
    #[expect(
        clippy::cast_ptr_alignment,
        reason = "_mm_loadu_si128 supports arbitrary unaligned byte addresses"
    )]
    unsafe fn prepare_row(
        &mut self,
        q_idx: usize,
        consts: &mut Avx2LocalSwRowConsts,
    ) -> (i16, i16) {
        use core::arch::x86_64::{__m128i, _mm_loadu_si128};
        let row = &self.rows[q_idx];
        self.cur_row = row;
        let gap_first = row.gap_open.saturating_add(row.gap_ext);
        let gap_ext = row.gap_ext;
        // SAFETY: Caller guarantees `target_feature = "avx2"` and `row.lut_lo`/`lut_hi` are 16-byte arrays.
        unsafe {
            if gap_first != self.cur_gap_first || gap_ext != self.cur_gap_ext {
                self.cur_gap_first = gap_first;
                self.cur_gap_ext = gap_ext;
                consts.set_gaps(gap_first, gap_ext);
            }
            consts.lut1_lo = _mm_loadu_si128(row.lut_lo.as_ptr().cast::<__m128i>());
            consts.lut1_hi = _mm_loadu_si128(row.lut_hi.as_ptr().cast::<__m128i>());
        }
        (gap_first, gap_ext)
    }

    #[expect(
        clippy::cast_ptr_alignment,
        reason = "_mm_loadu_si128 supports arbitrary unaligned byte addresses"
    )]
    #[inline(always)]
    unsafe fn load_sub_block16(
        &self,
        c: usize,
        consts: &Avx2LocalSwRowConsts,
    ) -> core::arch::x86_64::__m256i {
        use core::arch::x86_64::{
            __m128i, _mm_blendv_epi8, _mm_loadu_si128, _mm_shuffle_epi8, _mm_sub_epi8,
            _mm256_cvtepi8_epi16,
        };
        // SAFETY: Caller guarantees `target_feature = "avx2"` and `c + 16 <= t_len` for `t1_ptr`.
        unsafe {
            let t1_bytes = _mm_loadu_si128(self.t1_ptr.add(c).cast::<__m128i>());
            let idx1_hi = _mm_sub_epi8(t1_bytes, consts.v16);
            let s1_i8 = _mm_blendv_epi8(
                _mm_shuffle_epi8(consts.lut1_hi, idx1_hi),
                _mm_shuffle_epi8(consts.lut1_lo, t1_bytes),
                idx1_hi,
            );
            _mm256_cvtepi8_epi16(s1_i8)
        }
    }

    #[inline]
    fn sub_scalar(&self, c_idx: usize) -> i16 {
        i16::from(self.cur_row.sub_score_i8(self.target_aa[c_idx].as_usize()))
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
#[inline]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "_mm256_loadu_si256 and _mm256_storeu_si256 support arbitrary unaligned byte addresses"
)]
unsafe fn step_avx2_local_sw_trace_block16(
    v_sub: core::arch::x86_64::__m256i,
    h_ptr_col: *mut i16,
    f_ptr_col: *mut i16,
    t_ptr_col: *mut u8,
    carry: &mut Avx2LocalSwTraceCarry,
    consts: &Avx2LocalSwRowConsts,
) {
    use core::arch::x86_64::{
        __m256i, _mm256_adds_epi16, _mm256_alignr_epi8, _mm256_loadu_si256, _mm256_max_epi16,
        _mm256_permute2x128_si256, _mm256_storeu_si256,
    };

    // SAFETY: Caller guarantees `target_feature = "avx2"`, `h_ptr_col`/`f_ptr_col` have >= 16
    // writable `i16` lanes, and `t_ptr_col` has >= 16 writable bytes.
    unsafe {
        let h_up = _mm256_loadu_si256(h_ptr_col.cast::<__m256i>());
        let h_diag = _mm256_alignr_epi8::<14>(
            h_up,
            _mm256_permute2x128_si256::<0x21>(carry.prev_h_up, h_up),
        );
        carry.prev_h_up = h_up;

        let f_prev = _mm256_loadu_si256(f_ptr_col.cast::<__m256i>());
        let f_from_f = _mm256_adds_epi16(f_prev, consts.v_gap_ext);
        let f_from_m = _mm256_adds_epi16(h_up, consts.v_gap_first);
        let f_curr = _mm256_max_epi16(consts.v_zero, _mm256_max_epi16(f_from_f, f_from_m));
        _mm256_storeu_si256(f_ptr_col.cast::<__m256i>(), f_curr);

        let diag = _mm256_adds_epi16(h_diag, v_sub);
        let v_curr = _mm256_max_epi16(consts.v_zero, _mm256_max_epi16(diag, f_curr));
        let v_open = _mm256_max_epi16(consts.v_zero, _mm256_adds_epi16(v_curr, consts.v_gap_first));
        let e_vec = kogge_stone_e_scan_i16_avx2(
            v_open,
            carry.e_prev,
            consts.v_gap_ext,
            consts.v_2gap_ext,
            consts.v_4gap_ext,
            consts.v_8gap_ext,
            consts.v_zero,
        );

        let h_curr = _mm256_max_epi16(v_curr, e_vec);
        _mm256_storeu_si256(h_ptr_col.cast::<__m256i>(), h_curr);
        carry.row_max_h = _mm256_max_epi16(carry.row_max_h, h_curr);

        store_avx2_trace_block16(
            t_ptr_col,
            Avx2TraceVectors {
                diag,
                f_curr,
                f_from_f,
                f_from_m,
                e_vec,
                h_curr,
            },
            carry,
            consts,
        );

        carry.last_e_vec = e_vec;
        carry.last_h_vec = h_curr;
        carry.e_prev = _mm256_max_epi16(
            consts.v_zero,
            _mm256_max_epi16(
                _mm256_adds_epi16(e_vec, consts.v_gap_ext),
                _mm256_adds_epi16(h_curr, consts.v_gap_first),
            ),
        );
    }
}

#[cfg(any(
    all(target_arch = "x86_64", target_feature = "avx2"),
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
struct LocalSwTraceTailState<'a> {
    c_start: usize,
    t_len: usize,
    gap_first: i16,
    gap_extend: i16,
    prev_h_diag: i16,
    e_val: i16,
    h_left: i16,
    h_row: &'a mut [i16],
    f_row: &'a mut [i16],
}

#[cfg(any(
    all(target_arch = "x86_64", target_feature = "avx2"),
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[inline]
fn step_local_sw_trace_i16_scalar_tail(
    st: &mut LocalSwTraceTailState<'_>,
    row_trace: &mut [u8],
    row_best_tail: &mut i16,
    mut sub_at: impl FnMut(usize) -> i16,
) {
    let mut prev_h_diag = st.prev_h_diag;
    let mut e_val = st.e_val;
    let mut h_left = st.h_left;
    let mut best_tail = *row_best_tail;
    let gap_first = st.gap_first;
    let gap_extend = st.gap_extend;
    let cols = st.c_start + 1..=st.t_len;
    let h_tail = &mut st.h_row[cols.clone()];
    let f_tail = &mut st.f_row[cols.clone()];
    let t_tail = &mut row_trace[cols];
    for (offset, ((h_cell, f_cell), t_cell)) in h_tail
        .iter_mut()
        .zip(f_tail.iter_mut())
        .zip(t_tail.iter_mut())
        .enumerate()
    {
        let sub = sub_at(st.c_start + offset);
        let h_up = *h_cell;
        let f_from_f = (*f_cell).saturating_add(gap_extend);
        let f_from_m = h_up.saturating_add(gap_first);
        let ext_f = f_from_f >= f_from_m;
        let f_curr = f_from_f.max(f_from_m).max(0);
        *f_cell = f_curr;

        let e_from_e = e_val.saturating_add(gap_extend);
        let e_from_m = h_left.saturating_add(gap_first);
        let ext_e = e_from_e >= e_from_m;
        let e_curr = e_from_e.max(e_from_m).max(0);
        e_val = e_curr;

        let diag = prev_h_diag.saturating_add(sub);
        prev_h_diag = h_up;

        let best_gap = f_curr.max(e_curr);
        let h_curr = diag.max(best_gap).max(0);
        *h_cell = h_curr;
        h_left = h_curr;
        if h_curr > best_tail {
            best_tail = h_curr;
        }
        let raw_trace = pack_trace_byte_i16(diag, best_gap, f_curr, e_curr, ext_e, ext_f);
        *t_cell = raw_trace | (u8::from(h_curr <= 0) * TRACE_PRED_STOP);
    }
    st.prev_h_diag = prev_h_diag;
    st.e_val = e_val;
    st.h_left = h_left;
    *row_best_tail = best_tail;
}

#[cfg(any(
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[inline]
fn update_peak_from_row_i16(
    row_h: &[i16],
    q_row_1based: usize,
    peak_score: &mut i16,
    peak: &mut JointLocalSwPeak,
) {
    for (col, &hv) in row_h.iter().enumerate() {
        if hv > *peak_score {
            *peak_score = hv;
            *peak = JointLocalSwPeak {
                score: i32::from(hv),
                best_i: q_row_1based,
                best_j: col + 1,
            };
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
#[inline]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "_mm256_loadu_si256 supports arbitrary unaligned byte addresses"
)]
unsafe fn update_peak_from_row_avx2(
    row_h: &[i16],
    q_row_1based: usize,
    row_max_h: core::arch::x86_64::__m256i,
    row_tail_best: i16,
    peak_score: &mut i16,
    peak: &mut JointLocalSwPeak,
) {
    use core::arch::x86_64::{
        __m256i, _mm256_cmpeq_epi16, _mm256_loadu_si256, _mm256_movemask_epi8, _mm256_set1_epi16,
    };

    // SAFETY: Caller guarantees `target_feature = "avx2"`, `row_h` has length `t_len`, and
    // `c + 16 <= simd_end <= len` keeps every `_mm256_loadu_si256` within `row_h`.
    unsafe {
        let new_peak = horizontal_max_i16_avx2(row_max_h).max(row_tail_best);
        if new_peak <= *peak_score {
            return;
        }
        let v_target = _mm256_set1_epi16(new_peak);
        let len = row_h.len();
        let simd_end = len & !15;
        let ptr = row_h.as_ptr();
        let mut c = 0usize;
        while c < simd_end {
            let hv = _mm256_loadu_si256(ptr.add(c).cast::<__m256i>());
            let mask = _mm256_movemask_epi8(_mm256_cmpeq_epi16(hv, v_target));
            if mask != 0 {
                let lane = (mask.trailing_zeros() >> 1) as usize;
                *peak_score = new_peak;
                *peak = JointLocalSwPeak {
                    score: i32::from(new_peak),
                    best_i: q_row_1based,
                    best_j: c + lane + 1,
                };
                return;
            }
            c += 16;
        }
        for (offset, &hv) in row_h[simd_end..].iter().enumerate() {
            if hv == new_peak {
                *peak_score = new_peak;
                *peak = JointLocalSwPeak {
                    score: i32::from(new_peak),
                    best_i: q_row_1based,
                    best_j: simd_end + offset + 1,
                };
                return;
            }
        }
    }
}

#[cfg(any(
    all(target_arch = "x86_64", target_feature = "avx2"),
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
struct LocalSwTraceBufs<'a> {
    h_row: &'a mut Vec<i16>,
    f_row: &'a mut Vec<i16>,
    trace: &'a mut Vec<u8>,
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[expect(
    clippy::cast_possible_truncation,
    reason = "_mm256_extract_epi16 extracts a 16-bit lane zero-extended to i32; casting to i16 recovers the signed i16 lane"
)]
fn fill_local_sw_trace_i16_avx2<L: Avx2LocalSwSubLoader>(
    q_len: usize,
    t_len: usize,
    init_gaps: (i16, i16),
    loader: &mut L,
    bufs: &mut LocalSwTraceBufs<'_>,
) -> JointLocalSwPeak {
    use core::arch::x86_64::{
        _mm256_cmpgt_epi16, _mm256_extract_epi16, _mm256_movemask_epi8, _mm256_set1_epi16,
    };

    let stride = t_len + 1;
    let trace_len = (q_len + 1) * stride;
    let LocalSwTraceBufs {
        h_row: h_row_buf,
        f_row: f_row_buf,
        trace: trace_buf,
    } = bufs;
    if trace_buf.len() < trace_len {
        trace_buf.resize(trace_len, TRACE_PRED_STOP);
    }
    trace_buf[..stride].fill(TRACE_PRED_STOP);
    h_row_buf.clear();
    h_row_buf.resize(stride, 0);
    f_row_buf.clear();
    f_row_buf.resize(stride, 0);

    let simd_end = t_len & !15;
    let mut peak_score = 0i16;
    let mut peak = JointLocalSwPeak::default();

    // SAFETY: `target_feature = "avx2"` is enabled; `h_row_buf`/`f_row_buf` have `stride` elements,
    // `trace_buf` has `>= (q_len + 1) * stride` bytes, and `c + 16 <= simd_end <= t_len`.
    unsafe {
        let mut consts = Avx2LocalSwRowConsts::new_with_gaps(init_gaps.0, init_gaps.1);
        let v_zero = consts.v_zero;
        let mut v_peak = v_zero;

        for q_idx in 0..q_len {
            let (gap_first, gap_extend) = loader.prepare_row(q_idx, &mut consts);

            let row_start = (q_idx + 1) * stride;
            let row_trace = &mut trace_buf[row_start..row_start + stride];
            row_trace[0] = TRACE_PRED_STOP;
            let t_row_ptr = row_trace.as_mut_ptr();

            let mut carry = Avx2LocalSwTraceCarry {
                prev_h_up: v_zero,
                e_prev: v_zero,
                last_e_vec: v_zero,
                last_h_vec: v_zero,
                row_max_h: v_zero,
            };
            let (h_ptr, f_ptr) = (h_row_buf.as_mut_ptr(), f_row_buf.as_mut_ptr());
            let mut c = 0usize;
            while c < simd_end {
                let v_sub = loader.load_sub_block16(c, &consts);
                step_avx2_local_sw_trace_block16(
                    v_sub,
                    h_ptr.add(c + 1),
                    f_ptr.add(c + 1),
                    t_row_ptr.add(c + 1),
                    &mut carry,
                    &consts,
                );
                c += 16;
            }
            let mut row_tail_best = 0i16;
            if c < t_len {
                let mut tail = LocalSwTraceTailState {
                    c_start: c,
                    t_len,
                    gap_first,
                    gap_extend,
                    prev_h_diag: _mm256_extract_epi16::<15>(carry.prev_h_up) as i16,
                    e_val: _mm256_extract_epi16::<15>(carry.last_e_vec) as i16,
                    h_left: _mm256_extract_epi16::<15>(carry.last_h_vec) as i16,
                    h_row: &mut h_row_buf[..stride],
                    f_row: &mut f_row_buf[..stride],
                };
                step_local_sw_trace_i16_scalar_tail(
                    &mut tail,
                    row_trace,
                    &mut row_tail_best,
                    |i| loader.sub_scalar(i),
                );
            }
            if row_tail_best > peak_score
                || _mm256_movemask_epi8(_mm256_cmpgt_epi16(carry.row_max_h, v_peak)) != 0
            {
                update_peak_from_row_avx2(
                    &h_row_buf[1..=t_len],
                    q_idx + 1,
                    carry.row_max_h,
                    row_tail_best,
                    &mut peak_score,
                    &mut peak,
                );
                v_peak = _mm256_set1_epi16(peak_score);
            }
        }
    }
    peak
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[expect(
    clippy::cast_possible_truncation,
    reason = "can_use_joint_local_sw_i16_simd verified gap_first >= -16384 and gap_extend >= -2048 fit in i16"
)]
fn fill_local_sw_joint_trace_i16_avx2(
    params: &JointLocalSwSimdParams<'_>,
    q_len: usize,
    t_len: usize,
    use_1d: bool,
    bufs: &mut LocalSwTraceBufs<'_>,
) -> JointLocalSwPeak {
    let (gap_first, gap_extend) = (params.gap_first as i16, params.gap_extend as i16);
    let t3_ptr = state3di_slice_as_u8(&params.target_3di[..t_len]).as_ptr();
    let t1_ptr = if use_1d {
        residue_slice_as_u8(&params.target_aa[..t_len]).as_ptr()
    } else {
        t3_ptr
    };
    let mut loader = Avx2JointSubLoader {
        params,
        use_1d,
        t3_ptr,
        t1_ptr,
        gap_first,
        gap_extend,
        lut_3di: [0i8; 32],
        lut_1d: [0i8; 32],
    };
    fill_local_sw_trace_i16_avx2(q_len, t_len, (gap_first, gap_extend), &mut loader, bufs)
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
struct NeonLocalSwTraceConsts {
    gap_first: i16,
    gap_extend: i16,
    v_zero: core::arch::aarch64::int16x8_t,
    v_gap_first: core::arch::aarch64::int16x8_t,
    v_gap_ext: core::arch::aarch64::int16x8_t,
    v_2gap_ext: core::arch::aarch64::int16x8_t,
    v_4gap_ext: core::arch::aarch64::int16x8_t,
    lut3_tbl: core::arch::aarch64::uint8x16x2_t,
    lut1_tbl: core::arch::aarch64::uint8x16x2_t,
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
impl NeonLocalSwTraceConsts {
    #[inline]
    unsafe fn new_with_gaps(gap_first: i16, gap_extend: i16) -> Self {
        use core::arch::aarch64::{uint8x16x2_t, vdupq_n_s16, vdupq_n_u8};
        // SAFETY: `neon` is enabled on `aarch64`.
        unsafe {
            let zero_u8 = vdupq_n_u8(0);
            Self {
                gap_first,
                gap_extend,
                v_zero: vdupq_n_s16(0),
                v_gap_first: vdupq_n_s16(gap_first),
                v_gap_ext: vdupq_n_s16(gap_extend),
                v_2gap_ext: vdupq_n_s16(gap_extend.saturating_mul(2)),
                v_4gap_ext: vdupq_n_s16(gap_extend.saturating_mul(4)),
                lut3_tbl: uint8x16x2_t(zero_u8, zero_u8),
                lut1_tbl: uint8x16x2_t(zero_u8, zero_u8),
            }
        }
    }

    #[inline]
    unsafe fn set_gaps(&mut self, gap_first: i16, gap_extend: i16) {
        use core::arch::aarch64::vdupq_n_s16;
        self.gap_first = gap_first;
        self.gap_extend = gap_extend;
        // SAFETY: `neon` is enabled on `aarch64`.
        unsafe {
            self.v_gap_first = vdupq_n_s16(gap_first);
            self.v_gap_ext = vdupq_n_s16(gap_extend);
            self.v_2gap_ext = vdupq_n_s16(gap_extend.saturating_mul(2));
            self.v_4gap_ext = vdupq_n_s16(gap_extend.saturating_mul(4));
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
struct NeonLocalSwTraceCarry {
    prev_h_diag: i16,
    e_val: i16,
    h_left: i16,
    row_max_h: core::arch::aarch64::int16x8_t,
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
trait NeonLocalSwSubLoader {
    unsafe fn prepare_row(
        &mut self,
        q_idx: usize,
        consts: &mut NeonLocalSwTraceConsts,
    ) -> (i16, i16);

    unsafe fn load_sub_block8(
        &self,
        c: usize,
        consts: &NeonLocalSwTraceConsts,
    ) -> core::arch::aarch64::int16x8_t;

    fn sub_scalar(&self, c_idx: usize) -> i16;
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
struct NeonJointSubLoader<'a> {
    params: &'a JointLocalSwSimdParams<'a>,
    use_1d: bool,
    t3_ptr: *const u8,
    t1_ptr: *const u8,
    gap_first: i16,
    gap_extend: i16,
    lut_3di: [i8; 32],
    lut_1d: [i8; 32],
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
impl NeonLocalSwSubLoader for NeonJointSubLoader<'_> {
    #[inline]
    unsafe fn prepare_row(
        &mut self,
        q_idx: usize,
        consts: &mut NeonLocalSwTraceConsts,
    ) -> (i16, i16) {
        use core::arch::aarch64::{uint8x16x2_t, vld1q_u8};
        let (lut_3di, lut_1d) = build_row_luts_i8(self.params, q_idx, self.use_1d);
        self.lut_3di = lut_3di;
        self.lut_1d = lut_1d;
        // SAFETY: `neon` is enabled on `aarch64` and `lut_3di`/`lut_1d` are 32-byte arrays.
        unsafe {
            consts.lut3_tbl = uint8x16x2_t(
                vld1q_u8(self.lut_3di.as_ptr().cast::<u8>()),
                vld1q_u8(self.lut_3di.as_ptr().add(16).cast::<u8>()),
            );
            consts.lut1_tbl = uint8x16x2_t(
                vld1q_u8(self.lut_1d.as_ptr().cast::<u8>()),
                vld1q_u8(self.lut_1d.as_ptr().add(16).cast::<u8>()),
            );
        }
        (self.gap_first, self.gap_extend)
    }

    #[inline(always)]
    unsafe fn load_sub_block8(
        &self,
        c: usize,
        consts: &NeonLocalSwTraceConsts,
    ) -> core::arch::aarch64::int16x8_t {
        use core::arch::aarch64::{vld1_u8, vmovl_s8, vqaddq_s16, vqtbl2_u8, vreinterpret_s8_u8};
        // SAFETY: `neon` is enabled on `aarch64` and caller guarantees `c + 8 <= t_len`.
        unsafe {
            let mut v_sub = vmovl_s8(vreinterpret_s8_u8(vqtbl2_u8(
                consts.lut3_tbl,
                vld1_u8(self.t3_ptr.add(c)),
            )));
            if self.use_1d {
                let s1 = vmovl_s8(vreinterpret_s8_u8(vqtbl2_u8(
                    consts.lut1_tbl,
                    vld1_u8(self.t1_ptr.add(c)),
                )));
                v_sub = vqaddq_s16(v_sub, s1);
            }
            v_sub
        }
    }

    #[inline]
    fn sub_scalar(&self, c_idx: usize) -> i16 {
        let mut sub = i16::from(self.lut_3di[self.params.target_3di[c_idx].as_usize()]);
        if self.use_1d {
            sub = sub.saturating_add(i16::from(
                self.lut_1d[self.params.target_aa[c_idx].as_usize()],
            ));
        }
        sub
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
struct NeonOneDSubLoader<'a> {
    rows: &'a [PrecomputedSimdRowI16],
    target_aa: &'a [Residue],
    t1_ptr: *const u8,
    cur_gap_first: i16,
    cur_gap_ext: i16,
    cur_row_idx: usize,
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
impl NeonLocalSwSubLoader for NeonOneDSubLoader<'_> {
    #[inline]
    unsafe fn prepare_row(
        &mut self,
        q_idx: usize,
        consts: &mut NeonLocalSwTraceConsts,
    ) -> (i16, i16) {
        use core::arch::aarch64::{uint8x16x2_t, vld1q_u8};
        self.cur_row_idx = q_idx;
        let row = &self.rows[q_idx];
        let gap_first = row.gap_open.saturating_add(row.gap_ext);
        let gap_ext = row.gap_ext;
        // SAFETY: `neon` is enabled on `aarch64` and `row.lut_lo`/`lut_hi` are 16-byte arrays.
        unsafe {
            if gap_first != self.cur_gap_first || gap_ext != self.cur_gap_ext {
                self.cur_gap_first = gap_first;
                self.cur_gap_ext = gap_ext;
                consts.set_gaps(gap_first, gap_ext);
            }
            consts.lut1_tbl = uint8x16x2_t(
                vld1q_u8(row.lut_lo.as_ptr().cast::<u8>()),
                vld1q_u8(row.lut_hi.as_ptr().cast::<u8>()),
            );
        }
        (gap_first, gap_ext)
    }

    #[inline(always)]
    unsafe fn load_sub_block8(
        &self,
        c: usize,
        consts: &NeonLocalSwTraceConsts,
    ) -> core::arch::aarch64::int16x8_t {
        use core::arch::aarch64::{vld1_u8, vmovl_s8, vqtbl2_u8, vreinterpret_s8_u8};
        // SAFETY: `neon` is enabled on `aarch64` and caller guarantees `c + 8 <= t_len`.
        unsafe {
            vmovl_s8(vreinterpret_s8_u8(vqtbl2_u8(
                consts.lut1_tbl,
                vld1_u8(self.t1_ptr.add(c)),
            )))
        }
    }

    #[inline]
    fn sub_scalar(&self, c_idx: usize) -> i16 {
        i16::from(self.rows[self.cur_row_idx].sub_score_i8(self.target_aa[c_idx].as_usize()))
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
unsafe fn step_neon_local_sw_trace_block8(
    v_sub: core::arch::aarch64::int16x8_t,
    h_ptr_c: *mut i16,
    f_ptr_col: *mut i16,
    t_ptr_col: *mut u8,
    carry: &mut NeonLocalSwTraceCarry,
    consts: &NeonLocalSwTraceConsts,
) {
    use core::arch::aarch64::{
        vaddq_u16, vandq_u16, vbicq_u16, vcgtq_s16, vdupq_n_s16, vdupq_n_u16, vextq_s16,
        vgetq_lane_s16, vld1q_s16, vmaxq_s16, vmovn_u16, vorrq_u16, vqaddq_s16, vsetq_lane_s16,
        vst1_u8, vst1q_s16,
    };

    // SAFETY: `neon` is enabled on `aarch64`; caller guarantees `h_ptr_c` has >= 9 `i16` elements,
    // `f_ptr_col` has >= 8 `i16` elements, and `t_ptr_col` has >= 8 writable bytes.
    unsafe {
        let next_prev_h_diag = *h_ptr_c.add(8);
        let h_diag = vsetq_lane_s16::<0>(carry.prev_h_diag, vld1q_s16(h_ptr_c));
        let h_up = vld1q_s16(h_ptr_c.add(1));
        let f_prev = vld1q_s16(f_ptr_col);

        let f_from_f = vqaddq_s16(f_prev, consts.v_gap_ext);
        let f_from_m = vqaddq_s16(h_up, consts.v_gap_first);
        let f_curr = vmaxq_s16(consts.v_zero, vmaxq_s16(f_from_f, f_from_m));
        vst1q_s16(f_ptr_col, f_curr);

        let diag = vqaddq_s16(h_diag, v_sub);
        let v_curr = vmaxq_s16(consts.v_zero, vmaxq_s16(diag, f_curr));
        let e_in = carry
            .e_val
            .saturating_add(consts.gap_extend)
            .max(carry.h_left.saturating_add(consts.gap_first))
            .max(0);
        let v_open = vmaxq_s16(consts.v_zero, vqaddq_s16(v_curr, consts.v_gap_first));
        let e_vec = kogge_stone_e_scan_i16_neon(
            v_open,
            e_in,
            consts.v_gap_ext,
            consts.v_2gap_ext,
            consts.v_4gap_ext,
            consts.v_zero,
        );

        let h_curr = vmaxq_s16(v_curr, e_vec);
        vst1q_s16(h_ptr_c.add(1), h_curr);
        carry.row_max_h = vmaxq_s16(carry.row_max_h, h_curr);

        let e_left = vextq_s16::<7>(vdupq_n_s16(carry.e_val), e_vec);
        let h_left_v = vextq_s16::<7>(vdupq_n_s16(carry.h_left), h_curr);
        let e_from_e = vqaddq_s16(e_left, consts.v_gap_ext);
        let e_from_m = vqaddq_s16(h_left_v, consts.v_gap_first);

        let best_gap = vmaxq_s16(f_curr, e_vec);
        let is_gap = vcgtq_s16(best_gap, diag);
        let is_ins = vcgtq_s16(e_vec, f_curr);
        let v_one = vdupq_n_u16(1);
        let pred = vaddq_u16(
            vandq_u16(is_gap, v_one),
            vandq_u16(vandq_u16(is_gap, is_ins), v_one),
        );
        let is_stop = vbicq_u16(
            vdupq_n_u16(u16::from(TRACE_PRED_STOP)),
            vcgtq_s16(h_curr, consts.v_zero),
        );
        let ext_e = vbicq_u16(vdupq_n_u16(4), vcgtq_s16(e_from_m, e_from_e));
        let ext_f = vbicq_u16(vdupq_n_u16(8), vcgtq_s16(f_from_m, f_from_f));
        let packed = vmovn_u16(vorrq_u16(vorrq_u16(pred, is_stop), vorrq_u16(ext_e, ext_f)));
        vst1_u8(t_ptr_col, packed);

        carry.e_val = vgetq_lane_s16::<7>(e_vec);
        carry.h_left = vgetq_lane_s16::<7>(h_curr);
        carry.prev_h_diag = next_prev_h_diag;
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
fn fill_local_sw_trace_i16_neon<L: NeonLocalSwSubLoader>(
    q_len: usize,
    t_len: usize,
    init_gaps: (i16, i16),
    loader: &mut L,
    bufs: &mut LocalSwTraceBufs<'_>,
) -> JointLocalSwPeak {
    use core::arch::aarch64::vmaxvq_s16;

    let stride = t_len + 1;
    let trace_len = (q_len + 1) * stride;
    if bufs.trace.len() < trace_len {
        bufs.trace.resize(trace_len, TRACE_PRED_STOP);
    }
    bufs.trace[..stride].fill(TRACE_PRED_STOP);
    bufs.h_row.clear();
    bufs.h_row.resize(stride, 0);
    bufs.f_row.clear();
    bufs.f_row.resize(stride, 0);

    let simd_end = t_len & !7;
    let mut peak_score = 0i16;
    let mut peak = JointLocalSwPeak::default();

    // SAFETY: `neon` is enabled on `aarch64`; `h_row`/`f_row` have `stride` elements,
    // `trace` has `>= (q_len + 1) * stride` bytes, and `c + 8 <= simd_end <= t_len`.
    unsafe {
        let mut consts = NeonLocalSwTraceConsts::new_with_gaps(init_gaps.0, init_gaps.1);
        let v_zero = consts.v_zero;

        for q_idx in 0..q_len {
            let (gap_first, gap_extend) = loader.prepare_row(q_idx, &mut consts);

            let row_start = (q_idx + 1) * stride;
            let row_trace = &mut bufs.trace[row_start..row_start + stride];
            row_trace[0] = TRACE_PRED_STOP;
            let t_row_ptr = row_trace.as_mut_ptr();

            let mut carry = NeonLocalSwTraceCarry {
                prev_h_diag: 0,
                e_val: 0,
                h_left: 0,
                row_max_h: v_zero,
            };
            let (h_ptr, f_ptr) = (bufs.h_row.as_mut_ptr(), bufs.f_row.as_mut_ptr());
            let mut c = 0usize;
            while c < simd_end {
                let v_sub = loader.load_sub_block8(c, &consts);
                step_neon_local_sw_trace_block8(
                    v_sub,
                    h_ptr.add(c),
                    f_ptr.add(c + 1),
                    t_row_ptr.add(c + 1),
                    &mut carry,
                    &consts,
                );
                c += 8;
            }
            let mut row_tail_best = 0i16;
            if c < t_len {
                let mut tail = LocalSwTraceTailState {
                    c_start: c,
                    t_len,
                    gap_first,
                    gap_extend,
                    prev_h_diag: carry.prev_h_diag,
                    e_val: carry.e_val,
                    h_left: carry.h_left,
                    h_row: &mut bufs.h_row[..stride],
                    f_row: &mut bufs.f_row[..stride],
                };
                step_local_sw_trace_i16_scalar_tail(
                    &mut tail,
                    row_trace,
                    &mut row_tail_best,
                    |i| loader.sub_scalar(i),
                );
            }
            if row_tail_best > peak_score || vmaxvq_s16(carry.row_max_h) > peak_score {
                update_peak_from_row_i16(
                    &bufs.h_row[1..=t_len],
                    q_idx + 1,
                    &mut peak_score,
                    &mut peak,
                );
            }
        }
    }
    peak
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[expect(
    clippy::cast_possible_truncation,
    reason = "can_use_joint_local_sw_i16_simd verified gap_first >= -16384 and gap_extend >= -2048 fit in i16"
)]
fn fill_local_sw_joint_trace_i16_neon(
    params: &JointLocalSwSimdParams<'_>,
    q_len: usize,
    t_len: usize,
    use_1d: bool,
    bufs: &mut LocalSwTraceBufs<'_>,
) -> JointLocalSwPeak {
    let (gap_first, gap_extend) = (params.gap_first as i16, params.gap_extend as i16);
    let t3_ptr = state3di_slice_as_u8(&params.target_3di[..t_len]).as_ptr();
    let t1_ptr = if use_1d {
        residue_slice_as_u8(&params.target_aa[..t_len]).as_ptr()
    } else {
        t3_ptr
    };
    let mut loader = NeonJointSubLoader {
        params,
        use_1d,
        t3_ptr,
        t1_ptr,
        gap_first,
        gap_extend,
        lut_3di: [0i8; 32],
        lut_1d: [0i8; 32],
    };
    fill_local_sw_trace_i16_neon(q_len, t_len, (gap_first, gap_extend), &mut loader, bufs)
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
fn fill_local_sw_1d_trace_i16_neon(
    rows: &[PrecomputedSimdRowI16],
    target_aa: &[Residue],
    bufs: &mut LocalSwTraceBufs<'_>,
) -> JointLocalSwPeak {
    let q_len = rows.len();
    let t_len = target_aa.len();
    let first_gap_first = rows[0].gap_open.saturating_add(rows[0].gap_ext);
    let first_gap_ext = rows[0].gap_ext;
    let mut loader = NeonOneDSubLoader {
        rows,
        target_aa,
        t1_ptr: residue_slice_as_u8(&target_aa[..t_len]).as_ptr(),
        cur_gap_first: first_gap_first,
        cur_gap_ext: first_gap_ext,
        cur_row_idx: 0,
    };
    fill_local_sw_trace_i16_neon(
        q_len,
        t_len,
        (first_gap_first, first_gap_ext),
        &mut loader,
        bufs,
    )
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
struct WasmLocalSwTraceConsts {
    gap_first: i16,
    gap_extend: i16,
    v_zero: core::arch::wasm32::v128,
    v_gap_first: core::arch::wasm32::v128,
    v_gap_ext: core::arch::wasm32::v128,
    v_2gap_ext: core::arch::wasm32::v128,
    v_4gap_ext: core::arch::wasm32::v128,
    v16: core::arch::wasm32::v128,
    lut3_lo: core::arch::wasm32::v128,
    lut3_hi: core::arch::wasm32::v128,
    lut1_lo: core::arch::wasm32::v128,
    lut1_hi: core::arch::wasm32::v128,
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
impl WasmLocalSwTraceConsts {
    #[inline]
    fn new_with_gaps(gap_first: i16, gap_extend: i16) -> Self {
        use core::arch::wasm32::{i8x16_splat, i16x8_splat};
        let v_zero = i16x8_splat(0);
        Self {
            gap_first,
            gap_extend,
            v_zero,
            v_gap_first: i16x8_splat(gap_first),
            v_gap_ext: i16x8_splat(gap_extend),
            v_2gap_ext: i16x8_splat(gap_extend.saturating_mul(2)),
            v_4gap_ext: i16x8_splat(gap_extend.saturating_mul(4)),
            v16: i8x16_splat(16),
            lut3_lo: v_zero,
            lut3_hi: v_zero,
            lut1_lo: v_zero,
            lut1_hi: v_zero,
        }
    }

    #[inline]
    fn set_gaps(&mut self, gap_first: i16, gap_extend: i16) {
        use core::arch::wasm32::i16x8_splat;
        self.gap_first = gap_first;
        self.gap_extend = gap_extend;
        self.v_gap_first = i16x8_splat(gap_first);
        self.v_gap_ext = i16x8_splat(gap_extend);
        self.v_2gap_ext = i16x8_splat(gap_extend.saturating_mul(2));
        self.v_4gap_ext = i16x8_splat(gap_extend.saturating_mul(4));
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
struct WasmLocalSwTraceCarry {
    prev_h_diag: i16,
    e_val: i16,
    h_left: i16,
    row_max_h: core::arch::wasm32::v128,
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
trait WasmLocalSwSubLoader {
    unsafe fn prepare_row(
        &mut self,
        q_idx: usize,
        consts: &mut WasmLocalSwTraceConsts,
    ) -> (i16, i16);

    unsafe fn load_sub_block8(
        &self,
        c: usize,
        consts: &WasmLocalSwTraceConsts,
    ) -> core::arch::wasm32::v128;

    fn sub_scalar(&self, c_idx: usize) -> i16;
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
struct WasmJointSubLoader<'a> {
    params: &'a JointLocalSwSimdParams<'a>,
    use_1d: bool,
    t3_ptr: *const u8,
    t1_ptr: *const u8,
    gap_first: i16,
    gap_extend: i16,
    lut_3di: [i8; 32],
    lut_1d: [i8; 32],
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
impl WasmLocalSwSubLoader for WasmJointSubLoader<'_> {
    #[inline]
    #[expect(
        clippy::cast_ptr_alignment,
        reason = "v128_load supports arbitrary unaligned byte addresses"
    )]
    unsafe fn prepare_row(
        &mut self,
        q_idx: usize,
        consts: &mut WasmLocalSwTraceConsts,
    ) -> (i16, i16) {
        use core::arch::wasm32::{v128, v128_load};
        let (lut_3di, lut_1d) = build_row_luts_i8(self.params, q_idx, self.use_1d);
        self.lut_3di = lut_3di;
        self.lut_1d = lut_1d;
        // SAFETY: `lut_3di` and `lut_1d` are 32-byte arrays; both 16-byte loads are in-bounds.
        unsafe {
            consts.lut3_lo = v128_load(self.lut_3di.as_ptr().cast::<v128>());
            consts.lut3_hi = v128_load(self.lut_3di.as_ptr().add(16).cast::<v128>());
            consts.lut1_lo = v128_load(self.lut_1d.as_ptr().cast::<v128>());
            consts.lut1_hi = v128_load(self.lut_1d.as_ptr().add(16).cast::<v128>());
        }
        (self.gap_first, self.gap_extend)
    }

    #[expect(
        clippy::cast_ptr_alignment,
        reason = "v128_load64_zero supports arbitrary unaligned byte addresses"
    )]
    #[inline(always)]
    unsafe fn load_sub_block8(
        &self,
        c: usize,
        consts: &WasmLocalSwTraceConsts,
    ) -> core::arch::wasm32::v128 {
        use core::arch::wasm32::{
            i8x16_sub, i8x16_swizzle, i16x8_add_sat, i16x8_extend_low_i8x16, v128_load64_zero,
            v128_or,
        };
        // SAFETY: Caller guarantees `c + 8 <= t_len` for `t3_ptr` (and `t1_ptr` when `use_1d`).
        unsafe {
            let t3_bytes = v128_load64_zero(self.t3_ptr.add(c).cast::<u64>());
            let s3 = v128_or(
                i8x16_swizzle(consts.lut3_lo, t3_bytes),
                i8x16_swizzle(consts.lut3_hi, i8x16_sub(t3_bytes, consts.v16)),
            );
            let mut v_sub = i16x8_extend_low_i8x16(s3);
            if self.use_1d {
                let t1_bytes = v128_load64_zero(self.t1_ptr.add(c).cast::<u64>());
                let s1 = v128_or(
                    i8x16_swizzle(consts.lut1_lo, t1_bytes),
                    i8x16_swizzle(consts.lut1_hi, i8x16_sub(t1_bytes, consts.v16)),
                );
                v_sub = i16x8_add_sat(v_sub, i16x8_extend_low_i8x16(s1));
            }
            v_sub
        }
    }

    #[inline]
    fn sub_scalar(&self, c_idx: usize) -> i16 {
        let mut sub = i16::from(self.lut_3di[self.params.target_3di[c_idx].as_usize()]);
        if self.use_1d {
            sub = sub.saturating_add(i16::from(
                self.lut_1d[self.params.target_aa[c_idx].as_usize()],
            ));
        }
        sub
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
struct WasmOneDSubLoader<'a> {
    rows: &'a [PrecomputedSimdRowI16],
    target_aa: &'a [Residue],
    t1_ptr: *const u8,
    cur_gap_first: i16,
    cur_gap_ext: i16,
    cur_row_idx: usize,
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
impl WasmLocalSwSubLoader for WasmOneDSubLoader<'_> {
    #[inline]
    #[expect(
        clippy::cast_ptr_alignment,
        reason = "v128_load supports arbitrary unaligned byte addresses"
    )]
    unsafe fn prepare_row(
        &mut self,
        q_idx: usize,
        consts: &mut WasmLocalSwTraceConsts,
    ) -> (i16, i16) {
        use core::arch::wasm32::{v128, v128_load};
        self.cur_row_idx = q_idx;
        let row = &self.rows[q_idx];
        let gap_first = row.gap_open.saturating_add(row.gap_ext);
        let gap_ext = row.gap_ext;
        if gap_first != self.cur_gap_first || gap_ext != self.cur_gap_ext {
            self.cur_gap_first = gap_first;
            self.cur_gap_ext = gap_ext;
            consts.set_gaps(gap_first, gap_ext);
        }
        // SAFETY: `row.lut_lo` and `row.lut_hi` are 16-byte arrays.
        unsafe {
            consts.lut1_lo = v128_load(row.lut_lo.as_ptr().cast::<v128>());
            consts.lut1_hi = v128_load(row.lut_hi.as_ptr().cast::<v128>());
        }
        (gap_first, gap_ext)
    }

    #[expect(
        clippy::cast_ptr_alignment,
        reason = "v128_load64_zero supports arbitrary unaligned byte addresses"
    )]
    #[inline(always)]
    unsafe fn load_sub_block8(
        &self,
        c: usize,
        consts: &WasmLocalSwTraceConsts,
    ) -> core::arch::wasm32::v128 {
        use core::arch::wasm32::{
            i8x16_sub, i8x16_swizzle, i16x8_extend_low_i8x16, v128_load64_zero, v128_or,
        };
        // SAFETY: Caller guarantees `c + 8 <= t_len` for `t1_ptr`.
        unsafe {
            let t1_bytes = v128_load64_zero(self.t1_ptr.add(c).cast::<u64>());
            let s1 = v128_or(
                i8x16_swizzle(consts.lut1_lo, t1_bytes),
                i8x16_swizzle(consts.lut1_hi, i8x16_sub(t1_bytes, consts.v16)),
            );
            i16x8_extend_low_i8x16(s1)
        }
    }

    #[inline]
    fn sub_scalar(&self, c_idx: usize) -> i16 {
        i16::from(self.rows[self.cur_row_idx].sub_score_i8(self.target_aa[c_idx].as_usize()))
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "v128_load and v128_store support arbitrary unaligned byte addresses"
)]
unsafe fn step_wasm_local_sw_trace_block8(
    v_sub: core::arch::wasm32::v128,
    h_ptr_c: *mut i16,
    f_ptr_col: *mut i16,
    t_ptr_col: *mut u8,
    carry: &mut WasmLocalSwTraceCarry,
    consts: &WasmLocalSwTraceConsts,
) {
    use core::arch::wasm32::{
        i16x8_add, i16x8_add_sat, i16x8_extract_lane, i16x8_gt, i16x8_max, i16x8_replace_lane,
        i16x8_shuffle, i16x8_splat, u8x16_narrow_i16x8, u64x2_extract_lane, v128, v128_and,
        v128_andnot, v128_load, v128_or, v128_store,
    };

    // SAFETY: Caller guarantees `h_ptr_c` has >= 9 `i16` elements, `f_ptr_col` has >= 8 `i16`
    // elements, and `t_ptr_col` has >= 8 writable bytes.
    unsafe {
        let next_prev_h_diag = *h_ptr_c.add(8);
        let h_diag = i16x8_replace_lane::<0>(v128_load(h_ptr_c.cast::<v128>()), carry.prev_h_diag);
        let h_up = v128_load(h_ptr_c.add(1).cast::<v128>());
        let f_prev = v128_load(f_ptr_col.cast::<v128>());

        let f_from_f = i16x8_add_sat(f_prev, consts.v_gap_ext);
        let f_from_m = i16x8_add_sat(h_up, consts.v_gap_first);
        let f_curr = i16x8_max(consts.v_zero, i16x8_max(f_from_f, f_from_m));
        v128_store(f_ptr_col.cast::<v128>(), f_curr);

        let diag = i16x8_add_sat(h_diag, v_sub);
        let v_curr = i16x8_max(consts.v_zero, i16x8_max(diag, f_curr));
        let e_in = carry
            .e_val
            .saturating_add(consts.gap_extend)
            .max(carry.h_left.saturating_add(consts.gap_first))
            .max(0);
        let v_open = i16x8_max(consts.v_zero, i16x8_add_sat(v_curr, consts.v_gap_first));
        let e_vec = kogge_stone_e_scan_i16_wasm(
            v_open,
            e_in,
            consts.v_gap_ext,
            consts.v_2gap_ext,
            consts.v_4gap_ext,
            consts.v_zero,
        );

        let h_curr = i16x8_max(v_curr, e_vec);
        v128_store(h_ptr_c.add(1).cast::<v128>(), h_curr);
        carry.row_max_h = i16x8_max(carry.row_max_h, h_curr);

        let e_left = i16x8_replace_lane::<0>(
            i16x8_shuffle::<0, 0, 1, 2, 3, 4, 5, 6>(e_vec, e_vec),
            carry.e_val,
        );
        let h_left_v = i16x8_replace_lane::<0>(
            i16x8_shuffle::<0, 0, 1, 2, 3, 4, 5, 6>(h_curr, h_curr),
            carry.h_left,
        );
        let e_from_e = i16x8_add_sat(e_left, consts.v_gap_ext);
        let e_from_m = i16x8_add_sat(h_left_v, consts.v_gap_first);

        let best_gap = i16x8_max(f_curr, e_vec);
        let is_gap = i16x8_gt(best_gap, diag);
        let is_ins = i16x8_gt(e_vec, f_curr);
        let v_one = i16x8_splat(1);
        let pred = i16x8_add(
            v128_and(is_gap, v_one),
            v128_and(v128_and(is_gap, is_ins), v_one),
        );
        let is_stop = v128_andnot(
            i16x8_splat(i16::from(TRACE_PRED_STOP)),
            i16x8_gt(h_curr, consts.v_zero),
        );
        let ext_e = v128_andnot(i16x8_splat(4), i16x8_gt(e_from_m, e_from_e));
        let ext_f = v128_andnot(i16x8_splat(8), i16x8_gt(f_from_m, f_from_f));
        let trace_i16 = v128_or(v128_or(pred, is_stop), v128_or(ext_e, ext_f));
        let packed = u8x16_narrow_i16x8(trace_i16, consts.v_zero);
        let bytes = u64x2_extract_lane::<0>(packed).to_ne_bytes();
        core::ptr::copy_nonoverlapping(bytes.as_ptr(), t_ptr_col, 8);

        carry.e_val = i16x8_extract_lane::<7>(e_vec);
        carry.h_left = i16x8_extract_lane::<7>(h_curr);
        carry.prev_h_diag = next_prev_h_diag;
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
fn fill_local_sw_trace_i16_wasm<L: WasmLocalSwSubLoader>(
    q_len: usize,
    t_len: usize,
    init_gaps: (i16, i16),
    loader: &mut L,
    bufs: &mut LocalSwTraceBufs<'_>,
) -> JointLocalSwPeak {
    use core::arch::wasm32::{i16x8_gt, i16x8_splat, v128_any_true};

    let stride = t_len + 1;
    let trace_len = (q_len + 1) * stride;
    if bufs.trace.len() < trace_len {
        bufs.trace.resize(trace_len, TRACE_PRED_STOP);
    }
    bufs.trace[..stride].fill(TRACE_PRED_STOP);
    bufs.h_row.clear();
    bufs.h_row.resize(stride, 0);
    bufs.f_row.clear();
    bufs.f_row.resize(stride, 0);

    let simd_end = t_len & !7;
    let mut peak_score = 0i16;
    let mut peak = JointLocalSwPeak::default();

    // SAFETY: `h_row`/`f_row` have `stride` elements, `trace` has `>= (q_len + 1) * stride` bytes,
    // and `c + 8 <= simd_end <= t_len`.
    unsafe {
        let mut consts = WasmLocalSwTraceConsts::new_with_gaps(init_gaps.0, init_gaps.1);
        let v_zero = consts.v_zero;
        let mut v_peak = v_zero;

        for q_idx in 0..q_len {
            let (gap_first, gap_extend) = loader.prepare_row(q_idx, &mut consts);

            let row_start = (q_idx + 1) * stride;
            let row_trace = &mut bufs.trace[row_start..row_start + stride];
            row_trace[0] = TRACE_PRED_STOP;
            let t_row_ptr = row_trace.as_mut_ptr();

            let mut carry = WasmLocalSwTraceCarry {
                prev_h_diag: 0,
                e_val: 0,
                h_left: 0,
                row_max_h: v_zero,
            };
            let (h_ptr, f_ptr) = (bufs.h_row.as_mut_ptr(), bufs.f_row.as_mut_ptr());
            let mut c = 0usize;
            while c < simd_end {
                let v_sub = loader.load_sub_block8(c, &consts);
                step_wasm_local_sw_trace_block8(
                    v_sub,
                    h_ptr.add(c),
                    f_ptr.add(c + 1),
                    t_row_ptr.add(c + 1),
                    &mut carry,
                    &consts,
                );
                c += 8;
            }
            let mut row_tail_best = 0i16;
            if c < t_len {
                let mut tail = LocalSwTraceTailState {
                    c_start: c,
                    t_len,
                    gap_first,
                    gap_extend,
                    prev_h_diag: carry.prev_h_diag,
                    e_val: carry.e_val,
                    h_left: carry.h_left,
                    h_row: &mut bufs.h_row[..stride],
                    f_row: &mut bufs.f_row[..stride],
                };
                step_local_sw_trace_i16_scalar_tail(
                    &mut tail,
                    row_trace,
                    &mut row_tail_best,
                    |i| loader.sub_scalar(i),
                );
            }
            if row_tail_best > peak_score || v128_any_true(i16x8_gt(carry.row_max_h, v_peak)) {
                update_peak_from_row_i16(
                    &bufs.h_row[1..=t_len],
                    q_idx + 1,
                    &mut peak_score,
                    &mut peak,
                );
                v_peak = i16x8_splat(peak_score);
            }
        }
    }
    peak
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[expect(
    clippy::cast_possible_truncation,
    reason = "can_use_joint_local_sw_i16_simd verified gap_first >= -16384 and gap_extend >= -2048 fit in i16"
)]
fn fill_local_sw_joint_trace_i16_wasm(
    params: &JointLocalSwSimdParams<'_>,
    q_len: usize,
    t_len: usize,
    use_1d: bool,
    bufs: &mut LocalSwTraceBufs<'_>,
) -> JointLocalSwPeak {
    let (gap_first, gap_extend) = (params.gap_first as i16, params.gap_extend as i16);
    let t3_ptr = state3di_slice_as_u8(&params.target_3di[..t_len]).as_ptr();
    let t1_ptr = if use_1d {
        residue_slice_as_u8(&params.target_aa[..t_len]).as_ptr()
    } else {
        t3_ptr
    };
    let mut loader = WasmJointSubLoader {
        params,
        use_1d,
        t3_ptr,
        t1_ptr,
        gap_first,
        gap_extend,
        lut_3di: [0i8; 32],
        lut_1d: [0i8; 32],
    };
    fill_local_sw_trace_i16_wasm(q_len, t_len, (gap_first, gap_extend), &mut loader, bufs)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
fn fill_local_sw_1d_trace_i16_wasm(
    rows: &[PrecomputedSimdRowI16],
    target_aa: &[Residue],
    bufs: &mut LocalSwTraceBufs<'_>,
) -> JointLocalSwPeak {
    let q_len = rows.len();
    let t_len = target_aa.len();
    let first_gap_first = rows[0].gap_open.saturating_add(rows[0].gap_ext);
    let first_gap_ext = rows[0].gap_ext;
    let mut loader = WasmOneDSubLoader {
        rows,
        target_aa,
        t1_ptr: residue_slice_as_u8(&target_aa[..t_len]).as_ptr(),
        cur_gap_first: first_gap_first,
        cur_gap_ext: first_gap_ext,
        cur_row_idx: 0,
    };
    fill_local_sw_trace_i16_wasm(
        q_len,
        t_len,
        (first_gap_first, first_gap_ext),
        &mut loader,
        bufs,
    )
}

/// Attempts to fill the Local Smith-Waterman traceback matrix using cross-ISA 16-bit `i16` SIMD
/// (`AVX2` 16-lane, `aarch64 NEON` 8-lane, `wasm32 simd128` 8-lane;
/// `INV-JOINT-LOCAL-SW-SIMD-PARITY-1`), returning `None` when the scalar `i32` path is required.
#[must_use]
pub fn try_fill_local_sw_joint_trace_simd(
    params: &JointLocalSwSimdParams<'_>,
    h_row_i16: &mut Vec<i16>,
    f_row_i16: &mut Vec<i16>,
    trace_buf: &mut Vec<u8>,
) -> Option<JointLocalSwPeak> {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        let q_len = params.query_3di.len().min(usize::from(u16::MAX));
        let t_len = params.target_3di.len().min(usize::from(u16::MAX));
        if q_len == 0 || t_len < 16 {
            return None;
        }
        let use_1d =
            params.w_1d != 0 && params.query_aa.len() >= q_len && params.target_aa.len() >= t_len;
        if !can_use_joint_local_sw_i16_simd(q_len, t_len, use_1d, params) {
            return None;
        }
        Some(fill_local_sw_joint_trace_i16_avx2(
            params,
            q_len,
            t_len,
            use_1d,
            &mut LocalSwTraceBufs {
                h_row: h_row_i16,
                f_row: f_row_i16,
                trace: trace_buf,
            },
        ))
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        let q_len = params.query_3di.len().min(usize::from(u16::MAX));
        let t_len = params.target_3di.len().min(usize::from(u16::MAX));
        if q_len == 0 || t_len < 8 {
            return None;
        }
        let use_1d =
            params.w_1d != 0 && params.query_aa.len() >= q_len && params.target_aa.len() >= t_len;
        if !can_use_joint_local_sw_i16_simd(q_len, t_len, use_1d, params) {
            return None;
        }
        Some(fill_local_sw_joint_trace_i16_neon(
            params,
            q_len,
            t_len,
            use_1d,
            &mut LocalSwTraceBufs {
                h_row: h_row_i16,
                f_row: f_row_i16,
                trace: trace_buf,
            },
        ))
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let q_len = params.query_3di.len().min(usize::from(u16::MAX));
        let t_len = params.target_3di.len().min(usize::from(u16::MAX));
        if q_len == 0 || t_len < 8 {
            return None;
        }
        let use_1d =
            params.w_1d != 0 && params.query_aa.len() >= q_len && params.target_aa.len() >= t_len;
        if !can_use_joint_local_sw_i16_simd(q_len, t_len, use_1d, params) {
            return None;
        }
        Some(fill_local_sw_joint_trace_i16_wasm(
            params,
            q_len,
            t_len,
            use_1d,
            &mut LocalSwTraceBufs {
                h_row: h_row_i16,
                f_row: f_row_i16,
                trace: trace_buf,
            },
        ))
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        let _ = (params, h_row_i16, f_row_i16, trace_buf);
        None
    }
}

/// Verifies all closed-form `i64`/`u64` sign, Kogge-Stone (`gap_open <= 0` => `gap_first <= gap_ext`),
/// and non-saturation preconditions across **every** row of `rows` required for 16-bit `i16` SIMD
/// (`AVX2`, `aarch64 NEON`, `wasm32 simd128`) 1D Local Smith–Waterman traceback to match exact `i32`
/// scalar traceback byte-for-byte (`INV-JOINT-LOCAL-SW-SIMD-PARITY-1`).
#[inline]
#[must_use]
pub fn can_use_local_sw_1d_i16_trace_simd(
    rows: &[PrecomputedSimdRowI16],
    target_len: usize,
) -> bool {
    let q_len = rows.len();
    if q_len == 0
        || target_len < 8
        || q_len > usize::from(u16::MAX)
        || target_len > usize::from(u16::MAX)
    {
        return false;
    }
    let mut max_pos_sub = 0u64;
    for row in rows {
        if row.gap_open > 0 || row.gap_ext > 0 {
            return false;
        }
        let gap_first = i64::from(row.gap_open) + i64::from(row.gap_ext);
        if !(-16_384..0).contains(&gap_first) || i64::from(row.gap_ext) < -2_048 {
            return false;
        }
        for &v in &row.lut_lo {
            if v > 0 {
                max_pos_sub = max_pos_sub.max(u64::from(v.cast_unsigned()));
            }
        }
        for &v in &row.lut_hi[..10] {
            if v > 0 {
                max_pos_sub = max_pos_sub.max(u64::from(v.cast_unsigned()));
            }
        }
    }
    let min_dim = (q_len.min(target_len)) as u64;
    min_dim
        .checked_mul(max_pos_sub)
        .is_some_and(|bound| i16::try_from(bound).is_ok())
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
fn fill_local_sw_1d_trace_i16_avx2(
    rows: &[PrecomputedSimdRowI16],
    target_aa: &[Residue],
    bufs: &mut LocalSwTraceBufs<'_>,
) -> JointLocalSwPeak {
    let q_len = rows.len();
    let t_len = target_aa.len();
    let first_gap_first = rows[0].gap_open.saturating_add(rows[0].gap_ext);
    let first_gap_ext = rows[0].gap_ext;
    let mut loader = Avx2OneDSubLoader {
        rows,
        cur_row: &rows[0],
        target_aa,
        t1_ptr: residue_slice_as_u8(&target_aa[..t_len]).as_ptr(),
        cur_gap_first: first_gap_first,
        cur_gap_ext: first_gap_ext,
    };
    fill_local_sw_trace_i16_avx2(
        q_len,
        t_len,
        (first_gap_first, first_gap_ext),
        &mut loader,
        bufs,
    )
}

/// Attempts to fill the 1D (BLOSUM62 or variable-gap PSSM) Local Smith–Waterman traceback matrix
/// using cross-ISA 16-bit `i16` SIMD (`AVX2` 16-lane, `aarch64 NEON` 8-lane, `wasm32 simd128`
/// 8-lane) with per-row gap loading (`INV-JOINT-LOCAL-SW-SIMD-PARITY-1`), returning `None` when
/// exact `i32` scalar fallback is required.
#[must_use]
pub fn try_fill_local_sw_1d_trace_simd(
    rows: &[PrecomputedSimdRowI16],
    target_aa: &[Residue],
    h_row_i16: &mut Vec<i16>,
    f_row_i16: &mut Vec<i16>,
    trace_buf: &mut Vec<u8>,
) -> Option<JointLocalSwPeak> {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        if target_aa.len() < 16 || !can_use_local_sw_1d_i16_trace_simd(rows, target_aa.len()) {
            return None;
        }
        Some(fill_local_sw_1d_trace_i16_avx2(
            rows,
            target_aa,
            &mut LocalSwTraceBufs {
                h_row: h_row_i16,
                f_row: f_row_i16,
                trace: trace_buf,
            },
        ))
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if !can_use_local_sw_1d_i16_trace_simd(rows, target_aa.len()) {
            return None;
        }
        Some(fill_local_sw_1d_trace_i16_neon(
            rows,
            target_aa,
            &mut LocalSwTraceBufs {
                h_row: h_row_i16,
                f_row: f_row_i16,
                trace: trace_buf,
            },
        ))
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if !can_use_local_sw_1d_i16_trace_simd(rows, target_aa.len()) {
            return None;
        }
        Some(fill_local_sw_1d_trace_i16_wasm(
            rows,
            target_aa,
            &mut LocalSwTraceBufs {
                h_row: h_row_i16,
                f_row: f_row_i16,
                trace: trace_buf,
            },
        ))
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        let _ = (rows, target_aa, h_row_i16, f_row_i16, trace_buf);
        None
    }
}
