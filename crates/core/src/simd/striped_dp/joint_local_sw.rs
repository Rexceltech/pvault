//! Cross-ISA SIMD (`AVX2` 16-lane `i16`, `aarch64 NEON` 8-lane `i16`, `wasm32 simd128` 8-lane `i16`,
//! exact `i32` fallback) Score-Only Local Smith-Waterman Joint `1D (BLOSUM62) + 3Di` Kernel
//! (`INV-JOINT-LOCAL-SW-SIMD-PARITY-1`).

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
use super::kogge_stone_e_scan_i16_avx2;
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
use super::kogge_stone_e_scan_i16_neon;
use super::{PrecomputedSimdRowI16, select_max_i32};
use crate::blosum::BLOSUM62_SCORES;
#[cfg(any(
    all(target_arch = "x86_64", target_feature = "avx2"),
    all(target_arch = "aarch64", target_feature = "neon")
))]
use crate::simd::{residue_slice_as_u8, state3di_slice_as_u8};
use crate::types::{Residue, State3Di};

/// Cohesive parameter bundle for score-only Local Smith-Waterman joint `1D + 3Di` evaluation
/// (`INV-JOINT-LOCAL-SW-SIMD-PARITY-1`).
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

    let w3 = i64::from(params.w_3di);
    let min_3di_scaled = w3 * i64::from(min_3di);
    let max_3di_scaled = w3 * i64::from(max_3di);
    if min_3di_scaled < i64::from(i8::MIN) || max_3di_scaled > i64::from(i8::MAX) {
        return false;
    }

    let mut max_pos_cell = max_3di_scaled.max(0).cast_unsigned();
    if use_1d {
        let w1 = i64::from(params.w_1d);
        let min_1d_scaled = w1 * -4;
        let max_1d_scaled = w1 * 11;
        if min_1d_scaled < i64::from(i8::MIN) || max_1d_scaled > i64::from(i8::MAX) {
            return false;
        }
        max_pos_cell = max_pos_cell.saturating_add(max_1d_scaled.max(0).cast_unsigned());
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
    for (idx, slot) in s3_lut.iter_mut().enumerate() {
        *slot = i32::from(row_3di[idx]).saturating_mul(params.w_3di);
    }
    let mut s1_lut = [0i32; Residue::COUNT];
    if cfg.use_1d {
        let row_1d = &BLOSUM62_SCORES[params.query_aa[q_idx].as_usize()];
        for (idx, slot) in s1_lut.iter_mut().enumerate() {
            *slot = i32::from(row_1d[idx]).saturating_mul(params.w_1d);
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
    reason = "can_use_joint_local_sw_i16_simd already verified every scaled entry fits in i8"
)]
fn build_row_luts_i8(
    q_3di: State3Di,
    q_aa: Option<Residue>,
    w_1d: i32,
    w_3di: i32,
    scores_3di: &[[i8; 21]; 21],
) -> ([i8; 32], [i8; 32]) {
    let mut lut_3di = [0i8; 32];
    let row_3 = &scores_3di[q_3di.as_usize()];
    for (idx, &v) in row_3.iter().enumerate() {
        lut_3di[idx] = (i32::from(v) * w_3di) as i8;
    }
    let mut lut_1d = [0i8; 32];
    if let Some(aa) = q_aa {
        let row_1 = &BLOSUM62_SCORES[aa.as_usize()];
        for (idx, &v) in row_1.iter().enumerate() {
            lut_1d[idx] = (i32::from(v) * w_1d) as i8;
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
        let zero128 = _mm_set1_epi8(0);
        Self {
            lut3_lo: zero128,
            lut3_hi: zero128,
            lut1_lo: zero128,
            lut1_hi: zero128,
            v16: _mm_set1_epi8(16),
            v_gap_first: _mm256_set1_epi16(gap_first),
            v_gap_ext: _mm256_set1_epi16(gap_extend),
            v_2gap_ext: _mm256_set1_epi16(gap_extend * 2),
            v_4gap_ext: _mm256_set1_epi16(gap_extend * 4),
            v_8gap_ext: _mm256_set1_epi16(gap_extend * 8),
            v_zero: _mm256_setzero_si256(),
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    #[expect(
        clippy::cast_ptr_alignment,
        reason = "_mm_loadu_si128 supports arbitrary unaligned byte addresses"
    )]
    unsafe fn load_row_luts(&mut self, lut_3di: &[i8; 32], lut_1d: &[i8; 32]) {
        use core::arch::x86_64::{__m128i, _mm_loadu_si128};
        // SAFETY: `lut_3di` and `lut_1d` are 32-byte arrays and `target_feature = "avx2"` is enabled.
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
#[target_feature(enable = "avx2")]
#[inline]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "_mm256_storeu_si256 supports arbitrary unaligned byte addresses"
)]
unsafe fn horizontal_max_i16_avx2(v_max_h: core::arch::x86_64::__m256i, seed: i16) -> i32 {
    use core::arch::x86_64::{__m256i, _mm256_storeu_si256};
    let mut lanes = [0i16; 16];
    // SAFETY: `lanes` is a 32-byte mutable `[i16; 16]` array and `target_feature = "avx2"` is enabled.
    unsafe {
        _mm256_storeu_si256(lanes.as_mut_ptr().cast::<__m256i>(), v_max_h);
    }
    let mut best = seed;
    for lane in lanes {
        if lane > best {
            best = lane;
        }
    }
    i32::from(best)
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
            let (lut_3di, lut_1d) = build_row_luts_i8(
                params.query_3di[q_idx],
                use_1d.then(|| params.query_aa[q_idx]),
                params.w_1d,
                params.w_3di,
                params.scores_3di,
            );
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
        horizontal_max_i16_avx2(carry.max_h, scalar_best)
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
            let (lut_3di, lut_1d) = build_row_luts_i8(
                params.query_3di[q_idx],
                use_1d.then(|| params.query_aa[q_idx]),
                params.w_1d,
                params.w_3di,
                params.scores_3di,
            );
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
        i16x8_add_sat, i16x8_extract_lane, i16x8_max, i16x8_replace_lane, i16x8_shuffle, v128,
        v128_load, v128_store,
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
        let a = i16x8_replace_lane::<0>(
            i16x8_shuffle::<0, 0, 1, 2, 3, 4, 5, 6>(v_open, v_open),
            e_in,
        );
        let a_ext = i16x8_add_sat(a, consts.v_gap_ext);
        let s1 = i16x8_max(
            a,
            i16x8_shuffle::<0, 8, 9, 10, 11, 12, 13, 14>(consts.v_zero, a_ext),
        );
        let s1_ext2 = i16x8_add_sat(s1, consts.v_2gap_ext);
        let s2 = i16x8_max(
            s1,
            i16x8_shuffle::<0, 1, 8, 9, 10, 11, 12, 13>(consts.v_zero, s1_ext2),
        );
        let s2_ext4 = i16x8_add_sat(s2, consts.v_4gap_ext);
        let e_vec = i16x8_max(
            s2,
            i16x8_shuffle::<0, 1, 2, 3, 8, 9, 10, 11>(consts.v_zero, s2_ext4),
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
        let (lut_3di, lut_1d) = build_row_luts_i8(
            params.query_3di[q_idx],
            use_1d.then(|| params.query_aa[q_idx]),
            params.w_1d,
            params.w_3di,
            params.scores_3di,
        );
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
#[target_feature(enable = "avx2")]
#[inline]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "_mm_loadu_si128, _mm256_loadu_si256, and _mm256_storeu_si256 support arbitrary unaligned byte addresses"
)]
unsafe fn step_avx2_local_sw_trace_block16(
    ptrs: Avx2TargetPtrs,
    h_ptr_col: *mut i16,
    f_ptr_col: *mut i16,
    t_ptr_col: *mut u8,
    carry: &mut Avx2LocalSwTraceCarry,
    consts: &Avx2LocalSwRowConsts,
) {
    use core::arch::x86_64::{
        __m128i, __m256i, _mm_blendv_epi8, _mm_loadu_si128, _mm_shuffle_epi8, _mm_sub_epi8,
        _mm256_adds_epi16, _mm256_alignr_epi8, _mm256_cvtepi8_epi16, _mm256_loadu_si256,
        _mm256_max_epi16, _mm256_permute2x128_si256, _mm256_storeu_si256,
    };

    // SAFETY: Caller guarantees `target_feature = "avx2"`, `t3_ptr`/`t1_ptr` have >= 16 readable
    // bytes, `h_ptr_col`/`f_ptr_col` have >= 16 writable `i16` lanes, and `t_ptr_col` has >= 16 writable bytes.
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

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
fn step_local_sw_trace_i16_scalar_tail(
    st: &mut LocalSwTailState<'_>,
    row_trace: &mut [u8],
    row_best_tail: &mut i16,
) {
    for c_idx in st.c_start..st.t_len {
        let col = c_idx + 1;
        let mut sub = i16::from(st.lut_3di[st.target_3di[c_idx].as_usize()]);
        if st.use_1d {
            sub = sub.saturating_add(i16::from(st.lut_1d[st.target_aa[c_idx].as_usize()]));
        }
        let h_up = st.h_row[col];
        let f_from_f = st.f_row[col].saturating_add(st.gap_extend);
        let f_from_m = h_up.saturating_add(st.gap_first);
        let ext_f = f_from_f >= f_from_m;
        let f_curr = f_from_f.max(f_from_m).max(0);
        st.f_row[col] = f_curr;

        let e_from_e = st.e_val.saturating_add(st.gap_extend);
        let e_from_m = st.h_left.saturating_add(st.gap_first);
        let ext_e = e_from_e >= e_from_m;
        let e_curr = e_from_e.max(e_from_m).max(0);
        st.e_val = e_curr;

        let diag = st.prev_h_diag.saturating_add(sub);
        st.prev_h_diag = h_up;

        let best_gap = f_curr.max(e_curr);
        let h_curr = diag.max(best_gap).max(0);
        st.h_row[col] = h_curr;
        st.h_left = h_curr;
        if h_curr > *row_best_tail {
            *row_best_tail = h_curr;
        }
        let is_gap = u8::from(diag < best_gap);
        let is_ins = u8::from(f_curr < e_curr);
        let pred = is_gap + (is_gap & is_ins);
        let stop_mask = u8::from(h_curr <= 0) * 3;
        row_trace[col] = pred | stop_mask | (u8::from(ext_e) << 2) | (u8::from(ext_f) << 3);
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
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
#[expect(
    clippy::cast_possible_truncation,
    reason = "can_use_joint_local_sw_i16_simd verified gap_first >= -16384 and gap_extend >= -2048 fit in i16, and _mm256_extract_epi16 returns a 16-bit lane"
)]
fn fill_local_sw_joint_trace_i16_avx2(
    params: &JointLocalSwSimdParams<'_>,
    q_len: usize,
    t_len: usize,
    use_1d: bool,
    h_row_buf: &mut Vec<i16>,
    f_row_buf: &mut Vec<i16>,
    trace_buf: &mut Vec<u8>,
) -> JointLocalSwPeak {
    use core::arch::x86_64::{
        _mm256_cmpgt_epi16, _mm256_extract_epi16, _mm256_movemask_epi8, _mm256_set1_epi16,
    };

    let stride = t_len + 1;
    let trace_len = (q_len + 1) * stride;
    if trace_buf.len() < trace_len {
        trace_buf.resize(trace_len, 3);
    }
    trace_buf[..stride].fill(3);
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
    let mut peak_score = 0i16;
    let mut peak = JointLocalSwPeak::default();

    // SAFETY: `target_feature = "avx2"` is enabled; `h_row_buf`/`f_row_buf` have `stride` elements,
    // `trace_buf` has `>= (q_len + 1) * stride` bytes, and `c + 16 <= simd_end <= t_len`.
    unsafe {
        let mut consts = Avx2LocalSwRowConsts::new_with_gaps(gap_first, gap_extend);
        let v_zero = consts.v_zero;
        let mut v_peak = v_zero;

        for q_idx in 0..q_len {
            let row_start = (q_idx + 1) * stride;
            let row_trace = &mut trace_buf[row_start..row_start + stride];
            row_trace[0] = 3;
            let t_row_ptr = row_trace.as_mut_ptr();
            let (lut_3di, lut_1d) = build_row_luts_i8(
                params.query_3di[q_idx],
                use_1d.then(|| params.query_aa[q_idx]),
                params.w_1d,
                params.w_3di,
                params.scores_3di,
            );
            consts.load_row_luts(&lut_3di, &lut_1d);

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
                let ptrs = Avx2TargetPtrs {
                    t3_ptr: t3_ptr.add(c),
                    t1_ptr: t1_ptr.add(c),
                    use_1d,
                };
                step_avx2_local_sw_trace_block16(
                    ptrs,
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
                let mut tail = LocalSwTailState {
                    c_start: c,
                    t_len,
                    use_1d,
                    gap_first,
                    gap_extend,
                    prev_h_diag: _mm256_extract_epi16::<15>(carry.prev_h_up) as i16,
                    e_val: _mm256_extract_epi16::<15>(carry.last_e_vec) as i16,
                    h_left: _mm256_extract_epi16::<15>(carry.last_h_vec) as i16,
                    lut_3di: &lut_3di,
                    lut_1d: &lut_1d,
                    target_3di: params.target_3di,
                    target_aa: params.target_aa,
                    h_row: &mut h_row_buf[..stride],
                    f_row: &mut f_row_buf[..stride],
                };
                step_local_sw_trace_i16_scalar_tail(&mut tail, row_trace, &mut row_tail_best);
            }
            if row_tail_best > peak_score
                || _mm256_movemask_epi8(_mm256_cmpgt_epi16(carry.row_max_h, v_peak)) != 0
            {
                update_peak_from_row_i16(
                    &h_row_buf[1..=t_len],
                    q_idx + 1,
                    &mut peak_score,
                    &mut peak,
                );
                v_peak = _mm256_set1_epi16(peak_score);
            }
        }
    }
    peak
}

/// Attempts to fill the Local Smith-Waterman traceback matrix using `AVX2` 16-lane `i16` SIMD
/// (`INV-JOINT-LOCAL-SW-SIMD-PARITY-1`), returning `None` when the scalar `i32` path is required.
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
            params, q_len, t_len, use_1d, h_row_i16, f_row_i16, trace_buf,
        ))
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        let _ = (params, h_row_i16, f_row_i16, trace_buf);
        None
    }
}

/// Verifies all closed-form `i64`/`u64` sign, Kogge-Stone (`gap_open <= 0` => `gap_first <= gap_ext`),
/// and non-saturation preconditions across **every** row of `rows` required for 16-lane `i16` AVX2
/// 1D Local Smith–Waterman traceback to match exact `i32` scalar traceback byte-for-byte
/// (`INV-JOINT-LOCAL-SW-SIMD-PARITY-1`).
#[inline]
#[must_use]
pub fn can_use_local_sw_1d_i16_trace_simd(
    rows: &[PrecomputedSimdRowI16],
    target_len: usize,
) -> bool {
    let q_len = rows.len();
    if q_len == 0
        || target_len < 16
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
#[target_feature(enable = "avx2")]
#[inline]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "_mm_loadu_si128, _mm256_loadu_si256, and _mm256_storeu_si256 support arbitrary unaligned byte addresses"
)]
unsafe fn step_avx2_local_sw_1d_trace_block16(
    t1_ptr: *const u8,
    h_ptr_col: *mut i16,
    f_ptr_col: *mut i16,
    t_ptr_col: *mut u8,
    carry: &mut Avx2LocalSwTraceCarry,
    consts: &Avx2LocalSwRowConsts,
) {
    use core::arch::x86_64::{
        __m128i, __m256i, _mm_blendv_epi8, _mm_loadu_si128, _mm_shuffle_epi8, _mm_sub_epi8,
        _mm256_adds_epi16, _mm256_alignr_epi8, _mm256_cvtepi8_epi16, _mm256_loadu_si256,
        _mm256_max_epi16, _mm256_permute2x128_si256, _mm256_storeu_si256,
    };

    // SAFETY: Caller guarantees `target_feature = "avx2"`, `t1_ptr` has >= 16 readable bytes,
    // `h_ptr_col`/`f_ptr_col` have >= 16 writable `i16` lanes, and `t_ptr_col` has >= 16 writable bytes.
    unsafe {
        let h_up = _mm256_loadu_si256(h_ptr_col.cast::<__m256i>());
        let h_diag = _mm256_alignr_epi8::<14>(
            h_up,
            _mm256_permute2x128_si256::<0x21>(carry.prev_h_up, h_up),
        );
        carry.prev_h_up = h_up;

        let t1_bytes = _mm_loadu_si128(t1_ptr.cast::<__m128i>());
        let idx1_hi = _mm_sub_epi8(t1_bytes, consts.v16);
        let s1_i8 = _mm_blendv_epi8(
            _mm_shuffle_epi8(consts.lut1_hi, idx1_hi),
            _mm_shuffle_epi8(consts.lut1_lo, t1_bytes),
            idx1_hi,
        );
        let v_sub = _mm256_cvtepi8_epi16(s1_i8);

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

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
struct LocalSw1dTailState<'a> {
    c_start: usize,
    t_len: usize,
    gap_first: i16,
    gap_extend: i16,
    prev_h_diag: i16,
    e_val: i16,
    h_left: i16,
    row: &'a PrecomputedSimdRowI16,
    target_aa: &'a [Residue],
    h_row: &'a mut [i16],
    f_row: &'a mut [i16],
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
fn step_local_sw_1d_trace_i16_scalar_tail(
    st: &mut LocalSw1dTailState<'_>,
    row_trace: &mut [u8],
    row_best_tail: &mut i16,
) {
    for c_idx in st.c_start..st.t_len {
        let col = c_idx + 1;
        let sub = i16::from(st.row.sub_score_i8(st.target_aa[c_idx].as_usize()));
        let h_up = st.h_row[col];
        let f_from_f = st.f_row[col].saturating_add(st.gap_extend);
        let f_from_m = h_up.saturating_add(st.gap_first);
        let ext_f = f_from_f >= f_from_m;
        let f_curr = f_from_f.max(f_from_m).max(0);
        st.f_row[col] = f_curr;

        let e_from_e = st.e_val.saturating_add(st.gap_extend);
        let e_from_m = st.h_left.saturating_add(st.gap_first);
        let ext_e = e_from_e >= e_from_m;
        let e_curr = e_from_e.max(e_from_m).max(0);
        st.e_val = e_curr;

        let diag = st.prev_h_diag.saturating_add(sub);
        st.prev_h_diag = h_up;

        let best_gap = f_curr.max(e_curr);
        let h_curr = diag.max(best_gap).max(0);
        st.h_row[col] = h_curr;
        st.h_left = h_curr;
        if h_curr > *row_best_tail {
            *row_best_tail = h_curr;
        }
        let is_gap = u8::from(diag < best_gap);
        let is_ins = u8::from(f_curr < e_curr);
        let pred = is_gap + (is_gap & is_ins);
        let stop_mask = u8::from(h_curr <= 0) * 3;
        row_trace[col] = pred | stop_mask | (u8::from(ext_e) << 2) | (u8::from(ext_f) << 3);
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "_mm_loadu_si128 supports arbitrary unaligned byte addresses"
)]
#[expect(
    clippy::cast_possible_truncation,
    reason = "can_use_local_sw_1d_i16_trace_simd verified gap_first >= -16384 and gap_ext >= -2048 fit in i16, and _mm256_extract_epi16 returns a 16-bit lane"
)]
fn fill_local_sw_1d_trace_i16_avx2(
    rows: &[PrecomputedSimdRowI16],
    target_aa: &[Residue],
    h_row_buf: &mut Vec<i16>,
    f_row_buf: &mut Vec<i16>,
    trace_buf: &mut Vec<u8>,
) -> JointLocalSwPeak {
    use core::arch::x86_64::{
        __m128i, _mm_loadu_si128, _mm256_cmpgt_epi16, _mm256_extract_epi16, _mm256_movemask_epi8,
        _mm256_set1_epi16,
    };

    let q_len = rows.len();
    let t_len = target_aa.len();
    let stride = t_len + 1;
    let trace_len = (q_len + 1) * stride;
    if trace_buf.len() < trace_len {
        trace_buf.resize(trace_len, 3);
    }
    trace_buf[..stride].fill(3);
    h_row_buf.clear();
    h_row_buf.resize(stride, 0);
    f_row_buf.clear();
    f_row_buf.resize(stride, 0);

    let simd_end = t_len & !15;
    let t1_ptr = residue_slice_as_u8(&target_aa[..t_len]).as_ptr();
    let mut peak_score = 0i16;
    let mut peak = JointLocalSwPeak::default();

    let first_gap_first = rows[0].gap_open.saturating_add(rows[0].gap_ext);
    let first_gap_ext = rows[0].gap_ext;

    // SAFETY: `target_feature = "avx2"` is enabled; `h_row_buf`/`f_row_buf` have `stride` elements,
    // `trace_buf` has `>= (q_len + 1) * stride` bytes, and `c + 16 <= simd_end <= t_len`.
    unsafe {
        let mut cur_gap_first = first_gap_first;
        let mut cur_gap_ext = first_gap_ext;
        let mut consts = Avx2LocalSwRowConsts::new_with_gaps(cur_gap_first, cur_gap_ext);
        let v_zero = consts.v_zero;
        let mut v_peak = v_zero;

        for (q_idx, row) in rows.iter().enumerate() {
            let gap_first = row.gap_open.saturating_add(row.gap_ext);
            let gap_ext = row.gap_ext;
            if gap_first != cur_gap_first || gap_ext != cur_gap_ext {
                cur_gap_first = gap_first;
                cur_gap_ext = gap_ext;
                consts.v_gap_first = _mm256_set1_epi16(gap_first);
                consts.v_gap_ext = _mm256_set1_epi16(gap_ext);
                consts.v_2gap_ext = _mm256_set1_epi16(gap_ext.saturating_mul(2));
                consts.v_4gap_ext = _mm256_set1_epi16(gap_ext.saturating_mul(4));
                consts.v_8gap_ext = _mm256_set1_epi16(gap_ext.saturating_mul(8));
            }
            consts.lut1_lo = _mm_loadu_si128(row.lut_lo.as_ptr().cast::<__m128i>());
            consts.lut1_hi = _mm_loadu_si128(row.lut_hi.as_ptr().cast::<__m128i>());

            let row_start = (q_idx + 1) * stride;
            let row_trace = &mut trace_buf[row_start..row_start + stride];
            row_trace[0] = 3;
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
                step_avx2_local_sw_1d_trace_block16(
                    t1_ptr.add(c),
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
                let mut tail = LocalSw1dTailState {
                    c_start: c,
                    t_len,
                    gap_first,
                    gap_extend: gap_ext,
                    prev_h_diag: _mm256_extract_epi16::<15>(carry.prev_h_up) as i16,
                    e_val: _mm256_extract_epi16::<15>(carry.last_e_vec) as i16,
                    h_left: _mm256_extract_epi16::<15>(carry.last_h_vec) as i16,
                    row,
                    target_aa,
                    h_row: &mut h_row_buf[..stride],
                    f_row: &mut f_row_buf[..stride],
                };
                step_local_sw_1d_trace_i16_scalar_tail(&mut tail, row_trace, &mut row_tail_best);
            }
            if row_tail_best > peak_score
                || _mm256_movemask_epi8(_mm256_cmpgt_epi16(carry.row_max_h, v_peak)) != 0
            {
                update_peak_from_row_i16(
                    &h_row_buf[1..=t_len],
                    q_idx + 1,
                    &mut peak_score,
                    &mut peak,
                );
                v_peak = _mm256_set1_epi16(peak_score);
            }
        }
    }
    peak
}

/// Attempts to fill the 1D (BLOSUM62 or variable-gap PSSM) Local Smith–Waterman traceback matrix
/// using `AVX2` 16-lane `i16` SIMD with per-row gap loading (`INV-JOINT-LOCAL-SW-SIMD-PARITY-1`),
/// returning `None` when exact `i32` scalar fallback is required.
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
        if !can_use_local_sw_1d_i16_trace_simd(rows, target_aa.len()) {
            return None;
        }
        Some(fill_local_sw_1d_trace_i16_avx2(
            rows, target_aa, h_row_i16, f_row_i16, trace_buf,
        ))
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        let _ = (rows, target_aa, h_row_i16, f_row_i16, trace_buf);
        None
    }
}
