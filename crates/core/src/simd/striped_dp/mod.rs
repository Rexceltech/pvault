//! Cross-ISA Farrar striped 16-lane `i8` / 8-lane `i16` Smith-Waterman & 3Di Gotoh kernels.

use super::Residue;
#[cfg(any(
    all(target_arch = "x86_64", target_feature = "avx2"),
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
use super::residue_slice_as_u8;

/// Branchlessly selects `max(a, b)` using `core::hint::select_unpredictable` (`cmovge` on `x86_64`),
/// eliminating data-dependent branch mispredictions in inner Gotoh dynamic programming loops
/// (`INV-DP-BRANCHLESS-MAX-1`).
#[inline]
#[must_use]
pub fn select_max_i32(a: i32, b: i32) -> i32 {
    core::hint::select_unpredictable(a >= b, a, b)
}

/// Cohesive row parameters for a 32-bit `i32` score-only uniform-gap Gotoh dynamic programming sweep
/// (`INV-DP-TROPICAL-SCAN-SIMD-1`).
#[derive(Copy, Clone, Debug)]
pub struct ScoreOnlySimdRowParams<'a> {
    pub scores_q: &'a [i8; Residue::COUNT],
    pub q_bias: i8,
    pub gap_open: i32,
    pub gap_ext: i32,
    pub e_open: i32,
    pub e_ext: i32,
    pub neg_inf: i32,
}

/// Mutable row state and carry scalars for a 32-bit `i32` score-only uniform-gap Gotoh DP sweep
/// (`INV-DP-TROPICAL-SCAN-SIMD-1`).
#[derive(Debug)]
pub struct ScoreOnlySimdRowState<'a> {
    pub prev_h_diag: i32,
    pub e_val: i32,
    pub h_left: i32,
    pub h_row: &'a mut [i32],
    pub f_row: &'a mut [i32],
}

/// Branchless scalar reference implementation for evaluating the `0..centroid_inner.len()` main
/// columns (`1..=centroid_inner.len()` in `h_row` and `f_row`) of a score-only uniform-gap Gotoh DP row.
#[inline]
pub fn step_score_only_row_uniform_scalar(
    centroid_inner: &[Residue],
    params: ScoreOnlySimdRowParams<'_>,
    state: &mut ScoreOnlySimdRowState<'_>,
) {
    let inner_len = centroid_inner
        .len()
        .min(state.h_row.len().saturating_sub(1))
        .min(state.f_row.len().saturating_sub(1));
    if inner_len == 0 {
        return;
    }
    let q_bias_i32 = i32::from(params.q_bias);
    let f_first = params.gap_open.saturating_add(params.gap_ext);
    let e_first = params.e_open.saturating_add(params.e_ext);
    let mut prev_h_diag = state.prev_h_diag;
    let mut e_val = state.e_val;
    let mut h_left = state.h_left;

    for ((&c_res, h_slot), f_slot) in centroid_inner[..inner_len]
        .iter()
        .zip(&mut state.h_row[1..=inner_len])
        .zip(&mut state.f_row[1..=inner_len])
    {
        let sub_score = i32::from(params.scores_q[c_res.as_usize()]) + q_bias_i32;
        let h_up = *h_slot;
        let f_curr = select_max_i32(*f_slot + params.gap_ext, h_up + f_first);
        *f_slot = f_curr;

        let e_curr = select_max_i32(e_val + params.e_ext, h_left + e_first);
        e_val = e_curr;

        let diag = prev_h_diag + sub_score;
        prev_h_diag = h_up;

        let v_curr = select_max_i32(diag, f_curr);
        let h_curr = select_max_i32(v_curr, e_curr);
        *h_slot = h_curr;
        h_left = h_curr;
    }

    state.prev_h_diag = prev_h_diag;
    state.e_val = e_val;
    state.h_left = h_left;
}

#[cfg(any(
    all(target_arch = "x86_64", target_feature = "avx2"),
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
impl ScoreOnlySimdRowState<'_> {
    #[inline]
    fn step_scalar_tail(
        &mut self,
        c: usize,
        inner_len: usize,
        centroid_inner: &[Residue],
        params: ScoreOnlySimdRowParams<'_>,
    ) {
        if c < inner_len {
            let mut tail_state = ScoreOnlySimdRowState {
                prev_h_diag: self.prev_h_diag,
                e_val: self.e_val,
                h_left: self.h_left,
                h_row: &mut self.h_row[c..=inner_len],
                f_row: &mut self.f_row[c..=inner_len],
            };
            step_score_only_row_uniform_scalar(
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

/// Evaluates the `0..centroid_inner.len()` main columns of a score-only uniform-gap Gotoh DP row
/// using `x86_64` `AVX2` (8-lane `i32` + 3-step Kogge-Stone tropical prefix scan), `aarch64` `NEON`
/// (4-lane `i32` + 2-step Kogge-Stone prefix scan), `wasm32` `simd128` (4-lane `i32` + 2-step
/// Kogge-Stone prefix scan), or [`step_score_only_row_uniform_scalar`] (`INV-DP-TROPICAL-SCAN-SIMD-1`).
#[inline]
pub fn step_score_only_row_uniform_simd(
    centroid_inner: &[Residue],
    params: ScoreOnlySimdRowParams<'_>,
    state: &mut ScoreOnlySimdRowState<'_>,
) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        step_score_only_row_uniform_avx2(centroid_inner, params, state);
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        step_score_only_row_uniform_neon(centroid_inner, params, state);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        step_score_only_row_uniform_wasm_simd128(centroid_inner, params, state);
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        step_score_only_row_uniform_scalar(centroid_inner, params, state);
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn kogge_stone_e_scan_avx2(
    v_open: core::arch::x86_64::__m256i,
    v_e_prev: core::arch::x86_64::__m256i,
    v_e_ext: core::arch::x86_64::__m256i,
    v_2e_ext: core::arch::x86_64::__m256i,
    v_4e_ext: core::arch::x86_64::__m256i,
    v_neg_inf: core::arch::x86_64::__m256i,
) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::{
        _mm256_add_epi32, _mm256_alignr_epi8, _mm256_max_epi32, _mm256_permute2x128_si256,
    };
    let a = _mm256_alignr_epi8::<12>(v_open, _mm256_permute2x128_si256::<0x21>(v_e_prev, v_open));
    let a_ext = _mm256_add_epi32(a, v_e_ext);
    let t1 = _mm256_alignr_epi8::<12>(a_ext, _mm256_permute2x128_si256::<0x21>(v_neg_inf, a_ext));
    let s1 = _mm256_max_epi32(a, t1);
    let s1_ext2 = _mm256_add_epi32(s1, v_2e_ext);
    let t2 = _mm256_alignr_epi8::<8>(
        s1_ext2,
        _mm256_permute2x128_si256::<0x21>(v_neg_inf, s1_ext2),
    );
    let s2 = _mm256_max_epi32(s1, t2);
    let s2_ext4 = _mm256_add_epi32(s2, v_4e_ext);
    let t4 = _mm256_permute2x128_si256::<0x20>(v_neg_inf, s2_ext4);
    _mm256_max_epi32(s2, t4)
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "_mm_loadu_si128, _mm256_loadu_si256, and _mm256_storeu_si256 support arbitrary unaligned byte addresses"
)]
pub(super) fn step_score_only_row_uniform_avx2(
    centroid_inner: &[Residue],
    params: ScoreOnlySimdRowParams<'_>,
    state: &mut ScoreOnlySimdRowState<'_>,
) {
    use core::arch::x86_64::{
        __m128i, __m256i, _mm_add_epi8, _mm_adds_epi8, _mm_and_si128, _mm_blendv_epi8,
        _mm_cmpeq_epi8, _mm_loadl_epi64, _mm_loadu_si128, _mm_movemask_epi8, _mm_set1_epi8,
        _mm_shuffle_epi8, _mm_srli_si128, _mm_sub_epi8, _mm256_add_epi32, _mm256_alignr_epi8,
        _mm256_cvtepi8_epi32, _mm256_extract_epi32, _mm256_loadu_si256, _mm256_max_epi32,
        _mm256_permute2x128_si256, _mm256_set1_epi32, _mm256_storeu_si256,
    };

    const _: () = assert!(Residue::COUNT == 26);

    let inner_len = centroid_inner
        .len()
        .min(state.h_row.len().saturating_sub(1))
        .min(state.f_row.len().saturating_sub(1));
    if inner_len == 0 {
        return;
    }

    let mut prev_h_diag = state.prev_h_diag;
    let mut e_val = state.e_val;
    let mut h_left = state.h_left;
    let mut c = 0usize;

    if inner_len >= 8 {
        let simd_end = inner_len & !7;
        let c_u8 = residue_slice_as_u8(&centroid_inner[..inner_len]);
        let c_ptr = c_u8.as_ptr();
        let h_ptr = state.h_row.as_mut_ptr();
        let f_ptr = state.f_row.as_mut_ptr();
        let scores_ptr = params.scores_q.as_ptr();

        // SAFETY: `target_feature = "avx2"` is enabled; `scores_q` has 26 bytes so offsets 0 and 10 are in-bounds.
        unsafe {
            let lut_lo_raw = _mm_loadu_si128(scores_ptr.cast::<__m128i>());
            let lut_hi_raw =
                _mm_srli_si128::<6>(_mm_loadu_si128(scores_ptr.add(10).cast::<__m128i>()));
            let v_bias8 = _mm_set1_epi8(params.q_bias);
            let lut_lo = _mm_add_epi8(lut_lo_raw, v_bias8);
            let lut_hi = _mm_add_epi8(lut_hi_raw, v_bias8);
            let no_overflow_lo = _mm_cmpeq_epi8(lut_lo, _mm_adds_epi8(lut_lo_raw, v_bias8));
            let no_overflow_hi = _mm_cmpeq_epi8(lut_hi, _mm_adds_epi8(lut_hi_raw, v_bias8));
            if _mm_movemask_epi8(_mm_and_si128(no_overflow_lo, no_overflow_hi)) == 0xFFFF {
                let f_first = params.gap_open.saturating_add(params.gap_ext);
                let e_first = params.e_open.saturating_add(params.e_ext);
                let v16 = _mm_set1_epi8(16);
                let v_gap_open = _mm256_set1_epi32(f_first);
                let v_gap_ext = _mm256_set1_epi32(params.gap_ext);
                let v_e_open = _mm256_set1_epi32(e_first);
                let v_e_ext = _mm256_set1_epi32(params.e_ext);
                let v_2e_ext = _mm256_set1_epi32(params.e_ext.saturating_mul(2));
                let v_4e_ext = _mm256_set1_epi32(params.e_ext.saturating_mul(4));
                let v_neg_inf = _mm256_set1_epi32(params.neg_inf);

                let e_in0 = select_max_i32(e_val + params.e_ext, h_left + e_first);
                let mut v_e_prev = _mm256_set1_epi32(e_in0);
                let mut v_prev_h_up = _mm256_set1_epi32(prev_h_diag);
                let mut last_e_vec = v_neg_inf;
                let mut last_h_curr = v_neg_inf;

                // SAFETY: `simd_end = inner_len & !7` and `c < simd_end` with step 8 guarantee `c + 8 <= inner_len`,
                // and `inner_len <= min(h_row.len() - 1, f_row.len() - 1)` guarantees that `c_ptr.add(c)` has at least
                // 8 readable bytes (`c..c+8`) and both `h_ptr` and `f_ptr` have at least `c + 9` initialized `i32`
                // elements (`0..=inner_len`), so unaligned 8-lane loads/stores at `h_ptr.add(c + 1)` and `f_ptr.add(c + 1)`
                // are strictly in-bounds.
                while c < simd_end {
                    let h_up = _mm256_loadu_si256(h_ptr.add(c + 1).cast::<__m256i>());
                    let h_diag = _mm256_alignr_epi8::<12>(
                        h_up,
                        _mm256_permute2x128_si256::<0x21>(v_prev_h_up, h_up),
                    );
                    v_prev_h_up = h_up;

                    let c_bytes = _mm_loadl_epi64(c_ptr.add(c).cast::<__m128i>());
                    let idx_hi = _mm_sub_epi8(c_bytes, v16);
                    let lo = _mm_shuffle_epi8(lut_lo, c_bytes);
                    let hi = _mm_shuffle_epi8(lut_hi, idx_hi);
                    let sub_i8 = _mm_blendv_epi8(hi, lo, idx_hi);
                    let v_sub = _mm256_cvtepi8_epi32(sub_i8);

                    let f_prev = _mm256_loadu_si256(f_ptr.add(c + 1).cast::<__m256i>());
                    let f_curr = _mm256_max_epi32(
                        _mm256_add_epi32(f_prev, v_gap_ext),
                        _mm256_add_epi32(h_up, v_gap_open),
                    );
                    _mm256_storeu_si256(f_ptr.add(c + 1).cast::<__m256i>(), f_curr);

                    let diag = _mm256_add_epi32(h_diag, v_sub);
                    let v_curr = _mm256_max_epi32(diag, f_curr);
                    let v_open = _mm256_add_epi32(v_curr, v_e_open);
                    let e_vec = kogge_stone_e_scan_avx2(
                        v_open, v_e_prev, v_e_ext, v_2e_ext, v_4e_ext, v_neg_inf,
                    );

                    let h_curr = _mm256_max_epi32(v_curr, e_vec);
                    _mm256_storeu_si256(h_ptr.add(c + 1).cast::<__m256i>(), h_curr);

                    v_e_prev = _mm256_max_epi32(
                        _mm256_add_epi32(e_vec, v_e_ext),
                        _mm256_add_epi32(h_curr, v_e_open),
                    );
                    last_e_vec = e_vec;
                    last_h_curr = h_curr;
                    c += 8;
                }

                prev_h_diag = _mm256_extract_epi32::<7>(v_prev_h_up);
                e_val = _mm256_extract_epi32::<7>(last_e_vec);
                h_left = _mm256_extract_epi32::<7>(last_h_curr);
            }
        }
    }

    state.prev_h_diag = prev_h_diag;
    state.e_val = e_val;
    state.h_left = h_left;
    state.step_scalar_tail(c, inner_len, centroid_inner, params);
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
pub(super) fn step_score_only_row_uniform_neon(
    centroid_inner: &[Residue],
    params: ScoreOnlySimdRowParams<'_>,
    state: &mut ScoreOnlySimdRowState<'_>,
) {
    use core::arch::aarch64::{
        vaddq_s32, vdupq_n_s32, vextq_s32, vgetq_lane_s32, vld1q_s32, vmaxq_s32, vsetq_lane_s32,
        vst1q_s32,
    };

    let inner_len = centroid_inner
        .len()
        .min(state.h_row.len().saturating_sub(1))
        .min(state.f_row.len().saturating_sub(1));
    if inner_len == 0 {
        return;
    }

    let q_bias_i32 = i32::from(params.q_bias);
    let mut sub_lut = [0i32; 32];
    for (slot, &s) in sub_lut.iter_mut().zip(params.scores_q) {
        *slot = i32::from(s) + q_bias_i32;
    }

    let mut prev_h_diag = state.prev_h_diag;
    let mut e_val = state.e_val;
    let mut h_left = state.h_left;
    let mut c = 0usize;

    if inner_len >= 4 {
        let f_first = params.gap_open.saturating_add(params.gap_ext);
        let e_first = params.e_open.saturating_add(params.e_ext);
        let h_ptr = state.h_row.as_mut_ptr();
        let f_ptr = state.f_row.as_mut_ptr();

        // SAFETY: `neon` is enabled on `aarch64`, and inside `while c + 4 <= inner_len` with
        // `inner_len <= min(h_row.len() - 1, f_row.len() - 1)`, `h_ptr` and `f_ptr` each have
        // at least `c + 5` initialized `i32` elements.
        unsafe {
            let v_gap_open = vdupq_n_s32(f_first);
            let v_gap_ext = vdupq_n_s32(params.gap_ext);
            let v_e_open = vdupq_n_s32(e_first);
            let v_e_ext = vdupq_n_s32(params.e_ext);
            let v_2e_ext = vdupq_n_s32(params.e_ext.saturating_mul(2));
            let v_neg_inf = vdupq_n_s32(params.neg_inf);

            while c + 4 <= inner_len {
                let sub_arr = [
                    sub_lut[centroid_inner[c].as_usize()],
                    sub_lut[centroid_inner[c + 1].as_usize()],
                    sub_lut[centroid_inner[c + 2].as_usize()],
                    sub_lut[centroid_inner[c + 3].as_usize()],
                ];
                let v_sub = vld1q_s32(sub_arr.as_ptr());
                let next_prev_h_diag = *h_ptr.add(c + 4);
                let h_diag = vsetq_lane_s32::<0>(prev_h_diag, vld1q_s32(h_ptr.add(c)));
                let h_up = vld1q_s32(h_ptr.add(c + 1));
                let f_prev = vld1q_s32(f_ptr.add(c + 1));

                let f_curr = vmaxq_s32(vaddq_s32(f_prev, v_gap_ext), vaddq_s32(h_up, v_gap_open));
                vst1q_s32(f_ptr.add(c + 1), f_curr);

                let v_curr = vmaxq_s32(vaddq_s32(h_diag, v_sub), f_curr);
                let e_in = select_max_i32(e_val + params.e_ext, h_left + e_first);
                let v_open = vaddq_s32(v_curr, v_e_open);
                let a = vextq_s32::<3>(vdupq_n_s32(e_in), v_open);

                let s1 = vmaxq_s32(a, vextq_s32::<3>(v_neg_inf, vaddq_s32(a, v_e_ext)));
                let e_vec = vmaxq_s32(s1, vextq_s32::<2>(v_neg_inf, vaddq_s32(s1, v_2e_ext)));

                let h_curr = vmaxq_s32(v_curr, e_vec);
                vst1q_s32(h_ptr.add(c + 1), h_curr);

                e_val = vgetq_lane_s32::<3>(e_vec);
                h_left = vgetq_lane_s32::<3>(h_curr);
                prev_h_diag = next_prev_h_diag;
                c += 4;
            }
        }
    }

    state.prev_h_diag = prev_h_diag;
    state.e_val = e_val;
    state.h_left = h_left;
    state.step_scalar_tail(c, inner_len, centroid_inner, params);
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "v128_load and v128_store support arbitrary unaligned byte addresses"
)]
pub(super) fn step_score_only_row_uniform_wasm_simd128(
    centroid_inner: &[Residue],
    params: ScoreOnlySimdRowParams<'_>,
    state: &mut ScoreOnlySimdRowState<'_>,
) {
    use core::arch::wasm32::{
        i32x4, i32x4_add, i32x4_extract_lane, i32x4_max, i32x4_replace_lane, i32x4_shuffle,
        i32x4_splat, v128, v128_load, v128_store,
    };

    let inner_len = centroid_inner
        .len()
        .min(state.h_row.len().saturating_sub(1))
        .min(state.f_row.len().saturating_sub(1));
    if inner_len == 0 {
        return;
    }

    let q_bias_i32 = i32::from(params.q_bias);
    let mut sub_lut = [0i32; 32];
    for (slot, &s) in sub_lut.iter_mut().zip(params.scores_q) {
        *slot = i32::from(s) + q_bias_i32;
    }

    let mut prev_h_diag = state.prev_h_diag;
    let mut e_val = state.e_val;
    let mut h_left = state.h_left;
    let mut c = 0usize;

    if inner_len >= 4 {
        let f_first = params.gap_open.saturating_add(params.gap_ext);
        let e_first = params.e_open.saturating_add(params.e_ext);
        let h_ptr = state.h_row.as_mut_ptr();
        let f_ptr = state.f_row.as_mut_ptr();
        let v_gap_open = i32x4_splat(f_first);
        let v_gap_ext = i32x4_splat(params.gap_ext);
        let v_e_open = i32x4_splat(e_first);
        let v_e_ext = i32x4_splat(params.e_ext);
        let v_2e_ext = i32x4_splat(params.e_ext.saturating_mul(2));
        let v_neg_inf = i32x4_splat(params.neg_inf);

        // SAFETY: `c + 4 <= inner_len` and `inner_len <= min(h_row.len() - 1, f_row.len() - 1)`
        // guarantee that `h_ptr` and `f_ptr` have at least `c + 5` initialized `i32` elements,
        // so 4-lane `v128_load` / `v128_store` at `c` and `c + 1` and `*h_ptr.add(c + 4)` are in-bounds.
        while c + 4 <= inner_len {
            let v_sub = i32x4(
                sub_lut[centroid_inner[c].as_usize()],
                sub_lut[centroid_inner[c + 1].as_usize()],
                sub_lut[centroid_inner[c + 2].as_usize()],
                sub_lut[centroid_inner[c + 3].as_usize()],
            );
            unsafe {
                let next_prev_h_diag = *h_ptr.add(c + 4);
                let h_diag_raw = v128_load(h_ptr.add(c).cast::<v128>());
                let h_diag = i32x4_replace_lane::<0>(h_diag_raw, prev_h_diag);
                let h_up = v128_load(h_ptr.add(c + 1).cast::<v128>());
                let f_prev = v128_load(f_ptr.add(c + 1).cast::<v128>());

                let f_curr = i32x4_max(i32x4_add(f_prev, v_gap_ext), i32x4_add(h_up, v_gap_open));
                v128_store(f_ptr.add(c + 1).cast::<v128>(), f_curr);

                let diag = i32x4_add(h_diag, v_sub);
                let v_curr = i32x4_max(diag, f_curr);

                let e_in = select_max_i32(e_val + params.e_ext, h_left + e_first);
                let v_open = i32x4_add(v_curr, v_e_open);
                let a = i32x4_replace_lane::<0>(i32x4_shuffle::<0, 0, 1, 2>(v_open, v_open), e_in);

                let a_ext = i32x4_add(a, v_e_ext);
                let t1 = i32x4_shuffle::<0, 4, 5, 6>(v_neg_inf, a_ext);
                let s1 = i32x4_max(a, t1);

                let s1_ext2 = i32x4_add(s1, v_2e_ext);
                let t2 = i32x4_shuffle::<0, 1, 4, 5>(v_neg_inf, s1_ext2);
                let e_vec = i32x4_max(s1, t2);

                let h_curr = i32x4_max(v_curr, e_vec);
                v128_store(h_ptr.add(c + 1).cast::<v128>(), h_curr);

                e_val = i32x4_extract_lane::<3>(e_vec);
                h_left = i32x4_extract_lane::<3>(h_curr);
                prev_h_diag = next_prev_h_diag;
            }
            c += 4;
        }
    }

    state.prev_h_diag = prev_h_diag;
    state.e_val = e_val;
    state.h_left = h_left;
    state.step_scalar_tail(c, inner_len, centroid_inner, params);
}

/// Sentinel `-infinity` value (`-16,384`) for 16-bit `i16` score-only Gotoh dynamic programming
/// (`INV-SIMD-DP-I16`).
///
/// For `query_len.max(centroid_len) <= MAX_I16_SCORE_ONLY_DP_LEN` (`1,024`) with BLOSUM62 / PSSM
/// weights (`|w| <= 15`) and standard gap penalties (`gap_open = -11`, `gap_extend = -1`), any
/// valid DP path has score strictly in `[-15_360, +15_360]`, never underflowing into `NEG_INF_I16`,
/// and saturating 16-bit addition (`_mm256_adds_epi16` / `i16x8_add_sat` / `i16::saturating_add`)
/// prevents signed wrap-around on `NEG_INF_I16`.
pub const NEG_INF_I16: i16 = -16_384;

/// Maximum sequence length (`1,024`) eligible for 16-lane `i16` `AVX2` / 8-lane `i16` `wasm32 simd128`
/// score-only Gotoh dynamic programming (`INV-SIMD-DP-I16`).
pub const MAX_I16_SCORE_ONLY_DP_LEN: usize = 1_024;

/// Branchlessly selects `max(a, b)` for `i16` using `core::hint::select_unpredictable` (`INV-SIMD-DP-I16`).
#[inline]
#[must_use]
pub fn select_max_i16(a: i16, b: i16) -> i16 {
    core::hint::select_unpredictable(a >= b, a, b)
}

/// Cohesive row parameters for a 16-bit `i16` score-only uniform-gap Gotoh dynamic programming sweep
/// (`INV-SIMD-DP-I16`).
#[derive(Copy, Clone, Debug)]
pub struct ScoreOnlySimdRowParamsI16<'a> {
    pub scores_q: &'a [i8; Residue::COUNT],
    pub q_bias: i8,
    pub gap_open: i16,
    pub gap_ext: i16,
    pub e_open: i16,
    pub e_ext: i16,
    pub neg_inf: i16,
}

/// Mutable row state and carry scalars for a 16-bit `i16` score-only uniform-gap Gotoh DP sweep
/// (`INV-SIMD-DP-I16`).
#[derive(Debug)]
pub struct ScoreOnlySimdRowStateI16<'a> {
    pub prev_h_diag: i16,
    pub e_val: i16,
    pub h_left: i16,
    pub h_row: &'a mut [i16],
    pub f_row: &'a mut [i16],
}

/// Branchless scalar reference implementation for evaluating the `0..centroid_inner.len()` main
/// columns (`1..=centroid_inner.len()` in `h_row` and `f_row`) of a 16-bit `i16` score-only
/// uniform-gap Gotoh DP row (`INV-SIMD-DP-I16`).
#[inline]
pub fn step_score_only_row_uniform_i16_scalar(
    centroid_inner: &[Residue],
    params: ScoreOnlySimdRowParamsI16<'_>,
    state: &mut ScoreOnlySimdRowStateI16<'_>,
) {
    let inner_len = centroid_inner
        .len()
        .min(state.h_row.len().saturating_sub(1))
        .min(state.f_row.len().saturating_sub(1));
    if inner_len == 0 {
        return;
    }
    let q_bias_i16 = i16::from(params.q_bias);
    let f_first = params.gap_open.saturating_add(params.gap_ext);
    let e_first = params.e_open.saturating_add(params.e_ext);
    let mut prev_h_diag = state.prev_h_diag;
    let mut e_val = state.e_val;
    let mut h_left = state.h_left;

    for ((&c_res, h_slot), f_slot) in centroid_inner[..inner_len]
        .iter()
        .zip(&mut state.h_row[1..=inner_len])
        .zip(&mut state.f_row[1..=inner_len])
    {
        let sub_score = i16::from(params.scores_q[c_res.as_usize()]).saturating_add(q_bias_i16);
        let h_up = *h_slot;
        let f_curr = select_max_i16(
            (*f_slot).saturating_add(params.gap_ext),
            h_up.saturating_add(f_first),
        );
        *f_slot = f_curr;

        let e_curr = select_max_i16(
            e_val.saturating_add(params.e_ext),
            h_left.saturating_add(e_first),
        );
        e_val = e_curr;

        let diag = prev_h_diag.saturating_add(sub_score);
        prev_h_diag = h_up;

        let v_curr = select_max_i16(diag, f_curr);
        let h_curr = select_max_i16(v_curr, e_curr);
        *h_slot = h_curr;
        h_left = h_curr;
    }

    state.prev_h_diag = prev_h_diag;
    state.e_val = e_val;
    state.h_left = h_left;
}

#[cfg(any(
    all(target_arch = "x86_64", target_feature = "avx2"),
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
impl ScoreOnlySimdRowStateI16<'_> {
    #[inline]
    fn step_scalar_tail(
        &mut self,
        c: usize,
        inner_len: usize,
        centroid_inner: &[Residue],
        params: ScoreOnlySimdRowParamsI16<'_>,
    ) {
        if c < inner_len {
            let mut tail_state = ScoreOnlySimdRowStateI16 {
                prev_h_diag: self.prev_h_diag,
                e_val: self.e_val,
                h_left: self.h_left,
                h_row: &mut self.h_row[c..=inner_len],
                f_row: &mut self.f_row[c..=inner_len],
            };
            step_score_only_row_uniform_i16_scalar(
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

/// Evaluates the `0..centroid_inner.len()` main columns of a 16-bit `i16` score-only uniform-gap
/// Gotoh DP row using `x86_64` `AVX2` (16-lane `i16` + 4-step Kogge-Stone tropical prefix scan),
/// `aarch64` `NEON` (8-lane `i16` + 3-step Kogge-Stone prefix scan), `wasm32` `simd128` (8-lane
/// `i16` + 3-step Kogge-Stone prefix scan), or [`step_score_only_row_uniform_i16_scalar`] (`INV-SIMD-DP-I16`).
#[inline]
pub fn step_score_only_row_uniform_i16_simd(
    centroid_inner: &[Residue],
    params: ScoreOnlySimdRowParamsI16<'_>,
    state: &mut ScoreOnlySimdRowStateI16<'_>,
) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        step_score_only_row_uniform_i16_avx2(centroid_inner, params, state);
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        step_score_only_row_uniform_i16_neon(centroid_inner, params, state);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        step_score_only_row_uniform_i16_wasm_simd128(centroid_inner, params, state);
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        step_score_only_row_uniform_i16_scalar(centroid_inner, params, state);
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
pub(super) unsafe fn kogge_stone_e_scan_i16_neon(
    v_open: core::arch::aarch64::int16x8_t,
    e_in: i16,
    v_e_ext: core::arch::aarch64::int16x8_t,
    v_2e_ext: core::arch::aarch64::int16x8_t,
    v_4e_ext: core::arch::aarch64::int16x8_t,
    v_floor: core::arch::aarch64::int16x8_t,
) -> core::arch::aarch64::int16x8_t {
    use core::arch::aarch64::{vdupq_n_s16, vextq_s16, vmaxq_s16, vqaddq_s16};
    // SAFETY: `neon` is enabled on `aarch64`; all operations are pure register-to-register
    // 8-lane signed saturating `i16` arithmetic.
    unsafe {
        let a = vextq_s16::<7>(vdupq_n_s16(e_in), v_open);
        let s1 = vmaxq_s16(a, vextq_s16::<7>(v_floor, vqaddq_s16(a, v_e_ext)));
        let s2 = vmaxq_s16(s1, vextq_s16::<6>(v_floor, vqaddq_s16(s1, v_2e_ext)));
        vmaxq_s16(s2, vextq_s16::<4>(v_floor, vqaddq_s16(s2, v_4e_ext)))
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn kogge_stone_e_scan_i16_avx2(
    v_open: core::arch::x86_64::__m256i,
    v_e_prev: core::arch::x86_64::__m256i,
    v_e_ext: core::arch::x86_64::__m256i,
    v_2e_ext: core::arch::x86_64::__m256i,
    v_4e_ext: core::arch::x86_64::__m256i,
    v_8e_ext: core::arch::x86_64::__m256i,
    v_neg_inf: core::arch::x86_64::__m256i,
) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::{
        _mm256_adds_epi16, _mm256_alignr_epi8, _mm256_max_epi16, _mm256_permute2x128_si256,
    };
    let a = _mm256_alignr_epi8::<14>(v_open, _mm256_permute2x128_si256::<0x21>(v_e_prev, v_open));
    let a_ext = _mm256_adds_epi16(a, v_e_ext);
    let t1 = _mm256_alignr_epi8::<14>(a_ext, _mm256_permute2x128_si256::<0x21>(v_neg_inf, a_ext));
    let s1 = _mm256_max_epi16(a, t1);
    let s1_ext2 = _mm256_adds_epi16(s1, v_2e_ext);
    let t2 = _mm256_alignr_epi8::<12>(
        s1_ext2,
        _mm256_permute2x128_si256::<0x21>(v_neg_inf, s1_ext2),
    );
    let s2 = _mm256_max_epi16(s1, t2);
    let s2_ext4 = _mm256_adds_epi16(s2, v_4e_ext);
    let t4 = _mm256_alignr_epi8::<8>(
        s2_ext4,
        _mm256_permute2x128_si256::<0x21>(v_neg_inf, s2_ext4),
    );
    let s4 = _mm256_max_epi16(s2, t4);
    let s4_ext8 = _mm256_adds_epi16(s4, v_8e_ext);
    let t8 = _mm256_permute2x128_si256::<0x20>(v_neg_inf, s4_ext8);
    _mm256_max_epi16(s4, t8)
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
pub(super) struct Avx2RowConstsI16 {
    pub(super) lut_lo: core::arch::x86_64::__m128i,
    pub(super) lut_hi: core::arch::x86_64::__m128i,
    pub(super) v16: core::arch::x86_64::__m128i,
    pub(super) v_gap_open: core::arch::x86_64::__m256i,
    pub(super) v_gap_ext: core::arch::x86_64::__m256i,
    pub(super) v_e_open: core::arch::x86_64::__m256i,
    pub(super) v_e_ext: core::arch::x86_64::__m256i,
    pub(super) v_2e_ext: core::arch::x86_64::__m256i,
    pub(super) v_4e_ext: core::arch::x86_64::__m256i,
    pub(super) v_8e_ext: core::arch::x86_64::__m256i,
    pub(super) v_neg_inf: core::arch::x86_64::__m256i,
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
impl Avx2RowConstsI16 {
    #[target_feature(enable = "avx2")]
    #[inline]
    #[expect(
        clippy::cast_ptr_alignment,
        reason = "_mm_loadu_si128 supports arbitrary unaligned byte addresses"
    )]
    unsafe fn try_new(params: ScoreOnlySimdRowParamsI16<'_>) -> Option<Self> {
        use core::arch::x86_64::{
            __m128i, _mm_add_epi8, _mm_adds_epi8, _mm_and_si128, _mm_cmpeq_epi8, _mm_loadu_si128,
            _mm_movemask_epi8, _mm_set1_epi8, _mm_srli_si128, _mm256_set1_epi16,
        };
        const _: () = assert!(Residue::COUNT == 26);
        let scores_ptr = params.scores_q.as_ptr();
        // SAFETY: `target_feature = "avx2"` is enabled; `scores_q` has 26 bytes so offsets 0 and 10 are in-bounds.
        unsafe {
            let lut_lo_raw = _mm_loadu_si128(scores_ptr.cast::<__m128i>());
            let lut_hi_raw =
                _mm_srli_si128::<6>(_mm_loadu_si128(scores_ptr.add(10).cast::<__m128i>()));
            let v_bias8 = _mm_set1_epi8(params.q_bias);
            let lut_lo = _mm_add_epi8(lut_lo_raw, v_bias8);
            let lut_hi = _mm_add_epi8(lut_hi_raw, v_bias8);
            let no_overflow_lo = _mm_cmpeq_epi8(lut_lo, _mm_adds_epi8(lut_lo_raw, v_bias8));
            let no_overflow_hi = _mm_cmpeq_epi8(lut_hi, _mm_adds_epi8(lut_hi_raw, v_bias8));
            if _mm_movemask_epi8(_mm_and_si128(no_overflow_lo, no_overflow_hi)) != 0xFFFF {
                return None;
            }
            Some(Self {
                lut_lo,
                lut_hi,
                v16: _mm_set1_epi8(16),
                v_gap_open: _mm256_set1_epi16(params.gap_open.saturating_add(params.gap_ext)),
                v_gap_ext: _mm256_set1_epi16(params.gap_ext),
                v_e_open: _mm256_set1_epi16(params.e_open.saturating_add(params.e_ext)),
                v_e_ext: _mm256_set1_epi16(params.e_ext),
                v_2e_ext: _mm256_set1_epi16(params.e_ext.saturating_mul(2)),
                v_4e_ext: _mm256_set1_epi16(params.e_ext.saturating_mul(4)),
                v_8e_ext: _mm256_set1_epi16(params.e_ext.saturating_mul(8)),
                v_neg_inf: _mm256_set1_epi16(params.neg_inf),
            })
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
#[inline]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "_mm256_loadu_si256 and _mm256_storeu_si256 support arbitrary unaligned byte addresses"
)]
pub(super) unsafe fn step_avx2_i16_block16(
    c_bytes: core::arch::x86_64::__m128i,
    h_ptr_col: *mut i16,
    f_ptr_col: *mut i16,
    v_prev_h_up: &mut core::arch::x86_64::__m256i,
    v_e_prev: &mut core::arch::x86_64::__m256i,
    consts: &Avx2RowConstsI16,
) -> (core::arch::x86_64::__m256i, core::arch::x86_64::__m256i) {
    use core::arch::x86_64::{
        __m256i, _mm_blendv_epi8, _mm_shuffle_epi8, _mm_sub_epi8, _mm256_adds_epi16,
        _mm256_alignr_epi8, _mm256_cvtepi8_epi16, _mm256_loadu_si256, _mm256_max_epi16,
        _mm256_permute2x128_si256, _mm256_storeu_si256,
    };

    // SAFETY: Caller guarantees `target_feature = "avx2"` is enabled and `h_ptr_col` and `f_ptr_col`
    // each point to at least 16 writable `i16` elements (`32` bytes).
    unsafe {
        let h_up = _mm256_loadu_si256(h_ptr_col.cast::<__m256i>());
        let h_diag =
            _mm256_alignr_epi8::<14>(h_up, _mm256_permute2x128_si256::<0x21>(*v_prev_h_up, h_up));
        *v_prev_h_up = h_up;

        let idx_hi = _mm_sub_epi8(c_bytes, consts.v16);
        let lo = _mm_shuffle_epi8(consts.lut_lo, c_bytes);
        let hi = _mm_shuffle_epi8(consts.lut_hi, idx_hi);
        let sub_i8 = _mm_blendv_epi8(hi, lo, idx_hi);
        let v_sub = _mm256_cvtepi8_epi16(sub_i8);

        let f_prev = _mm256_loadu_si256(f_ptr_col.cast::<__m256i>());
        let f_curr = _mm256_max_epi16(
            _mm256_adds_epi16(f_prev, consts.v_gap_ext),
            _mm256_adds_epi16(h_up, consts.v_gap_open),
        );
        _mm256_storeu_si256(f_ptr_col.cast::<__m256i>(), f_curr);

        let diag = _mm256_adds_epi16(h_diag, v_sub);
        let v_curr = _mm256_max_epi16(diag, f_curr);
        let v_open = _mm256_adds_epi16(v_curr, consts.v_e_open);
        let e_vec = kogge_stone_e_scan_i16_avx2(
            v_open,
            *v_e_prev,
            consts.v_e_ext,
            consts.v_2e_ext,
            consts.v_4e_ext,
            consts.v_8e_ext,
            consts.v_neg_inf,
        );

        let h_curr = _mm256_max_epi16(v_curr, e_vec);
        _mm256_storeu_si256(h_ptr_col.cast::<__m256i>(), h_curr);

        *v_e_prev = _mm256_max_epi16(
            _mm256_adds_epi16(e_vec, consts.v_e_ext),
            _mm256_adds_epi16(h_curr, consts.v_e_open),
        );
        (e_vec, h_curr)
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "_mm_loadu_si128, _mm256_loadu_si256, and _mm256_storeu_si256 support arbitrary unaligned byte addresses"
)]
#[expect(
    clippy::cast_possible_truncation,
    reason = "_mm256_extract_epi16 extracts a 16-bit lane zero-extended into i32; casting to i16 recovers the exact signed 16-bit lane"
)]
pub(super) fn step_score_only_row_uniform_i16_avx2(
    centroid_inner: &[Residue],
    params: ScoreOnlySimdRowParamsI16<'_>,
    state: &mut ScoreOnlySimdRowStateI16<'_>,
) {
    use core::arch::x86_64::{
        __m128i, __m256i, _mm_loadu_si128, _mm256_extract_epi16, _mm256_set1_epi16,
        _mm256_storeu_si256,
    };

    let row_cap = state.h_row.len().min(state.f_row.len());
    let inner_len = centroid_inner.len().min(row_cap.saturating_sub(1));
    if inner_len == 0 {
        return;
    }

    let mut prev_h_diag = state.prev_h_diag;
    let mut e_val = state.e_val;
    let mut h_left = state.h_left;
    let mut c = 0usize;

    if inner_len >= 16 || row_cap >= 17 {
        let simd_end = inner_len & !15;
        let c_u8 = residue_slice_as_u8(&centroid_inner[..inner_len]);
        let c_ptr = c_u8.as_ptr();
        let h_ptr = state.h_row.as_mut_ptr();
        let f_ptr = state.f_row.as_mut_ptr();

        // SAFETY: `target_feature = "avx2"` is enabled; `h_ptr` and `f_ptr` bounds are checked against `row_cap`.
        unsafe {
            if let Some(consts) = Avx2RowConstsI16::try_new(params) {
                let e_first = params.e_open.saturating_add(params.e_ext);
                let e_in0 = select_max_i16(
                    e_val.saturating_add(params.e_ext),
                    h_left.saturating_add(e_first),
                );
                let mut v_e_prev = _mm256_set1_epi16(e_in0);
                let mut v_prev_h_up = _mm256_set1_epi16(prev_h_diag);
                let mut last_e_vec = consts.v_neg_inf;
                let mut last_h_curr = consts.v_neg_inf;

                while c < simd_end {
                    let c_bytes = _mm_loadu_si128(c_ptr.add(c).cast::<__m128i>());
                    (last_e_vec, last_h_curr) = step_avx2_i16_block16(
                        c_bytes,
                        h_ptr.add(c + 1),
                        f_ptr.add(c + 1),
                        &mut v_prev_h_up,
                        &mut v_e_prev,
                        &consts,
                    );
                    c += 16;
                }

                if c < inner_len && row_cap >= c + 17 {
                    let rem = inner_len - c;
                    let saved_h_last = *h_ptr.add(inner_len);
                    let saved_h_end = *h_ptr.add(inner_len + 1);
                    let saved_f_end = *f_ptr.add(inner_len + 1);
                    let mut tail_c = [0u8; 16];
                    core::ptr::copy_nonoverlapping(c_ptr.add(c), tail_c.as_mut_ptr(), rem);
                    let c_bytes = _mm_loadu_si128(tail_c.as_ptr().cast::<__m128i>());
                    let (e_vec, _) = step_avx2_i16_block16(
                        c_bytes,
                        h_ptr.add(c + 1),
                        f_ptr.add(c + 1),
                        &mut v_prev_h_up,
                        &mut v_e_prev,
                        &consts,
                    );
                    let mut e_lanes = [0i16; 16];
                    _mm256_storeu_si256(e_lanes.as_mut_ptr().cast::<__m256i>(), e_vec);
                    *h_ptr.add(inner_len + 1) = saved_h_end;
                    *f_ptr.add(inner_len + 1) = saved_f_end;
                    prev_h_diag = saved_h_last;
                    e_val = e_lanes[rem - 1];
                    h_left = *h_ptr.add(inner_len);
                    c = inner_len;
                } else if c > 0 {
                    prev_h_diag = _mm256_extract_epi16::<15>(v_prev_h_up) as i16;
                    e_val = _mm256_extract_epi16::<15>(last_e_vec) as i16;
                    h_left = _mm256_extract_epi16::<15>(last_h_curr) as i16;
                }
            }
        }
    }

    state.prev_h_diag = prev_h_diag;
    state.e_val = e_val;
    state.h_left = h_left;
    state.step_scalar_tail(c, inner_len, centroid_inner, params);
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
pub(super) fn step_score_only_row_uniform_i16_neon(
    centroid_inner: &[Residue],
    params: ScoreOnlySimdRowParamsI16<'_>,
    state: &mut ScoreOnlySimdRowStateI16<'_>,
) {
    use core::arch::aarch64::{
        vdupq_n_s16, vgetq_lane_s16, vld1q_s16, vmaxq_s16, vqaddq_s16, vsetq_lane_s16, vst1q_s16,
    };

    let inner_len = centroid_inner
        .len()
        .min(state.h_row.len().saturating_sub(1))
        .min(state.f_row.len().saturating_sub(1));
    if inner_len == 0 {
        return;
    }

    let q_bias_i16 = i16::from(params.q_bias);
    let mut sub_lut = [0i16; 32];
    for (slot, &s) in sub_lut.iter_mut().zip(params.scores_q) {
        *slot = i16::from(s).saturating_add(q_bias_i16);
    }

    let mut prev_h_diag = state.prev_h_diag;
    let mut e_val = state.e_val;
    let mut h_left = state.h_left;
    let mut c = 0usize;

    if inner_len >= 8 {
        let f_first = params.gap_open.saturating_add(params.gap_ext);
        let e_first = params.e_open.saturating_add(params.e_ext);
        let h_ptr = state.h_row.as_mut_ptr();
        let f_ptr = state.f_row.as_mut_ptr();

        // SAFETY: `neon` is enabled on `aarch64`, and inside `while c + 8 <= inner_len` with
        // `inner_len <= min(h_row.len() - 1, f_row.len() - 1)`, `h_ptr` and `f_ptr` each have
        // at least `c + 9` initialized `i16` elements.
        unsafe {
            let v_gap_open = vdupq_n_s16(f_first);
            let v_gap_ext = vdupq_n_s16(params.gap_ext);
            let v_e_open = vdupq_n_s16(e_first);
            let v_e_ext = vdupq_n_s16(params.e_ext);
            let v_2e_ext = vdupq_n_s16(params.e_ext.saturating_mul(2));
            let v_4e_ext = vdupq_n_s16(params.e_ext.saturating_mul(4));
            let v_neg_inf = vdupq_n_s16(params.neg_inf);

            while c + 8 <= inner_len {
                let sub_arr = [
                    sub_lut[centroid_inner[c].as_usize()],
                    sub_lut[centroid_inner[c + 1].as_usize()],
                    sub_lut[centroid_inner[c + 2].as_usize()],
                    sub_lut[centroid_inner[c + 3].as_usize()],
                    sub_lut[centroid_inner[c + 4].as_usize()],
                    sub_lut[centroid_inner[c + 5].as_usize()],
                    sub_lut[centroid_inner[c + 6].as_usize()],
                    sub_lut[centroid_inner[c + 7].as_usize()],
                ];
                let v_sub = vld1q_s16(sub_arr.as_ptr());
                let next_prev_h_diag = *h_ptr.add(c + 8);
                let h_diag = vsetq_lane_s16::<0>(prev_h_diag, vld1q_s16(h_ptr.add(c)));
                let h_up = vld1q_s16(h_ptr.add(c + 1));
                let f_prev = vld1q_s16(f_ptr.add(c + 1));

                let f_curr = vmaxq_s16(vqaddq_s16(f_prev, v_gap_ext), vqaddq_s16(h_up, v_gap_open));
                vst1q_s16(f_ptr.add(c + 1), f_curr);

                let v_curr = vmaxq_s16(vqaddq_s16(h_diag, v_sub), f_curr);
                let e_in = select_max_i16(
                    e_val.saturating_add(params.e_ext),
                    h_left.saturating_add(e_first),
                );
                let v_open = vqaddq_s16(v_curr, v_e_open);
                let e_vec = kogge_stone_e_scan_i16_neon(
                    v_open, e_in, v_e_ext, v_2e_ext, v_4e_ext, v_neg_inf,
                );

                let h_curr = vmaxq_s16(v_curr, e_vec);
                vst1q_s16(h_ptr.add(c + 1), h_curr);

                e_val = vgetq_lane_s16::<7>(e_vec);
                h_left = vgetq_lane_s16::<7>(h_curr);
                prev_h_diag = next_prev_h_diag;
                c += 8;
            }
        }
    }

    state.prev_h_diag = prev_h_diag;
    state.e_val = e_val;
    state.h_left = h_left;
    state.step_scalar_tail(c, inner_len, centroid_inner, params);
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "v128_load and v128_store support arbitrary unaligned byte addresses"
)]
pub(super) fn step_score_only_row_uniform_i16_wasm_simd128(
    centroid_inner: &[Residue],
    params: ScoreOnlySimdRowParamsI16<'_>,
    state: &mut ScoreOnlySimdRowStateI16<'_>,
) {
    use core::arch::wasm32::{
        i16x8, i16x8_add_sat, i16x8_extract_lane, i16x8_max, i16x8_replace_lane, i16x8_shuffle,
        i16x8_splat, v128, v128_load, v128_store,
    };

    let inner_len = centroid_inner
        .len()
        .min(state.h_row.len().saturating_sub(1))
        .min(state.f_row.len().saturating_sub(1));
    if inner_len == 0 {
        return;
    }

    let q_bias_i16 = i16::from(params.q_bias);
    let mut sub_lut = [0i16; 32];
    for (slot, &s) in sub_lut.iter_mut().zip(params.scores_q) {
        *slot = i16::from(s).saturating_add(q_bias_i16);
    }

    let mut prev_h_diag = state.prev_h_diag;
    let mut e_val = state.e_val;
    let mut h_left = state.h_left;
    let mut c = 0usize;

    if inner_len >= 8 {
        let f_first = params.gap_open.saturating_add(params.gap_ext);
        let e_first = params.e_open.saturating_add(params.e_ext);
        let h_ptr = state.h_row.as_mut_ptr();
        let f_ptr = state.f_row.as_mut_ptr();
        let v_gap_open = i16x8_splat(f_first);
        let v_gap_ext = i16x8_splat(params.gap_ext);
        let v_e_open = i16x8_splat(e_first);
        let v_e_ext = i16x8_splat(params.e_ext);
        let v_2e_ext = i16x8_splat(params.e_ext.saturating_mul(2));
        let v_4e_ext = i16x8_splat(params.e_ext.saturating_mul(4));
        let v_neg_inf = i16x8_splat(params.neg_inf);

        // SAFETY: `c + 8 <= inner_len` and `inner_len <= min(h_row.len() - 1, f_row.len() - 1)`
        // guarantee that `h_ptr` and `f_ptr` have at least `c + 9` initialized `i16` elements,
        // so 8-lane `v128_load` / `v128_store` at `c` and `c + 1` and `*h_ptr.add(c + 8)` are in-bounds.
        while c + 8 <= inner_len {
            let v_sub = i16x8(
                sub_lut[centroid_inner[c].as_usize()],
                sub_lut[centroid_inner[c + 1].as_usize()],
                sub_lut[centroid_inner[c + 2].as_usize()],
                sub_lut[centroid_inner[c + 3].as_usize()],
                sub_lut[centroid_inner[c + 4].as_usize()],
                sub_lut[centroid_inner[c + 5].as_usize()],
                sub_lut[centroid_inner[c + 6].as_usize()],
                sub_lut[centroid_inner[c + 7].as_usize()],
            );
            unsafe {
                let next_prev_h_diag = *h_ptr.add(c + 8);
                let h_diag_raw = v128_load(h_ptr.add(c).cast::<v128>());
                let h_diag = i16x8_replace_lane::<0>(h_diag_raw, prev_h_diag);
                let h_up = v128_load(h_ptr.add(c + 1).cast::<v128>());
                let f_prev = v128_load(f_ptr.add(c + 1).cast::<v128>());

                let f_curr = i16x8_max(
                    i16x8_add_sat(f_prev, v_gap_ext),
                    i16x8_add_sat(h_up, v_gap_open),
                );
                v128_store(f_ptr.add(c + 1).cast::<v128>(), f_curr);

                let diag = i16x8_add_sat(h_diag, v_sub);
                let v_curr = i16x8_max(diag, f_curr);

                let e_in = select_max_i16(
                    e_val.saturating_add(params.e_ext),
                    h_left.saturating_add(e_first),
                );
                let v_open = i16x8_add_sat(v_curr, v_e_open);
                let a = i16x8_replace_lane::<0>(
                    i16x8_shuffle::<0, 0, 1, 2, 3, 4, 5, 6>(v_open, v_open),
                    e_in,
                );

                let a_ext = i16x8_add_sat(a, v_e_ext);
                let t1 = i16x8_shuffle::<0, 8, 9, 10, 11, 12, 13, 14>(v_neg_inf, a_ext);
                let s1 = i16x8_max(a, t1);

                let s1_ext2 = i16x8_add_sat(s1, v_2e_ext);
                let t2 = i16x8_shuffle::<0, 1, 8, 9, 10, 11, 12, 13>(v_neg_inf, s1_ext2);
                let s2 = i16x8_max(s1, t2);

                let s2_ext4 = i16x8_add_sat(s2, v_4e_ext);
                let t4 = i16x8_shuffle::<0, 1, 2, 3, 8, 9, 10, 11>(v_neg_inf, s2_ext4);
                let e_vec = i16x8_max(s2, t4);

                let h_curr = i16x8_max(v_curr, e_vec);
                v128_store(h_ptr.add(c + 1).cast::<v128>(), h_curr);

                e_val = i16x8_extract_lane::<7>(e_vec);
                h_left = i16x8_extract_lane::<7>(h_curr);
                prev_h_diag = next_prev_h_diag;
            }
            c += 8;
        }
    }

    state.prev_h_diag = prev_h_diag;
    state.e_val = e_val;
    state.h_left = h_left;
    state.step_scalar_tail(c, inner_len, centroid_inner, params);
}

/// Precomputed 16-byte low/high substitution lookup tables and affine gap penalties for a single
/// query row in 16-bit `i16` score-only Gotoh dynamic programming (`INV-SIMD-DP-I16`).
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PrecomputedSimdRowI16 {
    pub lut_lo: [i8; 16],
    pub lut_hi: [i8; 16],
    pub gap_open: i16,
    pub gap_ext: i16,
}

impl PrecomputedSimdRowI16 {
    pub const ZERO: Self = Self {
        lut_lo: [0; 16],
        lut_hi: [0; 16],
        gap_open: -11,
        gap_ext: -1,
    };

    /// Precomputes biased `lut_lo` (`0..16`) and `lut_hi` (`16..26`) tables plus 16-bit affine
    /// gap penalties for a single query row (`INV-SIMD-DP-I16`), returning `None` if any biased
    /// entry overflows signed 8-bit `i8` (`[-128, 127]`).
    #[inline]
    #[must_use]
    pub fn try_from_row(
        scores_q: &[i8; Residue::COUNT],
        q_bias: i8,
        gap_open: i16,
        gap_ext: i16,
    ) -> Option<Self> {
        let q_bias_i16 = i16::from(q_bias);
        let mut lut_lo = [0i8; 16];
        let mut lut_hi = [0i8; 16];
        for (slot, &s) in lut_lo.iter_mut().zip(&scores_q[..16]) {
            *slot = i8::try_from(i16::from(s) + q_bias_i16).ok()?;
        }
        for (slot, &s) in lut_hi[..10].iter_mut().zip(&scores_q[16..26]) {
            *slot = i8::try_from(i16::from(s) + q_bias_i16).ok()?;
        }
        Some(Self {
            lut_lo,
            lut_hi,
            gap_open,
            gap_ext,
        })
    }

    /// Precomputes biased `lut_lo` (`0..16`) and `lut_hi` (`16..26`) tables plus 16-bit affine
    /// gap penalties for a single query row (`INV-SIMD-DP-I16`).
    #[inline]
    #[must_use]
    pub const fn from_row(
        scores_q: &[i8; Residue::COUNT],
        q_bias: i8,
        gap_open: i16,
        gap_ext: i16,
    ) -> Self {
        let mut lut_lo = [0i8; 16];
        let mut lut_hi = [0i8; 16];
        let mut i = 0usize;
        while i < 16 {
            lut_lo[i] = scores_q[i].saturating_add(q_bias);
            i += 1;
        }
        let mut j = 0usize;
        while j < 10 {
            lut_hi[j] = scores_q[16 + j].saturating_add(q_bias);
            j += 1;
        }
        Self {
            lut_lo,
            lut_hi,
            gap_open,
            gap_ext,
        }
    }

    #[inline]
    #[must_use]
    pub(super) const fn sub_score_i8(&self, aa: usize) -> i8 {
        if aa < 16 {
            self.lut_lo[aa]
        } else {
            self.lut_hi[aa - 16]
        }
    }

    #[inline]
    #[must_use]
    const fn sub_score(&self, aa: usize) -> i16 {
        self.sub_score_i8(aa) as i16
    }
}

/// Evaluates the full `rows.len() x centroid.len()` 16-bit `i16` score-only uniform-gap Gotoh
/// dynamic programming matrix using scalar arithmetic (`INV-SIMD-DP-I16`).
///
/// Expects `h_row[0..=centroid.len()]` and `f_row[0..=centroid.len()]` to be initialized for row `0`.
#[inline]
pub fn score_uniform_i16_matrix_scalar(
    rows: &[PrecomputedSimdRowI16],
    centroid: &[Residue],
    h_row: &mut [i16],
    f_row: &mut [i16],
) -> i32 {
    const GAP_EXT_I16: i16 = -1;
    let query_len = rows.len();
    let centroid_len = centroid.len();
    if query_len == 0 || centroid_len == 0 {
        return 0;
    }
    let free_query_overhang = true;
    let free_target_overhang = true;
    if free_target_overhang {
        h_row[centroid_len] = NEG_INF_I16;
    }
    let (f_open_last, f_ext_last) = if free_query_overhang {
        (0i16, 0i16)
    } else {
        (GAP_EXT_I16, GAP_EXT_I16)
    };
    let inner_len = centroid_len - 1;

    for (q_idx, row) in rows.iter().enumerate() {
        let is_last_q = q_idx + 1 == query_len;
        let (e_open, e_ext) = if is_last_q {
            if free_target_overhang {
                (0i16, 0i16)
            } else if free_query_overhang {
                (row.gap_open, row.gap_ext)
            } else {
                (GAP_EXT_I16, GAP_EXT_I16)
            }
        } else {
            (row.gap_open, row.gap_ext)
        };
        let f_first = row.gap_open.saturating_add(row.gap_ext);
        let e_first = e_open.saturating_add(e_ext);

        let mut prev_h_diag = h_row[0];
        h_row[0] = if free_query_overhang {
            if is_last_q { NEG_INF_I16 } else { 0 }
        } else {
            i16::try_from(q_idx + 1)
                .unwrap_or(i16::MAX)
                .saturating_mul(GAP_EXT_I16)
        };
        f_row[0] = NEG_INF_I16;

        let mut e_val = NEG_INF_I16;
        let mut h_left = h_row[0];

        for ((&c_res, h_slot), f_slot) in centroid[..inner_len]
            .iter()
            .zip(&mut h_row[1..=inner_len])
            .zip(&mut f_row[1..=inner_len])
        {
            let sub_score = row.sub_score(c_res.as_usize());
            let h_up = *h_slot;
            let f_curr = select_max_i16(
                (*f_slot).saturating_add(row.gap_ext),
                h_up.saturating_add(f_first),
            );
            *f_slot = f_curr;

            let e_curr =
                select_max_i16(e_val.saturating_add(e_ext), h_left.saturating_add(e_first));
            e_val = e_curr;

            let diag = prev_h_diag.saturating_add(sub_score);
            prev_h_diag = h_up;

            let v_curr = select_max_i16(diag, f_curr);
            let h_curr = select_max_i16(v_curr, e_curr);
            *h_slot = h_curr;
            h_left = h_curr;
        }

        let sub_score = row.sub_score(centroid[inner_len].as_usize());
        let h_up = h_row[centroid_len];
        let f_curr = select_max_i16(
            f_row[centroid_len].saturating_add(f_ext_last),
            h_up.saturating_add(f_open_last),
        );
        f_row[centroid_len] = f_curr;

        let e_curr = select_max_i16(e_val.saturating_add(e_ext), h_left.saturating_add(e_first));
        let diag = prev_h_diag.saturating_add(sub_score);
        let v_curr = select_max_i16(diag, f_curr);
        h_row[centroid_len] = select_max_i16(v_curr, e_curr);
    }

    i32::from(h_row[centroid_len]).max(0)
}

/// Evaluates the full `rows.len() x centroid.len()` 16-bit `i16` score-only uniform-gap Gotoh
/// dynamic programming matrix using 2-row register-pipelined 16-lane `AVX2`, 8-lane `aarch64` `NEON`,
/// 8-lane `wasm32 simd128`, or [`score_uniform_i16_matrix_scalar`] (`INV-SIMD-DP-I16`).
#[inline]
pub fn score_uniform_i16_matrix_simd(
    rows: &[PrecomputedSimdRowI16],
    centroid: &[Residue],
    h_row: &mut [i16],
    f_row: &mut [i16],
) -> i32 {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        if !rows.is_empty()
            && !centroid.is_empty()
            && centroid.len() <= MAX_I16_SCORE_ONLY_DP_LEN
            && h_row.len() >= centroid.len() + 17
            && f_row.len() >= centroid.len() + 17
        {
            // SAFETY: `target_feature = "avx2"` is enabled and bounds on `centroid`, `h_row`,
            // and `f_row` are verified above.
            return unsafe { score_uniform_i16_matrix_avx2(rows, centroid, h_row, f_row) };
        }
        score_uniform_i16_matrix_scalar(rows, centroid, h_row, f_row)
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if !rows.is_empty()
            && !centroid.is_empty()
            && centroid.len() <= MAX_I16_SCORE_ONLY_DP_LEN
            && h_row.len() >= centroid.len() + 9
            && f_row.len() >= centroid.len() + 9
        {
            // SAFETY: `neon` is enabled on `aarch64` and bounds on `centroid`, `h_row`,
            // and `f_row` are verified above.
            return unsafe { score_uniform_i16_matrix_neon(rows, centroid, h_row, f_row) };
        }
        score_uniform_i16_matrix_scalar(rows, centroid, h_row, f_row)
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if !rows.is_empty()
            && !centroid.is_empty()
            && centroid.len() <= MAX_I16_SCORE_ONLY_DP_LEN
            && h_row.len() >= centroid.len() + 9
            && f_row.len() >= centroid.len() + 9
        {
            // SAFETY: `target_feature = "simd128"` is enabled and bounds on `centroid`, `h_row`,
            // and `f_row` are verified above.
            return unsafe { score_uniform_i16_matrix_wasm_simd128(rows, centroid, h_row, f_row) };
        }
        score_uniform_i16_matrix_scalar(rows, centroid, h_row, f_row)
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        score_uniform_i16_matrix_scalar(rows, centroid, h_row, f_row)
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[derive(Copy, Clone)]
struct Avx2PreparedRowI16 {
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
impl Avx2PreparedRowI16 {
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
            let v_f_open = _mm256_set1_epi16(row.gap_open.saturating_add(row.gap_ext));
            let v_f_ext = _mm256_set1_epi16(row.gap_ext);
            let v_e_open = _mm256_set1_epi16(e_open.saturating_add(e_ext));
            let v_e_ext = _mm256_set1_epi16(e_ext);
            Self {
                lut_lo: _mm_loadu_si128(row.lut_lo.as_ptr().cast::<__m128i>()),
                lut_hi: _mm_loadu_si128(row.lut_hi.as_ptr().cast::<__m128i>()),
                v_f_open,
                v_f_ext,
                v_e_open,
                v_e_ext,
                v_2e_ext: _mm256_set1_epi16(e_ext.saturating_mul(2)),
                v_4e_ext: _mm256_set1_epi16(e_ext.saturating_mul(4)),
                v_8e_ext: _mm256_set1_epi16(e_ext.saturating_mul(8)),
                v_neg_inf: _mm256_set1_epi16(NEG_INF_I16),
            }
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn with_tail_f_mask(
        self,
        v_f_open_last: core::arch::x86_64::__m256i,
        v_f_ext_last: core::arch::x86_64::__m256i,
        v_last_mask: core::arch::x86_64::__m256i,
    ) -> Self {
        use core::arch::x86_64::_mm256_blendv_epi8;
        Self {
            v_f_open: _mm256_blendv_epi8(self.v_f_open, v_f_open_last, v_last_mask),
            v_f_ext: _mm256_blendv_epi8(self.v_f_ext, v_f_ext_last, v_last_mask),
            ..self
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn eval_block(
        &self,
        c_bytes: core::arch::x86_64::__m128i,
        idx_hi: core::arch::x86_64::__m128i,
        h_up: core::arch::x86_64::__m256i,
        f_prev: core::arch::x86_64::__m256i,
        v_prev_h_up: &mut core::arch::x86_64::__m256i,
        v_e_prev: &mut core::arch::x86_64::__m256i,
    ) -> (core::arch::x86_64::__m256i, core::arch::x86_64::__m256i) {
        use core::arch::x86_64::{
            _mm_blendv_epi8, _mm_shuffle_epi8, _mm256_adds_epi16, _mm256_alignr_epi8,
            _mm256_cvtepi8_epi16, _mm256_max_epi16, _mm256_permute2x128_si256,
        };
        // SAFETY: `target_feature = "avx2"` is enabled; all operations are register-to-register.
        unsafe {
            let h_diag = _mm256_alignr_epi8::<14>(
                h_up,
                _mm256_permute2x128_si256::<0x21>(*v_prev_h_up, h_up),
            );
            *v_prev_h_up = h_up;

            let lo = _mm_shuffle_epi8(self.lut_lo, c_bytes);
            let hi = _mm_shuffle_epi8(self.lut_hi, idx_hi);
            let sub_i8 = _mm_blendv_epi8(hi, lo, idx_hi);
            let v_sub = _mm256_cvtepi8_epi16(sub_i8);

            let f_curr = _mm256_max_epi16(
                _mm256_adds_epi16(f_prev, self.v_f_ext),
                _mm256_adds_epi16(h_up, self.v_f_open),
            );

            let diag = _mm256_adds_epi16(h_diag, v_sub);
            let v_curr = _mm256_max_epi16(diag, f_curr);
            let v_open = _mm256_adds_epi16(v_curr, self.v_e_open);
            let e_vec = kogge_stone_e_scan_i16_avx2(
                v_open,
                *v_e_prev,
                self.v_e_ext,
                self.v_2e_ext,
                self.v_4e_ext,
                self.v_8e_ext,
                self.v_neg_inf,
            );

            let h_curr = _mm256_max_epi16(v_curr, e_vec);
            *v_e_prev = _mm256_max_epi16(
                _mm256_adds_epi16(e_vec, self.v_e_ext),
                _mm256_adds_epi16(h_curr, self.v_e_open),
            );
            (f_curr, h_curr)
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
struct Avx2UniformDpCtx<'a> {
    c_chunks: &'a [(core::arch::x86_64::__m128i, core::arch::x86_64::__m128i)],
    v_f_open_last: core::arch::x86_64::__m256i,
    v_f_ext_last: core::arch::x86_64::__m256i,
    v_last_mask: core::arch::x86_64::__m256i,
    free_query_overhang: bool,
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
impl Avx2UniformDpCtx<'_> {
    #[target_feature(enable = "avx2")]
    #[inline]
    #[expect(
        clippy::cast_ptr_alignment,
        reason = "_mm256_loadu_si256 and _mm256_storeu_si256 support arbitrary unaligned byte addresses"
    )]
    unsafe fn step_two_rows(
        &self,
        row0: &PrecomputedSimdRowI16,
        row1: &PrecomputedSimdRowI16,
        q_idx: usize,
        h_ptr: *mut i16,
        f_ptr: *mut i16,
    ) {
        use core::arch::x86_64::{
            __m256i, _mm256_loadu_si256, _mm256_set1_epi16, _mm256_storeu_si256,
        };

        const GAP_EXT_I16: i16 = -1;
        let num_blocks = self.c_chunks.len();

        // SAFETY: `h_ptr` and `f_ptr` have `centroid_len + 17` elements (`num_blocks * 16 + 1`).
        unsafe {
            let r0 = Avx2PreparedRowI16::from_precomputed(row0, row0.gap_open, row0.gap_ext);
            let r1 = Avx2PreparedRowI16::from_precomputed(row1, row1.gap_open, row1.gap_ext);
            let r0_tail =
                r0.with_tail_f_mask(self.v_f_open_last, self.v_f_ext_last, self.v_last_mask);
            let r1_tail =
                r1.with_tail_f_mask(self.v_f_open_last, self.v_f_ext_last, self.v_last_mask);
            let h0_init = *h_ptr;
            let (h0_q0, h0_q1) = if self.free_query_overhang {
                (0i16, 0i16)
            } else {
                let q0_1 = i16::try_from(q_idx + 1).unwrap_or(i16::MAX);
                let q1_1 = i16::try_from(q_idx + 2).unwrap_or(i16::MAX);
                (
                    q0_1.saturating_mul(GAP_EXT_I16),
                    q1_1.saturating_mul(GAP_EXT_I16),
                )
            };
            *h_ptr = h0_q1;
            *f_ptr = NEG_INF_I16;

            let e_in0 = select_max_i16(
                NEG_INF_I16.saturating_add(row0.gap_ext),
                h0_q0.saturating_add(row0.gap_open.saturating_add(row0.gap_ext)),
            );
            let e_in1 = select_max_i16(
                NEG_INF_I16.saturating_add(row1.gap_ext),
                h0_q1.saturating_add(row1.gap_open.saturating_add(row1.gap_ext)),
            );
            let mut v_prev_h_up0 = _mm256_set1_epi16(h0_init);
            let mut v_e_prev0 = _mm256_set1_epi16(e_in0);
            let mut v_prev_h_up1 = _mm256_set1_epi16(h0_q0);
            let mut v_e_prev1 = _mm256_set1_epi16(e_in1);

            for (b, &(c_bytes, idx_hi)) in self.c_chunks.iter().enumerate().take(num_blocks - 1) {
                let col_offset = b * 16 + 1;
                let h_up0 = _mm256_loadu_si256(h_ptr.add(col_offset).cast::<__m256i>());
                let f_prev0 = _mm256_loadu_si256(f_ptr.add(col_offset).cast::<__m256i>());
                let (f_curr0, h_curr0) = r0.eval_block(
                    c_bytes,
                    idx_hi,
                    h_up0,
                    f_prev0,
                    &mut v_prev_h_up0,
                    &mut v_e_prev0,
                );
                let (f_curr1, h_curr1) = r1.eval_block(
                    c_bytes,
                    idx_hi,
                    h_curr0,
                    f_curr0,
                    &mut v_prev_h_up1,
                    &mut v_e_prev1,
                );
                _mm256_storeu_si256(f_ptr.add(col_offset).cast::<__m256i>(), f_curr1);
                _mm256_storeu_si256(h_ptr.add(col_offset).cast::<__m256i>(), h_curr1);
            }

            let last_b = num_blocks - 1;
            let (c_bytes, idx_hi) = self.c_chunks[last_b];
            let col_offset = last_b * 16 + 1;
            let h_up0 = _mm256_loadu_si256(h_ptr.add(col_offset).cast::<__m256i>());
            let f_prev0 = _mm256_loadu_si256(f_ptr.add(col_offset).cast::<__m256i>());
            let (f_curr0, h_curr0) = r0_tail.eval_block(
                c_bytes,
                idx_hi,
                h_up0,
                f_prev0,
                &mut v_prev_h_up0,
                &mut v_e_prev0,
            );
            let (f_curr1, h_curr1) = r1_tail.eval_block(
                c_bytes,
                idx_hi,
                h_curr0,
                f_curr0,
                &mut v_prev_h_up1,
                &mut v_e_prev1,
            );
            _mm256_storeu_si256(f_ptr.add(col_offset).cast::<__m256i>(), f_curr1);
            _mm256_storeu_si256(h_ptr.add(col_offset).cast::<__m256i>(), h_curr1);
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    #[expect(
        clippy::cast_ptr_alignment,
        reason = "_mm256_loadu_si256 and _mm256_storeu_si256 support arbitrary unaligned byte addresses"
    )]
    unsafe fn step_single_row(
        &self,
        row: &PrecomputedSimdRowI16,
        h0: i16,
        e_open: i16,
        e_ext: i16,
        h_ptr: *mut i16,
        f_ptr: *mut i16,
    ) {
        use core::arch::x86_64::{
            __m256i, _mm256_loadu_si256, _mm256_set1_epi16, _mm256_storeu_si256,
        };

        let num_blocks = self.c_chunks.len();

        // SAFETY: `h_ptr` and `f_ptr` have `centroid_len + 17` elements (`num_blocks * 16 + 1`).
        unsafe {
            let r = Avx2PreparedRowI16::from_precomputed(row, e_open, e_ext);
            let r_tail =
                r.with_tail_f_mask(self.v_f_open_last, self.v_f_ext_last, self.v_last_mask);
            let prev_h_diag = *h_ptr;
            *h_ptr = h0;
            *f_ptr = NEG_INF_I16;

            let e_in0 = select_max_i16(
                NEG_INF_I16.saturating_add(e_ext),
                h0.saturating_add(e_open.saturating_add(e_ext)),
            );
            let mut v_prev_h_up = _mm256_set1_epi16(prev_h_diag);
            let mut v_e_prev = _mm256_set1_epi16(e_in0);

            for (b, &(c_bytes, idx_hi)) in self.c_chunks.iter().enumerate().take(num_blocks - 1) {
                let col_offset = b * 16 + 1;
                let h_up = _mm256_loadu_si256(h_ptr.add(col_offset).cast::<__m256i>());
                let f_prev = _mm256_loadu_si256(f_ptr.add(col_offset).cast::<__m256i>());
                let (f_curr, h_curr) = r.eval_block(
                    c_bytes,
                    idx_hi,
                    h_up,
                    f_prev,
                    &mut v_prev_h_up,
                    &mut v_e_prev,
                );
                _mm256_storeu_si256(f_ptr.add(col_offset).cast::<__m256i>(), f_curr);
                _mm256_storeu_si256(h_ptr.add(col_offset).cast::<__m256i>(), h_curr);
            }

            let last_b = num_blocks - 1;
            let (c_bytes, idx_hi) = self.c_chunks[last_b];
            let col_offset = last_b * 16 + 1;
            let h_up = _mm256_loadu_si256(h_ptr.add(col_offset).cast::<__m256i>());
            let f_prev = _mm256_loadu_si256(f_ptr.add(col_offset).cast::<__m256i>());
            let (f_curr, h_curr) = r_tail.eval_block(
                c_bytes,
                idx_hi,
                h_up,
                f_prev,
                &mut v_prev_h_up,
                &mut v_e_prev,
            );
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
unsafe fn score_uniform_i16_matrix_avx2(
    rows: &[PrecomputedSimdRowI16],
    centroid: &[Residue],
    h_row: &mut [i16],
    f_row: &mut [i16],
) -> i32 {
    use core::arch::x86_64::{
        __m128i, _mm_loadu_si128, _mm_set1_epi8, _mm_setzero_si128, _mm_sub_epi8,
        _mm256_cmpeq_epi16, _mm256_set1_epi16, _mm256_setr_epi16,
    };

    const GAP_EXT_I16: i16 = -1;
    const MAX_BLOCKS: usize = MAX_I16_SCORE_ONLY_DP_LEN / 16;

    let query_len = rows.len();
    let centroid_len = centroid.len();
    let free_query_overhang = true;
    let free_target_overhang = true;
    if free_target_overhang {
        h_row[centroid_len] = NEG_INF_I16;
    }

    let num_blocks = centroid_len.div_ceil(16);
    let full_blocks = centroid_len / 16;
    let rem = centroid_len & 15;
    let c_u8 = residue_slice_as_u8(centroid);
    let c_ptr = c_u8.as_ptr();

    // SAFETY: `centroid_len <= MAX_I16_SCORE_ONLY_DP_LEN` (`1024`), so `num_blocks <= MAX_BLOCKS` (`64`).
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
        let (f_open_last, f_ext_last) = if free_query_overhang {
            (0i16, 0i16)
        } else {
            (GAP_EXT_I16, GAP_EXT_I16)
        };
        let ctx = Avx2UniformDpCtx {
            c_chunks: &c_chunks[..num_blocks],
            v_f_open_last: _mm256_set1_epi16(f_open_last),
            v_f_ext_last: _mm256_set1_epi16(f_ext_last),
            v_last_mask,
            free_query_overhang,
        };

        let h_ptr = h_row.as_mut_ptr();
        let f_ptr = f_row.as_mut_ptr();
        let interior_len = query_len - 1;
        let mut q_idx = 0usize;

        while q_idx + 2 <= interior_len {
            ctx.step_two_rows(&rows[q_idx], &rows[q_idx + 1], q_idx, h_ptr, f_ptr);
            q_idx += 2;
        }

        while q_idx < query_len {
            let row = &rows[q_idx];
            let is_last_q = q_idx + 1 == query_len;
            let h0 = if free_query_overhang {
                if is_last_q { NEG_INF_I16 } else { 0i16 }
            } else {
                i16::try_from(q_idx + 1)
                    .unwrap_or(i16::MAX)
                    .saturating_mul(GAP_EXT_I16)
            };
            let (e_open, e_ext) = if is_last_q {
                if free_target_overhang {
                    (0i16, 0i16)
                } else if free_query_overhang {
                    (row.gap_open, row.gap_ext)
                } else {
                    (GAP_EXT_I16, GAP_EXT_I16)
                }
            } else {
                (row.gap_open, row.gap_ext)
            };

            ctx.step_single_row(row, h0, e_open, e_ext, h_ptr, f_ptr);
            q_idx += 1;
        }
    }

    i32::from(h_row[centroid_len]).max(0)
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
struct NeonUniformDpCtx<'a> {
    c_chunks: &'a [core::arch::aarch64::uint8x8_t],
    v_f_open_last: core::arch::aarch64::int16x8_t,
    v_f_ext_last: core::arch::aarch64::int16x8_t,
    v_last_mask: core::arch::aarch64::uint16x8_t,
    v_neg_inf: core::arch::aarch64::int16x8_t,
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
impl NeonUniformDpCtx<'_> {
    #[inline]
    unsafe fn step_row(
        &self,
        row: &PrecomputedSimdRowI16,
        h0: i16,
        e_open: i16,
        e_ext: i16,
        h_ptr: *mut i16,
        f_ptr: *mut i16,
    ) {
        use core::arch::aarch64::{
            uint8x16x2_t, vbslq_s16, vdupq_n_s16, vgetq_lane_s16, vld1q_s16, vld1q_u8, vmaxq_s16,
            vmovl_s8, vqaddq_s16, vqtbl2_u8, vreinterpret_s8_u8, vsetq_lane_s16, vst1q_s16,
        };

        let num_blocks = self.c_chunks.len();

        // SAFETY: `neon` is enabled on `aarch64`; caller guarantees `h_ptr` and `f_ptr` have
        // `>= centroid_len + 9` elements (`>= num_blocks * 8 + 1`).
        unsafe {
            let f_first = row.gap_open.saturating_add(row.gap_ext);
            let e_first = e_open.saturating_add(e_ext);
            let lut_tbl = uint8x16x2_t(
                vld1q_u8(row.lut_lo.as_ptr().cast::<u8>()),
                vld1q_u8(row.lut_hi.as_ptr().cast::<u8>()),
            );
            let v_f_open = vdupq_n_s16(f_first);
            let v_f_ext = vdupq_n_s16(row.gap_ext);
            let v_f_open_tail = vbslq_s16(self.v_last_mask, self.v_f_open_last, v_f_open);
            let v_f_ext_tail = vbslq_s16(self.v_last_mask, self.v_f_ext_last, v_f_ext);
            let v_e_open = vdupq_n_s16(e_first);
            let v_e_ext = vdupq_n_s16(e_ext);
            let v_2e_ext = vdupq_n_s16(e_ext.saturating_mul(2));
            let v_4e_ext = vdupq_n_s16(e_ext.saturating_mul(4));

            let mut prev_h_diag = *h_ptr;
            *h_ptr = h0;
            *f_ptr = NEG_INF_I16;

            let mut e_val = NEG_INF_I16;
            let mut h_left = h0;

            for (b, &c_bytes) in self.c_chunks.iter().enumerate().take(num_blocks) {
                let col_offset = b * 8;
                let (cur_f_open, cur_f_ext) = if b + 1 == num_blocks {
                    (v_f_open_tail, v_f_ext_tail)
                } else {
                    (v_f_open, v_f_ext)
                };

                let next_prev_h_diag = *h_ptr.add(col_offset + 8);
                let h_diag = vsetq_lane_s16::<0>(prev_h_diag, vld1q_s16(h_ptr.add(col_offset)));
                let h_up = vld1q_s16(h_ptr.add(col_offset + 1));
                let f_prev = vld1q_s16(f_ptr.add(col_offset + 1));

                let v_sub = vmovl_s8(vreinterpret_s8_u8(vqtbl2_u8(lut_tbl, c_bytes)));

                let f_curr = vmaxq_s16(vqaddq_s16(f_prev, cur_f_ext), vqaddq_s16(h_up, cur_f_open));
                vst1q_s16(f_ptr.add(col_offset + 1), f_curr);

                let v_curr = vmaxq_s16(vqaddq_s16(h_diag, v_sub), f_curr);
                let e_in =
                    select_max_i16(e_val.saturating_add(e_ext), h_left.saturating_add(e_first));
                let v_open = vqaddq_s16(v_curr, v_e_open);
                let e_vec = kogge_stone_e_scan_i16_neon(
                    v_open,
                    e_in,
                    v_e_ext,
                    v_2e_ext,
                    v_4e_ext,
                    self.v_neg_inf,
                );

                let h_curr = vmaxq_s16(v_curr, e_vec);
                vst1q_s16(h_ptr.add(col_offset + 1), h_curr);

                e_val = vgetq_lane_s16::<7>(e_vec);
                h_left = vgetq_lane_s16::<7>(h_curr);
                prev_h_diag = next_prev_h_diag;
            }
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "last_lane is masked by & 7 (0..=7) which fits strictly in i16"
)]
unsafe fn score_uniform_i16_matrix_neon(
    rows: &[PrecomputedSimdRowI16],
    centroid: &[Residue],
    h_row: &mut [i16],
    f_row: &mut [i16],
) -> i32 {
    use core::arch::aarch64::{vceqq_s16, vdup_n_u8, vdupq_n_s16, vld1_u8, vld1q_s16};

    const GAP_EXT_I16: i16 = -1;
    const MAX_BLOCKS: usize = MAX_I16_SCORE_ONLY_DP_LEN / 8;
    const LANE_IDS: [i16; 8] = [0, 1, 2, 3, 4, 5, 6, 7];

    let query_len = rows.len();
    let centroid_len = centroid.len();
    let free_query_overhang = true;
    let free_target_overhang = true;
    if free_target_overhang {
        h_row[centroid_len] = NEG_INF_I16;
    }

    let num_blocks = centroid_len.div_ceil(8);
    let full_blocks = centroid_len / 8;
    let rem = centroid_len & 7;
    let c_u8 = residue_slice_as_u8(centroid);
    let c_ptr = c_u8.as_ptr();

    // SAFETY: `centroid_len <= MAX_I16_SCORE_ONLY_DP_LEN` (`1024`), so `num_blocks <= MAX_BLOCKS` (`128`),
    // and `neon` is enabled on `aarch64`.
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
        let (f_open_last, f_ext_last) = if free_query_overhang {
            (0i16, 0i16)
        } else {
            (GAP_EXT_I16, GAP_EXT_I16)
        };
        let ctx = NeonUniformDpCtx {
            c_chunks: &c_chunks[..num_blocks],
            v_f_open_last: vdupq_n_s16(f_open_last),
            v_f_ext_last: vdupq_n_s16(f_ext_last),
            v_last_mask,
            v_neg_inf: vdupq_n_s16(NEG_INF_I16),
        };

        let h_ptr = h_row.as_mut_ptr();
        let f_ptr = f_row.as_mut_ptr();

        for (q_idx, row) in rows.iter().enumerate() {
            let is_last_q = q_idx + 1 == query_len;
            let h0 = if free_query_overhang {
                if is_last_q { NEG_INF_I16 } else { 0i16 }
            } else {
                i16::try_from(q_idx + 1)
                    .unwrap_or(i16::MAX)
                    .saturating_mul(GAP_EXT_I16)
            };
            let (e_open, e_ext) = if is_last_q {
                if free_target_overhang {
                    (0i16, 0i16)
                } else if free_query_overhang {
                    (row.gap_open, row.gap_ext)
                } else {
                    (GAP_EXT_I16, GAP_EXT_I16)
                }
            } else {
                (row.gap_open, row.gap_ext)
            };

            ctx.step_row(row, h0, e_open, e_ext, h_ptr, f_ptr);
        }
    }

    i32::from(h_row[centroid_len]).max(0)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
struct WasmUniformDpCtx<'a> {
    c_chunks: &'a [(core::arch::wasm32::v128, core::arch::wasm32::v128)],
    v_f_open_last: core::arch::wasm32::v128,
    v_f_ext_last: core::arch::wasm32::v128,
    v_last_mask: core::arch::wasm32::v128,
    v_neg_inf: core::arch::wasm32::v128,
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
impl WasmUniformDpCtx<'_> {
    #[inline]
    #[expect(
        clippy::cast_ptr_alignment,
        reason = "v128_load and v128_store support arbitrary unaligned byte addresses"
    )]
    unsafe fn step_row(
        &self,
        row: &PrecomputedSimdRowI16,
        h0: i16,
        e_open: i16,
        e_ext: i16,
        h_ptr: *mut i16,
        f_ptr: *mut i16,
    ) {
        use core::arch::wasm32::{
            i8x16_swizzle, i16x8_add_sat, i16x8_extend_low_i8x16, i16x8_extract_lane, i16x8_max,
            i16x8_replace_lane, i16x8_shuffle, i16x8_splat, v128, v128_bitselect, v128_load,
            v128_or, v128_store,
        };

        let num_blocks = self.c_chunks.len();

        // SAFETY: `h_ptr` and `f_ptr` have `centroid_len + 17` elements.
        unsafe {
            let f_first = row.gap_open.saturating_add(row.gap_ext);
            let e_first = e_open.saturating_add(e_ext);
            let lut_lo = v128_load(row.lut_lo.as_ptr().cast::<v128>());
            let lut_hi = v128_load(row.lut_hi.as_ptr().cast::<v128>());
            let v_f_open = i16x8_splat(f_first);
            let v_f_ext = i16x8_splat(row.gap_ext);
            let v_f_open_tail = v128_bitselect(self.v_f_open_last, v_f_open, self.v_last_mask);
            let v_f_ext_tail = v128_bitselect(self.v_f_ext_last, v_f_ext, self.v_last_mask);
            let v_e_open = i16x8_splat(e_first);
            let v_e_ext = i16x8_splat(e_ext);
            let v_2e_ext = i16x8_splat(e_ext.saturating_mul(2));
            let v_4e_ext = i16x8_splat(e_ext.saturating_mul(4));

            let mut prev_h_diag = *h_ptr;
            *h_ptr = h0;
            *f_ptr = NEG_INF_I16;

            let mut e_val = NEG_INF_I16;
            let mut h_left = h0;

            for (b, &(c_bytes, idx_hi)) in self.c_chunks.iter().enumerate().take(num_blocks) {
                let col_offset = b * 8;
                let (cur_f_open, cur_f_ext) = if b + 1 == num_blocks {
                    (v_f_open_tail, v_f_ext_tail)
                } else {
                    (v_f_open, v_f_ext)
                };

                let next_prev_h_diag = *h_ptr.add(col_offset + 8);
                let h_diag_raw = v128_load(h_ptr.add(col_offset).cast::<v128>());
                let h_diag = i16x8_replace_lane::<0>(h_diag_raw, prev_h_diag);
                let h_up = v128_load(h_ptr.add(col_offset + 1).cast::<v128>());
                let f_prev = v128_load(f_ptr.add(col_offset + 1).cast::<v128>());

                let sub_i8 = v128_or(
                    i8x16_swizzle(lut_lo, c_bytes),
                    i8x16_swizzle(lut_hi, idx_hi),
                );
                let v_sub = i16x8_extend_low_i8x16(sub_i8);

                let f_curr = i16x8_max(
                    i16x8_add_sat(f_prev, cur_f_ext),
                    i16x8_add_sat(h_up, cur_f_open),
                );
                v128_store(f_ptr.add(col_offset + 1).cast::<v128>(), f_curr);

                let diag = i16x8_add_sat(h_diag, v_sub);
                let v_curr = i16x8_max(diag, f_curr);

                let e_in =
                    select_max_i16(e_val.saturating_add(e_ext), h_left.saturating_add(e_first));
                let v_open = i16x8_add_sat(v_curr, v_e_open);
                let a = i16x8_replace_lane::<0>(
                    i16x8_shuffle::<0, 0, 1, 2, 3, 4, 5, 6>(v_open, v_open),
                    e_in,
                );
                let a_ext = i16x8_add_sat(a, v_e_ext);
                let t1 = i16x8_shuffle::<0, 8, 9, 10, 11, 12, 13, 14>(self.v_neg_inf, a_ext);
                let s1 = i16x8_max(a, t1);
                let s1_ext2 = i16x8_add_sat(s1, v_2e_ext);
                let t2 = i16x8_shuffle::<0, 1, 8, 9, 10, 11, 12, 13>(self.v_neg_inf, s1_ext2);
                let s2 = i16x8_max(s1, t2);
                let s2_ext4 = i16x8_add_sat(s2, v_4e_ext);
                let t4 = i16x8_shuffle::<0, 1, 2, 3, 8, 9, 10, 11>(self.v_neg_inf, s2_ext4);
                let e_vec = i16x8_max(s2, t4);

                let h_curr = i16x8_max(v_curr, e_vec);
                v128_store(h_ptr.add(col_offset + 1).cast::<v128>(), h_curr);

                e_val = i16x8_extract_lane::<7>(e_vec);
                h_left = i16x8_extract_lane::<7>(h_curr);
                prev_h_diag = next_prev_h_diag;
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
unsafe fn score_uniform_i16_matrix_wasm_simd128(
    rows: &[PrecomputedSimdRowI16],
    centroid: &[Residue],
    h_row: &mut [i16],
    f_row: &mut [i16],
) -> i32 {
    use core::arch::wasm32::{
        i8x16_splat, i8x16_sub, i16x8, i16x8_eq, i16x8_splat, v128_load64_zero,
    };

    const GAP_EXT_I16: i16 = -1;
    const MAX_BLOCKS: usize = MAX_I16_SCORE_ONLY_DP_LEN / 8;

    let query_len = rows.len();
    let centroid_len = centroid.len();
    let free_query_overhang = true;
    let free_target_overhang = true;
    if free_target_overhang {
        h_row[centroid_len] = NEG_INF_I16;
    }

    let num_blocks = centroid_len.div_ceil(8);
    let full_blocks = centroid_len / 8;
    let rem = centroid_len & 7;
    let c_u8 = residue_slice_as_u8(centroid);
    let c_ptr = c_u8.as_ptr();

    // SAFETY: `centroid_len <= MAX_I16_SCORE_ONLY_DP_LEN` (`1024`), so `num_blocks <= MAX_BLOCKS` (`128`).
    unsafe {
        let z128 = i16x8_splat(0);
        let v16 = i8x16_splat(16);
        let mut c_chunks = [(z128, z128); MAX_BLOCKS];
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
        let v_lanes = i16x8(0, 1, 2, 3, 4, 5, 6, 7);
        let v_last_mask = i16x8_eq(v_lanes, i16x8_splat(last_lane));
        let (f_open_last, f_ext_last) = if free_query_overhang {
            (0i16, 0i16)
        } else {
            (GAP_EXT_I16, GAP_EXT_I16)
        };
        let ctx = WasmUniformDpCtx {
            c_chunks: &c_chunks[..num_blocks],
            v_f_open_last: i16x8_splat(f_open_last),
            v_f_ext_last: i16x8_splat(f_ext_last),
            v_last_mask,
            v_neg_inf: i16x8_splat(NEG_INF_I16),
        };

        let h_ptr = h_row.as_mut_ptr();
        let f_ptr = f_row.as_mut_ptr();

        for (q_idx, row) in rows.iter().enumerate() {
            let is_last_q = q_idx + 1 == query_len;
            let h0 = if free_query_overhang {
                if is_last_q { NEG_INF_I16 } else { 0i16 }
            } else {
                i16::try_from(q_idx + 1)
                    .unwrap_or(i16::MAX)
                    .saturating_mul(GAP_EXT_I16)
            };
            let (e_open, e_ext) = if is_last_q {
                if free_target_overhang {
                    (0i16, 0i16)
                } else if free_query_overhang {
                    (row.gap_open, row.gap_ext)
                } else {
                    (GAP_EXT_I16, GAP_EXT_I16)
                }
            } else {
                (row.gap_open, row.gap_ext)
            };

            ctx.step_row(row, h0, e_open, e_ext, h_ptr, f_ptr);
        }
    }

    i32::from(h_row[centroid_len]).max(0)
}

/// 32-byte aligned 16-lane `i16` SIMD vector (`1 x __m256i` on `AVX2`, `2 x v128` on `wasm32 simd128`)
/// used by [`StripedPssmProfileI16`] (`INV-WAVE6-STRIPED-PSSM-DP-3`).
#[repr(C, align(32))]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SimdVecI16(pub [i16; 16]);

impl SimdVecI16 {
    pub const ZERO: Self = Self([0i16; 16]);
    pub const NEG_INF: Self = Self([NEG_INF_I16; 16]);

    #[inline]
    #[must_use]
    const fn splat(val: i16) -> Self {
        Self([val; 16])
    }

    #[inline]
    #[must_use]
    fn shift_left_1_lane(self, lane0: i16) -> Self {
        let mut out = [0i16; 16];
        out[0] = lane0;
        let mut k = 1usize;
        while k < 16 {
            out[k] = self.0[k - 1];
            k += 1;
        }
        Self(out)
    }

    #[inline]
    #[must_use]
    fn saturating_add(self, rhs: Self) -> Self {
        let mut out = [0i16; 16];
        for ((slot, &a), &b) in out.iter_mut().zip(&self.0).zip(&rhs.0) {
            *slot = a.saturating_add(b);
        }
        Self(out)
    }

    #[inline]
    #[must_use]
    fn max(self, rhs: Self) -> Self {
        let mut out = [0i16; 16];
        for ((slot, &a), &b) in out.iter_mut().zip(&self.0).zip(&rhs.0) {
            *slot = select_max_i16(a, b);
        }
        Self(out)
    }

    #[inline]
    #[must_use]
    fn blend_valid(self, mask: Self) -> Self {
        let mut out = [0i16; 16];
        for ((slot, &v), &m) in out.iter_mut().zip(&self.0).zip(&mask.0) {
            *slot = if m != 0 { v } else { NEG_INF_I16 };
        }
        Self(out)
    }

    #[inline]
    #[must_use]
    fn any_lane_gt(self, rhs: Self) -> bool {
        let mut k = 0usize;
        while k < 16 {
            if self.0[k] > rhs.0[k] {
                return true;
            }
            k += 1;
        }
        false
    }

    #[inline]
    #[must_use]
    fn horizontal_max(self) -> i16 {
        let mut m = self.0[0];
        let mut k = 1usize;
        while k < 16 {
            m = select_max_i16(m, self.0[k]);
            k += 1;
        }
        m
    }
}

/// Pre-transposed column-outer vertical Farrar striped 16-bit `i16` PSSM profile
/// (`INV-WAVE6-STRIPED-PSSM-DP-3`).
///
/// Packs `query_len` (`<= 1,024`) into `S = query_len.div_ceil(16)` segments of 16 `i16` lanes
/// where segment `seg in 0..S`, lane `k in 0..16` holds 0-based query position `q = k * S + seg`.
/// Substitution scores are stored directly as signed 16-bit `i16` values (`scores_q[aa] + q_bias`),
/// eliminating all `vpshufb` shuffle-LUT instructions, horizontal Kogge-Stone prefix scans, and
/// 8-bit `i8` bias clamping.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StripedPssmProfileI16 {
    query_len: usize,
    num_segs: usize,
    last_q_seg: usize,
    last_q_lane: usize,
    first_row_f_open: i16,
    sub_vecs: Box<[SimdVecI16]>,
    h_init_penalized: Box<[SimdVecI16]>,
    h_init_free_query: Box<[SimdVecI16]>,
    e_open_free_query: Box<[SimdVecI16]>,
    e_ext_free_query: Box<[SimdVecI16]>,
    e_open_free_target: Box<[SimdVecI16]>,
    e_ext_free_target: Box<[SimdVecI16]>,
    e_open_equal: Box<[SimdVecI16]>,
    e_ext_equal: Box<[SimdVecI16]>,
    next_f_open: Box<[SimdVecI16]>,
    next_f_ext: Box<[SimdVecI16]>,
    last_col_next_f_open: Box<[SimdVecI16]>,
    last_col_next_f_ext: Box<[SimdVecI16]>,
    valid_q_mask: Box<[SimdVecI16]>,
}

impl StripedPssmProfileI16 {
    /// Synthesizes a [`StripedPssmProfileI16`] for `rows` (`1 <= rows.len() <= MAX_I16_SCORE_ONLY_DP_LEN`),
    /// optional per-position `comp_bias`, and per-position `(gap_open, gap_ext)` penalties.
    #[must_use]
    pub fn try_new(
        rows: &[[i8; Residue::COUNT]],
        comp_bias: &[i8],
        col_gaps: &[(i16, i16)],
    ) -> Option<Self> {
        let query_len = rows.len();
        if query_len == 0 || query_len > MAX_I16_SCORE_ONLY_DP_LEN || col_gaps.len() < query_len {
            return None;
        }
        let num_segs = query_len.div_ceil(16);
        let last_q_seg = (query_len - 1) % num_segs;
        let last_q_lane = (query_len - 1) / num_segs;
        let first_row_f_open = col_gaps[0].0.saturating_add(col_gaps[0].1);

        let mut sub_vecs = vec![SimdVecI16::ZERO; Residue::COUNT * num_segs].into_boxed_slice();
        let mut h_init_penalized = vec![SimdVecI16::ZERO; num_segs].into_boxed_slice();
        let mut h_init_free_query = vec![SimdVecI16::NEG_INF; num_segs].into_boxed_slice();
        let mut e_open_free_query = vec![SimdVecI16::ZERO; num_segs].into_boxed_slice();
        let mut e_ext_free_query = vec![SimdVecI16::ZERO; num_segs].into_boxed_slice();
        let mut e_open_free_target = vec![SimdVecI16::ZERO; num_segs].into_boxed_slice();
        let mut e_ext_free_target = vec![SimdVecI16::ZERO; num_segs].into_boxed_slice();
        let mut e_open_equal = vec![SimdVecI16::ZERO; num_segs].into_boxed_slice();
        let mut e_ext_equal = vec![SimdVecI16::ZERO; num_segs].into_boxed_slice();
        let mut next_f_open = vec![SimdVecI16::ZERO; num_segs].into_boxed_slice();
        let mut next_f_ext = vec![SimdVecI16::splat(i16::MIN); num_segs].into_boxed_slice();
        let mut last_col_next_f_open = vec![SimdVecI16::ZERO; num_segs].into_boxed_slice();
        let mut last_col_next_f_ext =
            vec![SimdVecI16::splat(i16::MIN); num_segs].into_boxed_slice();
        let mut valid_q_mask = vec![SimdVecI16::ZERO; num_segs].into_boxed_slice();

        for seg in 0..num_segs {
            for k in 0..16 {
                let q = k * num_segs + seg;
                if q < query_len {
                    let q_bias = i16::from(comp_bias.get(q).copied().unwrap_or(0));
                    for aa in 0..Residue::COUNT {
                        sub_vecs[aa * num_segs + seg].0[k] =
                            i16::from(rows[q][aa]).saturating_add(q_bias);
                    }
                    valid_q_mask[seg].0[k] = -1i16;
                    h_init_penalized[seg].0[k] = -i16::try_from(q + 1).unwrap_or(i16::MAX);
                    h_init_free_query[seg].0[k] = if q + 1 == query_len {
                        NEG_INF_I16
                    } else {
                        0i16
                    };
                    let (go, ge) = col_gaps[q];
                    let go_first = go.saturating_add(ge);
                    if q + 1 == query_len {
                        e_open_free_query[seg].0[k] = 0;
                        e_ext_free_query[seg].0[k] = 0;
                        e_open_free_target[seg].0[k] = 0;
                        e_ext_free_target[seg].0[k] = 0;
                        e_open_equal[seg].0[k] = 0;
                        e_ext_equal[seg].0[k] = 0;
                    } else {
                        e_open_free_query[seg].0[k] = go_first;
                        e_ext_free_query[seg].0[k] = ge;
                        e_open_free_target[seg].0[k] = go_first;
                        e_ext_free_target[seg].0[k] = ge;
                        e_open_equal[seg].0[k] = go_first;
                        e_ext_equal[seg].0[k] = ge;
                    }
                }
                if q + 1 < query_len {
                    let (next_go, next_ge) = col_gaps[q + 1];
                    next_f_open[seg].0[k] = next_go.saturating_add(next_ge);
                    next_f_ext[seg].0[k] = next_ge;
                    last_col_next_f_open[seg].0[k] = 0;
                    last_col_next_f_ext[seg].0[k] = 0;
                }
            }
        }

        Some(Self {
            query_len,
            num_segs,
            last_q_seg,
            last_q_lane,
            first_row_f_open,
            sub_vecs,
            h_init_penalized,
            h_init_free_query,
            e_open_free_query,
            e_ext_free_query,
            e_open_free_target,
            e_ext_free_target,
            e_open_equal,
            e_ext_equal,
            next_f_open,
            next_f_ext,
            last_col_next_f_open,
            last_col_next_f_ext,
            valid_q_mask,
        })
    }

    /// Returns the number of query columns in the striped profile.
    #[inline]
    #[must_use]
    pub const fn query_len(&self) -> usize {
        self.query_len
    }

    #[inline]
    #[must_use]
    fn select_e_gap_vecs(&self, centroid_len: usize) -> (&[SimdVecI16], &[SimdVecI16]) {
        match self.query_len.cmp(&centroid_len) {
            core::cmp::Ordering::Greater => (&self.e_open_free_query, &self.e_ext_free_query),
            core::cmp::Ordering::Less => (&self.e_open_free_target, &self.e_ext_free_target),
            core::cmp::Ordering::Equal => (&self.e_open_equal, &self.e_ext_equal),
        }
    }
}

/// Evaluates the column-outer vertical Farrar striped 16-bit `i16` PSSM Gotoh DP recurrence
/// using scalar arithmetic (`INV-WAVE6-STRIPED-PSSM-DP-3`).
#[must_use]
pub fn score_striped_pssm_i16_scalar(profile: &StripedPssmProfileI16, centroid: &[Residue]) -> i32 {
    const MAX_SEGS: usize = MAX_I16_SCORE_ONLY_DP_LEN / 16;
    let query_len = profile.query_len;
    let centroid_len = centroid.len();
    if query_len == 0 || centroid_len == 0 {
        return 0;
    }
    let num_segs = profile.num_segs;
    let free_query_overhang = true;
    let free_target_overhang = true;
    let (e_open, e_ext) = profile.select_e_gap_vecs(centroid_len);

    let mut v_h = [SimdVecI16::ZERO; MAX_SEGS];
    let mut v_e = [SimdVecI16::NEG_INF; MAX_SEGS];
    let h_init = if free_query_overhang {
        &profile.h_init_free_query
    } else {
        &profile.h_init_penalized
    };
    v_h[..num_segs].copy_from_slice(h_init);
    let mut h_0_prev = 0i16;

    for (c_idx, &c_res) in centroid.iter().enumerate() {
        let is_last_col = c_idx + 1 == centroid_len;
        let h_0_curr = if free_target_overhang {
            if is_last_col { NEG_INF_I16 } else { 0i16 }
        } else {
            -i16::try_from(c_idx + 1).unwrap_or(i16::MAX)
        };
        let aa = c_res.as_usize();
        let sub_row = &profile.sub_vecs[aa * num_segs..(aa + 1) * num_segs];

        if is_last_col && free_query_overhang {
            let mut v_diag = v_h[num_segs - 1].shift_left_1_lane(h_0_prev);
            let mut v_max_w = SimdVecI16::NEG_INF;
            for seg in 0..num_segs {
                let h_prev = v_h[seg];
                let e_curr = v_e[seg]
                    .saturating_add(e_ext[seg])
                    .max(h_prev.saturating_add(e_open[seg]));
                let w_curr = v_diag
                    .saturating_add(sub_row[seg])
                    .max(e_curr)
                    .blend_valid(profile.valid_q_mask[seg]);
                v_max_w = v_max_w.max(w_curr);
                v_diag = h_prev;
            }
            return i32::from(select_max_i16(v_max_w.horizontal_max(), h_0_curr)).max(0);
        }

        let (nf_open, nf_ext, col_first_f_open) = if is_last_col {
            (
                &profile.last_col_next_f_open[..num_segs],
                &profile.last_col_next_f_ext[..num_segs],
                -1i16,
            )
        } else {
            (
                &profile.next_f_open[..num_segs],
                &profile.next_f_ext[..num_segs],
                profile.first_row_f_open,
            )
        };

        let mut v_diag = v_h[num_segs - 1].shift_left_1_lane(h_0_prev);
        let mut v_f =
            SimdVecI16::NEG_INF.shift_left_1_lane(h_0_curr.saturating_add(col_first_f_open));
        h_0_prev = h_0_curr;

        for seg in 0..num_segs {
            let h_prev = v_h[seg];
            let e_curr = v_e[seg]
                .saturating_add(e_ext[seg])
                .max(h_prev.saturating_add(e_open[seg]));
            v_e[seg] = e_curr;
            let w_curr = v_diag.saturating_add(sub_row[seg]).max(e_curr);
            let h_curr = w_curr.max(v_f);
            v_h[seg] = h_curr;
            v_f = v_f
                .saturating_add(nf_ext[seg])
                .max(h_curr.saturating_add(nf_open[seg]));
            v_diag = h_prev;
        }

        v_f = v_f.shift_left_1_lane(NEG_INF_I16);
        let mut seg = 0usize;
        loop {
            let old_h = v_h[seg];
            let thresh = old_h.saturating_add(nf_open[seg]);
            v_h[seg] = old_h.max(v_f);
            v_f = v_f.saturating_add(nf_ext[seg]);
            if !v_f.any_lane_gt(thresh) {
                break;
            }
            seg += 1;
            if seg == num_segs {
                seg = 0;
                v_f = v_f.shift_left_1_lane(NEG_INF_I16);
            }
        }
    }

    i32::from(v_h[profile.last_q_seg].0[profile.last_q_lane]).max(0)
}

/// Evaluates the column-outer vertical Farrar striped 16-bit `i16` PSSM Gotoh DP recurrence
/// using 16-lane `x86_64` `AVX2`, `2 x 8`-lane `aarch64` `NEON`, `2 x 8`-lane `wasm32` `simd128`,
/// or [`score_striped_pssm_i16_scalar`] (`INV-WAVE6-STRIPED-PSSM-DP-3`).
#[inline]
#[must_use]
pub fn score_striped_pssm_i16_simd(profile: &StripedPssmProfileI16, centroid: &[Residue]) -> i32 {
    if profile.query_len == 0 || centroid.is_empty() {
        return 0;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        if centroid.len() <= MAX_I16_SCORE_ONLY_DP_LEN {
            // SAFETY: `target_feature = "avx2"` is enabled and `profile.num_segs <= 64`.
            return unsafe { score_striped_pssm_i16_avx2(profile, centroid) };
        }
        score_striped_pssm_i16_scalar(profile, centroid)
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if centroid.len() <= MAX_I16_SCORE_ONLY_DP_LEN {
            // SAFETY: `neon` is enabled on `aarch64` and `profile.num_segs <= 64`.
            return unsafe { score_striped_pssm_i16_neon(profile, centroid) };
        }
        score_striped_pssm_i16_scalar(profile, centroid)
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if centroid.len() <= MAX_I16_SCORE_ONLY_DP_LEN {
            // SAFETY: `target_feature = "simd128"` is enabled and `profile.num_segs <= 64`.
            return unsafe { score_striped_pssm_i16_wasm_simd128(profile, centroid) };
        }
        score_striped_pssm_i16_scalar(profile, centroid)
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        score_striped_pssm_i16_scalar(profile, centroid)
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn load_avx2_vec(v: &SimdVecI16) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::{__m256i, _mm256_load_si256};
    // SAFETY: `SimdVecI16` is `#[repr(C, align(32))]` with 32 initialized bytes.
    unsafe { _mm256_load_si256(core::ptr::from_ref(v).cast::<__m256i>()) }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn shift_left_1_lane_avx2(
    v: core::arch::x86_64::__m256i,
    lane0: i16,
) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::{_mm256_alignr_epi8, _mm256_permute2x128_si256, _mm256_set1_epi16};
    let v_in = _mm256_set1_epi16(lane0);
    _mm256_alignr_epi8::<14>(v, _mm256_permute2x128_si256::<0x20>(v_in, v))
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "_mm_extract_epi16 extracts a 16-bit lane zero-extended to i32; casting to i16 recovers the signed i16 lane"
)]
unsafe fn horizontal_max_i16_avx2(v: core::arch::x86_64::__m256i) -> i16 {
    use core::arch::x86_64::{
        _mm_extract_epi16, _mm_max_epi16, _mm_srli_si128, _mm256_castsi256_si128,
        _mm256_extracti128_si256,
    };
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256::<1>(v);
    let mut m = _mm_max_epi16(lo, hi);
    m = _mm_max_epi16(m, _mm_srli_si128::<8>(m));
    m = _mm_max_epi16(m, _mm_srli_si128::<4>(m));
    m = _mm_max_epi16(m, _mm_srli_si128::<2>(m));
    _mm_extract_epi16::<0>(m) as i16
}

#[cfg(any(
    all(target_arch = "x86_64", target_feature = "avx2"),
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[derive(Copy, Clone)]
struct StripedColStepParams<'a> {
    sub_row: &'a [SimdVecI16],
    e_open: &'a [SimdVecI16],
    e_ext: &'a [SimdVecI16],
    nf_open: &'a [SimdVecI16],
    nf_ext: &'a [SimdVecI16],
    h_0_prev: i16,
    f_init_0: i16,
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn eval_striped_col_avx2(
    num_segs: usize,
    v_h: &mut [core::arch::x86_64::__m256i],
    v_e: &mut [core::arch::x86_64::__m256i],
    p: StripedColStepParams<'_>,
) {
    use core::arch::x86_64::{
        _mm256_adds_epi16, _mm256_cmpgt_epi16, _mm256_max_epi16, _mm256_movemask_epi8,
        _mm256_set1_epi16,
    };
    // SAFETY: Caller guarantees `num_segs <= v_h.len()` and all slices have length `>= num_segs`.
    unsafe {
        let v_neg_inf = _mm256_set1_epi16(NEG_INF_I16);
        let mut v_diag = shift_left_1_lane_avx2(v_h[num_segs - 1], p.h_0_prev);
        let mut v_f = shift_left_1_lane_avx2(v_neg_inf, p.f_init_0);

        for seg in 0..num_segs {
            let h_prev = v_h[seg];
            let e_curr = _mm256_max_epi16(
                _mm256_adds_epi16(v_e[seg], load_avx2_vec(&p.e_ext[seg])),
                _mm256_adds_epi16(h_prev, load_avx2_vec(&p.e_open[seg])),
            );
            v_e[seg] = e_curr;
            let w_curr = _mm256_max_epi16(
                _mm256_adds_epi16(v_diag, load_avx2_vec(&p.sub_row[seg])),
                e_curr,
            );
            let h_curr = _mm256_max_epi16(w_curr, v_f);
            v_h[seg] = h_curr;
            v_f = _mm256_max_epi16(
                _mm256_adds_epi16(v_f, load_avx2_vec(&p.nf_ext[seg])),
                _mm256_adds_epi16(h_curr, load_avx2_vec(&p.nf_open[seg])),
            );
            v_diag = h_prev;
        }

        v_f = shift_left_1_lane_avx2(v_f, NEG_INF_I16);
        let mut seg = 0usize;
        loop {
            let old_h = v_h[seg];
            let thresh = _mm256_adds_epi16(old_h, load_avx2_vec(&p.nf_open[seg]));
            v_h[seg] = _mm256_max_epi16(old_h, v_f);
            v_f = _mm256_adds_epi16(v_f, load_avx2_vec(&p.nf_ext[seg]));
            if _mm256_movemask_epi8(_mm256_cmpgt_epi16(v_f, thresh)) == 0 {
                break;
            }
            seg += 1;
            if seg == num_segs {
                seg = 0;
                v_f = shift_left_1_lane_avx2(v_f, NEG_INF_I16);
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn score_striped_pssm_i16_avx2(
    profile: &StripedPssmProfileI16,
    centroid: &[Residue],
) -> i32 {
    use core::arch::x86_64::{
        __m256i, _mm256_adds_epi16, _mm256_blendv_epi8, _mm256_max_epi16, _mm256_set1_epi16,
        _mm256_store_si256,
    };

    const MAX_SEGS: usize = MAX_I16_SCORE_ONLY_DP_LEN / 16;
    let centroid_len = centroid.len();
    let num_segs = profile.num_segs;
    let free_query_overhang = true;
    let free_target_overhang = true;
    let (e_open, e_ext) = profile.select_e_gap_vecs(centroid_len);
    let h_init = if free_query_overhang {
        &profile.h_init_free_query
    } else {
        &profile.h_init_penalized
    };

    // SAFETY: `target_feature = "avx2"` is enabled; `num_segs <= MAX_SEGS` (`64`).
    unsafe {
        let v_neg_inf = _mm256_set1_epi16(NEG_INF_I16);
        let mut v_h = [v_neg_inf; MAX_SEGS];
        let mut v_e = [v_neg_inf; MAX_SEGS];
        for seg in 0..num_segs {
            v_h[seg] = load_avx2_vec(&h_init[seg]);
        }
        let mut h_0_prev = 0i16;

        for (c_idx, &c_res) in centroid.iter().enumerate() {
            let is_last_col = c_idx + 1 == centroid_len;
            let h_0_curr = if free_target_overhang {
                if is_last_col { NEG_INF_I16 } else { 0i16 }
            } else {
                -i16::try_from(c_idx + 1).unwrap_or(i16::MAX)
            };
            let aa = c_res.as_usize();
            let sub_row = &profile.sub_vecs[aa * num_segs..(aa + 1) * num_segs];

            if is_last_col && free_query_overhang {
                let mut v_diag = shift_left_1_lane_avx2(v_h[num_segs - 1], h_0_prev);
                let mut v_max_w = v_neg_inf;
                for seg in 0..num_segs {
                    let h_prev = v_h[seg];
                    let e_curr = _mm256_max_epi16(
                        _mm256_adds_epi16(v_e[seg], load_avx2_vec(&e_ext[seg])),
                        _mm256_adds_epi16(h_prev, load_avx2_vec(&e_open[seg])),
                    );
                    let w_curr = _mm256_max_epi16(
                        _mm256_adds_epi16(v_diag, load_avx2_vec(&sub_row[seg])),
                        e_curr,
                    );
                    let w_valid = _mm256_blendv_epi8(
                        v_neg_inf,
                        w_curr,
                        load_avx2_vec(&profile.valid_q_mask[seg]),
                    );
                    v_max_w = _mm256_max_epi16(v_max_w, w_valid);
                    v_diag = h_prev;
                }
                return i32::from(select_max_i16(horizontal_max_i16_avx2(v_max_w), h_0_curr))
                    .max(0);
            }

            let (nf_open, nf_ext, col_first_f_open) = if is_last_col {
                (
                    &profile.last_col_next_f_open[..num_segs],
                    &profile.last_col_next_f_ext[..num_segs],
                    -1i16,
                )
            } else {
                (
                    &profile.next_f_open[..num_segs],
                    &profile.next_f_ext[..num_segs],
                    profile.first_row_f_open,
                )
            };
            let f_init_0 = h_0_curr.saturating_add(col_first_f_open);
            eval_striped_col_avx2(
                num_segs,
                &mut v_h[..num_segs],
                &mut v_e[..num_segs],
                StripedColStepParams {
                    sub_row,
                    e_open,
                    e_ext,
                    nf_open,
                    nf_ext,
                    h_0_prev,
                    f_init_0,
                },
            );
            h_0_prev = h_0_curr;
        }

        let mut last_seg = SimdVecI16::ZERO;
        _mm256_store_si256(
            core::ptr::from_mut(&mut last_seg).cast::<__m256i>(),
            v_h[profile.last_q_seg],
        );
        i32::from(last_seg.0[profile.last_q_lane]).max(0)
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[derive(Copy, Clone)]
struct NeonVecI16Pair {
    lo: core::arch::aarch64::int16x8_t,
    hi: core::arch::aarch64::int16x8_t,
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
impl NeonVecI16Pair {
    #[inline]
    unsafe fn splat(val: i16) -> Self {
        // SAFETY: `neon` is enabled on `aarch64`.
        let v = unsafe { core::arch::aarch64::vdupq_n_s16(val) };
        Self { lo: v, hi: v }
    }

    #[inline]
    unsafe fn load(v: &SimdVecI16) -> Self {
        use core::arch::aarch64::vld1q_s16;
        let ptr = v.0.as_ptr();
        // SAFETY: `v.0` has 16 initialized `i16` elements (`32` bytes), and `neon` is enabled.
        unsafe {
            Self {
                lo: vld1q_s16(ptr),
                hi: vld1q_s16(ptr.add(8)),
            }
        }
    }

    #[inline]
    unsafe fn store(self, out: &mut SimdVecI16) {
        use core::arch::aarch64::vst1q_s16;
        let ptr = out.0.as_mut_ptr();
        // SAFETY: `out.0` has 16 writable `i16` elements (`32` bytes), and `neon` is enabled.
        unsafe {
            vst1q_s16(ptr, self.lo);
            vst1q_s16(ptr.add(8), self.hi);
        }
    }

    #[inline]
    unsafe fn shift_left_1_lane(self, lane0: i16) -> Self {
        use core::arch::aarch64::{vdupq_n_s16, vextq_s16};
        // SAFETY: `neon` is enabled on `aarch64`; pure register shifts.
        unsafe {
            Self {
                lo: vextq_s16::<7>(vdupq_n_s16(lane0), self.lo),
                hi: vextq_s16::<7>(self.lo, self.hi),
            }
        }
    }

    #[inline]
    unsafe fn adds(self, rhs: Self) -> Self {
        use core::arch::aarch64::vqaddq_s16;
        // SAFETY: `neon` is enabled on `aarch64`.
        unsafe {
            Self {
                lo: vqaddq_s16(self.lo, rhs.lo),
                hi: vqaddq_s16(self.hi, rhs.hi),
            }
        }
    }

    #[inline]
    unsafe fn max(self, rhs: Self) -> Self {
        use core::arch::aarch64::vmaxq_s16;
        // SAFETY: `neon` is enabled on `aarch64`.
        unsafe {
            Self {
                lo: vmaxq_s16(self.lo, rhs.lo),
                hi: vmaxq_s16(self.hi, rhs.hi),
            }
        }
    }

    #[inline]
    unsafe fn blend_valid(self, mask: Self, neg_inf: Self) -> Self {
        use core::arch::aarch64::{vbslq_s16, vreinterpretq_u16_s16};
        // SAFETY: `neon` is enabled on `aarch64`; `mask` lanes are `-1` (`0xFFFF`) or `0`.
        unsafe {
            Self {
                lo: vbslq_s16(vreinterpretq_u16_s16(mask.lo), self.lo, neg_inf.lo),
                hi: vbslq_s16(vreinterpretq_u16_s16(mask.hi), self.hi, neg_inf.hi),
            }
        }
    }

    #[inline]
    unsafe fn any_lane_gt(self, rhs: Self) -> bool {
        use core::arch::aarch64::{vcgtq_s16, vmaxvq_u16, vorrq_u16};
        // SAFETY: `neon` is enabled on `aarch64`.
        unsafe {
            let gt = vorrq_u16(vcgtq_s16(self.lo, rhs.lo), vcgtq_s16(self.hi, rhs.hi));
            vmaxvq_u16(gt) != 0
        }
    }

    #[inline]
    unsafe fn horizontal_max(self) -> i16 {
        use core::arch::aarch64::{vmaxq_s16, vmaxvq_s16};
        // SAFETY: `neon` is enabled on `aarch64`.
        unsafe { vmaxvq_s16(vmaxq_s16(self.lo, self.hi)) }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
unsafe fn eval_striped_col_neon(
    num_segs: usize,
    v_h: &mut [NeonVecI16Pair],
    v_e: &mut [NeonVecI16Pair],
    p: StripedColStepParams<'_>,
) {
    // SAFETY: Caller guarantees all slices have length `>= num_segs` and `neon` is enabled.
    unsafe {
        let v_neg_inf = NeonVecI16Pair::splat(NEG_INF_I16);
        let mut v_diag = v_h[num_segs - 1].shift_left_1_lane(p.h_0_prev);
        let mut v_f = v_neg_inf.shift_left_1_lane(p.f_init_0);

        for seg in 0..num_segs {
            let h_prev = v_h[seg];
            let e_curr = v_e[seg]
                .adds(NeonVecI16Pair::load(&p.e_ext[seg]))
                .max(h_prev.adds(NeonVecI16Pair::load(&p.e_open[seg])));
            v_e[seg] = e_curr;
            let w_curr = v_diag
                .adds(NeonVecI16Pair::load(&p.sub_row[seg]))
                .max(e_curr);
            let h_curr = w_curr.max(v_f);
            v_h[seg] = h_curr;
            v_f = v_f
                .adds(NeonVecI16Pair::load(&p.nf_ext[seg]))
                .max(h_curr.adds(NeonVecI16Pair::load(&p.nf_open[seg])));
            v_diag = h_prev;
        }

        v_f = v_f.shift_left_1_lane(NEG_INF_I16);
        let mut seg = 0usize;
        loop {
            let old_h = v_h[seg];
            let thresh = old_h.adds(NeonVecI16Pair::load(&p.nf_open[seg]));
            v_h[seg] = old_h.max(v_f);
            v_f = v_f.adds(NeonVecI16Pair::load(&p.nf_ext[seg]));
            if !v_f.any_lane_gt(thresh) {
                break;
            }
            seg += 1;
            if seg == num_segs {
                seg = 0;
                v_f = v_f.shift_left_1_lane(NEG_INF_I16);
            }
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
unsafe fn score_striped_pssm_i16_neon(
    profile: &StripedPssmProfileI16,
    centroid: &[Residue],
) -> i32 {
    const MAX_SEGS: usize = MAX_I16_SCORE_ONLY_DP_LEN / 16;
    let centroid_len = centroid.len();
    let num_segs = profile.num_segs;
    let free_query_overhang = true;
    let free_target_overhang = true;
    let (e_open, e_ext) = profile.select_e_gap_vecs(centroid_len);
    let h_init = if free_query_overhang {
        &profile.h_init_free_query
    } else {
        &profile.h_init_penalized
    };

    // SAFETY: `num_segs <= MAX_SEGS` (`64`), and `neon` is enabled on `aarch64`.
    unsafe {
        let v_neg_inf = NeonVecI16Pair::splat(NEG_INF_I16);
        let mut v_h = [v_neg_inf; MAX_SEGS];
        let mut v_e = [v_neg_inf; MAX_SEGS];
        for seg in 0..num_segs {
            v_h[seg] = NeonVecI16Pair::load(&h_init[seg]);
        }
        let mut h_0_prev = 0i16;

        for (c_idx, &c_res) in centroid.iter().enumerate() {
            let is_last_col = c_idx + 1 == centroid_len;
            let h_0_curr = if free_target_overhang {
                if is_last_col { NEG_INF_I16 } else { 0i16 }
            } else {
                -i16::try_from(c_idx + 1).unwrap_or(i16::MAX)
            };
            let aa = c_res.as_usize();
            let sub_row = &profile.sub_vecs[aa * num_segs..(aa + 1) * num_segs];

            if is_last_col && free_query_overhang {
                let mut v_diag = v_h[num_segs - 1].shift_left_1_lane(h_0_prev);
                let mut v_max_w = v_neg_inf;
                for seg in 0..num_segs {
                    let h_prev = v_h[seg];
                    let e_curr = v_e[seg]
                        .adds(NeonVecI16Pair::load(&e_ext[seg]))
                        .max(h_prev.adds(NeonVecI16Pair::load(&e_open[seg])));
                    let w_curr = v_diag
                        .adds(NeonVecI16Pair::load(&sub_row[seg]))
                        .max(e_curr)
                        .blend_valid(NeonVecI16Pair::load(&profile.valid_q_mask[seg]), v_neg_inf);
                    v_max_w = v_max_w.max(w_curr);
                    v_diag = h_prev;
                }
                return i32::from(select_max_i16(v_max_w.horizontal_max(), h_0_curr)).max(0);
            }

            let (nf_open, nf_ext, col_first_f_open) = if is_last_col {
                (
                    &profile.last_col_next_f_open[..num_segs],
                    &profile.last_col_next_f_ext[..num_segs],
                    -1i16,
                )
            } else {
                (
                    &profile.next_f_open[..num_segs],
                    &profile.next_f_ext[..num_segs],
                    profile.first_row_f_open,
                )
            };
            let f_init_0 = h_0_curr.saturating_add(col_first_f_open);
            eval_striped_col_neon(
                num_segs,
                &mut v_h[..num_segs],
                &mut v_e[..num_segs],
                StripedColStepParams {
                    sub_row,
                    e_open,
                    e_ext,
                    nf_open,
                    nf_ext,
                    h_0_prev,
                    f_init_0,
                },
            );
            h_0_prev = h_0_curr;
        }

        let mut last_seg = SimdVecI16::ZERO;
        v_h[profile.last_q_seg].store(&mut last_seg);
        i32::from(last_seg.0[profile.last_q_lane]).max(0)
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[derive(Copy, Clone)]
struct WasmVecI16Pair {
    lo: core::arch::wasm32::v128,
    hi: core::arch::wasm32::v128,
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
impl WasmVecI16Pair {
    #[inline]
    fn splat(val: i16) -> Self {
        use core::arch::wasm32::i16x8_splat;
        let v = i16x8_splat(val);
        Self { lo: v, hi: v }
    }

    #[inline]
    #[expect(
        clippy::cast_ptr_alignment,
        reason = "v128_load supports arbitrary unaligned byte addresses"
    )]
    unsafe fn load(v: &SimdVecI16) -> Self {
        use core::arch::wasm32::{v128, v128_load};
        let ptr = v.0.as_ptr();
        // SAFETY: `v.0` has 16 `i16` elements (`32` bytes).
        unsafe {
            Self {
                lo: v128_load(ptr.cast::<v128>()),
                hi: v128_load(ptr.add(8).cast::<v128>()),
            }
        }
    }

    #[inline]
    #[expect(
        clippy::cast_ptr_alignment,
        reason = "v128_store supports arbitrary unaligned byte addresses"
    )]
    unsafe fn store(self, out: &mut SimdVecI16) {
        use core::arch::wasm32::{v128, v128_store};
        let ptr = out.0.as_mut_ptr();
        // SAFETY: `out.0` has 16 writable `i16` elements (`32` bytes).
        unsafe {
            v128_store(ptr.cast::<v128>(), self.lo);
            v128_store(ptr.add(8).cast::<v128>(), self.hi);
        }
    }

    #[inline]
    fn shift_left_1_lane(self, lane0: i16) -> Self {
        use core::arch::wasm32::{i16x8_shuffle, i16x8_splat};
        let v_in = i16x8_splat(lane0);
        Self {
            lo: i16x8_shuffle::<0, 8, 9, 10, 11, 12, 13, 14>(v_in, self.lo),
            hi: i16x8_shuffle::<7, 8, 9, 10, 11, 12, 13, 14>(self.lo, self.hi),
        }
    }

    #[inline]
    fn adds(self, rhs: Self) -> Self {
        use core::arch::wasm32::i16x8_add_sat;
        Self {
            lo: i16x8_add_sat(self.lo, rhs.lo),
            hi: i16x8_add_sat(self.hi, rhs.hi),
        }
    }

    #[inline]
    fn max(self, rhs: Self) -> Self {
        use core::arch::wasm32::i16x8_max;
        Self {
            lo: i16x8_max(self.lo, rhs.lo),
            hi: i16x8_max(self.hi, rhs.hi),
        }
    }

    #[inline]
    fn blend_valid(self, mask: Self, neg_inf: Self) -> Self {
        use core::arch::wasm32::v128_bitselect;
        Self {
            lo: v128_bitselect(self.lo, neg_inf.lo, mask.lo),
            hi: v128_bitselect(self.hi, neg_inf.hi, mask.hi),
        }
    }

    #[inline]
    fn any_lane_gt(self, rhs: Self) -> bool {
        use core::arch::wasm32::{i16x8_gt, v128_any_true, v128_or};
        v128_any_true(v128_or(
            i16x8_gt(self.lo, rhs.lo),
            i16x8_gt(self.hi, rhs.hi),
        ))
    }

    #[inline]
    fn horizontal_max(self) -> i16 {
        use core::arch::wasm32::{i16x8_extract_lane, i16x8_max};
        let m8 = i16x8_max(self.lo, self.hi);
        let l0 = i16x8_extract_lane::<0>(m8);
        let l1 = i16x8_extract_lane::<1>(m8);
        let l2 = i16x8_extract_lane::<2>(m8);
        let l3 = i16x8_extract_lane::<3>(m8);
        let l4 = i16x8_extract_lane::<4>(m8);
        let l5 = i16x8_extract_lane::<5>(m8);
        let l6 = i16x8_extract_lane::<6>(m8);
        let l7 = i16x8_extract_lane::<7>(m8);
        l0.max(l1).max(l2.max(l3)).max(l4.max(l5).max(l6.max(l7)))
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
unsafe fn eval_striped_col_wasm(
    num_segs: usize,
    v_h: &mut [WasmVecI16Pair],
    v_e: &mut [WasmVecI16Pair],
    p: StripedColStepParams<'_>,
) {
    // SAFETY: Caller guarantees all slices have length `>= num_segs`.
    unsafe {
        let v_neg_inf = WasmVecI16Pair::splat(NEG_INF_I16);
        let mut v_diag = v_h[num_segs - 1].shift_left_1_lane(p.h_0_prev);
        let mut v_f = v_neg_inf.shift_left_1_lane(p.f_init_0);

        for seg in 0..num_segs {
            let h_prev = v_h[seg];
            let e_curr = v_e[seg]
                .adds(WasmVecI16Pair::load(&p.e_ext[seg]))
                .max(h_prev.adds(WasmVecI16Pair::load(&p.e_open[seg])));
            v_e[seg] = e_curr;
            let w_curr = v_diag
                .adds(WasmVecI16Pair::load(&p.sub_row[seg]))
                .max(e_curr);
            let h_curr = w_curr.max(v_f);
            v_h[seg] = h_curr;
            v_f = v_f
                .adds(WasmVecI16Pair::load(&p.nf_ext[seg]))
                .max(h_curr.adds(WasmVecI16Pair::load(&p.nf_open[seg])));
            v_diag = h_prev;
        }

        v_f = v_f.shift_left_1_lane(NEG_INF_I16);
        let mut seg = 0usize;
        loop {
            let old_h = v_h[seg];
            let thresh = old_h.adds(WasmVecI16Pair::load(&p.nf_open[seg]));
            v_h[seg] = old_h.max(v_f);
            v_f = v_f.adds(WasmVecI16Pair::load(&p.nf_ext[seg]));
            if !v_f.any_lane_gt(thresh) {
                break;
            }
            seg += 1;
            if seg == num_segs {
                seg = 0;
                v_f = v_f.shift_left_1_lane(NEG_INF_I16);
            }
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
unsafe fn score_striped_pssm_i16_wasm_simd128(
    profile: &StripedPssmProfileI16,
    centroid: &[Residue],
) -> i32 {
    const MAX_SEGS: usize = MAX_I16_SCORE_ONLY_DP_LEN / 16;
    let centroid_len = centroid.len();
    let num_segs = profile.num_segs;
    let free_query_overhang = true;
    let free_target_overhang = true;
    let (e_open, e_ext) = profile.select_e_gap_vecs(centroid_len);
    let h_init = if free_query_overhang {
        &profile.h_init_free_query
    } else {
        &profile.h_init_penalized
    };

    // SAFETY: `num_segs <= MAX_SEGS` (`64`).
    unsafe {
        let v_neg_inf = WasmVecI16Pair::splat(NEG_INF_I16);
        let mut v_h = [v_neg_inf; MAX_SEGS];
        let mut v_e = [v_neg_inf; MAX_SEGS];
        for seg in 0..num_segs {
            v_h[seg] = WasmVecI16Pair::load(&h_init[seg]);
        }
        let mut h_0_prev = 0i16;

        for (c_idx, &c_res) in centroid.iter().enumerate() {
            let is_last_col = c_idx + 1 == centroid_len;
            let h_0_curr = if free_target_overhang {
                if is_last_col { NEG_INF_I16 } else { 0i16 }
            } else {
                -i16::try_from(c_idx + 1).unwrap_or(i16::MAX)
            };
            let aa = c_res.as_usize();
            let sub_row = &profile.sub_vecs[aa * num_segs..(aa + 1) * num_segs];

            if is_last_col && free_query_overhang {
                let mut v_diag = v_h[num_segs - 1].shift_left_1_lane(h_0_prev);
                let mut v_max_w = v_neg_inf;
                for seg in 0..num_segs {
                    let h_prev = v_h[seg];
                    let e_curr = v_e[seg]
                        .adds(WasmVecI16Pair::load(&e_ext[seg]))
                        .max(h_prev.adds(WasmVecI16Pair::load(&e_open[seg])));
                    let w_curr = v_diag
                        .adds(WasmVecI16Pair::load(&sub_row[seg]))
                        .max(e_curr)
                        .blend_valid(WasmVecI16Pair::load(&profile.valid_q_mask[seg]), v_neg_inf);
                    v_max_w = v_max_w.max(w_curr);
                    v_diag = h_prev;
                }
                return i32::from(select_max_i16(v_max_w.horizontal_max(), h_0_curr)).max(0);
            }

            let (nf_open, nf_ext, col_first_f_open) = if is_last_col {
                (
                    &profile.last_col_next_f_open[..num_segs],
                    &profile.last_col_next_f_ext[..num_segs],
                    -1i16,
                )
            } else {
                (
                    &profile.next_f_open[..num_segs],
                    &profile.next_f_ext[..num_segs],
                    profile.first_row_f_open,
                )
            };
            let f_init_0 = h_0_curr.saturating_add(col_first_f_open);
            eval_striped_col_wasm(
                num_segs,
                &mut v_h[..num_segs],
                &mut v_e[..num_segs],
                StripedColStepParams {
                    sub_row,
                    e_open,
                    e_ext,
                    nf_open,
                    nf_ext,
                    h_0_prev,
                    f_init_0,
                },
            );
            h_0_prev = h_0_curr;
        }

        let mut last_seg = SimdVecI16::ZERO;
        v_h[profile.last_q_seg].store(&mut last_seg);
        i32::from(last_seg.0[profile.last_q_lane]).max(0)
    }
}

/// 32-byte-aligned 16-lane Farrar (2007) striped `i16` profile for true Local Smith–Waterman
/// Gotoh score-only Pass-1 gating (`query_len <= MAX_I16_SCORE_ONLY_DP_LEN`, `gap_open <= 0`,
/// `gap_ext <= 0`, saturation guard `>= 30_000` -> `None` for exact `i32` fallback).
#[derive(Clone, Debug)]
pub struct StripedLocalSwProfileI16 {
    query_len: usize,
    num_segs: usize,
    /// `Residue::COUNT * num_segs` striped substitution + bias vectors (`i16::MIN` on padding).
    sub_vecs: Vec<SimdVecI16>,
    /// Per-segment horizontal first-gap penalties (`g_open(q) + g_ext(q)`; `i16::MIN` on padding).
    e_open: Vec<SimdVecI16>,
    /// Per-segment horizontal gap-extension penalties (`g_ext(q)`; `i16::MIN` on padding).
    e_ext: Vec<SimdVecI16>,
    /// Per-segment vertical next-row first-gap penalties (`g_open(q+1) + g_ext(q+1)`; `i16::MIN`
    /// when `q + 1 >= query_len` so padding lanes never receive positive `F`).
    nf_open: Vec<SimdVecI16>,
    /// Per-segment vertical next-row extension penalties (`g_ext(q+1)`; `i16::MIN` when `q + 1 >= query_len`).
    nf_ext: Vec<SimdVecI16>,
}

impl StripedLocalSwProfileI16 {
    /// Saturation guard strictly below `i16::MAX - 127` (`32_640`) so any cell approaching `i16`
    /// overflow triggers an exact `i32` fallback before wrapping or clamping.
    pub const OVERFLOW_GUARD: i16 = 30_000;

    /// Builds a 16-lane striped `i16` Local SW profile from arbitrary per-column substitution and
    /// gap-penalty accessors. Returns `None` if `query_len == 0`, `query_len > 1024`, or any
    /// column violates `gap_open <= 0 && gap_ext <= 0 && gap_open + gap_ext < 0`.
    #[must_use]
    pub fn try_new_from_accessors<'a, R, B, G>(
        query_len: usize,
        row_fn: R,
        bias_fn: B,
        gap_fn: G,
    ) -> Option<Self>
    where
        R: Fn(usize) -> &'a [i8; Residue::COUNT],
        B: Fn(usize) -> i8,
        G: Fn(usize) -> (i16, i16),
    {
        if query_len == 0 || query_len > MAX_I16_SCORE_ONLY_DP_LEN {
            return None;
        }
        for q in 0..query_len {
            let (go, ge) = gap_fn(q);
            if go > 0 || ge > 0 || go.saturating_add(ge) >= 0 {
                return None;
            }
        }
        let num_segs = query_len.div_ceil(16);
        let pad = SimdVecI16([i16::MIN; 16]);
        let mut sub_vecs = vec![pad; Residue::COUNT * num_segs];
        let mut e_open = vec![pad; num_segs];
        let mut e_ext = vec![pad; num_segs];
        let mut nf_open = vec![pad; num_segs];
        let mut nf_ext = vec![pad; num_segs];

        for lane in 0..16 {
            for seg in 0..num_segs {
                let q = lane * num_segs + seg;
                if q >= query_len {
                    continue;
                }
                let row = row_fn(q);
                let q_bias = i16::from(bias_fn(q));
                for aa in 0..Residue::COUNT {
                    sub_vecs[aa * num_segs + seg].0[lane] =
                        i16::from(row[aa]).saturating_add(q_bias);
                }
                let (go, ge) = gap_fn(q);
                e_open[seg].0[lane] = go.saturating_add(ge);
                e_ext[seg].0[lane] = ge;
                if q + 1 < query_len {
                    let (ngo, nge) = gap_fn(q + 1);
                    nf_open[seg].0[lane] = ngo.saturating_add(nge);
                    nf_ext[seg].0[lane] = nge;
                }
            }
        }

        Some(Self {
            query_len,
            num_segs,
            sub_vecs,
            e_open,
            e_ext,
            nf_open,
            nf_ext,
        })
    }

    #[inline]
    #[must_use]
    pub const fn query_len(&self) -> usize {
        self.query_len
    }
}

#[inline]
const fn shift_left_1_lane_scalar(v: SimdVecI16, lane0: i16) -> SimdVecI16 {
    SimdVecI16([
        lane0, v.0[0], v.0[1], v.0[2], v.0[3], v.0[4], v.0[5], v.0[6], v.0[7], v.0[8], v.0[9],
        v.0[10], v.0[11], v.0[12], v.0[13], v.0[14],
    ])
}

/// Scalar reference for [`StripedLocalSwProfileI16`], returning `None` iff the `i16` saturation
/// guard (`>= 30_000`) is reached.
#[must_use]
pub fn score_striped_local_sw_i16_scalar(
    profile: &StripedLocalSwProfileI16,
    target: &[Residue],
) -> Option<i32> {
    let num_segs = profile.num_segs;
    if profile.query_len == 0 || target.is_empty() {
        return Some(0);
    }
    let mut v_h = [SimdVecI16::ZERO; MAX_I16_SCORE_ONLY_DP_LEN / 16];
    let mut v_e = [SimdVecI16::ZERO; MAX_I16_SCORE_ONLY_DP_LEN / 16];
    let mut max_score = 0i16;

    for &t_res in target {
        let sub_row =
            &profile.sub_vecs[t_res.as_usize() * num_segs..(t_res.as_usize() + 1) * num_segs];
        let mut v_diag = shift_left_1_lane_scalar(v_h[num_segs - 1], 0);
        let mut v_f = SimdVecI16::ZERO;

        for seg in 0..num_segs {
            let h_prev = v_h[seg];
            let mut e_curr = SimdVecI16::ZERO;
            let mut h_curr = SimdVecI16::ZERO;
            let mut f_next = SimdVecI16::ZERO;
            for lane in 0..16 {
                let ec = v_e[seg].0[lane]
                    .saturating_add(profile.e_ext[seg].0[lane])
                    .max(h_prev.0[lane].saturating_add(profile.e_open[seg].0[lane]))
                    .max(0);
                e_curr.0[lane] = ec;
                let diag = v_diag.0[lane].saturating_add(sub_row[seg].0[lane]);
                let hc = diag.max(ec).max(v_f.0[lane]);
                h_curr.0[lane] = hc;
                max_score = max_score.max(hc);
                f_next.0[lane] = v_f.0[lane]
                    .saturating_add(profile.nf_ext[seg].0[lane])
                    .max(hc.saturating_add(profile.nf_open[seg].0[lane]));
            }
            v_e[seg] = e_curr;
            v_h[seg] = h_curr;
            v_f = f_next;
            v_diag = h_prev;
        }

        v_f = shift_left_1_lane_scalar(v_f, 0);
        if v_f.0.iter().any(|&x| x > 0) {
            let mut seg = 0usize;
            loop {
                let old_h = v_h[seg];
                let mut any_gt = false;
                for lane in 0..16 {
                    let hc = old_h.0[lane].max(v_f.0[lane]);
                    v_h[seg].0[lane] = hc;
                    max_score = max_score.max(hc);
                    let thresh = old_h.0[lane]
                        .saturating_add(profile.nf_open[seg].0[lane])
                        .max(0);
                    let nf = v_f.0[lane].saturating_add(profile.nf_ext[seg].0[lane]);
                    v_f.0[lane] = nf;
                    if nf > thresh {
                        any_gt = true;
                    }
                }
                if !any_gt {
                    break;
                }
                seg += 1;
                if seg == num_segs {
                    seg = 0;
                    v_f = shift_left_1_lane_scalar(v_f, 0);
                    if !v_f.0.iter().any(|&x| x > 0) {
                        break;
                    }
                }
            }
        }
    }

    if max_score >= StripedLocalSwProfileI16::OVERFLOW_GUARD {
        None
    } else {
        Some(i32::from(max_score.max(0)))
    }
}

/// Evaluates exact Local Smith–Waterman Gotoh score for [`StripedLocalSwProfileI16`] using
/// 16-lane `x86_64` `AVX2`, `2 x 8`-lane `aarch64` `NEON`, `2 x 8`-lane `wasm32` `simd128`,
/// or [`score_striped_local_sw_i16_scalar`]. Returns `None` iff `i16` saturation (`>= 30_000`)
/// is reached so the caller can fall back to exact `i32`.
#[inline]
#[must_use]
pub fn score_striped_local_sw_i16_simd(
    profile: &StripedLocalSwProfileI16,
    target: &[Residue],
) -> Option<i32> {
    if profile.query_len == 0 || target.is_empty() {
        return Some(0);
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        // SAFETY: `target_feature = "avx2"` is enabled and `profile.num_segs <= 64`.
        unsafe { score_striped_local_sw_i16_avx2(profile, target) }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: `neon` is enabled on `aarch64` and `profile.num_segs <= 64`.
        unsafe { score_striped_local_sw_i16_neon(profile, target) }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        // SAFETY: `target_feature = "simd128"` is enabled and `profile.num_segs <= 64`.
        unsafe { score_striped_local_sw_i16_wasm_simd128(profile, target) }
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        score_striped_local_sw_i16_scalar(profile, target)
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn eval_local_sw_striped_avx2(
    profile: &StripedLocalSwProfileI16,
    target: &[Residue],
    v_h: &mut [core::arch::x86_64::__m256i],
    v_e: &mut [core::arch::x86_64::__m256i],
) -> Option<i32> {
    use core::arch::x86_64::{
        _mm256_adds_epi16, _mm256_cmpgt_epi16, _mm256_max_epi16, _mm256_movemask_epi8,
        _mm256_setzero_si256,
    };
    let num_segs = profile.num_segs;
    // SAFETY: Caller guarantees `v_h.len() == num_segs`, `v_e.len() == num_segs`, and `avx2` is enabled.
    unsafe {
        let v_zero = _mm256_setzero_si256();
        let mut v_max = v_zero;
        let e_open = &profile.e_open[..num_segs];
        let e_ext = &profile.e_ext[..num_segs];
        let nf_open = &profile.nf_open[..num_segs];
        let nf_ext = &profile.nf_ext[..num_segs];

        for &t_res in target {
            let aa = t_res.as_usize();
            let sub_row = &profile.sub_vecs[aa * num_segs..(aa + 1) * num_segs];
            let mut v_diag = shift_left_1_lane_avx2(v_h[num_segs - 1], 0);
            let mut v_f = v_zero;

            for seg in 0..num_segs {
                let h_prev = v_h[seg];
                let e_curr = _mm256_max_epi16(
                    _mm256_max_epi16(
                        _mm256_adds_epi16(v_e[seg], load_avx2_vec(&e_ext[seg])),
                        _mm256_adds_epi16(h_prev, load_avx2_vec(&e_open[seg])),
                    ),
                    v_zero,
                );
                v_e[seg] = e_curr;
                let w_curr = _mm256_max_epi16(
                    _mm256_adds_epi16(v_diag, load_avx2_vec(&sub_row[seg])),
                    e_curr,
                );
                let h_curr = _mm256_max_epi16(w_curr, v_f);
                v_h[seg] = h_curr;
                v_max = _mm256_max_epi16(v_max, h_curr);
                v_f = _mm256_max_epi16(
                    _mm256_adds_epi16(v_f, load_avx2_vec(&nf_ext[seg])),
                    _mm256_adds_epi16(h_curr, load_avx2_vec(&nf_open[seg])),
                );
                v_diag = h_prev;
            }

            v_f = shift_left_1_lane_avx2(v_f, 0);
            if _mm256_movemask_epi8(_mm256_cmpgt_epi16(v_f, v_zero)) != 0 {
                let mut seg = 0usize;
                loop {
                    let old_h = v_h[seg];
                    let new_h = _mm256_max_epi16(old_h, v_f);
                    v_h[seg] = new_h;
                    v_max = _mm256_max_epi16(v_max, new_h);
                    let thresh = _mm256_max_epi16(
                        _mm256_adds_epi16(old_h, load_avx2_vec(&nf_open[seg])),
                        v_zero,
                    );
                    v_f = _mm256_adds_epi16(v_f, load_avx2_vec(&nf_ext[seg]));
                    if _mm256_movemask_epi8(_mm256_cmpgt_epi16(v_f, thresh)) == 0 {
                        break;
                    }
                    seg += 1;
                    if seg == num_segs {
                        seg = 0;
                        v_f = shift_left_1_lane_avx2(v_f, 0);
                        if _mm256_movemask_epi8(_mm256_cmpgt_epi16(v_f, v_zero)) == 0 {
                            break;
                        }
                    }
                }
            }
        }

        let max_s = horizontal_max_i16_avx2(v_max);
        if max_s >= StripedLocalSwProfileI16::OVERFLOW_GUARD {
            None
        } else {
            Some(i32::from(max_s.max(0)))
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn score_striped_local_sw_i16_avx2(
    profile: &StripedLocalSwProfileI16,
    target: &[Residue],
) -> Option<i32> {
    use core::arch::x86_64::_mm256_setzero_si256;
    const SMALL_SEGS: usize = 16;
    const MAX_SEGS: usize = MAX_I16_SCORE_ONLY_DP_LEN / 16;
    let num_segs = profile.num_segs;
    // SAFETY: `target_feature = "avx2"` is enabled; `num_segs <= MAX_SEGS` (`64`).
    unsafe {
        let v_zero = _mm256_setzero_si256();
        if num_segs <= SMALL_SEGS {
            let mut v_h = [v_zero; SMALL_SEGS];
            let mut v_e = [v_zero; SMALL_SEGS];
            eval_local_sw_striped_avx2(profile, target, &mut v_h[..num_segs], &mut v_e[..num_segs])
        } else {
            let mut v_h = [v_zero; MAX_SEGS];
            let mut v_e = [v_zero; MAX_SEGS];
            eval_local_sw_striped_avx2(profile, target, &mut v_h[..num_segs], &mut v_e[..num_segs])
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
unsafe fn score_striped_local_sw_i16_neon(
    profile: &StripedLocalSwProfileI16,
    target: &[Residue],
) -> Option<i32> {
    const MAX_SEGS: usize = MAX_I16_SCORE_ONLY_DP_LEN / 16;
    let num_segs = profile.num_segs;
    // SAFETY: `neon` is enabled on `aarch64` and `num_segs <= MAX_SEGS`.
    unsafe {
        let v_zero = NeonVecI16Pair::splat(0);
        let mut v_h = [v_zero; MAX_SEGS];
        let mut v_e = [v_zero; MAX_SEGS];
        let mut v_max = v_zero;

        for &t_res in target {
            let aa = t_res.as_usize();
            let sub_row = &profile.sub_vecs[aa * num_segs..(aa + 1) * num_segs];
            let mut v_diag = v_h[num_segs - 1].shift_left_1_lane(0);
            let mut v_f = v_zero;

            for seg in 0..num_segs {
                let h_prev = v_h[seg];
                let e_curr = v_e[seg]
                    .adds(NeonVecI16Pair::load(&profile.e_ext[seg]))
                    .max(h_prev.adds(NeonVecI16Pair::load(&profile.e_open[seg])))
                    .max(v_zero);
                v_e[seg] = e_curr;
                let h_curr = v_diag
                    .adds(NeonVecI16Pair::load(&sub_row[seg]))
                    .max(e_curr)
                    .max(v_f);
                v_h[seg] = h_curr;
                v_max = v_max.max(h_curr);
                v_f = v_f
                    .adds(NeonVecI16Pair::load(&profile.nf_ext[seg]))
                    .max(h_curr.adds(NeonVecI16Pair::load(&profile.nf_open[seg])));
                v_diag = h_prev;
            }

            v_f = v_f.shift_left_1_lane(0);
            if v_f.any_lane_gt(v_zero) {
                let mut seg = 0usize;
                loop {
                    let old_h = v_h[seg];
                    let new_h = old_h.max(v_f);
                    v_h[seg] = new_h;
                    v_max = v_max.max(new_h);
                    let thresh = old_h
                        .adds(NeonVecI16Pair::load(&profile.nf_open[seg]))
                        .max(v_zero);
                    v_f = v_f.adds(NeonVecI16Pair::load(&profile.nf_ext[seg]));
                    if !v_f.any_lane_gt(thresh) {
                        break;
                    }
                    seg += 1;
                    if seg == num_segs {
                        seg = 0;
                        v_f = v_f.shift_left_1_lane(0);
                        if !v_f.any_lane_gt(v_zero) {
                            break;
                        }
                    }
                }
            }
        }

        let max_s = v_max.horizontal_max();
        if max_s >= StripedLocalSwProfileI16::OVERFLOW_GUARD {
            None
        } else {
            Some(i32::from(max_s.max(0)))
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
unsafe fn score_striped_local_sw_i16_wasm_simd128(
    profile: &StripedLocalSwProfileI16,
    target: &[Residue],
) -> Option<i32> {
    const MAX_SEGS: usize = MAX_I16_SCORE_ONLY_DP_LEN / 16;
    let num_segs = profile.num_segs;
    // SAFETY: `simd128` is enabled on `wasm32` and `num_segs <= MAX_SEGS`.
    unsafe {
        let v_zero = WasmVecI16Pair::splat(0);
        let mut v_h = [v_zero; MAX_SEGS];
        let mut v_e = [v_zero; MAX_SEGS];
        let mut v_max = v_zero;

        for &t_res in target {
            let aa = t_res.as_usize();
            let sub_row = &profile.sub_vecs[aa * num_segs..(aa + 1) * num_segs];
            let mut v_diag = v_h[num_segs - 1].shift_left_1_lane(0);
            let mut v_f = v_zero;

            for seg in 0..num_segs {
                let h_prev = v_h[seg];
                let e_curr = v_e[seg]
                    .adds(WasmVecI16Pair::load(&profile.e_ext[seg]))
                    .max(h_prev.adds(WasmVecI16Pair::load(&profile.e_open[seg])))
                    .max(v_zero);
                v_e[seg] = e_curr;
                let h_curr = v_diag
                    .adds(WasmVecI16Pair::load(&sub_row[seg]))
                    .max(e_curr)
                    .max(v_f);
                v_h[seg] = h_curr;
                v_max = v_max.max(h_curr);
                v_f = v_f
                    .adds(WasmVecI16Pair::load(&profile.nf_ext[seg]))
                    .max(h_curr.adds(WasmVecI16Pair::load(&profile.nf_open[seg])));
                v_diag = h_prev;
            }

            v_f = v_f.shift_left_1_lane(0);
            if v_f.any_lane_gt(v_zero) {
                let mut seg = 0usize;
                loop {
                    let old_h = v_h[seg];
                    let new_h = old_h.max(v_f);
                    v_h[seg] = new_h;
                    v_max = v_max.max(new_h);
                    let thresh = old_h
                        .adds(WasmVecI16Pair::load(&profile.nf_open[seg]))
                        .max(v_zero);
                    v_f = v_f.adds(WasmVecI16Pair::load(&profile.nf_ext[seg]));
                    if !v_f.any_lane_gt(thresh) {
                        break;
                    }
                    seg += 1;
                    if seg == num_segs {
                        seg = 0;
                        v_f = v_f.shift_left_1_lane(0);
                        if !v_f.any_lane_gt(v_zero) {
                            break;
                        }
                    }
                }
            }
        }

        let max_s = v_max.horizontal_max();
        if max_s >= StripedLocalSwProfileI16::OVERFLOW_GUARD {
            None
        } else {
            Some(i32::from(max_s.max(0)))
        }
    }
}

/// Branchless 16-lane `u16` bitmask hit accumulator (`INV-KMER-MULTISCORER-L1-1`).
///
/// Accumulates per-scorer exact 3-mer hit counts across 16 queries simultaneously
/// using a 256-bit `AVX2` register (`16 x u16`), two 128-bit `aarch64` `NEON` registers
/// (`2 x 8 x u16`), two 128-bit `wasm32` `simd128` registers (`2 x 8 x u16`), or a `[u16; 16]`
/// array, eliminating data-dependent branch mispredictions.
#[derive(Copy, Clone, Debug)]
pub(crate) struct SimdBitmaskCounter16 {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    counts: core::arch::x86_64::__m256i,
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    lo: core::arch::aarch64::uint16x8_t,
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    hi: core::arch::aarch64::uint16x8_t,
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    lo: core::arch::wasm32::v128,
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    hi: core::arch::wasm32::v128,
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    counts: [u16; 16],
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
const NEON_BIT_MASKS_LO: [u16; 8] = [
    1 << 0,
    1 << 1,
    1 << 2,
    1 << 3,
    1 << 4,
    1 << 5,
    1 << 6,
    1 << 7,
];

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
const NEON_BIT_MASKS_HI: [u16; 8] = [
    1 << 8,
    1 << 9,
    1 << 10,
    1 << 11,
    1 << 12,
    1 << 13,
    1 << 14,
    1 << 15,
];

impl SimdBitmaskCounter16 {
    /// Creates a zero-initialized 16-lane `u16` bitmask hit accumulator.
    #[inline]
    #[must_use]
    pub(crate) fn new() -> Self {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            // SAFETY: `target_feature = "avx2"` is enabled on this `x86_64` build.
            let counts = unsafe { core::arch::x86_64::_mm256_setzero_si256() };
            Self { counts }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            // SAFETY: `neon` is enabled on this `aarch64` build.
            let zero = unsafe { core::arch::aarch64::vdupq_n_u16(0) };
            Self { lo: zero, hi: zero }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            let zero = core::arch::wasm32::u16x8_splat(0);
            Self { lo: zero, hi: zero }
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", target_feature = "avx2"),
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128")
        )))]
        {
            Self { counts: [0u16; 16] }
        }
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline]
    fn accumulate_masks_slice_avx2(&mut self, masks: &[u16]) {
        use core::arch::x86_64::{
            _mm256_and_si256, _mm256_cmpeq_epi16, _mm256_set1_epi16, _mm256_setr_epi16,
            _mm256_sub_epi16,
        };
        // SAFETY: `target_feature = "avx2"` is enabled on this `x86_64` build; all operations
        // are pure register-to-register `16 x u16` SIMD arithmetic.
        unsafe {
            let bit_masks = _mm256_setr_epi16(
                1 << 0,
                1 << 1,
                1 << 2,
                1 << 3,
                1 << 4,
                1 << 5,
                1 << 6,
                1 << 7,
                1 << 8,
                1 << 9,
                1 << 10,
                1 << 11,
                1 << 12,
                1 << 13,
                1 << 14,
                -32768i16,
            );
            let mut acc = self.counts;
            for &m in masks {
                let v_m = _mm256_set1_epi16(m.cast_signed());
                let v_hit = _mm256_cmpeq_epi16(_mm256_and_si256(v_m, bit_masks), bit_masks);
                acc = _mm256_sub_epi16(acc, v_hit);
            }
            self.counts = acc;
        }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[inline]
    fn accumulate_masks_slice_neon(&mut self, masks: &[u16]) {
        use core::arch::aarch64::{vdupq_n_u16, vld1q_u16, vsubq_u16, vtstq_u16};
        // SAFETY: `neon` is enabled on `aarch64`; `NEON_BIT_MASKS_LO`/`HI` are 8-element `[u16; 8]`
        // arrays and `vtstq_u16` yields `0xFFFF` (`-1` mod 2^16) iff the corresponding bit is set.
        unsafe {
            let mask_lo = vld1q_u16(NEON_BIT_MASKS_LO.as_ptr());
            let mask_hi = vld1q_u16(NEON_BIT_MASKS_HI.as_ptr());
            let mut lo = self.lo;
            let mut hi = self.hi;
            for &m in masks {
                let v_m = vdupq_n_u16(m);
                lo = vsubq_u16(lo, vtstq_u16(v_m, mask_lo));
                hi = vsubq_u16(hi, vtstq_u16(v_m, mask_hi));
            }
            self.lo = lo;
            self.hi = hi;
        }
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    #[inline]
    fn accumulate_masks_slice_wasm(&mut self, masks: &[u16]) {
        use core::arch::wasm32::{u16x8, u16x8_eq, u16x8_splat, u16x8_sub, v128_and};
        let mask_lo = u16x8(
            1 << 0,
            1 << 1,
            1 << 2,
            1 << 3,
            1 << 4,
            1 << 5,
            1 << 6,
            1 << 7,
        );
        let mask_hi = u16x8(
            1 << 8,
            1 << 9,
            1 << 10,
            1 << 11,
            1 << 12,
            1 << 13,
            1 << 14,
            1 << 15,
        );
        let mut lo = self.lo;
        let mut hi = self.hi;
        for &m in masks {
            let v_m = u16x8_splat(m);
            let hit_lo = u16x8_eq(v128_and(v_m, mask_lo), mask_lo);
            let hit_hi = u16x8_eq(v128_and(v_m, mask_hi), mask_hi);
            lo = u16x8_sub(lo, hit_lo);
            hi = u16x8_sub(hi, hit_hi);
        }
        self.lo = lo;
        self.hi = hi;
    }

    /// Branchlessly tests all 16 bits of `mask` in parallel and increments each lane `s in 0..16`
    /// where `(mask & (1 << s)) != 0` by `1`.
    #[inline]
    pub(crate) fn accumulate_mask(&mut self, mask: u16) {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        self.accumulate_masks_slice_avx2(&[mask]);
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        self.accumulate_masks_slice_neon(&[mask]);
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        self.accumulate_masks_slice_wasm(&[mask]);
        #[cfg(not(any(
            all(target_arch = "x86_64", target_feature = "avx2"),
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128")
        )))]
        for (i, slot) in self.counts.iter_mut().enumerate() {
            *slot = slot.wrapping_add((mask >> i) & 1);
        }
    }

    /// Branchlessly accumulates 8 16-bit bitmasks in a single unrolled batch, hoisting the
    /// bit-position constant vector (`1 << 0 .. 1 << 15`) outside the 8-residue block
    /// (`INV-KMER-MULTISCORER-L1-1`).
    #[inline]
    pub(crate) fn accumulate_masks_8(&mut self, masks: [u16; 8]) {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        self.accumulate_masks_slice_avx2(&masks);
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        self.accumulate_masks_slice_neon(&masks);
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        self.accumulate_masks_slice_wasm(&masks);
        #[cfg(not(any(
            all(target_arch = "x86_64", target_feature = "avx2"),
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128")
        )))]
        for m in masks {
            self.accumulate_mask(m);
        }
    }

    /// Writes the 16 accumulated `u16` counts into `out`.
    #[inline]
    #[cfg_attr(
        any(
            all(target_arch = "x86_64", target_feature = "avx2"),
            all(target_arch = "wasm32", target_feature = "simd128")
        ),
        expect(
            clippy::cast_ptr_alignment,
            reason = "_mm256_storeu_si256 and v128_store support arbitrary unaligned byte addresses"
        )
    )]
    pub(crate) fn store_into(&self, out: &mut [u16; 16]) {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            use core::arch::x86_64::{__m256i, _mm256_storeu_si256};
            // SAFETY: `out` is a mutable `[u16; 16]` (`32` bytes), so an unaligned 256-bit store is in-bounds.
            unsafe {
                _mm256_storeu_si256(out.as_mut_ptr().cast::<__m256i>(), self.counts);
            }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            use core::arch::aarch64::vst1q_u16;
            // SAFETY: `out` is a mutable `[u16; 16]` (`32` bytes), so two 128-bit NEON stores at `0` and `8` are in-bounds.
            unsafe {
                vst1q_u16(out.as_mut_ptr(), self.lo);
                vst1q_u16(out.as_mut_ptr().add(8), self.hi);
            }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            use core::arch::wasm32::{v128, v128_store};
            // SAFETY: `out` is a mutable `[u16; 16]` (`32` bytes), so two 128-bit stores at `0` and `8` are in-bounds.
            unsafe {
                v128_store(out.as_mut_ptr().cast::<v128>(), self.lo);
                v128_store(out.as_mut_ptr().add(8).cast::<v128>(), self.hi);
            }
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", target_feature = "avx2"),
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128")
        )))]
        {
            *out = self.counts;
        }
    }
}

#[cfg(test)]
mod tests;

pub mod i32_long;
pub use i32_long::{
    MAX_STRIPED_I32_GAP_MAGNITUDE, MAX_STRIPED_I32_QUERY_LEN, NEG_INF_I32, PAD_SENTINEL_I32,
    SimdVecI32, StripedLocalSwProfileI32, StripedProfileI32, SubStripeI8, score_striped_i32_scalar,
    score_striped_i32_simd, score_striped_local_sw_i32_scalar, score_striped_local_sw_i32_simd,
    score_uniform_i32_matrix_scalar, score_uniform_i32_matrix_simd,
};

pub mod joint_local_sw;
pub use joint_local_sw::{
    JointLocalSwPeak, JointLocalSwScratch, JointLocalSwSimdParams, can_use_joint_local_sw_i16_simd,
    can_use_local_sw_1d_i16_trace_simd, score_local_sw_joint_1d_3di_simd,
    score_local_sw_joint_i32_scalar, try_fill_local_sw_1d_trace_simd,
    try_fill_local_sw_joint_trace_simd,
};
