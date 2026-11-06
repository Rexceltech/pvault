//! Cross-ISA Farrar striped 16-lane `i8` / 8-lane `i16` Smith-Waterman & 3Di Gotoh kernels.

use super::{Residue, residue_slice_as_u8};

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
        let f_curr = select_max_i32(*f_slot + params.gap_ext, h_up + params.gap_open);
        *f_slot = f_curr;

        let e_curr = select_max_i32(e_val + params.e_ext, h_left + params.e_open);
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
/// using `x86_64` `AVX2` (8-lane `i32` + 3-step Kogge-Stone tropical prefix scan), `wasm32` `simd128`
/// (4-lane `i32` + 2-step Kogge-Stone prefix scan), or [`step_score_only_row_uniform_scalar`]
/// (`INV-DP-TROPICAL-SCAN-SIMD-1`).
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
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        step_score_only_row_uniform_wasm_simd128(centroid_inner, params, state);
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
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
                let v16 = _mm_set1_epi8(16);
                let v_gap_open = _mm256_set1_epi32(params.gap_open);
                let v_gap_ext = _mm256_set1_epi32(params.gap_ext);
                let v_e_open = _mm256_set1_epi32(params.e_open);
                let v_e_ext = _mm256_set1_epi32(params.e_ext);
                let v_2e_ext = _mm256_set1_epi32(params.e_ext.saturating_mul(2));
                let v_4e_ext = _mm256_set1_epi32(params.e_ext.saturating_mul(4));
                let v_neg_inf = _mm256_set1_epi32(params.neg_inf);

                let e_in0 = select_max_i32(e_val + params.e_ext, h_left + params.e_open);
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
    for aa_idx in 0..Residue::COUNT {
        sub_lut[aa_idx] = i32::from(params.scores_q[aa_idx]) + q_bias_i32;
    }

    let mut prev_h_diag = state.prev_h_diag;
    let mut e_val = state.e_val;
    let mut h_left = state.h_left;
    let mut c = 0usize;

    if inner_len >= 4 {
        let h_ptr = state.h_row.as_mut_ptr();
        let f_ptr = state.f_row.as_mut_ptr();
        let v_gap_open = i32x4_splat(params.gap_open);
        let v_gap_ext = i32x4_splat(params.gap_ext);
        let v_e_open = i32x4_splat(params.e_open);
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

                let e_in = select_max_i32(e_val + params.e_ext, h_left + params.e_open);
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
            h_up.saturating_add(params.gap_open),
        );
        *f_slot = f_curr;

        let e_curr = select_max_i16(
            e_val.saturating_add(params.e_ext),
            h_left.saturating_add(params.e_open),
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
/// `wasm32` `simd128` (8-lane `i16` + 3-step Kogge-Stone prefix scan), or
/// [`step_score_only_row_uniform_i16_scalar`] (`INV-SIMD-DP-I16`).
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
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        step_score_only_row_uniform_i16_wasm_simd128(centroid_inner, params, state);
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        step_score_only_row_uniform_i16_scalar(centroid_inner, params, state);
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
                v_gap_open: _mm256_set1_epi16(params.gap_open),
                v_gap_ext: _mm256_set1_epi16(params.gap_ext),
                v_e_open: _mm256_set1_epi16(params.e_open),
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
                let e_in0 = select_max_i16(
                    e_val.saturating_add(params.e_ext),
                    h_left.saturating_add(params.e_open),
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
    for aa_idx in 0..Residue::COUNT {
        sub_lut[aa_idx] = i16::from(params.scores_q[aa_idx]).saturating_add(q_bias_i16);
    }

    let mut prev_h_diag = state.prev_h_diag;
    let mut e_val = state.e_val;
    let mut h_left = state.h_left;
    let mut c = 0usize;

    if inner_len >= 8 {
        let h_ptr = state.h_row.as_mut_ptr();
        let f_ptr = state.f_row.as_mut_ptr();
        let v_gap_open = i16x8_splat(params.gap_open);
        let v_gap_ext = i16x8_splat(params.gap_ext);
        let v_e_open = i16x8_splat(params.e_open);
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
                    h_left.saturating_add(params.e_open),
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

/// Branchless 16-lane `u16` bitmask hit accumulator (`INV-KMER-MULTISCORER-L1-1`).
///
/// Accumulates per-scorer exact 3-mer hit counts across 16 queries simultaneously
/// using a 256-bit `AVX2` register (`16 x u16`), two 128-bit `wasm32` `simd128` registers
/// (`2 x 8 x u16`), or a `[u16; 16]` array, eliminating data-dependent branch mispredictions.
#[derive(Copy, Clone, Debug)]
pub(crate) struct SimdBitmaskCounter16 {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    counts: core::arch::x86_64::__m256i,
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    lo: core::arch::wasm32::v128,
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    hi: core::arch::wasm32::v128,
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    counts: [u16; 16],
}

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
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            let zero = core::arch::wasm32::u16x8_splat(0);
            Self { lo: zero, hi: zero }
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", target_feature = "avx2"),
            all(target_arch = "wasm32", target_feature = "simd128")
        )))]
        {
            Self { counts: [0u16; 16] }
        }
    }

    /// Branchlessly tests all 16 bits of `mask` in parallel and increments each lane `s in 0..16`
    /// where `(mask & (1 << s)) != 0` by `1`.
    #[inline]
    pub(crate) fn accumulate_mask(&mut self, mask: u16) {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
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
                let v_m = _mm256_set1_epi16(mask.cast_signed());
                let v_hit = _mm256_cmpeq_epi16(_mm256_and_si256(v_m, bit_masks), bit_masks);
                self.counts = _mm256_sub_epi16(self.counts, v_hit);
            }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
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
            let v_m = u16x8_splat(mask);
            let hit_lo = u16x8_eq(v128_and(v_m, mask_lo), mask_lo);
            let hit_hi = u16x8_eq(v128_and(v_m, mask_hi), mask_hi);
            self.lo = u16x8_sub(self.lo, hit_lo);
            self.hi = u16x8_sub(self.hi, hit_hi);
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", target_feature = "avx2"),
            all(target_arch = "wasm32", target_feature = "simd128")
        )))]
        {
            for (i, slot) in self.counts.iter_mut().enumerate() {
                *slot = slot.wrapping_add((mask >> i) & 1);
            }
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
            all(target_arch = "wasm32", target_feature = "simd128")
        )))]
        {
            *out = self.counts;
        }
    }
}
