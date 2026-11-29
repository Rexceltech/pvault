//! Cross-ISA 32-Bit `i32` Score-Only Gotoh Affine-Gap DP Kernels for Long Sequences (`> 1,024 aa`)
//! (`INV-SIMD-DP-I32-LONG-1`, `INV-SIMD-DP-I32-OVERFLOW-PROOF-3`).
//!
//! Provides two complementary bit-exact `i32` SIMD engines covering `query_len` and `centroid_len`
//! up to `MAX_SEQ_LEN = 65,535` (including `MAX_AUDIT_RESIDUES = 16,384`) with zero `i32` overflow:
//! 1. [`score_uniform_i32_matrix_simd`]: 2-row register-pipelined `x86_64` `AVX2` (`i32x8`, 3-step
//!    Kogge-Stone tropical prefix scan), `aarch64` `NEON` (`i32x4`, 2-step Kogge-Stone scan), and
//!    `wasm32` `simd128` (`i32x4`, 2-step Kogge-Stone scan) row-major matrix scorer with strict
//!    load-width containment and zero fixed `MAX_BLOCKS` ceiling.
//! 2. [`StripedProfileI32`] + [`score_striped_i32_simd`]: Pre-transposed column-outer vertical
//!    Farrar striped 8-lane `AVX2` (`i32x8`) / `2 x 4`-lane `NEON` (`i32x4`) / `2 x 4`-lane
//!    `wasm32` `simd128` (`i32x4`) scorer with compact `8 B` `SubStripeI8` substitution tables and
//!    reusable `AlignerScratch` row buffers.

use super::{PrecomputedSimdRowI16, Residue, select_max_i32};
use crate::blosum::BLOSUM62_SCORES;
#[cfg(any(
    all(target_arch = "x86_64", target_feature = "avx2"),
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
use crate::simd::residue_slice_as_u8;

/// Sentinel `-infinity` value (`-1,000,000,000`) for 32-bit `i32` score-only Gotoh DP
/// (`INV-SIMD-DP-I32-OVERFLOW-PROOF-3`).
pub const NEG_INF_I32: i32 = -1_000_000_000;

/// Fixed-point sentinel (`+1,000,000,000`) placed on inactive padding lanes (`q >= query_len`) of
/// [`StripedProfileI32`] so padding lanes never wrap, never trigger `lazy_f`, and are masked to
/// [`NEG_INF_I32`] by `valid_q_mask` on the final-column reduction
/// (`INV-SIMD-DP-I32-OVERFLOW-PROOF-3`).
pub const PAD_SENTINEL_I32: i32 = 1_000_000_000;

/// Maximum per-column gap magnitude (`1,024`) admitted by [`StripedProfileI32`], proving zero
/// signed `i32` wraparound across all sequences up to `u16::MAX` (`65,535`).
pub const MAX_STRIPED_I32_GAP_MAGNITUDE: i32 = 1_024;

/// Maximum query length (`65,535`) admitted by [`StripedProfileI32`].
pub const MAX_STRIPED_I32_QUERY_LEN: usize = u16::MAX as usize;

/// 32-byte aligned 8-lane `i32` SIMD vector (`1 x __m256i` on `AVX2`, `2 x int32x4_t` on `NEON`,
/// `2 x v128` on `wasm32 simd128`) used by [`StripedProfileI32`] (`INV-SIMD-DP-I32-LONG-1`).
#[repr(C, align(32))]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SimdVecI32(pub [i32; 8]);

impl SimdVecI32 {
    pub const ZERO: Self = Self([0i32; 8]);
    pub const NEG_INF: Self = Self([NEG_INF_I32; 8]);
    pub const PAD: Self = Self([PAD_SENTINEL_I32; 8]);

    #[inline]
    #[must_use]
    fn shift_left_1_lane(self, lane0: i32) -> Self {
        Self([
            lane0, self.0[0], self.0[1], self.0[2], self.0[3], self.0[4], self.0[5], self.0[6],
        ])
    }

    #[inline]
    #[must_use]
    fn add(self, rhs: Self) -> Self {
        let mut out = [0i32; 8];
        for ((slot, &a), &b) in out.iter_mut().zip(&self.0).zip(&rhs.0) {
            *slot = a.wrapping_add(b);
        }
        Self(out)
    }

    #[inline]
    #[must_use]
    fn add_sub_i8(self, sub: SubStripeI8) -> Self {
        let mut out = [0i32; 8];
        for ((slot, &a), &b) in out.iter_mut().zip(&self.0).zip(&sub.0) {
            *slot = a.wrapping_add(i32::from(b));
        }
        Self(out)
    }

    #[inline]
    #[must_use]
    fn max(self, rhs: Self) -> Self {
        let mut out = [0i32; 8];
        for ((slot, &a), &b) in out.iter_mut().zip(&self.0).zip(&rhs.0) {
            *slot = select_max_i32(a, b);
        }
        Self(out)
    }

    #[inline]
    #[must_use]
    fn blend_valid(self, mask: Self) -> Self {
        let mut out = [0i32; 8];
        for ((slot, &v), &m) in out.iter_mut().zip(&self.0).zip(&mask.0) {
            *slot = if m != 0 { v } else { NEG_INF_I32 };
        }
        Self(out)
    }

    #[inline]
    #[must_use]
    fn any_lane_gt(self, rhs: Self) -> bool {
        let mut k = 0usize;
        while k < 8 {
            if self.0[k] > rhs.0[k] {
                return true;
            }
            k += 1;
        }
        false
    }

    #[inline]
    #[must_use]
    fn horizontal_max(self) -> i32 {
        let mut m = self.0[0];
        let mut k = 1usize;
        while k < 8 {
            m = select_max_i32(m, self.0[k]);
            k += 1;
        }
        m
    }
}

/// 8-byte aligned compact 8-lane signed `i8` substitution stripe for [`StripedProfileI32`],
/// keeping the `26 x num_segs` table L2-resident (`81.7 KiB` at `3,142 aa`, `426 KiB` at `16,384 aa`).
#[repr(C, align(8))]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SubStripeI8(pub [i8; 8]);

impl SubStripeI8 {
    pub const ZERO: Self = Self([0i8; 8]);
}

/// Pre-transposed column-outer vertical Farrar striped 32-bit `i32` Gotoh profile supporting
/// both uniform BLOSUM62 and position-specific PSSM gap penalties up to `MAX_SEQ_LEN = 65,535`
/// (`INV-SIMD-DP-I32-LONG-1`, `INV-SIMD-DP-I32-OVERFLOW-PROOF-3`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StripedProfileI32 {
    query_len: usize,
    num_segs: usize,
    last_q_seg: usize,
    last_q_lane: usize,
    first_row_f_open: i32,
    sub_vecs: Box<[SubStripeI8]>,
    h_init_free_query: Box<[SimdVecI32]>,
    e_open: Box<[SimdVecI32]>,
    e_ext: Box<[SimdVecI32]>,
    next_f_open: Box<[SimdVecI32]>,
    next_f_ext: Box<[SimdVecI32]>,
    valid_q_mask: Box<[SimdVecI32]>,
}

impl StripedProfileI32 {
    /// Builds a [`StripedProfileI32`] from per-position substitution rows, optional `comp_bias`,
    /// and per-position `(gap_open, gap_ext)` penalties.
    ///
    /// Returns `None` if `query_len == 0`, `query_len > MAX_STRIPED_I32_QUERY_LEN`, any biased
    /// substitution entry overflows `i8` (`[-128, 127]`), or any gap penalty falls outside
    /// `[-MAX_STRIPED_I32_GAP_MAGNITUDE, 0]`.
    #[must_use]
    pub fn try_new(
        rows: &[[i8; Residue::COUNT]],
        comp_bias: &[i8],
        col_gaps: &[(i32, i32)],
    ) -> Option<Self> {
        let query_len = rows.len();
        if query_len == 0 || query_len > MAX_STRIPED_I32_QUERY_LEN || col_gaps.len() < query_len {
            return None;
        }
        Self::build_from_accessors(
            query_len,
            |q| &rows[q],
            |q| comp_bias.get(q).copied().unwrap_or(0),
            |q| col_gaps[q],
        )
    }

    /// Builds a [`StripedProfileI32`] for a uniform-gap BLOSUM62 query sequence with optional
    /// per-position composition bias (`INV-SIMD-DP-I32-LONG-1`).
    #[must_use]
    pub fn try_new_uniform_blosum62(
        query: &[Residue],
        comp_bias: &[i8],
        gap_open: i32,
        gap_ext: i32,
    ) -> Option<Self> {
        let query_len = query.len();
        if query_len == 0 || query_len > MAX_STRIPED_I32_QUERY_LEN {
            return None;
        }
        Self::build_from_accessors(
            query_len,
            |q| &BLOSUM62_SCORES[query[q].as_usize()],
            |q| comp_bias.get(q).copied().unwrap_or(0),
            |_| (gap_open, gap_ext),
        )
    }

    fn build_from_accessors<'a, FRow, FBias, FGap>(
        query_len: usize,
        row_fn: FRow,
        bias_fn: FBias,
        gap_fn: FGap,
    ) -> Option<Self>
    where
        FRow: Fn(usize) -> &'a [i8; Residue::COUNT],
        FBias: Fn(usize) -> i8,
        FGap: Fn(usize) -> (i32, i32),
    {
        for q in 0..query_len {
            let (go, ge) = gap_fn(q);
            if !(-MAX_STRIPED_I32_GAP_MAGNITUDE..=0).contains(&go)
                || !(-MAX_STRIPED_I32_GAP_MAGNITUDE..=0).contains(&ge)
            {
                return None;
            }
        }
        let num_segs = query_len.div_ceil(8);
        let last_q_seg = (query_len - 1) % num_segs;
        let last_q_lane = (query_len - 1) / num_segs;
        let (go0, ge0) = gap_fn(0);
        let first_row_f_open = go0 + ge0;

        let mut sub_vecs = vec![SubStripeI8::ZERO; Residue::COUNT * num_segs].into_boxed_slice();
        let mut h_init_free_query = vec![SimdVecI32::PAD; num_segs].into_boxed_slice();
        let mut e_open = vec![SimdVecI32::ZERO; num_segs].into_boxed_slice();
        let mut e_ext = vec![SimdVecI32::ZERO; num_segs].into_boxed_slice();
        let mut next_f_open = vec![SimdVecI32::ZERO; num_segs].into_boxed_slice();
        let mut next_f_ext = vec![SimdVecI32::ZERO; num_segs].into_boxed_slice();
        let mut valid_q_mask = vec![SimdVecI32::ZERO; num_segs].into_boxed_slice();

        for seg in 0..num_segs {
            for k in 0..8 {
                let q = k * num_segs + seg;
                if q < query_len {
                    let scores_q = row_fn(q);
                    let q_bias = i16::from(bias_fn(q));
                    for aa in 0..Residue::COUNT {
                        let biased = i8::try_from(i16::from(scores_q[aa]) + q_bias).ok()?;
                        sub_vecs[aa * num_segs + seg].0[k] = biased;
                    }
                    valid_q_mask[seg].0[k] = -1i32;
                    h_init_free_query[seg].0[k] = if q + 1 == query_len {
                        NEG_INF_I32
                    } else {
                        0i32
                    };
                    if q + 1 < query_len {
                        let (go, ge) = gap_fn(q);
                        e_open[seg].0[k] = go + ge;
                        e_ext[seg].0[k] = ge;
                        let (next_go, next_ge) = gap_fn(q + 1);
                        next_f_open[seg].0[k] = next_go + next_ge;
                        next_f_ext[seg].0[k] = next_ge;
                    }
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
            h_init_free_query,
            e_open,
            e_ext,
            next_f_open,
            next_f_ext,
            valid_q_mask,
        })
    }

    /// Returns the number of query positions encoded in this striped profile.
    #[inline]
    #[must_use]
    pub const fn query_len(&self) -> usize {
        self.query_len
    }

    /// Returns the number of 8-lane striped segments (`query_len.div_ceil(8)`).
    #[inline]
    #[must_use]
    pub const fn num_segs(&self) -> usize {
        self.num_segs
    }
}

/// Evaluates the full `rows.len() x centroid.len()` 32-bit `i32` score-only uniform-gap Gotoh
/// matrix under four-terminus free overhangs using exact scalar arithmetic
/// (`INV-SIMD-DP-I32-LONG-1`).
///
/// Expects `h_row[0..=centroid.len()]` and `f_row[0..=centroid.len()]` to be initialized for row `0`.
#[inline]
pub fn score_uniform_i32_matrix_scalar(
    rows: &[PrecomputedSimdRowI16],
    centroid: &[Residue],
    h_row: &mut [i32],
    f_row: &mut [i32],
) -> i32 {
    let query_len = rows.len();
    let centroid_len = centroid.len();
    if query_len == 0
        || centroid_len == 0
        || h_row.len() <= centroid_len
        || f_row.len() <= centroid_len
    {
        return 0;
    }
    h_row[centroid_len] = NEG_INF_I32;
    let inner_len = centroid_len - 1;

    for (q_idx, row) in rows.iter().enumerate() {
        let is_last_q = q_idx + 1 == query_len;
        let gap_open = i32::from(row.gap_open);
        let gap_ext = i32::from(row.gap_ext);
        let (e_open, e_ext) = if is_last_q {
            (0, 0)
        } else {
            (gap_open, gap_ext)
        };
        let f_first = gap_open.saturating_add(gap_ext);
        let e_first = e_open.saturating_add(e_ext);

        let mut prev_h_diag = h_row[0];
        h_row[0] = if is_last_q { NEG_INF_I32 } else { 0 };
        f_row[0] = NEG_INF_I32;

        let mut e_val = NEG_INF_I32;
        let mut h_left = h_row[0];

        for ((&c_res, h_slot), f_slot) in centroid[..inner_len]
            .iter()
            .zip(&mut h_row[1..=inner_len])
            .zip(&mut f_row[1..=inner_len])
        {
            let sub_score = i32::from(row.sub_score_i8(c_res.as_usize()));
            let h_up = *h_slot;
            let f_curr = select_max_i32(*f_slot + gap_ext, h_up + f_first);
            *f_slot = f_curr;

            let e_curr = select_max_i32(e_val + e_ext, h_left + e_first);
            e_val = e_curr;

            let diag = prev_h_diag + sub_score;
            prev_h_diag = h_up;

            let v_curr = select_max_i32(diag, f_curr);
            let h_curr = select_max_i32(v_curr, e_curr);
            *h_slot = h_curr;
            h_left = h_curr;
        }

        let sub_score = i32::from(row.sub_score_i8(centroid[inner_len].as_usize()));
        let h_up = h_row[centroid_len];
        let f_curr = select_max_i32(f_row[centroid_len], h_up);
        f_row[centroid_len] = f_curr;

        let e_curr = select_max_i32(e_val + e_ext, h_left + e_first);
        let diag = prev_h_diag + sub_score;
        let v_curr = select_max_i32(diag, f_curr);
        h_row[centroid_len] = select_max_i32(v_curr, e_curr);
    }

    h_row[centroid_len].max(0)
}

/// Evaluates the full `rows.len() x centroid.len()` 32-bit `i32` score-only uniform-gap Gotoh
/// matrix using 2-row register-pipelined 8-lane `AVX2` (`i32x8` + 3-step Kogge-Stone scan),
/// 4-lane `aarch64` `NEON` (`i32x4` + 2-step Kogge-Stone scan), 4-lane `wasm32 simd128`
/// (`i32x4` + 2-step Kogge-Stone scan), or [`score_uniform_i32_matrix_scalar`]
/// (`INV-SIMD-DP-I32-LONG-1`).
///
/// Expects `h_row` and `f_row` to have length `>= centroid.len() + 9` and be initialized for row `0`.
#[inline]
pub fn score_uniform_i32_matrix_simd(
    rows: &[PrecomputedSimdRowI16],
    centroid: &[Residue],
    h_row: &mut [i32],
    f_row: &mut [i32],
) -> i32 {
    if rows.is_empty() || centroid.is_empty() {
        return 0;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        if h_row.len() >= centroid.len() + 9 && f_row.len() >= centroid.len() + 9 {
            // SAFETY: `target_feature = "avx2"` is enabled and `h_row`/`f_row` have `>= centroid_len + 9` elements.
            return unsafe { score_uniform_i32_matrix_avx2(rows, centroid, h_row, f_row) };
        }
        score_uniform_i32_matrix_scalar(rows, centroid, h_row, f_row)
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if h_row.len() >= centroid.len() + 5 && f_row.len() >= centroid.len() + 5 {
            // SAFETY: `neon` is enabled on `aarch64` and `h_row`/`f_row` have `>= centroid_len + 5` elements.
            return unsafe { score_uniform_i32_matrix_neon(rows, centroid, h_row, f_row) };
        }
        score_uniform_i32_matrix_scalar(rows, centroid, h_row, f_row)
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if h_row.len() >= centroid.len() + 5 && f_row.len() >= centroid.len() + 5 {
            // SAFETY: `target_feature = "simd128"` is enabled and `h_row`/`f_row` have `>= centroid_len + 5` elements.
            return unsafe { score_uniform_i32_matrix_wasm_simd128(rows, centroid, h_row, f_row) };
        }
        score_uniform_i32_matrix_scalar(rows, centroid, h_row, f_row)
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        score_uniform_i32_matrix_scalar(rows, centroid, h_row, f_row)
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[derive(Copy, Clone)]
struct Avx2PreparedRowI32 {
    lut_lo: core::arch::x86_64::__m128i,
    lut_hi: core::arch::x86_64::__m128i,
    v_f_open: core::arch::x86_64::__m256i,
    v_f_ext: core::arch::x86_64::__m256i,
    v_e_open: core::arch::x86_64::__m256i,
    v_e_ext: core::arch::x86_64::__m256i,
    v_2e_ext: core::arch::x86_64::__m256i,
    v_4e_ext: core::arch::x86_64::__m256i,
    v_neg_inf: core::arch::x86_64::__m256i,
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
impl Avx2PreparedRowI32 {
    #[target_feature(enable = "avx2")]
    #[inline]
    #[expect(
        clippy::cast_ptr_alignment,
        reason = "_mm_loadu_si128 supports arbitrary unaligned byte addresses"
    )]
    unsafe fn from_precomputed(row: &PrecomputedSimdRowI16, e_open: i32, e_ext: i32) -> Self {
        use core::arch::x86_64::{__m128i, _mm_loadu_si128, _mm256_set1_epi32};
        let go = i32::from(row.gap_open);
        let ge = i32::from(row.gap_ext);
        // SAFETY: `row.lut_lo` and `row.lut_hi` are `[i8; 16]` arrays.
        unsafe {
            Self {
                lut_lo: _mm_loadu_si128(row.lut_lo.as_ptr().cast::<__m128i>()),
                lut_hi: _mm_loadu_si128(row.lut_hi.as_ptr().cast::<__m128i>()),
                v_f_open: _mm256_set1_epi32(go.saturating_add(ge)),
                v_f_ext: _mm256_set1_epi32(ge),
                v_e_open: _mm256_set1_epi32(e_open.saturating_add(e_ext)),
                v_e_ext: _mm256_set1_epi32(e_ext),
                v_2e_ext: _mm256_set1_epi32(e_ext.saturating_mul(2)),
                v_4e_ext: _mm256_set1_epi32(e_ext.saturating_mul(4)),
                v_neg_inf: _mm256_set1_epi32(NEG_INF_I32),
            }
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn with_tail_f_mask(self, v_last_mask: core::arch::x86_64::__m256i) -> Self {
        use core::arch::x86_64::{_mm256_blendv_epi8, _mm256_setzero_si256};
        let zero = _mm256_setzero_si256();
        Self {
            v_f_open: _mm256_blendv_epi8(self.v_f_open, zero, v_last_mask),
            v_f_ext: _mm256_blendv_epi8(self.v_f_ext, zero, v_last_mask),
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
            _mm_blendv_epi8, _mm_shuffle_epi8, _mm256_add_epi32, _mm256_alignr_epi8,
            _mm256_cvtepi8_epi32, _mm256_max_epi32, _mm256_permute2x128_si256,
        };
        // SAFETY: `target_feature = "avx2"` is enabled; all ops are register-to-register.
        unsafe {
            let h_diag = _mm256_alignr_epi8::<12>(
                h_up,
                _mm256_permute2x128_si256::<0x21>(*v_prev_h_up, h_up),
            );
            *v_prev_h_up = h_up;

            let lo = _mm_shuffle_epi8(self.lut_lo, c_bytes);
            let hi = _mm_shuffle_epi8(self.lut_hi, idx_hi);
            let sub_i8 = _mm_blendv_epi8(hi, lo, idx_hi);
            let v_sub = _mm256_cvtepi8_epi32(sub_i8);

            let f_curr = _mm256_max_epi32(
                _mm256_add_epi32(f_prev, self.v_f_ext),
                _mm256_add_epi32(h_up, self.v_f_open),
            );
            let diag = _mm256_add_epi32(h_diag, v_sub);
            let v_curr = _mm256_max_epi32(diag, f_curr);
            let v_open = _mm256_add_epi32(v_curr, self.v_e_open);
            let e_vec = super::kogge_stone_e_scan_avx2(
                v_open,
                *v_e_prev,
                self.v_e_ext,
                self.v_2e_ext,
                self.v_4e_ext,
                self.v_neg_inf,
            );
            let h_curr = _mm256_max_epi32(v_curr, e_vec);
            *v_e_prev = _mm256_max_epi32(
                _mm256_add_epi32(e_vec, self.v_e_ext),
                _mm256_add_epi32(h_curr, self.v_e_open),
            );
            (f_curr, h_curr)
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
struct Avx2UniformDpI32Ctx<'a> {
    c_u8: &'a [u8],
    full_blocks: usize,
    tail_c_bytes: core::arch::x86_64::__m128i,
    tail_idx_hi: core::arch::x86_64::__m128i,
    v16: core::arch::x86_64::__m128i,
    v_last_mask: core::arch::x86_64::__m256i,
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
impl Avx2UniformDpI32Ctx<'_> {
    #[target_feature(enable = "avx2")]
    #[inline]
    #[expect(
        clippy::cast_ptr_alignment,
        reason = "_mm_loadl_epi64, _mm256_loadu_si256, and _mm256_storeu_si256 support unaligned byte addresses"
    )]
    unsafe fn step_two_rows(
        &self,
        row0: &PrecomputedSimdRowI16,
        row1: &PrecomputedSimdRowI16,
        h_ptr: *mut i32,
        f_ptr: *mut i32,
    ) {
        use core::arch::x86_64::{
            __m128i, __m256i, _mm_loadl_epi64, _mm_sub_epi8, _mm256_loadu_si256, _mm256_set1_epi32,
            _mm256_storeu_si256,
        };
        let c_ptr = self.c_u8.as_ptr();
        let num_blocks = self.c_u8.len().div_ceil(8);
        let interior_blocks = num_blocks - 1;

        // SAFETY: `h_ptr` and `f_ptr` have `>= centroid_len + 9 >= num_blocks * 8 + 1` elements,
        // and `b < interior_blocks <= full_blocks` guarantees `b * 8 + 8 <= c_u8.len()`.
        unsafe {
            let r0 = Avx2PreparedRowI32::from_precomputed(
                row0,
                i32::from(row0.gap_open),
                i32::from(row0.gap_ext),
            );
            let r1 = Avx2PreparedRowI32::from_precomputed(
                row1,
                i32::from(row1.gap_open),
                i32::from(row1.gap_ext),
            );
            let r0_tail = r0.with_tail_f_mask(self.v_last_mask);
            let r1_tail = r1.with_tail_f_mask(self.v_last_mask);

            let h0_init = *h_ptr;
            *h_ptr = 0;
            *f_ptr = NEG_INF_I32;

            let e_in0 = select_max_i32(
                NEG_INF_I32 + i32::from(row0.gap_ext),
                i32::from(row0.gap_open) + i32::from(row0.gap_ext),
            );
            let e_in1 = select_max_i32(
                NEG_INF_I32 + i32::from(row1.gap_ext),
                i32::from(row1.gap_open) + i32::from(row1.gap_ext),
            );
            let mut v_prev_h_up0 = _mm256_set1_epi32(h0_init);
            let mut v_e_prev0 = _mm256_set1_epi32(e_in0);
            let mut v_prev_h_up1 = _mm256_set1_epi32(0);
            let mut v_e_prev1 = _mm256_set1_epi32(e_in1);

            for b in 0..interior_blocks {
                let c_bytes = _mm_loadl_epi64(c_ptr.add(b * 8).cast::<__m128i>());
                let idx_hi = _mm_sub_epi8(c_bytes, self.v16);
                let col_off = b * 8 + 1;
                let h_up0 = _mm256_loadu_si256(h_ptr.add(col_off).cast::<__m256i>());
                let f_prev0 = _mm256_loadu_si256(f_ptr.add(col_off).cast::<__m256i>());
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
                _mm256_storeu_si256(f_ptr.add(col_off).cast::<__m256i>(), f_curr1);
                _mm256_storeu_si256(h_ptr.add(col_off).cast::<__m256i>(), h_curr1);
            }

            let (c_bytes, idx_hi) = if interior_blocks < self.full_blocks {
                let cb = _mm_loadl_epi64(c_ptr.add(interior_blocks * 8).cast::<__m128i>());
                (cb, _mm_sub_epi8(cb, self.v16))
            } else {
                (self.tail_c_bytes, self.tail_idx_hi)
            };
            let col_off = interior_blocks * 8 + 1;
            let h_up0 = _mm256_loadu_si256(h_ptr.add(col_off).cast::<__m256i>());
            let f_prev0 = _mm256_loadu_si256(f_ptr.add(col_off).cast::<__m256i>());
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
            _mm256_storeu_si256(f_ptr.add(col_off).cast::<__m256i>(), f_curr1);
            _mm256_storeu_si256(h_ptr.add(col_off).cast::<__m256i>(), h_curr1);
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    #[expect(
        clippy::cast_ptr_alignment,
        reason = "_mm_loadl_epi64, _mm256_loadu_si256, and _mm256_storeu_si256 support unaligned byte addresses"
    )]
    unsafe fn step_single_row(
        &self,
        row: &PrecomputedSimdRowI16,
        h0: i32,
        e_open: i32,
        e_ext: i32,
        h_ptr: *mut i32,
        f_ptr: *mut i32,
    ) {
        use core::arch::x86_64::{
            __m128i, __m256i, _mm_loadl_epi64, _mm_sub_epi8, _mm256_loadu_si256, _mm256_set1_epi32,
            _mm256_storeu_si256,
        };
        let c_ptr = self.c_u8.as_ptr();
        let num_blocks = self.c_u8.len().div_ceil(8);
        let interior_blocks = num_blocks - 1;

        // SAFETY: `h_ptr` and `f_ptr` have `>= centroid_len + 9 >= num_blocks * 8 + 1` elements.
        unsafe {
            let r = Avx2PreparedRowI32::from_precomputed(row, e_open, e_ext);
            let r_tail = r.with_tail_f_mask(self.v_last_mask);
            let prev_h_diag = *h_ptr;
            *h_ptr = h0;
            *f_ptr = NEG_INF_I32;

            let e_in0 = select_max_i32(NEG_INF_I32 + e_ext, h0 + e_open.saturating_add(e_ext));
            let mut v_prev_h_up = _mm256_set1_epi32(prev_h_diag);
            let mut v_e_prev = _mm256_set1_epi32(e_in0);

            for b in 0..interior_blocks {
                let c_bytes = _mm_loadl_epi64(c_ptr.add(b * 8).cast::<__m128i>());
                let idx_hi = _mm_sub_epi8(c_bytes, self.v16);
                let col_off = b * 8 + 1;
                let h_up = _mm256_loadu_si256(h_ptr.add(col_off).cast::<__m256i>());
                let f_prev = _mm256_loadu_si256(f_ptr.add(col_off).cast::<__m256i>());
                let (f_curr, h_curr) = r.eval_block(
                    c_bytes,
                    idx_hi,
                    h_up,
                    f_prev,
                    &mut v_prev_h_up,
                    &mut v_e_prev,
                );
                _mm256_storeu_si256(f_ptr.add(col_off).cast::<__m256i>(), f_curr);
                _mm256_storeu_si256(h_ptr.add(col_off).cast::<__m256i>(), h_curr);
            }

            let (c_bytes, idx_hi) = if interior_blocks < self.full_blocks {
                let cb = _mm_loadl_epi64(c_ptr.add(interior_blocks * 8).cast::<__m128i>());
                (cb, _mm_sub_epi8(cb, self.v16))
            } else {
                (self.tail_c_bytes, self.tail_idx_hi)
            };
            let col_off = interior_blocks * 8 + 1;
            let h_up = _mm256_loadu_si256(h_ptr.add(col_off).cast::<__m256i>());
            let f_prev = _mm256_loadu_si256(f_ptr.add(col_off).cast::<__m256i>());
            let (f_curr, h_curr) = r_tail.eval_block(
                c_bytes,
                idx_hi,
                h_up,
                f_prev,
                &mut v_prev_h_up,
                &mut v_e_prev,
            );
            _mm256_storeu_si256(f_ptr.add(col_off).cast::<__m256i>(), f_curr);
            _mm256_storeu_si256(h_ptr.add(col_off).cast::<__m256i>(), h_curr);
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
#[inline]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "_mm_loadl_epi64 supports arbitrary unaligned byte addresses"
)]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "last_lane is masked by & 7 (0..=7) which fits strictly in i32"
)]
unsafe fn score_uniform_i32_matrix_avx2(
    rows: &[PrecomputedSimdRowI16],
    centroid: &[Residue],
    h_row: &mut [i32],
    f_row: &mut [i32],
) -> i32 {
    use core::arch::x86_64::{
        __m128i, _mm_loadl_epi64, _mm_set1_epi8, _mm_setzero_si128, _mm_sub_epi8,
        _mm256_cmpeq_epi32, _mm256_set1_epi32, _mm256_setr_epi32,
    };

    let query_len = rows.len();
    let centroid_len = centroid.len();
    h_row[centroid_len] = NEG_INF_I32;

    let c_u8 = residue_slice_as_u8(centroid);
    let full_blocks = centroid_len / 8;
    let rem = centroid_len & 7;

    // SAFETY: `target_feature = "avx2"` is enabled; `tail_c` has 8 initialized bytes for `_mm_loadl_epi64`.
    unsafe {
        let v16 = _mm_set1_epi8(16);
        let (tail_c_bytes, tail_idx_hi) = if rem != 0 {
            let mut tail_c = [0u8; 8];
            tail_c[..rem].copy_from_slice(&c_u8[full_blocks * 8..]);
            let cb = _mm_loadl_epi64(tail_c.as_ptr().cast::<__m128i>());
            (cb, _mm_sub_epi8(cb, v16))
        } else {
            (_mm_setzero_si128(), _mm_setzero_si128())
        };

        let last_lane = ((centroid_len - 1) & 7) as i32;
        let v_lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        let v_last_mask = _mm256_cmpeq_epi32(v_lanes, _mm256_set1_epi32(last_lane));

        let ctx = Avx2UniformDpI32Ctx {
            c_u8,
            full_blocks,
            tail_c_bytes,
            tail_idx_hi,
            v16,
            v_last_mask,
        };

        let h_ptr = h_row.as_mut_ptr();
        let f_ptr = f_row.as_mut_ptr();
        let interior_len = query_len - 1;
        let mut q_idx = 0usize;

        while q_idx + 2 <= interior_len {
            ctx.step_two_rows(&rows[q_idx], &rows[q_idx + 1], h_ptr, f_ptr);
            q_idx += 2;
        }
        while q_idx < query_len {
            let row = &rows[q_idx];
            let is_last_q = q_idx + 1 == query_len;
            let h0 = if is_last_q { NEG_INF_I32 } else { 0 };
            let (e_open, e_ext) = if is_last_q {
                (0, 0)
            } else {
                (i32::from(row.gap_open), i32::from(row.gap_ext))
            };
            ctx.step_single_row(row, h0, e_open, e_ext, h_ptr, f_ptr);
            q_idx += 1;
        }
    }

    h_row[centroid_len].max(0)
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
unsafe fn load_neon_4_residues_as_u8x8(bytes: [u8; 4]) -> core::arch::aarch64::uint8x8_t {
    use core::arch::aarch64::vcreate_u8;
    let word = u32::from_ne_bytes(bytes);
    // SAFETY: `neon` is enabled on `aarch64`; strictly 4 bytes are copied into the low 32 bits.
    unsafe { vcreate_u8(u64::from(word)) }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
unsafe fn kogge_stone_e_scan_i32_neon(
    v_open: core::arch::aarch64::int32x4_t,
    e_in: i32,
    v_e_ext: core::arch::aarch64::int32x4_t,
    v_2e_ext: core::arch::aarch64::int32x4_t,
    v_neg_inf: core::arch::aarch64::int32x4_t,
) -> core::arch::aarch64::int32x4_t {
    use core::arch::aarch64::{vaddq_s32, vdupq_n_s32, vextq_s32, vmaxq_s32};
    // SAFETY: `neon` is enabled on `aarch64`; all operations are register-to-register.
    unsafe {
        let a = vextq_s32::<3>(vdupq_n_s32(e_in), v_open);
        let s1 = vmaxq_s32(a, vextq_s32::<3>(v_neg_inf, vaddq_s32(a, v_e_ext)));
        vmaxq_s32(s1, vextq_s32::<2>(v_neg_inf, vaddq_s32(s1, v_2e_ext)))
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "last_lane is masked by & 3 (0..=3) which fits strictly in i32"
)]
unsafe fn score_uniform_i32_matrix_neon(
    rows: &[PrecomputedSimdRowI16],
    centroid: &[Residue],
    h_row: &mut [i32],
    f_row: &mut [i32],
) -> i32 {
    use core::arch::aarch64::{
        uint8x16x2_t, vaddq_s32, vbslq_s32, vceqq_s32, vdupq_n_s32, vget_low_s16, vgetq_lane_s32,
        vld1q_s32, vld1q_u8, vmaxq_s32, vmovl_s8, vmovl_s16, vqtbl2_u8, vreinterpret_s8_u8,
        vsetq_lane_s32, vst1q_s32,
    };

    const LANE_IDS: [i32; 4] = [0, 1, 2, 3];
    let query_len = rows.len();
    let centroid_len = centroid.len();
    h_row[centroid_len] = NEG_INF_I32;

    let c_u8 = residue_slice_as_u8(centroid);
    let num_blocks = centroid_len.div_ceil(4);
    let full_blocks = centroid_len / 4;
    let rem = centroid_len & 3;
    let mut tail_arr = [0u8; 4];
    if rem != 0 {
        tail_arr[..rem].copy_from_slice(&c_u8[full_blocks * 4..]);
    }

    // SAFETY: `neon` is enabled on `aarch64`; caller guarantees `h_row` and `f_row` have
    // `>= centroid_len + 5 >= num_blocks * 4 + 1` elements, and every block reads strictly 4 bytes.
    unsafe {
        let last_lane = ((centroid_len - 1) & 3) as i32;
        let v_last_mask = vceqq_s32(vld1q_s32(LANE_IDS.as_ptr()), vdupq_n_s32(last_lane));
        let v_zero = vdupq_n_s32(0);
        let v_neg_inf = vdupq_n_s32(NEG_INF_I32);
        let tail_c = load_neon_4_residues_as_u8x8(tail_arr);
        let h_ptr = h_row.as_mut_ptr();
        let f_ptr = f_row.as_mut_ptr();

        for (q_idx, row) in rows.iter().enumerate() {
            let is_last_q = q_idx + 1 == query_len;
            let h0 = if is_last_q { NEG_INF_I32 } else { 0 };
            let go = i32::from(row.gap_open);
            let ge = i32::from(row.gap_ext);
            let (e_open, e_ext) = if is_last_q { (0, 0) } else { (go, ge) };
            let f_first = go.saturating_add(ge);
            let e_first = e_open.saturating_add(e_ext);

            let lut_tbl = uint8x16x2_t(
                vld1q_u8(row.lut_lo.as_ptr().cast::<u8>()),
                vld1q_u8(row.lut_hi.as_ptr().cast::<u8>()),
            );
            let v_f_open = vdupq_n_s32(f_first);
            let v_f_ext = vdupq_n_s32(ge);
            let v_f_open_tail = vbslq_s32(v_last_mask, v_zero, v_f_open);
            let v_f_ext_tail = vbslq_s32(v_last_mask, v_zero, v_f_ext);
            let v_e_open = vdupq_n_s32(e_first);
            let v_e_ext = vdupq_n_s32(e_ext);
            let v_2e_ext = vdupq_n_s32(e_ext.saturating_mul(2));

            let mut prev_h_diag = *h_ptr;
            *h_ptr = h0;
            *f_ptr = NEG_INF_I32;
            let mut e_val = NEG_INF_I32;
            let mut h_left = h0;

            for b in 0..num_blocks {
                let col_off = b * 4;
                let c_bytes = if b < full_blocks {
                    let s = &c_u8[col_off..col_off + 4];
                    load_neon_4_residues_as_u8x8([s[0], s[1], s[2], s[3]])
                } else {
                    tail_c
                };
                let (cur_f_open, cur_f_ext) = if b + 1 == num_blocks {
                    (v_f_open_tail, v_f_ext_tail)
                } else {
                    (v_f_open, v_f_ext)
                };
                let next_prev_h_diag = *h_ptr.add(col_off + 4);
                let h_diag = vsetq_lane_s32::<0>(prev_h_diag, vld1q_s32(h_ptr.add(col_off)));
                let h_up = vld1q_s32(h_ptr.add(col_off + 1));
                let f_prev = vld1q_s32(f_ptr.add(col_off + 1));

                let sub_i16 = vmovl_s8(vreinterpret_s8_u8(vqtbl2_u8(lut_tbl, c_bytes)));
                let v_sub = vmovl_s16(vget_low_s16(sub_i16));

                let f_curr = vmaxq_s32(vaddq_s32(f_prev, cur_f_ext), vaddq_s32(h_up, cur_f_open));
                vst1q_s32(f_ptr.add(col_off + 1), f_curr);

                let v_curr = vmaxq_s32(vaddq_s32(h_diag, v_sub), f_curr);
                let e_in = select_max_i32(e_val + e_ext, h_left + e_first);
                let v_open = vaddq_s32(v_curr, v_e_open);
                let e_vec = kogge_stone_e_scan_i32_neon(v_open, e_in, v_e_ext, v_2e_ext, v_neg_inf);

                let h_curr = vmaxq_s32(v_curr, e_vec);
                vst1q_s32(h_ptr.add(col_off + 1), h_curr);

                e_val = vgetq_lane_s32::<3>(e_vec);
                h_left = vgetq_lane_s32::<3>(h_curr);
                prev_h_diag = next_prev_h_diag;
            }
        }
    }

    h_row[centroid_len].max(0)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "v128_load32_zero, v128_load, and v128_store support arbitrary unaligned byte addresses"
)]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "last_lane is masked by & 3 (0..=3) which fits strictly in i32"
)]
unsafe fn score_uniform_i32_matrix_wasm_simd128(
    rows: &[PrecomputedSimdRowI16],
    centroid: &[Residue],
    h_row: &mut [i32],
    f_row: &mut [i32],
) -> i32 {
    use core::arch::wasm32::{
        i8x16_splat, i8x16_sub, i8x16_swizzle, i16x8_extend_low_i8x16, i32x4, i32x4_add, i32x4_eq,
        i32x4_extend_low_i16x8, i32x4_extract_lane, i32x4_max, i32x4_replace_lane, i32x4_shuffle,
        i32x4_splat, v128, v128_bitselect, v128_load, v128_load32_zero, v128_or, v128_store,
    };

    let query_len = rows.len();
    let centroid_len = centroid.len();
    h_row[centroid_len] = NEG_INF_I32;

    let c_u8 = residue_slice_as_u8(centroid);
    let c_ptr = c_u8.as_ptr();
    let num_blocks = centroid_len.div_ceil(4);
    let full_blocks = centroid_len / 4;
    let rem = centroid_len & 3;
    let mut tail_arr = [0u8; 4];
    if rem != 0 {
        tail_arr[..rem].copy_from_slice(&c_u8[full_blocks * 4..]);
    }

    // SAFETY: `target_feature = "simd128"` is enabled; caller guarantees `h_row` and `f_row` have
    // `>= centroid_len + 5 >= num_blocks * 4 + 1` elements, and `v128_load32_zero` loads strictly 4 bytes.
    unsafe {
        let v16 = i8x16_splat(16);
        let tail_c = v128_load32_zero(tail_arr.as_ptr().cast::<u32>());
        let last_lane = ((centroid_len - 1) & 3) as i32;
        let v_last_mask = i32x4_eq(i32x4(0, 1, 2, 3), i32x4_splat(last_lane));
        let v_zero = i32x4_splat(0);
        let v_neg_inf = i32x4_splat(NEG_INF_I32);
        let h_ptr = h_row.as_mut_ptr();
        let f_ptr = f_row.as_mut_ptr();

        for (q_idx, row) in rows.iter().enumerate() {
            let is_last_q = q_idx + 1 == query_len;
            let h0 = if is_last_q { NEG_INF_I32 } else { 0 };
            let go = i32::from(row.gap_open);
            let ge = i32::from(row.gap_ext);
            let (e_open, e_ext) = if is_last_q { (0, 0) } else { (go, ge) };
            let f_first = go.saturating_add(ge);
            let e_first = e_open.saturating_add(e_ext);

            let lut_lo = v128_load(row.lut_lo.as_ptr().cast::<v128>());
            let lut_hi = v128_load(row.lut_hi.as_ptr().cast::<v128>());
            let v_f_open = i32x4_splat(f_first);
            let v_f_ext = i32x4_splat(ge);
            let v_f_open_tail = v128_bitselect(v_zero, v_f_open, v_last_mask);
            let v_f_ext_tail = v128_bitselect(v_zero, v_f_ext, v_last_mask);
            let v_e_open = i32x4_splat(e_first);
            let v_e_ext = i32x4_splat(e_ext);
            let v_2e_ext = i32x4_splat(e_ext.saturating_mul(2));

            let mut prev_h_diag = *h_ptr;
            *h_ptr = h0;
            *f_ptr = NEG_INF_I32;
            let mut e_val = NEG_INF_I32;
            let mut h_left = h0;

            for b in 0..num_blocks {
                let col_off = b * 4;
                let c_bytes = if b < full_blocks {
                    v128_load32_zero(c_ptr.add(col_off).cast::<u32>())
                } else {
                    tail_c
                };
                let idx_hi = i8x16_sub(c_bytes, v16);
                let (cur_f_open, cur_f_ext) = if b + 1 == num_blocks {
                    (v_f_open_tail, v_f_ext_tail)
                } else {
                    (v_f_open, v_f_ext)
                };

                let next_prev_h_diag = *h_ptr.add(col_off + 4);
                let h_diag_raw = v128_load(h_ptr.add(col_off).cast::<v128>());
                let h_diag = i32x4_replace_lane::<0>(h_diag_raw, prev_h_diag);
                let h_up = v128_load(h_ptr.add(col_off + 1).cast::<v128>());
                let f_prev = v128_load(f_ptr.add(col_off + 1).cast::<v128>());

                let sub_i8 = v128_or(
                    i8x16_swizzle(lut_lo, c_bytes),
                    i8x16_swizzle(lut_hi, idx_hi),
                );
                let v_sub = i32x4_extend_low_i16x8(i16x8_extend_low_i8x16(sub_i8));

                let f_curr = i32x4_max(i32x4_add(f_prev, cur_f_ext), i32x4_add(h_up, cur_f_open));
                v128_store(f_ptr.add(col_off + 1).cast::<v128>(), f_curr);

                let v_curr = i32x4_max(i32x4_add(h_diag, v_sub), f_curr);
                let e_in = select_max_i32(e_val + e_ext, h_left + e_first);
                let v_open = i32x4_add(v_curr, v_e_open);
                let a = i32x4_replace_lane::<0>(i32x4_shuffle::<0, 0, 1, 2>(v_open, v_open), e_in);
                let t1 = i32x4_shuffle::<0, 4, 5, 6>(v_neg_inf, i32x4_add(a, v_e_ext));
                let s1 = i32x4_max(a, t1);
                let t2 = i32x4_shuffle::<0, 1, 4, 5>(v_neg_inf, i32x4_add(s1, v_2e_ext));
                let e_vec = i32x4_max(s1, t2);

                let h_curr = i32x4_max(v_curr, e_vec);
                v128_store(h_ptr.add(col_off + 1).cast::<v128>(), h_curr);

                e_val = i32x4_extract_lane::<3>(e_vec);
                h_left = i32x4_extract_lane::<3>(h_curr);
                prev_h_diag = next_prev_h_diag;
            }
        }
    }

    h_row[centroid_len].max(0)
}

/// Evaluates [`StripedProfileI32`] against `centroid` using exact scalar 8-lane arithmetic
/// (`INV-SIMD-DP-I32-LONG-1`).
#[must_use]
pub fn score_striped_i32_scalar(
    profile: &StripedProfileI32,
    centroid: &[Residue],
    v_h: &mut Vec<SimdVecI32>,
    v_e: &mut Vec<SimdVecI32>,
) -> i32 {
    let query_len = profile.query_len;
    let centroid_len = centroid.len();
    if query_len == 0 || centroid_len == 0 {
        return 0;
    }
    let num_segs = profile.num_segs;
    v_h.clear();
    v_h.extend_from_slice(&profile.h_init_free_query);
    v_e.clear();
    v_e.resize(num_segs, SimdVecI32::NEG_INF);

    let mut h_0_prev = 0i32;
    for (c_idx, &c_res) in centroid.iter().enumerate() {
        let is_last_col = c_idx + 1 == centroid_len;
        let h_0_curr = if is_last_col { NEG_INF_I32 } else { 0i32 };
        let aa = c_res.as_usize();
        let sub_row = &profile.sub_vecs[aa * num_segs..(aa + 1) * num_segs];

        if is_last_col {
            let mut v_diag = v_h[num_segs - 1].shift_left_1_lane(h_0_prev);
            let mut v_max_w = SimdVecI32::NEG_INF;
            for seg in 0..num_segs {
                let h_prev = v_h[seg];
                let e_curr = v_e[seg]
                    .add(profile.e_ext[seg])
                    .max(h_prev.add(profile.e_open[seg]));
                let w_curr = v_diag
                    .add_sub_i8(sub_row[seg])
                    .max(e_curr)
                    .blend_valid(profile.valid_q_mask[seg]);
                v_max_w = v_max_w.max(w_curr);
                v_diag = h_prev;
            }
            return select_max_i32(v_max_w.horizontal_max(), h_0_curr).max(0);
        }

        let mut v_diag = v_h[num_segs - 1].shift_left_1_lane(h_0_prev);
        let mut v_f = SimdVecI32::NEG_INF.shift_left_1_lane(h_0_curr + profile.first_row_f_open);
        h_0_prev = h_0_curr;

        for seg in 0..num_segs {
            let h_prev = v_h[seg];
            let e_curr = v_e[seg]
                .add(profile.e_ext[seg])
                .max(h_prev.add(profile.e_open[seg]));
            v_e[seg] = e_curr;
            let w_curr = v_diag.add_sub_i8(sub_row[seg]).max(e_curr);
            let h_curr = w_curr.max(v_f);
            v_h[seg] = h_curr;
            v_f = v_f
                .add(profile.next_f_ext[seg])
                .max(h_curr.add(profile.next_f_open[seg]));
            v_diag = h_prev;
        }

        v_f = v_f.shift_left_1_lane(NEG_INF_I32);
        let mut seg = 0usize;
        loop {
            let old_h = v_h[seg];
            let thresh = old_h.add(profile.next_f_open[seg]);
            v_h[seg] = old_h.max(v_f);
            v_f = v_f.add(profile.next_f_ext[seg]);
            if !v_f.any_lane_gt(thresh) {
                break;
            }
            seg += 1;
            if seg == num_segs {
                seg = 0;
                v_f = v_f.shift_left_1_lane(NEG_INF_I32);
            }
        }
    }

    v_h[profile.last_q_seg].0[profile.last_q_lane].max(0)
}

/// Evaluates [`StripedProfileI32`] against `centroid` using 8-lane `x86_64` `AVX2`, `2 x 4`-lane
/// `aarch64` `NEON`, `2 x 4`-lane `wasm32 simd128`, or [`score_striped_i32_scalar`]
/// (`INV-SIMD-DP-I32-LONG-1`).
#[inline]
#[must_use]
pub fn score_striped_i32_simd(
    profile: &StripedProfileI32,
    centroid: &[Residue],
    v_h: &mut Vec<SimdVecI32>,
    v_e: &mut Vec<SimdVecI32>,
) -> i32 {
    if profile.query_len == 0 || centroid.is_empty() {
        return 0;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        // SAFETY: `target_feature = "avx2"` is enabled; `profile.num_segs >= 1`.
        unsafe { score_striped_i32_avx2(profile, centroid, v_h, v_e) }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: `neon` is enabled on `aarch64`; `profile.num_segs >= 1`.
        unsafe { score_striped_i32_neon(profile, centroid, v_h, v_e) }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        // SAFETY: `target_feature = "simd128"` is enabled; `profile.num_segs >= 1`.
        unsafe { score_striped_i32_wasm_simd128(profile, centroid, v_h, v_e) }
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        score_striped_i32_scalar(profile, centroid, v_h, v_e)
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn load_avx2_i32(v: &SimdVecI32) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::{__m256i, _mm256_load_si256};
    // SAFETY: `SimdVecI32` is `#[repr(C, align(32))]` with 32 initialized bytes.
    unsafe { _mm256_load_si256(core::ptr::from_ref(v).cast::<__m256i>()) }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn store_avx2_i32(dst: &mut SimdVecI32, v: core::arch::x86_64::__m256i) {
    use core::arch::x86_64::{__m256i, _mm256_store_si256};
    // SAFETY: `SimdVecI32` is `#[repr(C, align(32))]` with 32 writable bytes.
    unsafe { _mm256_store_si256(core::ptr::from_mut(dst).cast::<__m256i>(), v) }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
#[inline]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "_mm_loadl_epi64 loads strictly 8 bytes without 16-byte alignment requirement"
)]
unsafe fn load_sub_i8_as_i32x8_avx2(s: &SubStripeI8) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::{__m128i, _mm_loadl_epi64, _mm256_cvtepi8_epi32};
    // SAFETY: `SubStripeI8` is `#[repr(C, align(8))]` with 8 initialized bytes.
    unsafe { _mm256_cvtepi8_epi32(_mm_loadl_epi64(core::ptr::from_ref(s).cast::<__m128i>())) }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn shift_left_1_lane_i32_avx2(
    v: core::arch::x86_64::__m256i,
    lane0: i32,
) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::{_mm256_alignr_epi8, _mm256_permute2x128_si256, _mm256_set1_epi32};
    let v_in = _mm256_set1_epi32(lane0);
    _mm256_alignr_epi8::<12>(v, _mm256_permute2x128_si256::<0x20>(v_in, v))
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn horizontal_max_i32_avx2(v: core::arch::x86_64::__m256i) -> i32 {
    use core::arch::x86_64::{
        _mm_cvtsi128_si32, _mm_max_epi32, _mm_srli_si128, _mm256_castsi256_si128,
        _mm256_extracti128_si256,
    };
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256::<1>(v);
    let mut m = _mm_max_epi32(lo, hi);
    m = _mm_max_epi32(m, _mm_srli_si128::<8>(m));
    m = _mm_max_epi32(m, _mm_srli_si128::<4>(m));
    _mm_cvtsi128_si32(m)
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn eval_striped_i32_col_avx2(
    profile: &StripedProfileI32,
    sub_row: &[SubStripeI8],
    v_h: &mut [SimdVecI32],
    v_e: &mut [SimdVecI32],
    h_0_prev: i32,
    f_init_0: i32,
) {
    use core::arch::x86_64::{
        _mm256_add_epi32, _mm256_cmpgt_epi32, _mm256_max_epi32, _mm256_movemask_epi8,
        _mm256_set1_epi32,
    };
    let num_segs = profile.num_segs;
    // SAFETY: Caller guarantees `v_h.len() >= num_segs`, `v_e.len() >= num_segs`, and `sub_row.len() >= num_segs`.
    unsafe {
        let v_neg_inf = _mm256_set1_epi32(NEG_INF_I32);
        let mut v_diag = shift_left_1_lane_i32_avx2(load_avx2_i32(&v_h[num_segs - 1]), h_0_prev);
        let mut v_f = shift_left_1_lane_i32_avx2(v_neg_inf, f_init_0);

        for seg in 0..num_segs {
            let h_prev = load_avx2_i32(&v_h[seg]);
            let e_prev = load_avx2_i32(&v_e[seg]);
            let e_curr = _mm256_max_epi32(
                _mm256_add_epi32(e_prev, load_avx2_i32(&profile.e_ext[seg])),
                _mm256_add_epi32(h_prev, load_avx2_i32(&profile.e_open[seg])),
            );
            store_avx2_i32(&mut v_e[seg], e_curr);

            let w_curr = _mm256_max_epi32(
                _mm256_add_epi32(v_diag, load_sub_i8_as_i32x8_avx2(&sub_row[seg])),
                e_curr,
            );
            let h_curr = _mm256_max_epi32(w_curr, v_f);
            store_avx2_i32(&mut v_h[seg], h_curr);

            v_f = _mm256_max_epi32(
                _mm256_add_epi32(v_f, load_avx2_i32(&profile.next_f_ext[seg])),
                _mm256_add_epi32(h_curr, load_avx2_i32(&profile.next_f_open[seg])),
            );
            v_diag = h_prev;
        }

        v_f = shift_left_1_lane_i32_avx2(v_f, NEG_INF_I32);
        let mut seg = 0usize;
        loop {
            let old_h = load_avx2_i32(&v_h[seg]);
            let thresh = _mm256_add_epi32(old_h, load_avx2_i32(&profile.next_f_open[seg]));
            store_avx2_i32(&mut v_h[seg], _mm256_max_epi32(old_h, v_f));
            v_f = _mm256_add_epi32(v_f, load_avx2_i32(&profile.next_f_ext[seg]));
            if _mm256_movemask_epi8(_mm256_cmpgt_epi32(v_f, thresh)) == 0 {
                break;
            }
            seg += 1;
            if seg == num_segs {
                seg = 0;
                v_f = shift_left_1_lane_i32_avx2(v_f, NEG_INF_I32);
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn score_striped_i32_avx2(
    profile: &StripedProfileI32,
    centroid: &[Residue],
    v_h: &mut Vec<SimdVecI32>,
    v_e: &mut Vec<SimdVecI32>,
) -> i32 {
    use core::arch::x86_64::{
        _mm256_add_epi32, _mm256_blendv_epi8, _mm256_max_epi32, _mm256_set1_epi32,
    };

    let num_segs = profile.num_segs;
    let centroid_len = centroid.len();
    v_h.clear();
    v_h.extend_from_slice(&profile.h_init_free_query);
    v_e.clear();
    v_e.resize(num_segs, SimdVecI32::NEG_INF);

    let mut h_0_prev = 0i32;
    let c_u8 = residue_slice_as_u8(centroid);
    let last_c_idx = centroid_len - 1;

    // SAFETY: `target_feature = "avx2"` is enabled; `v_h` and `v_e` have `num_segs` initialized `SimdVecI32` elements.
    unsafe {
        for &aa_u8 in &c_u8[..last_c_idx] {
            let aa = usize::from(aa_u8);
            let sub_row = &profile.sub_vecs[aa * num_segs..(aa + 1) * num_segs];
            eval_striped_i32_col_avx2(
                profile,
                sub_row,
                v_h,
                v_e,
                h_0_prev,
                profile.first_row_f_open,
            );
            h_0_prev = 0;
        }

        let last_aa = usize::from(c_u8[last_c_idx]);
        let sub_row = &profile.sub_vecs[last_aa * num_segs..(last_aa + 1) * num_segs];
        let v_neg_inf = _mm256_set1_epi32(NEG_INF_I32);
        let mut v_diag = shift_left_1_lane_i32_avx2(load_avx2_i32(&v_h[num_segs - 1]), h_0_prev);
        let mut v_max_w = v_neg_inf;
        for seg in 0..num_segs {
            let h_prev = load_avx2_i32(&v_h[seg]);
            let e_prev = load_avx2_i32(&v_e[seg]);
            let e_curr = _mm256_max_epi32(
                _mm256_add_epi32(e_prev, load_avx2_i32(&profile.e_ext[seg])),
                _mm256_add_epi32(h_prev, load_avx2_i32(&profile.e_open[seg])),
            );
            let w_raw = _mm256_max_epi32(
                _mm256_add_epi32(v_diag, load_sub_i8_as_i32x8_avx2(&sub_row[seg])),
                e_curr,
            );
            let w_curr =
                _mm256_blendv_epi8(v_neg_inf, w_raw, load_avx2_i32(&profile.valid_q_mask[seg]));
            v_max_w = _mm256_max_epi32(v_max_w, w_curr);
            v_diag = h_prev;
        }
        horizontal_max_i32_avx2(v_max_w).max(0)
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
unsafe fn load_neon_i32x8(
    v: &SimdVecI32,
) -> (
    core::arch::aarch64::int32x4_t,
    core::arch::aarch64::int32x4_t,
) {
    use core::arch::aarch64::vld1q_s32;
    let p = v.0.as_ptr();
    // SAFETY: `SimdVecI32` holds 8 contiguous `i32`s.
    unsafe { (vld1q_s32(p), vld1q_s32(p.add(4))) }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
unsafe fn store_neon_i32x8(
    dst: &mut SimdVecI32,
    v: (
        core::arch::aarch64::int32x4_t,
        core::arch::aarch64::int32x4_t,
    ),
) {
    use core::arch::aarch64::vst1q_s32;
    let p = dst.0.as_mut_ptr();
    // SAFETY: `SimdVecI32` holds 8 writable `i32`s.
    unsafe {
        vst1q_s32(p, v.0);
        vst1q_s32(p.add(4), v.1);
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
unsafe fn load_sub_i8_as_i32x8_neon(
    s: &SubStripeI8,
) -> (
    core::arch::aarch64::int32x4_t,
    core::arch::aarch64::int32x4_t,
) {
    use core::arch::aarch64::{vget_high_s16, vget_low_s16, vld1_s8, vmovl_s8, vmovl_s16};
    // SAFETY: `SubStripeI8` holds 8 initialized `i8`s.
    unsafe {
        let wide16 = vmovl_s8(vld1_s8(s.0.as_ptr()));
        (
            vmovl_s16(vget_low_s16(wide16)),
            vmovl_s16(vget_high_s16(wide16)),
        )
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
unsafe fn shift_left_1_lane_i32_neon(
    v: (
        core::arch::aarch64::int32x4_t,
        core::arch::aarch64::int32x4_t,
    ),
    lane0: i32,
) -> (
    core::arch::aarch64::int32x4_t,
    core::arch::aarch64::int32x4_t,
) {
    use core::arch::aarch64::{vdupq_n_s32, vextq_s32};
    // SAFETY: `neon` is enabled on `aarch64`; register-to-register shift.
    unsafe {
        let new_hi = vextq_s32::<3>(v.0, v.1);
        let new_lo = vextq_s32::<3>(vdupq_n_s32(lane0), v.0);
        (new_lo, new_hi)
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
unsafe fn eval_striped_i32_col_neon(
    profile: &StripedProfileI32,
    sub_row: &[SubStripeI8],
    v_h: &mut [SimdVecI32],
    v_e: &mut [SimdVecI32],
    h_0_prev: i32,
    f_init_0: i32,
) {
    use core::arch::aarch64::{
        vaddq_s32, vcgtq_s32, vdupq_n_s32, vmaxq_s32, vmaxvq_u32, vorrq_u32,
    };
    let num_segs = profile.num_segs;
    // SAFETY: Caller guarantees `v_h`, `v_e`, and `sub_row` have `>= num_segs` elements.
    unsafe {
        let v_neg = vdupq_n_s32(NEG_INF_I32);
        let mut v_diag = shift_left_1_lane_i32_neon(load_neon_i32x8(&v_h[num_segs - 1]), h_0_prev);
        let mut v_f = shift_left_1_lane_i32_neon((v_neg, v_neg), f_init_0);

        for seg in 0..num_segs {
            let h_prev = load_neon_i32x8(&v_h[seg]);
            let e_prev = load_neon_i32x8(&v_e[seg]);
            let e_ext = load_neon_i32x8(&profile.e_ext[seg]);
            let e_open = load_neon_i32x8(&profile.e_open[seg]);
            let e_curr = (
                vmaxq_s32(vaddq_s32(e_prev.0, e_ext.0), vaddq_s32(h_prev.0, e_open.0)),
                vmaxq_s32(vaddq_s32(e_prev.1, e_ext.1), vaddq_s32(h_prev.1, e_open.1)),
            );
            store_neon_i32x8(&mut v_e[seg], e_curr);

            let sub = load_sub_i8_as_i32x8_neon(&sub_row[seg]);
            let w_curr = (
                vmaxq_s32(vaddq_s32(v_diag.0, sub.0), e_curr.0),
                vmaxq_s32(vaddq_s32(v_diag.1, sub.1), e_curr.1),
            );
            let h_curr = (vmaxq_s32(w_curr.0, v_f.0), vmaxq_s32(w_curr.1, v_f.1));
            store_neon_i32x8(&mut v_h[seg], h_curr);

            let nf_ext = load_neon_i32x8(&profile.next_f_ext[seg]);
            let nf_open = load_neon_i32x8(&profile.next_f_open[seg]);
            v_f = (
                vmaxq_s32(vaddq_s32(v_f.0, nf_ext.0), vaddq_s32(h_curr.0, nf_open.0)),
                vmaxq_s32(vaddq_s32(v_f.1, nf_ext.1), vaddq_s32(h_curr.1, nf_open.1)),
            );
            v_diag = h_prev;
        }

        v_f = shift_left_1_lane_i32_neon(v_f, NEG_INF_I32);
        let mut seg = 0usize;
        loop {
            let old_h = load_neon_i32x8(&v_h[seg]);
            let nf_open = load_neon_i32x8(&profile.next_f_open[seg]);
            let nf_ext = load_neon_i32x8(&profile.next_f_ext[seg]);
            let thresh = (vaddq_s32(old_h.0, nf_open.0), vaddq_s32(old_h.1, nf_open.1));
            store_neon_i32x8(
                &mut v_h[seg],
                (vmaxq_s32(old_h.0, v_f.0), vmaxq_s32(old_h.1, v_f.1)),
            );
            v_f = (vaddq_s32(v_f.0, nf_ext.0), vaddq_s32(v_f.1, nf_ext.1));
            if vmaxvq_u32(vorrq_u32(
                vcgtq_s32(v_f.0, thresh.0),
                vcgtq_s32(v_f.1, thresh.1),
            )) == 0
            {
                break;
            }
            seg += 1;
            if seg == num_segs {
                seg = 0;
                v_f = shift_left_1_lane_i32_neon(v_f, NEG_INF_I32);
            }
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
unsafe fn score_striped_i32_neon(
    profile: &StripedProfileI32,
    centroid: &[Residue],
    v_h: &mut Vec<SimdVecI32>,
    v_e: &mut Vec<SimdVecI32>,
) -> i32 {
    use core::arch::aarch64::{
        vaddq_s32, vbslq_s32, vdupq_n_s32, vmaxq_s32, vmaxvq_s32, vreinterpretq_u32_s32,
    };

    let num_segs = profile.num_segs;
    let centroid_len = centroid.len();
    v_h.clear();
    v_h.extend_from_slice(&profile.h_init_free_query);
    v_e.clear();
    v_e.resize(num_segs, SimdVecI32::NEG_INF);

    let c_u8 = residue_slice_as_u8(centroid);
    let last_c_idx = centroid_len - 1;
    let mut h_0_prev = 0i32;

    // SAFETY: `neon` is enabled on `aarch64`; `v_h` and `v_e` have `num_segs` elements.
    unsafe {
        for &aa_u8 in &c_u8[..last_c_idx] {
            let aa = usize::from(aa_u8);
            let sub_row = &profile.sub_vecs[aa * num_segs..(aa + 1) * num_segs];
            eval_striped_i32_col_neon(
                profile,
                sub_row,
                v_h,
                v_e,
                h_0_prev,
                profile.first_row_f_open,
            );
            h_0_prev = 0;
        }

        let last_aa = usize::from(c_u8[last_c_idx]);
        let sub_row = &profile.sub_vecs[last_aa * num_segs..(last_aa + 1) * num_segs];
        let v_neg = vdupq_n_s32(NEG_INF_I32);
        let mut v_diag = shift_left_1_lane_i32_neon(load_neon_i32x8(&v_h[num_segs - 1]), h_0_prev);
        let mut v_max = (v_neg, v_neg);
        for seg in 0..num_segs {
            let h_prev = load_neon_i32x8(&v_h[seg]);
            let e_prev = load_neon_i32x8(&v_e[seg]);
            let e_ext = load_neon_i32x8(&profile.e_ext[seg]);
            let e_open = load_neon_i32x8(&profile.e_open[seg]);
            let e_curr = (
                vmaxq_s32(vaddq_s32(e_prev.0, e_ext.0), vaddq_s32(h_prev.0, e_open.0)),
                vmaxq_s32(vaddq_s32(e_prev.1, e_ext.1), vaddq_s32(h_prev.1, e_open.1)),
            );
            let sub = load_sub_i8_as_i32x8_neon(&sub_row[seg]);
            let w_raw = (
                vmaxq_s32(vaddq_s32(v_diag.0, sub.0), e_curr.0),
                vmaxq_s32(vaddq_s32(v_diag.1, sub.1), e_curr.1),
            );
            let mask = load_neon_i32x8(&profile.valid_q_mask[seg]);
            let w_curr = (
                vbslq_s32(vreinterpretq_u32_s32(mask.0), w_raw.0, v_neg),
                vbslq_s32(vreinterpretq_u32_s32(mask.1), w_raw.1, v_neg),
            );
            v_max = (vmaxq_s32(v_max.0, w_curr.0), vmaxq_s32(v_max.1, w_curr.1));
            v_diag = h_prev;
        }
        vmaxvq_s32(vmaxq_s32(v_max.0, v_max.1)).max(0)
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "v128_load and v128_store support arbitrary unaligned byte addresses"
)]
unsafe fn load_wasm_i32x8(v: &SimdVecI32) -> (core::arch::wasm32::v128, core::arch::wasm32::v128) {
    use core::arch::wasm32::{v128, v128_load};
    let p = v.0.as_ptr();
    // SAFETY: `SimdVecI32` holds 8 contiguous `i32`s.
    unsafe {
        (
            v128_load(p.cast::<v128>()),
            v128_load(p.add(4).cast::<v128>()),
        )
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "v128_store supports arbitrary unaligned byte addresses"
)]
unsafe fn store_wasm_i32x8(
    dst: &mut SimdVecI32,
    v: (core::arch::wasm32::v128, core::arch::wasm32::v128),
) {
    use core::arch::wasm32::{v128, v128_store};
    let p = dst.0.as_mut_ptr();
    // SAFETY: `SimdVecI32` holds 8 writable `i32`s.
    unsafe {
        v128_store(p.cast::<v128>(), v.0);
        v128_store(p.add(4).cast::<v128>(), v.1);
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "v128_load64_zero supports arbitrary unaligned byte addresses"
)]
unsafe fn load_sub_i8_as_i32x8_wasm(
    s: &SubStripeI8,
) -> (core::arch::wasm32::v128, core::arch::wasm32::v128) {
    use core::arch::wasm32::{
        i16x8_extend_low_i8x16, i32x4_extend_high_i16x8, i32x4_extend_low_i16x8, v128_load64_zero,
    };
    // SAFETY: `SubStripeI8` holds 8 initialized `i8`s.
    unsafe {
        let wide16 = i16x8_extend_low_i8x16(v128_load64_zero(s.0.as_ptr().cast::<u64>()));
        (
            i32x4_extend_low_i16x8(wide16),
            i32x4_extend_high_i16x8(wide16),
        )
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn shift_left_1_lane_i32_wasm(
    v: (core::arch::wasm32::v128, core::arch::wasm32::v128),
    lane0: i32,
) -> (core::arch::wasm32::v128, core::arch::wasm32::v128) {
    use core::arch::wasm32::{i32x4_replace_lane, i32x4_shuffle};
    let new_hi = i32x4_shuffle::<3, 4, 5, 6>(v.0, v.1);
    let new_lo = i32x4_replace_lane::<0>(i32x4_shuffle::<0, 0, 1, 2>(v.0, v.0), lane0);
    (new_lo, new_hi)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
unsafe fn eval_striped_i32_col_wasm(
    profile: &StripedProfileI32,
    sub_row: &[SubStripeI8],
    v_h: &mut [SimdVecI32],
    v_e: &mut [SimdVecI32],
    h_0_prev: i32,
    f_init_0: i32,
) {
    use core::arch::wasm32::{i32x4_add, i32x4_gt, i32x4_max, i32x4_splat, v128_any_true, v128_or};
    let num_segs = profile.num_segs;
    // SAFETY: Caller guarantees `v_h`, `v_e`, and `sub_row` have `>= num_segs` elements.
    unsafe {
        let v_neg = i32x4_splat(NEG_INF_I32);
        let mut v_diag = shift_left_1_lane_i32_wasm(load_wasm_i32x8(&v_h[num_segs - 1]), h_0_prev);
        let mut v_f = shift_left_1_lane_i32_wasm((v_neg, v_neg), f_init_0);

        for seg in 0..num_segs {
            let h_prev = load_wasm_i32x8(&v_h[seg]);
            let e_prev = load_wasm_i32x8(&v_e[seg]);
            let e_ext = load_wasm_i32x8(&profile.e_ext[seg]);
            let e_open = load_wasm_i32x8(&profile.e_open[seg]);
            let e_curr = (
                i32x4_max(i32x4_add(e_prev.0, e_ext.0), i32x4_add(h_prev.0, e_open.0)),
                i32x4_max(i32x4_add(e_prev.1, e_ext.1), i32x4_add(h_prev.1, e_open.1)),
            );
            store_wasm_i32x8(&mut v_e[seg], e_curr);

            let sub = load_sub_i8_as_i32x8_wasm(&sub_row[seg]);
            let w_curr = (
                i32x4_max(i32x4_add(v_diag.0, sub.0), e_curr.0),
                i32x4_max(i32x4_add(v_diag.1, sub.1), e_curr.1),
            );
            let h_curr = (i32x4_max(w_curr.0, v_f.0), i32x4_max(w_curr.1, v_f.1));
            store_wasm_i32x8(&mut v_h[seg], h_curr);

            let nf_ext = load_wasm_i32x8(&profile.next_f_ext[seg]);
            let nf_open = load_wasm_i32x8(&profile.next_f_open[seg]);
            v_f = (
                i32x4_max(i32x4_add(v_f.0, nf_ext.0), i32x4_add(h_curr.0, nf_open.0)),
                i32x4_max(i32x4_add(v_f.1, nf_ext.1), i32x4_add(h_curr.1, nf_open.1)),
            );
            v_diag = h_prev;
        }

        v_f = shift_left_1_lane_i32_wasm(v_f, NEG_INF_I32);
        let mut seg = 0usize;
        loop {
            let old_h = load_wasm_i32x8(&v_h[seg]);
            let nf_open = load_wasm_i32x8(&profile.next_f_open[seg]);
            let nf_ext = load_wasm_i32x8(&profile.next_f_ext[seg]);
            let thresh = (i32x4_add(old_h.0, nf_open.0), i32x4_add(old_h.1, nf_open.1));
            store_wasm_i32x8(
                &mut v_h[seg],
                (i32x4_max(old_h.0, v_f.0), i32x4_max(old_h.1, v_f.1)),
            );
            v_f = (i32x4_add(v_f.0, nf_ext.0), i32x4_add(v_f.1, nf_ext.1));
            if !v128_any_true(v128_or(
                i32x4_gt(v_f.0, thresh.0),
                i32x4_gt(v_f.1, thresh.1),
            )) {
                break;
            }
            seg += 1;
            if seg == num_segs {
                seg = 0;
                v_f = shift_left_1_lane_i32_wasm(v_f, NEG_INF_I32);
            }
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
unsafe fn score_striped_i32_wasm_simd128(
    profile: &StripedProfileI32,
    centroid: &[Residue],
    v_h: &mut Vec<SimdVecI32>,
    v_e: &mut Vec<SimdVecI32>,
) -> i32 {
    use core::arch::wasm32::{
        i32x4_add, i32x4_extract_lane, i32x4_max, i32x4_splat, v128_bitselect,
    };

    let num_segs = profile.num_segs;
    let centroid_len = centroid.len();
    v_h.clear();
    v_h.extend_from_slice(&profile.h_init_free_query);
    v_e.clear();
    v_e.resize(num_segs, SimdVecI32::NEG_INF);

    let c_u8 = residue_slice_as_u8(centroid);
    let last_c_idx = centroid_len - 1;
    let mut h_0_prev = 0i32;

    // SAFETY: `target_feature = "simd128"` is enabled; `v_h` and `v_e` have `num_segs` elements.
    unsafe {
        for &aa_u8 in &c_u8[..last_c_idx] {
            let aa = usize::from(aa_u8);
            let sub_row = &profile.sub_vecs[aa * num_segs..(aa + 1) * num_segs];
            eval_striped_i32_col_wasm(
                profile,
                sub_row,
                v_h,
                v_e,
                h_0_prev,
                profile.first_row_f_open,
            );
            h_0_prev = 0;
        }

        let last_aa = usize::from(c_u8[last_c_idx]);
        let sub_row = &profile.sub_vecs[last_aa * num_segs..(last_aa + 1) * num_segs];
        let v_neg = i32x4_splat(NEG_INF_I32);
        let mut v_diag = shift_left_1_lane_i32_wasm(load_wasm_i32x8(&v_h[num_segs - 1]), h_0_prev);
        let mut v_max = (v_neg, v_neg);
        for seg in 0..num_segs {
            let h_prev = load_wasm_i32x8(&v_h[seg]);
            let e_prev = load_wasm_i32x8(&v_e[seg]);
            let e_ext = load_wasm_i32x8(&profile.e_ext[seg]);
            let e_open = load_wasm_i32x8(&profile.e_open[seg]);
            let e_curr = (
                i32x4_max(i32x4_add(e_prev.0, e_ext.0), i32x4_add(h_prev.0, e_open.0)),
                i32x4_max(i32x4_add(e_prev.1, e_ext.1), i32x4_add(h_prev.1, e_open.1)),
            );
            let sub = load_sub_i8_as_i32x8_wasm(&sub_row[seg]);
            let w_raw = (
                i32x4_max(i32x4_add(v_diag.0, sub.0), e_curr.0),
                i32x4_max(i32x4_add(v_diag.1, sub.1), e_curr.1),
            );
            let mask = load_wasm_i32x8(&profile.valid_q_mask[seg]);
            let w_curr = (
                v128_bitselect(w_raw.0, v_neg, mask.0),
                v128_bitselect(w_raw.1, v_neg, mask.1),
            );
            v_max = (i32x4_max(v_max.0, w_curr.0), i32x4_max(v_max.1, w_curr.1));
            v_diag = h_prev;
        }
        let m4 = i32x4_max(v_max.0, v_max.1);
        let m01 = select_max_i32(i32x4_extract_lane::<0>(m4), i32x4_extract_lane::<1>(m4));
        let m23 = select_max_i32(i32x4_extract_lane::<2>(m4), i32x4_extract_lane::<3>(m4));
        select_max_i32(m01, m23).max(0)
    }
}

/// Pre-transposed column-outer vertical Farrar striped 32-bit `i32` **Local Smith–Waterman**
/// Gotoh profile supporting both uniform BLOSUM62 and position-specific PSSM gap penalties up to
/// `MAX_SEQ_LEN = 65,535` (`INV-SIMD-DP-I32-LONG-1`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StripedLocalSwProfileI32 {
    query_len: usize,
    num_segs: usize,
    sub_vecs: Box<[SubStripeI8]>,
    e_open: Box<[SimdVecI32]>,
    e_ext: Box<[SimdVecI32]>,
    next_f_open: Box<[SimdVecI32]>,
    next_f_ext: Box<[SimdVecI32]>,
    valid_q_mask: Box<[SimdVecI32]>,
}

impl StripedLocalSwProfileI32 {
    /// Builds a [`StripedLocalSwProfileI32`] from per-position substitution rows, optional
    /// `comp_bias`, and per-position `(gap_open, gap_ext)` penalties.
    ///
    /// Returns `None` if `query_len == 0`, `query_len > MAX_STRIPED_I32_QUERY_LEN`, any biased
    /// substitution entry overflows `i8` (`[-128, 127]`), or any gap penalty violates
    /// `gap_open <= 0`, `gap_ext <= 0`, `gap_open + gap_ext < 0`, or
    /// `[-MAX_STRIPED_I32_GAP_MAGNITUDE, 0]`.
    #[must_use]
    pub fn try_new(
        rows: &[[i8; Residue::COUNT]],
        comp_bias: &[i8],
        col_gaps: &[(i32, i32)],
    ) -> Option<Self> {
        let query_len = rows.len();
        if query_len == 0 || query_len > MAX_STRIPED_I32_QUERY_LEN || col_gaps.len() < query_len {
            return None;
        }
        Self::build_from_accessors(
            query_len,
            |q| &rows[q],
            |q| comp_bias.get(q).copied().unwrap_or(0),
            |q| col_gaps[q],
        )
    }

    /// Builds a [`StripedLocalSwProfileI32`] for a uniform-gap BLOSUM62 query sequence with
    /// optional per-position composition bias (`INV-SIMD-DP-I32-LONG-1`).
    #[must_use]
    pub fn try_new_uniform_blosum62(
        query: &[Residue],
        comp_bias: &[i8],
        gap_open: i32,
        gap_ext: i32,
    ) -> Option<Self> {
        let query_len = query.len();
        if query_len == 0 || query_len > MAX_STRIPED_I32_QUERY_LEN {
            return None;
        }
        Self::build_from_accessors(
            query_len,
            |q| &BLOSUM62_SCORES[query[q].as_usize()],
            |q| comp_bias.get(q).copied().unwrap_or(0),
            |_| (gap_open, gap_ext),
        )
    }

    fn build_from_accessors<'a, FRow, FBias, FGap>(
        query_len: usize,
        row_fn: FRow,
        bias_fn: FBias,
        gap_fn: FGap,
    ) -> Option<Self>
    where
        FRow: Fn(usize) -> &'a [i8; Residue::COUNT],
        FBias: Fn(usize) -> i8,
        FGap: Fn(usize) -> (i32, i32),
    {
        for q in 0..query_len {
            let (go, ge) = gap_fn(q);
            if !(-MAX_STRIPED_I32_GAP_MAGNITUDE..=0).contains(&go)
                || !(-MAX_STRIPED_I32_GAP_MAGNITUDE..=0).contains(&ge)
                || go.saturating_add(ge) >= 0
            {
                return None;
            }
        }
        let num_segs = query_len.div_ceil(8);
        let mut sub_vecs = vec![SubStripeI8::ZERO; Residue::COUNT * num_segs].into_boxed_slice();
        let mut e_open = vec![SimdVecI32::NEG_INF; num_segs].into_boxed_slice();
        let mut e_ext = vec![SimdVecI32::NEG_INF; num_segs].into_boxed_slice();
        let mut next_f_open = vec![SimdVecI32::NEG_INF; num_segs].into_boxed_slice();
        let mut next_f_ext = vec![SimdVecI32::NEG_INF; num_segs].into_boxed_slice();
        let mut valid_q_mask = vec![SimdVecI32::ZERO; num_segs].into_boxed_slice();

        for seg in 0..num_segs {
            for k in 0..8 {
                let q = k * num_segs + seg;
                if q < query_len {
                    let scores_q = row_fn(q);
                    let q_bias = i16::from(bias_fn(q));
                    for aa in 0..Residue::COUNT {
                        let biased = i8::try_from(i16::from(scores_q[aa]) + q_bias).ok()?;
                        sub_vecs[aa * num_segs + seg].0[k] = biased;
                    }
                    valid_q_mask[seg].0[k] = -1i32;
                    let (go, ge) = gap_fn(q);
                    e_open[seg].0[k] = go + ge;
                    e_ext[seg].0[k] = ge;
                    if q + 1 < query_len {
                        let (next_go, next_ge) = gap_fn(q + 1);
                        next_f_open[seg].0[k] = next_go + next_ge;
                        next_f_ext[seg].0[k] = next_ge;
                    }
                }
            }
        }

        Some(Self {
            query_len,
            num_segs,
            sub_vecs,
            e_open,
            e_ext,
            next_f_open,
            next_f_ext,
            valid_q_mask,
        })
    }

    /// Returns the number of query positions encoded in this striped Local SW profile.
    #[inline]
    #[must_use]
    pub const fn query_len(&self) -> usize {
        self.query_len
    }

    /// Returns the number of 8-lane striped segments (`query_len.div_ceil(8)`).
    #[inline]
    #[must_use]
    pub const fn num_segs(&self) -> usize {
        self.num_segs
    }
}

impl SimdVecI32 {
    #[inline]
    #[must_use]
    fn bitand(self, mask: Self) -> Self {
        let mut out = [0i32; 8];
        for ((slot, &a), &m) in out.iter_mut().zip(&self.0).zip(&mask.0) {
            *slot = a & m;
        }
        Self(out)
    }
}

/// Evaluates [`StripedLocalSwProfileI32`] against `target` using exact scalar 8-lane `SimdVecI32`
/// arithmetic (`INV-SIMD-DP-I32-LONG-1`).
#[must_use]
pub fn score_striped_local_sw_i32_scalar(
    profile: &StripedLocalSwProfileI32,
    target: &[Residue],
    v_h: &mut Vec<SimdVecI32>,
    v_e: &mut Vec<SimdVecI32>,
) -> i32 {
    let num_segs = profile.num_segs;
    if profile.query_len == 0 || target.is_empty() {
        return 0;
    }
    v_h.clear();
    v_h.resize(num_segs, SimdVecI32::ZERO);
    v_e.clear();
    v_e.resize(num_segs, SimdVecI32::ZERO);

    let mut v_max = SimdVecI32::ZERO;
    for &t_res in target {
        let aa = t_res.as_usize();
        let sub_row = &profile.sub_vecs[aa * num_segs..(aa + 1) * num_segs];
        let mut v_diag = v_h[num_segs - 1].shift_left_1_lane(0);
        let mut v_f = SimdVecI32::ZERO;

        for seg in 0..num_segs {
            let h_prev = v_h[seg];
            let e_curr = v_e[seg]
                .add(profile.e_ext[seg])
                .max(h_prev.add(profile.e_open[seg]))
                .max(SimdVecI32::ZERO);
            v_e[seg] = e_curr;

            let w_curr = v_diag
                .add_sub_i8(sub_row[seg])
                .max(e_curr)
                .max(SimdVecI32::ZERO);
            let h_curr = w_curr.max(v_f).bitand(profile.valid_q_mask[seg]);
            v_h[seg] = h_curr;
            v_max = v_max.max(h_curr);

            v_f = v_f
                .add(profile.next_f_ext[seg])
                .max(h_curr.add(profile.next_f_open[seg]))
                .max(SimdVecI32::ZERO);
            v_diag = h_prev;
        }

        v_f = v_f.shift_left_1_lane(0);
        let mut seg = 0usize;
        loop {
            let old_h = v_h[seg];
            let h_new = old_h.max(v_f).bitand(profile.valid_q_mask[seg]);
            v_h[seg] = h_new;
            v_max = v_max.max(h_new);
            let thresh = old_h.add(profile.next_f_open[seg]).max(SimdVecI32::ZERO);
            v_f = v_f.add(profile.next_f_ext[seg]).max(SimdVecI32::ZERO);
            if !v_f.any_lane_gt(thresh) {
                break;
            }
            seg += 1;
            if seg == num_segs {
                seg = 0;
                v_f = v_f.shift_left_1_lane(0);
            }
        }
    }
    v_max.horizontal_max().max(0)
}

/// Evaluates [`StripedLocalSwProfileI32`] against `target` using 8-lane `x86_64` `AVX2`,
/// `2 x 4`-lane `aarch64` `NEON`, `2 x 4`-lane `wasm32 simd128`, or
/// [`score_striped_local_sw_i32_scalar`] (`INV-SIMD-DP-I32-LONG-1`).
#[inline]
#[must_use]
pub fn score_striped_local_sw_i32_simd(
    profile: &StripedLocalSwProfileI32,
    target: &[Residue],
    v_h: &mut Vec<SimdVecI32>,
    v_e: &mut Vec<SimdVecI32>,
) -> i32 {
    if profile.query_len == 0 || target.is_empty() {
        return 0;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        // SAFETY: `target_feature = "avx2"` is enabled; `profile.num_segs >= 1`.
        unsafe { score_striped_local_sw_i32_avx2(profile, target, v_h, v_e) }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: `neon` is enabled on `aarch64`; `profile.num_segs >= 1`.
        unsafe { score_striped_local_sw_i32_neon(profile, target, v_h, v_e) }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        // SAFETY: `target_feature = "simd128"` is enabled; `profile.num_segs >= 1`.
        unsafe { score_striped_local_sw_i32_wasm_simd128(profile, target, v_h, v_e) }
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        score_striped_local_sw_i32_scalar(profile, target, v_h, v_e)
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn eval_striped_local_sw_i32_col_avx2(
    profile: &StripedLocalSwProfileI32,
    sub_row: &[SubStripeI8],
    v_h: &mut [SimdVecI32],
    v_e: &mut [SimdVecI32],
    v_max: &mut core::arch::x86_64::__m256i,
) {
    use core::arch::x86_64::{
        _mm256_add_epi32, _mm256_and_si256, _mm256_cmpgt_epi32, _mm256_max_epi32,
        _mm256_movemask_epi8, _mm256_setzero_si256,
    };
    let num_segs = profile.num_segs;
    // SAFETY: Caller guarantees `v_h`, `v_e`, and `sub_row` have `>= num_segs` elements.
    unsafe {
        let v_zero = _mm256_setzero_si256();
        let mut v_diag = shift_left_1_lane_i32_avx2(load_avx2_i32(&v_h[num_segs - 1]), 0);
        let mut v_f = v_zero;
        let mut col_max = *v_max;

        for seg in 0..num_segs {
            let h_prev = load_avx2_i32(&v_h[seg]);
            let e_prev = load_avx2_i32(&v_e[seg]);
            let e_curr = _mm256_max_epi32(
                v_zero,
                _mm256_max_epi32(
                    _mm256_add_epi32(e_prev, load_avx2_i32(&profile.e_ext[seg])),
                    _mm256_add_epi32(h_prev, load_avx2_i32(&profile.e_open[seg])),
                ),
            );
            store_avx2_i32(&mut v_e[seg], e_curr);

            let w_curr = _mm256_max_epi32(
                v_zero,
                _mm256_max_epi32(
                    _mm256_add_epi32(v_diag, load_sub_i8_as_i32x8_avx2(&sub_row[seg])),
                    e_curr,
                ),
            );
            let h_curr = _mm256_and_si256(
                _mm256_max_epi32(w_curr, v_f),
                load_avx2_i32(&profile.valid_q_mask[seg]),
            );
            store_avx2_i32(&mut v_h[seg], h_curr);
            col_max = _mm256_max_epi32(col_max, h_curr);

            v_f = _mm256_max_epi32(
                v_zero,
                _mm256_max_epi32(
                    _mm256_add_epi32(v_f, load_avx2_i32(&profile.next_f_ext[seg])),
                    _mm256_add_epi32(h_curr, load_avx2_i32(&profile.next_f_open[seg])),
                ),
            );
            v_diag = h_prev;
        }

        v_f = shift_left_1_lane_i32_avx2(v_f, 0);
        let mut seg = 0usize;
        loop {
            let old_h = load_avx2_i32(&v_h[seg]);
            let h_new = _mm256_and_si256(
                _mm256_max_epi32(old_h, v_f),
                load_avx2_i32(&profile.valid_q_mask[seg]),
            );
            store_avx2_i32(&mut v_h[seg], h_new);
            col_max = _mm256_max_epi32(col_max, h_new);
            let thresh = _mm256_max_epi32(
                v_zero,
                _mm256_add_epi32(old_h, load_avx2_i32(&profile.next_f_open[seg])),
            );
            v_f = _mm256_max_epi32(
                v_zero,
                _mm256_add_epi32(v_f, load_avx2_i32(&profile.next_f_ext[seg])),
            );
            if _mm256_movemask_epi8(_mm256_cmpgt_epi32(v_f, thresh)) == 0 {
                break;
            }
            seg += 1;
            if seg == num_segs {
                seg = 0;
                v_f = shift_left_1_lane_i32_avx2(v_f, 0);
            }
        }
        *v_max = col_max;
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn score_striped_local_sw_i32_avx2(
    profile: &StripedLocalSwProfileI32,
    target: &[Residue],
    v_h: &mut Vec<SimdVecI32>,
    v_e: &mut Vec<SimdVecI32>,
) -> i32 {
    use core::arch::x86_64::_mm256_setzero_si256;

    let num_segs = profile.num_segs;
    v_h.clear();
    v_h.resize(num_segs, SimdVecI32::ZERO);
    v_e.clear();
    v_e.resize(num_segs, SimdVecI32::ZERO);

    let t_u8 = residue_slice_as_u8(target);
    // SAFETY: `target_feature = "avx2"` is enabled; `v_h` and `v_e` have `num_segs` elements.
    unsafe {
        let mut v_max = _mm256_setzero_si256();
        for &aa_u8 in t_u8 {
            let aa = usize::from(aa_u8);
            let sub_row = &profile.sub_vecs[aa * num_segs..(aa + 1) * num_segs];
            eval_striped_local_sw_i32_col_avx2(profile, sub_row, v_h, v_e, &mut v_max);
        }
        horizontal_max_i32_avx2(v_max).max(0)
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
unsafe fn eval_striped_local_sw_i32_col_neon(
    profile: &StripedLocalSwProfileI32,
    sub_row: &[SubStripeI8],
    v_h: &mut [SimdVecI32],
    v_e: &mut [SimdVecI32],
    v_max: &mut (
        core::arch::aarch64::int32x4_t,
        core::arch::aarch64::int32x4_t,
    ),
) {
    use core::arch::aarch64::{
        vaddq_s32, vandq_s32, vcgtq_s32, vdupq_n_s32, vmaxq_s32, vmaxvq_u32, vorrq_u32,
    };
    let num_segs = profile.num_segs;
    // SAFETY: Caller guarantees `v_h`, `v_e`, and `sub_row` have `>= num_segs` elements.
    unsafe {
        let v_zero = vdupq_n_s32(0);
        let mut v_diag = shift_left_1_lane_i32_neon(load_neon_i32x8(&v_h[num_segs - 1]), 0);
        let mut v_f = (v_zero, v_zero);
        let mut col_max = *v_max;

        for seg in 0..num_segs {
            let h_prev = load_neon_i32x8(&v_h[seg]);
            let e_prev = load_neon_i32x8(&v_e[seg]);
            let e_ext = load_neon_i32x8(&profile.e_ext[seg]);
            let e_open = load_neon_i32x8(&profile.e_open[seg]);
            let e_curr = (
                vmaxq_s32(
                    v_zero,
                    vmaxq_s32(vaddq_s32(e_prev.0, e_ext.0), vaddq_s32(h_prev.0, e_open.0)),
                ),
                vmaxq_s32(
                    v_zero,
                    vmaxq_s32(vaddq_s32(e_prev.1, e_ext.1), vaddq_s32(h_prev.1, e_open.1)),
                ),
            );
            store_neon_i32x8(&mut v_e[seg], e_curr);

            let sub = load_sub_i8_as_i32x8_neon(&sub_row[seg]);
            let w_curr = (
                vmaxq_s32(v_zero, vmaxq_s32(vaddq_s32(v_diag.0, sub.0), e_curr.0)),
                vmaxq_s32(v_zero, vmaxq_s32(vaddq_s32(v_diag.1, sub.1), e_curr.1)),
            );
            let mask = load_neon_i32x8(&profile.valid_q_mask[seg]);
            let h_curr = (
                vandq_s32(vmaxq_s32(w_curr.0, v_f.0), mask.0),
                vandq_s32(vmaxq_s32(w_curr.1, v_f.1), mask.1),
            );
            store_neon_i32x8(&mut v_h[seg], h_curr);
            col_max = (
                vmaxq_s32(col_max.0, h_curr.0),
                vmaxq_s32(col_max.1, h_curr.1),
            );

            let nf_ext = load_neon_i32x8(&profile.next_f_ext[seg]);
            let nf_open = load_neon_i32x8(&profile.next_f_open[seg]);
            v_f = (
                vmaxq_s32(
                    v_zero,
                    vmaxq_s32(vaddq_s32(v_f.0, nf_ext.0), vaddq_s32(h_curr.0, nf_open.0)),
                ),
                vmaxq_s32(
                    v_zero,
                    vmaxq_s32(vaddq_s32(v_f.1, nf_ext.1), vaddq_s32(h_curr.1, nf_open.1)),
                ),
            );
            v_diag = h_prev;
        }

        v_f = shift_left_1_lane_i32_neon(v_f, 0);
        let mut seg = 0usize;
        loop {
            let old_h = load_neon_i32x8(&v_h[seg]);
            let mask = load_neon_i32x8(&profile.valid_q_mask[seg]);
            let h_new = (
                vandq_s32(vmaxq_s32(old_h.0, v_f.0), mask.0),
                vandq_s32(vmaxq_s32(old_h.1, v_f.1), mask.1),
            );
            store_neon_i32x8(&mut v_h[seg], h_new);
            col_max = (vmaxq_s32(col_max.0, h_new.0), vmaxq_s32(col_max.1, h_new.1));

            let nf_open = load_neon_i32x8(&profile.next_f_open[seg]);
            let nf_ext = load_neon_i32x8(&profile.next_f_ext[seg]);
            let thresh = (
                vmaxq_s32(v_zero, vaddq_s32(old_h.0, nf_open.0)),
                vmaxq_s32(v_zero, vaddq_s32(old_h.1, nf_open.1)),
            );
            v_f = (
                vmaxq_s32(v_zero, vaddq_s32(v_f.0, nf_ext.0)),
                vmaxq_s32(v_zero, vaddq_s32(v_f.1, nf_ext.1)),
            );
            if vmaxvq_u32(vorrq_u32(
                vcgtq_s32(v_f.0, thresh.0),
                vcgtq_s32(v_f.1, thresh.1),
            )) == 0
            {
                break;
            }
            seg += 1;
            if seg == num_segs {
                seg = 0;
                v_f = shift_left_1_lane_i32_neon(v_f, 0);
            }
        }
        *v_max = col_max;
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
unsafe fn score_striped_local_sw_i32_neon(
    profile: &StripedLocalSwProfileI32,
    target: &[Residue],
    v_h: &mut Vec<SimdVecI32>,
    v_e: &mut Vec<SimdVecI32>,
) -> i32 {
    use core::arch::aarch64::{vdupq_n_s32, vmaxq_s32, vmaxvq_s32};

    let num_segs = profile.num_segs;
    v_h.clear();
    v_h.resize(num_segs, SimdVecI32::ZERO);
    v_e.clear();
    v_e.resize(num_segs, SimdVecI32::ZERO);

    let t_u8 = residue_slice_as_u8(target);
    // SAFETY: `neon` is enabled on `aarch64`; `v_h` and `v_e` have `num_segs` elements.
    unsafe {
        let v_zero = vdupq_n_s32(0);
        let mut v_max = (v_zero, v_zero);
        for &aa_u8 in t_u8 {
            let aa = usize::from(aa_u8);
            let sub_row = &profile.sub_vecs[aa * num_segs..(aa + 1) * num_segs];
            eval_striped_local_sw_i32_col_neon(profile, sub_row, v_h, v_e, &mut v_max);
        }
        vmaxvq_s32(vmaxq_s32(v_max.0, v_max.1)).max(0)
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
unsafe fn eval_striped_local_sw_i32_col_wasm(
    profile: &StripedLocalSwProfileI32,
    sub_row: &[SubStripeI8],
    v_h: &mut [SimdVecI32],
    v_e: &mut [SimdVecI32],
    v_max: &mut (core::arch::wasm32::v128, core::arch::wasm32::v128),
) {
    use core::arch::wasm32::{
        i32x4_add, i32x4_gt, i32x4_max, i32x4_splat, v128_and, v128_any_true, v128_or,
    };
    let num_segs = profile.num_segs;
    // SAFETY: Caller guarantees `v_h`, `v_e`, and `sub_row` have `>= num_segs` elements.
    unsafe {
        let v_zero = i32x4_splat(0);
        let mut v_diag = shift_left_1_lane_i32_wasm(load_wasm_i32x8(&v_h[num_segs - 1]), 0);
        let mut v_f = (v_zero, v_zero);
        let mut col_max = *v_max;

        for seg in 0..num_segs {
            let h_prev = load_wasm_i32x8(&v_h[seg]);
            let e_prev = load_wasm_i32x8(&v_e[seg]);
            let e_ext = load_wasm_i32x8(&profile.e_ext[seg]);
            let e_open = load_wasm_i32x8(&profile.e_open[seg]);
            let e_curr = (
                i32x4_max(
                    v_zero,
                    i32x4_max(i32x4_add(e_prev.0, e_ext.0), i32x4_add(h_prev.0, e_open.0)),
                ),
                i32x4_max(
                    v_zero,
                    i32x4_max(i32x4_add(e_prev.1, e_ext.1), i32x4_add(h_prev.1, e_open.1)),
                ),
            );
            store_wasm_i32x8(&mut v_e[seg], e_curr);

            let sub = load_sub_i8_as_i32x8_wasm(&sub_row[seg]);
            let w_curr = (
                i32x4_max(v_zero, i32x4_max(i32x4_add(v_diag.0, sub.0), e_curr.0)),
                i32x4_max(v_zero, i32x4_max(i32x4_add(v_diag.1, sub.1), e_curr.1)),
            );
            let mask = load_wasm_i32x8(&profile.valid_q_mask[seg]);
            let h_curr = (
                v128_and(i32x4_max(w_curr.0, v_f.0), mask.0),
                v128_and(i32x4_max(w_curr.1, v_f.1), mask.1),
            );
            store_wasm_i32x8(&mut v_h[seg], h_curr);
            col_max = (
                i32x4_max(col_max.0, h_curr.0),
                i32x4_max(col_max.1, h_curr.1),
            );

            let nf_ext = load_wasm_i32x8(&profile.next_f_ext[seg]);
            let nf_open = load_wasm_i32x8(&profile.next_f_open[seg]);
            v_f = (
                i32x4_max(
                    v_zero,
                    i32x4_max(i32x4_add(v_f.0, nf_ext.0), i32x4_add(h_curr.0, nf_open.0)),
                ),
                i32x4_max(
                    v_zero,
                    i32x4_max(i32x4_add(v_f.1, nf_ext.1), i32x4_add(h_curr.1, nf_open.1)),
                ),
            );
            v_diag = h_prev;
        }

        v_f = shift_left_1_lane_i32_wasm(v_f, 0);
        let mut seg = 0usize;
        loop {
            let old_h = load_wasm_i32x8(&v_h[seg]);
            let mask = load_wasm_i32x8(&profile.valid_q_mask[seg]);
            let h_new = (
                v128_and(i32x4_max(old_h.0, v_f.0), mask.0),
                v128_and(i32x4_max(old_h.1, v_f.1), mask.1),
            );
            store_wasm_i32x8(&mut v_h[seg], h_new);
            col_max = (i32x4_max(col_max.0, h_new.0), i32x4_max(col_max.1, h_new.1));

            let nf_open = load_wasm_i32x8(&profile.next_f_open[seg]);
            let nf_ext = load_wasm_i32x8(&profile.next_f_ext[seg]);
            let thresh = (
                i32x4_max(v_zero, i32x4_add(old_h.0, nf_open.0)),
                i32x4_max(v_zero, i32x4_add(old_h.1, nf_open.1)),
            );
            v_f = (
                i32x4_max(v_zero, i32x4_add(v_f.0, nf_ext.0)),
                i32x4_max(v_zero, i32x4_add(v_f.1, nf_ext.1)),
            );
            if !v128_any_true(v128_or(
                i32x4_gt(v_f.0, thresh.0),
                i32x4_gt(v_f.1, thresh.1),
            )) {
                break;
            }
            seg += 1;
            if seg == num_segs {
                seg = 0;
                v_f = shift_left_1_lane_i32_wasm(v_f, 0);
            }
        }
        *v_max = col_max;
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
unsafe fn score_striped_local_sw_i32_wasm_simd128(
    profile: &StripedLocalSwProfileI32,
    target: &[Residue],
    v_h: &mut Vec<SimdVecI32>,
    v_e: &mut Vec<SimdVecI32>,
) -> i32 {
    use core::arch::wasm32::{i32x4_extract_lane, i32x4_max, i32x4_splat};

    let num_segs = profile.num_segs;
    v_h.clear();
    v_h.resize(num_segs, SimdVecI32::ZERO);
    v_e.clear();
    v_e.resize(num_segs, SimdVecI32::ZERO);

    let t_u8 = residue_slice_as_u8(target);
    // SAFETY: `target_feature = "simd128"` is enabled; `v_h` and `v_e` have `num_segs` elements.
    unsafe {
        let v_zero = i32x4_splat(0);
        let mut v_max = (v_zero, v_zero);
        for &aa_u8 in t_u8 {
            let aa = usize::from(aa_u8);
            let sub_row = &profile.sub_vecs[aa * num_segs..(aa + 1) * num_segs];
            eval_striped_local_sw_i32_col_wasm(profile, sub_row, v_h, v_e, &mut v_max);
        }
        let m4 = i32x4_max(v_max.0, v_max.1);
        let m01 = select_max_i32(i32x4_extract_lane::<0>(m4), i32x4_extract_lane::<1>(m4));
        let m23 = select_max_i32(i32x4_extract_lane::<2>(m4), i32x4_extract_lane::<3>(m4));
        select_max_i32(m01, m23).max(0)
    }
}
