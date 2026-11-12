//! Cross-ISA SIMD (`AVX2`, `SSE2`, `NEON`, `wasm32 simd128`) & Scalar Reference Kernels for
//! Bounded 3D Gaussian Volumetric Row Splatting (`pvault_core::simd::gaussian_splat`).
//!
//! Evaluates `contrib = exp(-beta * (r^2 / r_eff^2 - 1))` across contiguous X-axis voxel slices
//! `[0..len)` where `dx[i] = dx0 + i * step` and `r^2 = dx[i]^2 + r2_yz <= cutoff2`, accumulating
//! `density_row[i] += contrib` and updating `(best_contrib_row[i], nearest_atom_row[i])` whenever
//! `contrib > best_contrib_row[i]`.

const LOG2_E: f32 = core::f32::consts::LOG2_E;
const LN2_HI: f32 = 0.693_145_75;
const LN2_LO: f32 = 1.428_606_8e-6;
const ROUND_MAGIC: f32 = 12_582_912.0; // 1.5 * 2^23 (IEEE-754 round-to-nearest-even for |t| < 2^22)
const EXP_MIN_X: f32 = -87.0;
const EXP_MAX_X: f32 = 88.0;
const POLY_C5: f32 = 1.0 / 120.0;
const POLY_C4: f32 = 1.0 / 24.0;
const POLY_C3: f32 = 1.0 / 6.0;
const POLY_C2: f32 = 0.5;
const POLY_C1: f32 = 1.0;

/// Cohesive scanline parameters for splatting a single heavy atom's Gaussian density onto a
/// contiguous X-axis voxel row `[ix0..=ix1]`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct GaussianRowSplatParams {
    /// Signed X offset `(min_x + ix0 * step) - atom_x` at slice index `0`.
    pub dx0: f32,
    /// Uniform voxel pitch `step` in Angstroms (`dx[i] = dx0 + i * step`).
    pub step: f32,
    /// Precomputed `dy^2 + dz^2` squared distance in the YZ plane for this scanline.
    pub r2_yz: f32,
    /// Squared spherical cutoff distance (`(2.15 * r_eff)^2`). Voxels with `r^2 > cutoff2` are skipped.
    pub cutoff2: f32,
    /// Precomputed `beta / (r_eff * r_eff)`.
    pub inv_r_eff2_beta: f32,
    /// Gaussian blobbiness parameter `beta` (`2.25`), so `-u = beta - r^2 * inv_r_eff2_beta`.
    pub beta: f32,
    /// Atom index (`0..M`) stored into `nearest_atom_row[i]` when `contrib > best_contrib_row[i]`.
    pub atom_index: u32,
}

/// Fast IEEE-754 range-reduced degree-5 polynomial approximation of `exp(x)` matching the SIMD
/// vector lanes to `< 3.5e-6` relative error across `[-12.0, +4.0]`.
#[inline]
#[must_use]
pub fn fast_exp_f32_scalar(x_raw: f32) -> f32 {
    let clamped_x = x_raw.clamp(EXP_MIN_X, EXP_MAX_X);
    let magic_sum = (clamped_x * LOG2_E) + ROUND_MAGIC;
    let exp_int = magic_sum - ROUND_MAGIC;
    let rem = (clamped_x - (exp_int * LN2_HI)) - (exp_int * LN2_LO);
    let mut poly = (POLY_C5 * rem) + POLY_C4;
    poly = (poly * rem) + POLY_C3;
    poly = (poly * rem) + POLY_C2;
    poly = (poly * rem) + POLY_C1;
    poly = (poly * rem) + POLY_C1;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "clamped_x is in [-87.0, 88.0], so rounded integer exp_int lies strictly in [-126, 127]"
    )]
    let biased_exp = (exp_int as i32) + 127;
    let pow2n = f32::from_bits(biased_exp.cast_unsigned() << 23);
    poly * pow2n
}

/// Safe scalar reference implementation of bounded 3D Gaussian row splatting.
#[inline]
pub fn splat_gaussian_density_row_scalar(
    params: GaussianRowSplatParams,
    density_row: &mut [f32],
    best_contrib_row: &mut [f32],
    nearest_atom_row: &mut [u32],
) {
    let len = density_row
        .len()
        .min(best_contrib_row.len())
        .min(nearest_atom_row.len());
    for idx in 0..len {
        #[expect(
            clippy::cast_precision_loss,
            reason = "volumetric grid X dimension is bounded (<= 72 voxels), exact in f32"
        )]
        let dx = params.dx0 + (idx as f32) * params.step;
        let r2 = (dx * dx) + params.r2_yz;
        if r2 <= params.cutoff2 {
            let neg_u = params.beta - (r2 * params.inv_r_eff2_beta);
            let contrib = fast_exp_f32_scalar(neg_u);
            density_row[idx] += contrib;
            if contrib > best_contrib_row[idx] {
                best_contrib_row[idx] = contrib;
                nearest_atom_row[idx] = params.atom_index;
            }
        }
    }
}

/// Cross-ISA SIMD bounded 3D Gaussian row splatting (`x86_64 AVX2` 8-wide, `x86_64 SSE2` 4-wide,
/// `aarch64 NEON` 4-wide, `wasm32 simd128` 4-wide, or safe scalar fallback).
#[inline]
pub fn splat_gaussian_density_row(
    params: GaussianRowSplatParams,
    density_row: &mut [f32],
    best_contrib_row: &mut [f32],
    nearest_atom_row: &mut [u32],
) {
    let len = density_row
        .len()
        .min(best_contrib_row.len())
        .min(nearest_atom_row.len());
    if len == 0 || params.r2_yz > params.cutoff2 {
        return;
    }
    let density = &mut density_row[..len];
    let best = &mut best_contrib_row[..len];
    let nearest = &mut nearest_atom_row[..len];

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        splat_gaussian_density_row_avx2(params, density, best, nearest);
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    {
        splat_gaussian_density_row_sse2(params, density, best, nearest);
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        splat_gaussian_density_row_neon(params, density, best, nearest);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        splat_gaussian_density_row_wasm_simd128(params, density, best, nearest);
    }
    #[cfg(not(any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        splat_gaussian_density_row_scalar(params, density, best, nearest);
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
fn splat_gaussian_density_row_avx2(
    params: GaussianRowSplatParams,
    density_row: &mut [f32],
    best_contrib_row: &mut [f32],
    nearest_atom_row: &mut [u32],
) {
    use core::arch::x86_64::{
        __m256i, _CMP_GT_OQ, _CMP_LE_OQ, _mm256_add_epi32, _mm256_add_ps, _mm256_and_ps,
        _mm256_blendv_epi8, _mm256_blendv_ps, _mm256_castps_si256, _mm256_castsi256_ps,
        _mm256_cmp_ps, _mm256_cvttps_epi32, _mm256_loadu_ps, _mm256_loadu_si256, _mm256_max_ps,
        _mm256_min_ps, _mm256_movemask_ps, _mm256_mul_ps, _mm256_set_ps, _mm256_set1_epi32,
        _mm256_set1_ps, _mm256_slli_epi32, _mm256_storeu_ps, _mm256_storeu_si256, _mm256_sub_ps,
    };

    let len = density_row.len();
    let mut idx = 0usize;
    if len >= 8 {
        // SAFETY: `target_feature = "avx2"` guarantees AVX + AVX2 vector instructions.
        // Inside the `while idx + 8 <= len` loop, `density_row`, `best_contrib_row`, and
        // `nearest_atom_row` all have length `len`, so unaligned 32-byte loads/stores at `idx..idx+8`
        // stay strictly in-bounds.
        unsafe {
            let mut dx = _mm256_add_ps(
                _mm256_set1_ps(params.dx0),
                _mm256_mul_ps(
                    _mm256_set_ps(7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0),
                    _mm256_set1_ps(params.step),
                ),
            );
            let step8 = _mm256_set1_ps(params.step * 8.0);
            let r2_yz = _mm256_set1_ps(params.r2_yz);
            let cutoff2 = _mm256_set1_ps(params.cutoff2);
            let inv_r2_beta = _mm256_set1_ps(params.inv_r_eff2_beta);
            let beta = _mm256_set1_ps(params.beta);
            let atom_vec = _mm256_set1_epi32(params.atom_index.cast_signed());

            let v_min_x = _mm256_set1_ps(EXP_MIN_X);
            let v_max_x = _mm256_set1_ps(EXP_MAX_X);
            let v_log2e = _mm256_set1_ps(LOG2_E);
            let v_magic = _mm256_set1_ps(ROUND_MAGIC);
            let v_ln2_hi = _mm256_set1_ps(LN2_HI);
            let v_ln2_lo = _mm256_set1_ps(LN2_LO);
            let v_c5 = _mm256_set1_ps(POLY_C5);
            let v_c4 = _mm256_set1_ps(POLY_C4);
            let v_c3 = _mm256_set1_ps(POLY_C3);
            let v_c2 = _mm256_set1_ps(POLY_C2);
            let v_c1 = _mm256_set1_ps(POLY_C1);
            let v_bias = _mm256_set1_epi32(127);

            let d_ptr = density_row.as_mut_ptr();
            let b_ptr = best_contrib_row.as_mut_ptr();
            let n_ptr = nearest_atom_row.as_mut_ptr();

            while idx + 8 <= len {
                let r2 = _mm256_add_ps(_mm256_mul_ps(dx, dx), r2_yz);
                let in_mask = _mm256_cmp_ps::<_CMP_LE_OQ>(r2, cutoff2);
                if _mm256_movemask_ps(in_mask) != 0 {
                    let neg_u = _mm256_sub_ps(beta, _mm256_mul_ps(r2, inv_r2_beta));
                    let clamped_x = _mm256_min_ps(_mm256_max_ps(neg_u, v_min_x), v_max_x);
                    let magic_sum = _mm256_add_ps(_mm256_mul_ps(clamped_x, v_log2e), v_magic);
                    let exp_int = _mm256_sub_ps(magic_sum, v_magic);
                    let rem = _mm256_sub_ps(
                        _mm256_sub_ps(clamped_x, _mm256_mul_ps(exp_int, v_ln2_hi)),
                        _mm256_mul_ps(exp_int, v_ln2_lo),
                    );
                    let mut poly = _mm256_add_ps(_mm256_mul_ps(v_c5, rem), v_c4);
                    poly = _mm256_add_ps(_mm256_mul_ps(poly, rem), v_c3);
                    poly = _mm256_add_ps(_mm256_mul_ps(poly, rem), v_c2);
                    poly = _mm256_add_ps(_mm256_mul_ps(poly, rem), v_c1);
                    poly = _mm256_add_ps(_mm256_mul_ps(poly, rem), v_c1);

                    let biased_exp = _mm256_add_epi32(_mm256_cvttps_epi32(exp_int), v_bias);
                    let pow2n = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(biased_exp));
                    let contrib = _mm256_and_ps(_mm256_mul_ps(poly, pow2n), in_mask);

                    let cur_d = _mm256_loadu_ps(d_ptr.add(idx));
                    _mm256_storeu_ps(d_ptr.add(idx), _mm256_add_ps(cur_d, contrib));

                    let cur_b = _mm256_loadu_ps(b_ptr.add(idx));
                    let better = _mm256_cmp_ps::<_CMP_GT_OQ>(contrib, cur_b);
                    if _mm256_movemask_ps(better) != 0 {
                        _mm256_storeu_ps(b_ptr.add(idx), _mm256_blendv_ps(cur_b, contrib, better));
                        #[expect(
                            clippy::cast_ptr_alignment,
                            reason = "_mm256_loadu_si256 and _mm256_storeu_si256 support arbitrary unaligned addresses"
                        )]
                        let n_vec_ptr = n_ptr.add(idx).cast::<__m256i>();
                        let cur_n = _mm256_loadu_si256(n_vec_ptr);
                        let next_n =
                            _mm256_blendv_epi8(cur_n, atom_vec, _mm256_castps_si256(better));
                        _mm256_storeu_si256(n_vec_ptr, next_n);
                    }
                }
                dx = _mm256_add_ps(dx, step8);
                idx += 8;
            }
        }
    }

    if idx < len {
        #[expect(
            clippy::cast_precision_loss,
            reason = "volumetric grid X dimension is bounded (<= 72 voxels), exact in f32"
        )]
        let tail_dx0 = params.dx0 + (idx as f32) * params.step;
        let tail_params = GaussianRowSplatParams {
            dx0: tail_dx0,
            ..params
        };
        splat_gaussian_density_row_scalar(
            tail_params,
            &mut density_row[idx..],
            &mut best_contrib_row[idx..],
            &mut nearest_atom_row[idx..],
        );
    }
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[inline]
fn splat_gaussian_density_row_sse2(
    params: GaussianRowSplatParams,
    density_row: &mut [f32],
    best_contrib_row: &mut [f32],
    nearest_atom_row: &mut [u32],
) {
    use core::arch::x86_64::{
        __m128i, _mm_add_epi32, _mm_add_ps, _mm_and_ps, _mm_and_si128, _mm_andnot_ps,
        _mm_andnot_si128, _mm_castps_si128, _mm_castsi128_ps, _mm_cmpeq_epi32, _mm_cmplt_ps,
        _mm_cvttps_epi32, _mm_loadu_ps, _mm_loadu_si128, _mm_max_ps, _mm_min_ps, _mm_movemask_ps,
        _mm_mul_ps, _mm_or_ps, _mm_or_si128, _mm_set_ps, _mm_set1_epi32, _mm_set1_ps,
        _mm_slli_epi32, _mm_storeu_ps, _mm_storeu_si128, _mm_sub_ps, _mm_xor_si128,
    };

    let len = density_row.len();
    let mut idx = 0usize;
    if len >= 4 {
        // SAFETY: `SSE2` is guaranteed enabled on all `x86_64` targets. Inside `while idx + 4 <= len`,
        // all unaligned 16-byte loads/stores access `idx..idx+4`, strictly within slice bounds `0..len`.
        unsafe {
            let mut dx = _mm_add_ps(
                _mm_set1_ps(params.dx0),
                _mm_mul_ps(_mm_set_ps(3.0, 2.0, 1.0, 0.0), _mm_set1_ps(params.step)),
            );
            let step4 = _mm_set1_ps(params.step * 4.0);
            let r2_yz = _mm_set1_ps(params.r2_yz);
            let cutoff2 = _mm_set1_ps(params.cutoff2);
            let inv_r2_beta = _mm_set1_ps(params.inv_r_eff2_beta);
            let beta = _mm_set1_ps(params.beta);
            let atom_vec = _mm_set1_epi32(params.atom_index.cast_signed());
            let all_ones = _mm_cmpeq_epi32(atom_vec, atom_vec);

            let v_min_x = _mm_set1_ps(EXP_MIN_X);
            let v_max_x = _mm_set1_ps(EXP_MAX_X);
            let v_log2e = _mm_set1_ps(LOG2_E);
            let v_magic = _mm_set1_ps(ROUND_MAGIC);
            let v_ln2_hi = _mm_set1_ps(LN2_HI);
            let v_ln2_lo = _mm_set1_ps(LN2_LO);
            let v_c5 = _mm_set1_ps(POLY_C5);
            let v_c4 = _mm_set1_ps(POLY_C4);
            let v_c3 = _mm_set1_ps(POLY_C3);
            let v_c2 = _mm_set1_ps(POLY_C2);
            let v_c1 = _mm_set1_ps(POLY_C1);
            let v_bias = _mm_set1_epi32(127);

            let d_ptr = density_row.as_mut_ptr();
            let b_ptr = best_contrib_row.as_mut_ptr();
            let n_ptr = nearest_atom_row.as_mut_ptr();

            while idx + 4 <= len {
                let r2 = _mm_add_ps(_mm_mul_ps(dx, dx), r2_yz);
                let gt_cut = _mm_cmplt_ps(cutoff2, r2);
                let in_mask = _mm_castsi128_ps(_mm_xor_si128(_mm_castps_si128(gt_cut), all_ones));
                if _mm_movemask_ps(in_mask) != 0 {
                    let neg_u = _mm_sub_ps(beta, _mm_mul_ps(r2, inv_r2_beta));
                    let clamped_x = _mm_min_ps(_mm_max_ps(neg_u, v_min_x), v_max_x);
                    let magic_sum = _mm_add_ps(_mm_mul_ps(clamped_x, v_log2e), v_magic);
                    let exp_int = _mm_sub_ps(magic_sum, v_magic);
                    let rem = _mm_sub_ps(
                        _mm_sub_ps(clamped_x, _mm_mul_ps(exp_int, v_ln2_hi)),
                        _mm_mul_ps(exp_int, v_ln2_lo),
                    );
                    let mut poly = _mm_add_ps(_mm_mul_ps(v_c5, rem), v_c4);
                    poly = _mm_add_ps(_mm_mul_ps(poly, rem), v_c3);
                    poly = _mm_add_ps(_mm_mul_ps(poly, rem), v_c2);
                    poly = _mm_add_ps(_mm_mul_ps(poly, rem), v_c1);
                    poly = _mm_add_ps(_mm_mul_ps(poly, rem), v_c1);

                    let biased_exp = _mm_add_epi32(_mm_cvttps_epi32(exp_int), v_bias);
                    let pow2n = _mm_castsi128_ps(_mm_slli_epi32::<23>(biased_exp));
                    let contrib = _mm_and_ps(_mm_mul_ps(poly, pow2n), in_mask);

                    let cur_d = _mm_loadu_ps(d_ptr.add(idx));
                    _mm_storeu_ps(d_ptr.add(idx), _mm_add_ps(cur_d, contrib));

                    let cur_b = _mm_loadu_ps(b_ptr.add(idx));
                    let better = _mm_cmplt_ps(cur_b, contrib);
                    if _mm_movemask_ps(better) != 0 {
                        let next_b =
                            _mm_or_ps(_mm_and_ps(better, contrib), _mm_andnot_ps(better, cur_b));
                        _mm_storeu_ps(b_ptr.add(idx), next_b);
                        #[expect(
                            clippy::cast_ptr_alignment,
                            reason = "_mm_loadu_si128 and _mm_storeu_si128 support arbitrary unaligned addresses"
                        )]
                        let n_vec_ptr = n_ptr.add(idx).cast::<__m128i>();
                        let cur_n = _mm_loadu_si128(n_vec_ptr);
                        let bm = _mm_castps_si128(better);
                        let next_n =
                            _mm_or_si128(_mm_and_si128(bm, atom_vec), _mm_andnot_si128(bm, cur_n));
                        _mm_storeu_si128(n_vec_ptr, next_n);
                    }
                }
                dx = _mm_add_ps(dx, step4);
                idx += 4;
            }
        }
    }

    if idx < len {
        #[expect(
            clippy::cast_precision_loss,
            reason = "volumetric grid X dimension is bounded (<= 72 voxels), exact in f32"
        )]
        let tail_dx0 = params.dx0 + (idx as f32) * params.step;
        splat_gaussian_density_row_scalar(
            GaussianRowSplatParams {
                dx0: tail_dx0,
                ..params
            },
            &mut density_row[idx..],
            &mut best_contrib_row[idx..],
            &mut nearest_atom_row[idx..],
        );
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
fn splat_gaussian_density_row_neon(
    params: GaussianRowSplatParams,
    density_row: &mut [f32],
    best_contrib_row: &mut [f32],
    nearest_atom_row: &mut [u32],
) {
    use core::arch::aarch64::{
        vaddq_f32, vaddq_s32, vandq_u32, vbslq_f32, vbslq_u32, vcgtq_f32, vcleq_f32, vcvtq_s32_f32,
        vdupq_n_f32, vdupq_n_s32, vdupq_n_u32, vld1q_f32, vld1q_u32, vmaxq_f32, vmaxvq_u32,
        vminq_f32, vmulq_f32, vreinterpretq_f32_s32, vreinterpretq_f32_u32, vreinterpretq_u32_f32,
        vshlq_n_s32, vst1q_f32, vst1q_u32, vsubq_f32,
    };

    let len = density_row.len();
    let mut idx = 0usize;
    if len >= 4 {
        let lanes: [f32; 4] = [0.0, 1.0, 2.0, 3.0];
        // SAFETY: `neon` is enabled on `aarch64`, and all `vld1q_*` / `vst1q_*` calls inside
        // `while idx + 4 <= len` access offsets `idx..idx+4` strictly within `0..len`.
        unsafe {
            let mut dx = vaddq_f32(
                vdupq_n_f32(params.dx0),
                vmulq_f32(vld1q_f32(lanes.as_ptr()), vdupq_n_f32(params.step)),
            );
            let step4 = vdupq_n_f32(params.step * 4.0);
            let r2_yz = vdupq_n_f32(params.r2_yz);
            let cutoff2 = vdupq_n_f32(params.cutoff2);
            let inv_r2_beta = vdupq_n_f32(params.inv_r_eff2_beta);
            let beta = vdupq_n_f32(params.beta);
            let atom_vec = vdupq_n_u32(params.atom_index);

            let v_min_x = vdupq_n_f32(EXP_MIN_X);
            let v_max_x = vdupq_n_f32(EXP_MAX_X);
            let v_log2e = vdupq_n_f32(LOG2_E);
            let v_magic = vdupq_n_f32(ROUND_MAGIC);
            let v_ln2_hi = vdupq_n_f32(LN2_HI);
            let v_ln2_lo = vdupq_n_f32(LN2_LO);
            let v_c5 = vdupq_n_f32(POLY_C5);
            let v_c4 = vdupq_n_f32(POLY_C4);
            let v_c3 = vdupq_n_f32(POLY_C3);
            let v_c2 = vdupq_n_f32(POLY_C2);
            let v_c1 = vdupq_n_f32(POLY_C1);
            let v_bias = vdupq_n_s32(127);

            let d_ptr = density_row.as_mut_ptr();
            let b_ptr = best_contrib_row.as_mut_ptr();
            let n_ptr = nearest_atom_row.as_mut_ptr();

            while idx + 4 <= len {
                let r2 = vaddq_f32(vmulq_f32(dx, dx), r2_yz);
                let in_mask = vcleq_f32(r2, cutoff2);
                if vmaxvq_u32(in_mask) != 0 {
                    let neg_u = vsubq_f32(beta, vmulq_f32(r2, inv_r2_beta));
                    let clamped_x = vminq_f32(vmaxq_f32(neg_u, v_min_x), v_max_x);
                    let magic_sum = vaddq_f32(vmulq_f32(clamped_x, v_log2e), v_magic);
                    let exp_int = vsubq_f32(magic_sum, v_magic);
                    let rem = vsubq_f32(
                        vsubq_f32(clamped_x, vmulq_f32(exp_int, v_ln2_hi)),
                        vmulq_f32(exp_int, v_ln2_lo),
                    );
                    let mut poly = vaddq_f32(vmulq_f32(v_c5, rem), v_c4);
                    poly = vaddq_f32(vmulq_f32(poly, rem), v_c3);
                    poly = vaddq_f32(vmulq_f32(poly, rem), v_c2);
                    poly = vaddq_f32(vmulq_f32(poly, rem), v_c1);
                    poly = vaddq_f32(vmulq_f32(poly, rem), v_c1);

                    let biased_exp = vaddq_s32(vcvtq_s32_f32(exp_int), v_bias);
                    let pow2n = vreinterpretq_f32_s32(vshlq_n_s32::<23>(biased_exp));
                    let raw_contrib = vmulq_f32(poly, pow2n);
                    let contrib = vreinterpretq_f32_u32(vandq_u32(
                        vreinterpretq_u32_f32(raw_contrib),
                        in_mask,
                    ));

                    let cur_d = vld1q_f32(d_ptr.add(idx));
                    vst1q_f32(d_ptr.add(idx), vaddq_f32(cur_d, contrib));

                    let cur_b = vld1q_f32(b_ptr.add(idx));
                    let better = vcgtq_f32(contrib, cur_b);
                    if vmaxvq_u32(better) != 0 {
                        vst1q_f32(b_ptr.add(idx), vbslq_f32(better, contrib, cur_b));
                        let cur_n = vld1q_u32(n_ptr.add(idx));
                        vst1q_u32(n_ptr.add(idx), vbslq_u32(better, atom_vec, cur_n));
                    }
                }
                dx = vaddq_f32(dx, step4);
                idx += 4;
            }
        }
    }

    if idx < len {
        #[expect(
            clippy::cast_precision_loss,
            reason = "volumetric grid X dimension is bounded (<= 72 voxels), exact in f32"
        )]
        let tail_dx0 = params.dx0 + (idx as f32) * params.step;
        splat_gaussian_density_row_scalar(
            GaussianRowSplatParams {
                dx0: tail_dx0,
                ..params
            },
            &mut density_row[idx..],
            &mut best_contrib_row[idx..],
            &mut nearest_atom_row[idx..],
        );
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "v128_load and v128_store support arbitrary unaligned byte addresses in WebAssembly SIMD128"
)]
fn splat_gaussian_density_row_wasm_simd128(
    params: GaussianRowSplatParams,
    density_row: &mut [f32],
    best_contrib_row: &mut [f32],
    nearest_atom_row: &mut [u32],
) {
    use core::arch::wasm32::{
        f32x4, f32x4_add, f32x4_gt, f32x4_le, f32x4_max, f32x4_min, f32x4_mul, f32x4_splat,
        f32x4_sub, i32x4_add, i32x4_shl, i32x4_splat, i32x4_trunc_sat_f32x4, u32x4_splat, v128,
        v128_and, v128_any_true, v128_bitselect, v128_load, v128_store,
    };

    let len = density_row.len();
    let mut idx = 0usize;
    if len >= 4 {
        let mut dx = f32x4_add(
            f32x4_splat(params.dx0),
            f32x4_mul(f32x4(0.0, 1.0, 2.0, 3.0), f32x4_splat(params.step)),
        );
        let step4 = f32x4_splat(params.step * 4.0);
        let r2_yz = f32x4_splat(params.r2_yz);
        let cutoff2 = f32x4_splat(params.cutoff2);
        let inv_r2_beta = f32x4_splat(params.inv_r_eff2_beta);
        let beta = f32x4_splat(params.beta);
        let atom_vec = u32x4_splat(params.atom_index);

        let v_min_x = f32x4_splat(EXP_MIN_X);
        let v_max_x = f32x4_splat(EXP_MAX_X);
        let v_log2e = f32x4_splat(LOG2_E);
        let v_magic = f32x4_splat(ROUND_MAGIC);
        let v_ln2_hi = f32x4_splat(LN2_HI);
        let v_ln2_lo = f32x4_splat(LN2_LO);
        let v_c5 = f32x4_splat(POLY_C5);
        let v_c4 = f32x4_splat(POLY_C4);
        let v_c3 = f32x4_splat(POLY_C3);
        let v_c2 = f32x4_splat(POLY_C2);
        let v_c1 = f32x4_splat(POLY_C1);
        let v_bias = i32x4_splat(127);

        let d_ptr = density_row.as_mut_ptr();
        let b_ptr = best_contrib_row.as_mut_ptr();
        let n_ptr = nearest_atom_row.as_mut_ptr();

        while idx + 4 <= len {
            let r2 = f32x4_add(f32x4_mul(dx, dx), r2_yz);
            let in_mask = f32x4_le(r2, cutoff2);
            if v128_any_true(in_mask) {
                let neg_u = f32x4_sub(beta, f32x4_mul(r2, inv_r2_beta));
                let clamped_x = f32x4_min(f32x4_max(neg_u, v_min_x), v_max_x);
                let magic_sum = f32x4_add(f32x4_mul(clamped_x, v_log2e), v_magic);
                let exp_int = f32x4_sub(magic_sum, v_magic);
                let rem = f32x4_sub(
                    f32x4_sub(clamped_x, f32x4_mul(exp_int, v_ln2_hi)),
                    f32x4_mul(exp_int, v_ln2_lo),
                );
                let mut poly = f32x4_add(f32x4_mul(v_c5, rem), v_c4);
                poly = f32x4_add(f32x4_mul(poly, rem), v_c3);
                poly = f32x4_add(f32x4_mul(poly, rem), v_c2);
                poly = f32x4_add(f32x4_mul(poly, rem), v_c1);
                poly = f32x4_add(f32x4_mul(poly, rem), v_c1);

                let biased_exp = i32x4_add(i32x4_trunc_sat_f32x4(exp_int), v_bias);
                let pow2n = i32x4_shl(biased_exp, 23);
                let contrib = v128_and(f32x4_mul(poly, pow2n), in_mask);

                // SAFETY: `idx + 4 <= len` guarantees 16 initialized bytes at `idx..idx+4` across all
                // three slices; `v128_load` / `v128_store` accept unaligned addresses.
                unsafe {
                    let d_v = d_ptr.add(idx).cast::<v128>();
                    let cur_d = v128_load(d_v);
                    v128_store(d_v, f32x4_add(cur_d, contrib));

                    let b_v = b_ptr.add(idx).cast::<v128>();
                    let cur_b = v128_load(b_v);
                    let better = f32x4_gt(contrib, cur_b);
                    if v128_any_true(better) {
                        v128_store(b_v, v128_bitselect(contrib, cur_b, better));
                        let n_v = n_ptr.add(idx).cast::<v128>();
                        let cur_n = v128_load(n_v);
                        v128_store(n_v, v128_bitselect(atom_vec, cur_n, better));
                    }
                }
            }
            dx = f32x4_add(dx, step4);
            idx += 4;
        }
    }

    if idx < len {
        #[expect(
            clippy::cast_precision_loss,
            reason = "volumetric grid X dimension is bounded (<= 72 voxels), exact in f32"
        )]
        let tail_dx0 = params.dx0 + (idx as f32) * params.step;
        splat_gaussian_density_row_scalar(
            GaussianRowSplatParams {
                dx0: tail_dx0,
                ..params
            },
            &mut density_row[idx..],
            &mut best_contrib_row[idx..],
            &mut nearest_atom_row[idx..],
        );
    }
}
