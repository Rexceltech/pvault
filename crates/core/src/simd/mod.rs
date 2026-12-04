//! Narrowly-Scoped Cross-ISA SIMD (`AVX2`, `NEON`, `wasm32 simd128`) & 64-Bit SWAR Hot-Path Kernels (`pvault_core::simd`).
//!
//! This module is the **only** module in `pvault_core` permitted to use `unsafe` code
//! (`#![expect(unsafe_code)]`), guarded by `#![deny(clippy::undocumented_unsafe_blocks)]` and
//! verified for bit-exact equivalence against safe scalar/SWAR reference routines via `proptest`
//! and boundary unit tests.

#![expect(
    unsafe_code,
    reason = "Cross-ISA SIMD (x86_64 AVX2/SSE2, aarch64 NEON, wasm32 simd128) and SWAR 8-residue bit-unpacking kernels require narrowly-scoped unsafe intrinsics verified against scalar references"
)]
#![deny(clippy::undocumented_unsafe_blocks)]

use crate::packed::{unpack_3di_at, unpack_residue_at};
use crate::types::{CentroidCol0, ModelAtomIdx0, RawSeqBiophys, Residue, State3Di};
use core::ops::ControlFlow;

/// Scalar reference implementation for computing the maximum `u16` across a 64-bin `DiagonalHistogram`.
#[inline]
#[must_use]
pub const fn max_u16_64_scalar(bins: &[u16; 64]) -> u16 {
    let mut m = 0u16;
    let mut i = 0usize;
    while i < 64 {
        let v = bins[i];
        if v > m {
            m = v;
        }
        i += 1;
    }
    m
}

/// Computes the maximum `u16` across a 64-bin (`128-byte`) histogram using `x86_64` `AVX2`
/// (`_mm256_max_epu16`, or `SSE4.1` `_mm_max_epu16` / `SSE2` fallback), `aarch64` `NEON`
/// (`vmaxq_u16` + `vmaxvq_u16`), `wasm32` `simd128` (`u16x8_max`), or `max_u16_64_scalar`.
#[inline]
#[must_use]
pub fn max_u16_64(bins: &[u16; 64]) -> u16 {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        max_u16_64_avx2(bins)
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    {
        max_u16_64_sse2(bins)
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        max_u16_64_neon(bins)
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        max_u16_64_wasm_simd128(bins)
    }
    #[cfg(not(any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        max_u16_64_scalar(bins)
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
#[must_use]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "_mm256_loadu_si256 is an unaligned AVX2 load instruction; DiagonalHistogram is also #[repr(C, align(64))]"
)]
pub(super) fn max_u16_64_avx2(bins: &[u16; 64]) -> u16 {
    use core::arch::x86_64::{
        __m256i, _mm_cvtsi128_si32, _mm_max_epu16, _mm_srli_si128, _mm256_castsi256_si128,
        _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_max_epu16,
    };

    let base = bins.as_ptr().cast::<__m256i>();
    // SAFETY: `bins` is a valid reference to `[u16; 64]` (`128` contiguous initialized bytes,
    // i.e., exactly 4 `__m256i` 32-byte vectors), and `target_feature = "avx2"` is enabled at compile time.
    // `_mm256_loadu_si256` supports arbitrary byte alignment and reads offsets `0..4` (`0..128` bytes).
    unsafe {
        let v0 = _mm256_loadu_si256(base);
        let v1 = _mm256_loadu_si256(base.add(1));
        let v2 = _mm256_loadu_si256(base.add(2));
        let v3 = _mm256_loadu_si256(base.add(3));

        let m01 = _mm256_max_epu16(v0, v1);
        let m23 = _mm256_max_epu16(v2, v3);
        let m256 = _mm256_max_epu16(m01, m23);

        let lo = _mm256_castsi256_si128(m256);
        let hi = _mm256_extracti128_si256::<1>(m256);
        let mut m128 = _mm_max_epu16(lo, hi);
        m128 = _mm_max_epu16(m128, _mm_srli_si128(m128, 8));
        m128 = _mm_max_epu16(m128, _mm_srli_si128(m128, 4));
        m128 = _mm_max_epu16(m128, _mm_srli_si128(m128, 2));
        (_mm_cvtsi128_si32(m128).cast_unsigned() & 0xFFFF) as u16
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
#[must_use]
pub(super) fn max_u16_64_neon(bins: &[u16; 64]) -> u16 {
    use core::arch::aarch64::{vld1q_u16, vmaxq_u16, vmaxvq_u16};

    let base = bins.as_ptr();
    // SAFETY: `bins` is a valid reference to `[u16; 64]` (`128` initialized bytes = 8 `uint16x8_t` vectors)
    // and `neon` is enabled on `aarch64`. `vld1q_u16` reads 8 `u16` lanes per call within `0..64`.
    unsafe {
        let v0 = vld1q_u16(base);
        let v1 = vld1q_u16(base.add(8));
        let v2 = vld1q_u16(base.add(16));
        let v3 = vld1q_u16(base.add(24));
        let v4 = vld1q_u16(base.add(32));
        let v5 = vld1q_u16(base.add(40));
        let v6 = vld1q_u16(base.add(48));
        let v7 = vld1q_u16(base.add(56));

        let m01 = vmaxq_u16(v0, v1);
        let m23 = vmaxq_u16(v2, v3);
        let m45 = vmaxq_u16(v4, v5);
        let m67 = vmaxq_u16(v6, v7);
        let m = vmaxq_u16(vmaxq_u16(m01, m23), vmaxq_u16(m45, m67));
        vmaxvq_u16(m)
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
#[must_use]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "v128_load supports arbitrary unaligned byte addresses; DiagonalHistogram is also #[repr(C, align(64))]"
)]
pub(super) fn max_u16_64_wasm_simd128(bins: &[u16; 64]) -> u16 {
    use core::arch::wasm32::{u16x8_extract_lane, u16x8_max, v128, v128_load};

    let base = bins.as_ptr().cast::<v128>();
    // SAFETY: `bins` is a valid reference to `[u16; 64]` (`128` contiguous initialized bytes,
    // i.e., exactly 8 `v128` 16-byte SIMD vectors). `v128_load` supports arbitrary byte alignment
    // and reads offsets `0..8` (`0..128` bytes), which are strictly within `bins`.
    let m8 = unsafe {
        let v01 = u16x8_max(v128_load(base), v128_load(base.add(1)));
        let v23 = u16x8_max(v128_load(base.add(2)), v128_load(base.add(3)));
        let v45 = u16x8_max(v128_load(base.add(4)), v128_load(base.add(5)));
        let v67 = u16x8_max(v128_load(base.add(6)), v128_load(base.add(7)));
        u16x8_max(u16x8_max(v01, v23), u16x8_max(v45, v67))
    };

    let l0 = u16x8_extract_lane::<0>(m8);
    let l1 = u16x8_extract_lane::<1>(m8);
    let l2 = u16x8_extract_lane::<2>(m8);
    let l3 = u16x8_extract_lane::<3>(m8);
    let l4 = u16x8_extract_lane::<4>(m8);
    let l5 = u16x8_extract_lane::<5>(m8);
    let l6 = u16x8_extract_lane::<6>(m8);
    let l7 = u16x8_extract_lane::<7>(m8);
    l0.max(l1).max(l2.max(l3)).max(l4.max(l5).max(l6.max(l7)))
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[inline]
#[must_use]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "_mm_loadu_si128 is an unaligned SSE2 load instruction; DiagonalHistogram is also #[repr(C, align(64))]"
)]
pub(super) fn max_u16_64_sse2(bins: &[u16; 64]) -> u16 {
    use core::arch::x86_64::{
        __m128i, _mm_add_epi16, _mm_cvtsi128_si32, _mm_loadu_si128, _mm_srli_si128, _mm_subs_epu16,
    };

    #[inline]
    fn max_epu16_sse2(a: __m128i, b: __m128i) -> __m128i {
        // SAFETY: `SSE2` is guaranteed enabled on all `x86_64` targets; `a + saturating_sub_u16(b, a)`
        // computes exact lane-wise `max(a, b)` across all unsigned `u16` (`0..=65535`).
        unsafe { _mm_add_epi16(a, _mm_subs_epu16(b, a)) }
    }

    let base = bins.as_ptr().cast::<__m128i>();
    // SAFETY: `bins` is a valid reference to `[u16; 64]` (`128` contiguous initialized bytes,
    // i.e., exactly 8 `__m128i` 16-byte vectors). `_mm_loadu_si128` does not require alignment
    // and reads offsets `0..8` (`0..128` bytes), which are strictly within `bins`.
    let (v0, v1, v2, v3, v4, v5, v6, v7) = unsafe {
        (
            _mm_loadu_si128(base),
            _mm_loadu_si128(base.add(1)),
            _mm_loadu_si128(base.add(2)),
            _mm_loadu_si128(base.add(3)),
            _mm_loadu_si128(base.add(4)),
            _mm_loadu_si128(base.add(5)),
            _mm_loadu_si128(base.add(6)),
            _mm_loadu_si128(base.add(7)),
        )
    };

    let m01 = max_epu16_sse2(v0, v1);
    let m23 = max_epu16_sse2(v2, v3);
    let m45 = max_epu16_sse2(v4, v5);
    let m67 = max_epu16_sse2(v6, v7);
    let mut m128 = max_epu16_sse2(max_epu16_sse2(m01, m23), max_epu16_sse2(m45, m67));
    // SAFETY: `SSE2` vector shifts and lane extraction are guaranteed enabled on all `x86_64` targets.
    unsafe {
        m128 = max_epu16_sse2(m128, _mm_srli_si128(m128, 8));
        m128 = max_epu16_sse2(m128, _mm_srli_si128(m128, 4));
        m128 = max_epu16_sse2(m128, _mm_srli_si128(m128, 2));
        (_mm_cvtsi128_si32(m128).cast_unsigned() & 0xFFFF) as u16
    }
}

pub(crate) mod bitmask_counter;
pub mod blis_gemm;
pub mod ekeberg;
pub mod gaussian_splat;
pub mod sha256_hw;
pub mod soa_mask64;
pub mod stockholm_gap;
pub mod striped_dp;
pub mod swar_pack;
pub mod teddy;
pub mod trace_dp;

pub use self::blis_gemm::*;
pub use self::ekeberg::*;
pub use self::gaussian_splat::*;
pub use self::sha256_hw::*;
pub use self::soa_mask64::*;
pub use self::stockholm_gap::*;
pub use self::striped_dp::*;
pub(crate) use self::swar_pack::{
    MASK_60BIT_12LANES, decode_8_residues_swar, decode_8_state3di_swar,
    packed_8x_5bit_all_below_26, packed_8x_5bit_has_lane_eq, packed_8x_5bit_has_pair_eq,
    packed_8x_5bit_lane_eq_mask, packed_8x_5bit_pair_eq_mask, packed_12x_5bit_has_lane_eq,
    packed_12x_5bit_has_pair_eq, packed_12x_5bit_lane_eq_mask, packed_12x_5bit_pair_eq_mask,
    state3di_slice_as_u8, unpack_5bit_to_u8, unpack_packed_window_fixed64, visit_packed_3di_5bit,
    visit_packed_residue_blocks_5bit,
};
pub use self::swar_pack::{
    extend_residues_ascii_lower, extend_residues_ascii_upper, residue_slice_as_u8,
    unpack_packed_residue_window_5bit, visit_packed_residues_5bit,
};
pub use self::teddy::*;
pub use self::trace_dp::*;

#[cfg(test)]
mod proptest_kernels;
#[cfg(test)]
mod tests;
