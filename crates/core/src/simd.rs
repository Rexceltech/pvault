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
use crate::types::{CentroidPos, RawSeqBiophys, Residue, State3Di};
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
fn max_u16_64_avx2(bins: &[u16; 64]) -> u16 {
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
fn max_u16_64_neon(bins: &[u16; 64]) -> u16 {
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
fn max_u16_64_wasm_simd128(bins: &[u16; 64]) -> u16 {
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
fn max_u16_64_sse2(bins: &[u16; 64]) -> u16 {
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

const LANE_LSB_5BIT: u64 = 0x0000_0008_4210_8421;
const LANE_MSB_5BIT: u64 = 0x0000_0084_2108_4210;
const LANE_LOW4_5BIT: u64 = 0x0000_007B_DEF7_BDEF;

const LANE12_LSB_5BIT: u64 = 0x0084_2108_4210_8421;
const LANE12_MSB_5BIT: u64 = 0x0842_1084_2108_4210;
const LANE12_LOW4_5BIT: u64 = 0x07BD_EF7B_DEF7_BDEF;
/// 60-bit mask covering 12 packed 5-bit residue lanes (`12 * 5 = 60` bits) inside a `u64`.
pub const MASK_60BIT_12LANES: u64 = 0x0FFF_FFFF_FFFF_FFFF;

/// Checks in parallel directly on a packed 40-bit (8 x 5-bit lane) word `w` whether all 8 lanes
/// hold valid `Residue` discriminants (`< 26`) without butterfly unpacking.
///
/// A 5-bit code is `>= 26` (`11010_2 ..= 11111_2`) if and only if bit 4 (`16`) and bit 3 (`8`)
/// are both `1`, and at least one of bit 2 (`4`) or bit 1 (`2`) is `1`.
#[inline]
#[must_use]
pub const fn packed_8x_5bit_all_below_26(w: u64) -> bool {
    ((w & (w << 1) & ((w << 2) | (w << 3))) & LANE_MSB_5BIT) == 0
}

/// Checks in parallel directly on a packed 40-bit (8 x 5-bit lane) word `w` whether any of the 8
/// 5-bit lanes equals `code` (`0..32`) without butterfly unpacking.
#[inline]
#[must_use]
pub const fn packed_8x_5bit_has_lane_eq(w: u64, code: u8) -> bool {
    let x = w ^ (code as u64).wrapping_mul(LANE_LSB_5BIT);
    (x.wrapping_sub(LANE_LSB_5BIT) & !x & LANE_MSB_5BIT) != 0
}

/// Computes an exact 8-lane bitmask on a packed 40-bit (8 x 5-bit lane) word `w` where bit
/// `5 * k + 4` (`k in 0..8`) is `1` if and only if the `k`-th 5-bit lane equals `code` (`0..32`),
/// with zero cross-lane borrow.
#[inline]
#[must_use]
pub const fn packed_8x_5bit_lane_eq_mask(w: u64, code: u8) -> u64 {
    let x = w ^ (code as u64).wrapping_mul(LANE_LSB_5BIT);
    !(x | ((x & LANE_LOW4_5BIT).wrapping_add(LANE_LOW4_5BIT))) & LANE_MSB_5BIT
}

/// Checks in parallel across 8 5-bit lanes whether ANY lane `k in 0..8` simultaneously satisfies
/// `lane_k(w_lead) == lead_code` AND `lane_k(w_trail) == trail_code` without unpacking.
#[inline]
#[must_use]
pub const fn packed_8x_5bit_has_pair_eq(
    w_lead: u64,
    lead_code: u8,
    w_trail: u64,
    trail_code: u8,
) -> bool {
    let x = (w_lead ^ (lead_code as u64).wrapping_mul(LANE_LSB_5BIT))
        | (w_trail ^ (trail_code as u64).wrapping_mul(LANE_LSB_5BIT));
    (x.wrapping_sub(LANE_LSB_5BIT) & !x & LANE_MSB_5BIT) != 0
}

/// Computes an exact 8-lane bitmask where bit `5 * k + 4` (`k in 0..8`) is `1` if and only if
/// `lane_k(w_lead) == lead_code` AND `lane_k(w_trail) == trail_code`, with zero cross-lane borrow.
#[inline]
#[must_use]
pub const fn packed_8x_5bit_pair_eq_mask(
    w_lead: u64,
    lead_code: u8,
    w_trail: u64,
    trail_code: u8,
) -> u64 {
    let x = (w_lead ^ (lead_code as u64).wrapping_mul(LANE_LSB_5BIT))
        | (w_trail ^ (trail_code as u64).wrapping_mul(LANE_LSB_5BIT));
    !(x | ((x & LANE_LOW4_5BIT).wrapping_add(LANE_LOW4_5BIT))) & LANE_MSB_5BIT
}

/// Checks in parallel directly on a packed 60-bit (`12 x 5-bit` lane) word `w60` whether any of
/// the 12 5-bit lanes equals `code` (`0..32`) without unpacking (`INV-SWAR12-5BIT-SAFETY`).
#[inline]
#[must_use]
pub const fn packed_12x_5bit_has_lane_eq(w60: u64, code: u8) -> bool {
    let x = w60 ^ (code as u64).wrapping_mul(LANE12_LSB_5BIT);
    (x.wrapping_sub(LANE12_LSB_5BIT) & !x & LANE12_MSB_5BIT) != 0
}

/// Computes an exact 12-lane bitmask on a packed 60-bit (`12 x 5-bit` lane) word `w60` where bit
/// `5 * k + 4` (`k in 0..12`) is `1` if and only if the `k`-th 5-bit lane equals `code` (`0..32`),
/// with zero cross-lane borrow (`INV-SWAR12-5BIT-SAFETY`).
#[inline]
#[must_use]
pub const fn packed_12x_5bit_lane_eq_mask(w60: u64, code: u8) -> u64 {
    let x = w60 ^ (code as u64).wrapping_mul(LANE12_LSB_5BIT);
    !(x | ((x & LANE12_LOW4_5BIT).wrapping_add(LANE12_LOW4_5BIT))) & LANE12_MSB_5BIT
}

/// Checks in parallel across 12 5-bit lanes (`60 bits`) whether ANY lane `k in 0..12`
/// simultaneously satisfies `lane_k(w_lead60) == lead_code` AND `lane_k(w_trail60) == trail_code`
/// without unpacking (`INV-SWAR12-5BIT-SAFETY`).
#[inline]
#[must_use]
pub const fn packed_12x_5bit_has_pair_eq(
    w_lead60: u64,
    lead_code: u8,
    w_trail60: u64,
    trail_code: u8,
) -> bool {
    let x = (w_lead60 ^ (lead_code as u64).wrapping_mul(LANE12_LSB_5BIT))
        | (w_trail60 ^ (trail_code as u64).wrapping_mul(LANE12_LSB_5BIT));
    (x.wrapping_sub(LANE12_LSB_5BIT) & !x & LANE12_MSB_5BIT) != 0
}

/// Computes an exact 12-lane bitmask on 60-bit words `w_lead60` and `w_trail60` where bit
/// `5 * k + 4` (`k in 0..12`) is `1` if and only if `lane_k(w_lead60) == lead_code` AND
/// `lane_k(w_trail60) == trail_code`, with zero cross-lane borrow (`INV-SWAR12-5BIT-SAFETY`).
#[inline]
#[must_use]
pub const fn packed_12x_5bit_pair_eq_mask(
    w_lead60: u64,
    lead_code: u8,
    w_trail60: u64,
    trail_code: u8,
) -> u64 {
    let x = (w_lead60 ^ (lead_code as u64).wrapping_mul(LANE12_LSB_5BIT))
        | (w_trail60 ^ (trail_code as u64).wrapping_mul(LANE12_LSB_5BIT));
    !(x | ((x & LANE12_LOW4_5BIT).wrapping_add(LANE12_LOW4_5BIT))) & LANE12_MSB_5BIT
}

/// Unpacks 8 consecutive 5-bit codes (`40 bits` in `bits 0..40` of `w`) into the 8 bytes of a `u64`
/// using a 3-step (`O(log2(8))`) parallel SWAR butterfly.
///
/// Each output byte holds a value in `0..=31` (`0x1F`).
#[inline]
#[must_use]
pub const fn unpack_5bit_8x_swar(w: u64) -> u64 {
    // Keep lowest 40 bits (two 20-bit halves: residues 0..4 and 4..8)
    let x0 = w & 0x0000_00FF_FFFF_FFFF;
    // Step 1: separate the two 20-bit halves into the low 20 bits of each 32-bit dword
    let x1 = (x0 & 0x0000_0000_000F_FFFF) | ((x0 & 0x0000_00FF_FFF0_0000) << 12);
    // Step 2: separate each 20-bit half into two 10-bit pairs in each 16-bit word
    let x2 = (x1 & 0x0000_03FF_0000_03FF) | ((x1 & 0x000F_FC00_000F_FC00) << 6);
    // Step 3: separate each 10-bit pair into two 5-bit codes in each 8-bit byte
    (x2 & 0x001F_001F_001F_001F) | ((x2 & 0x03E0_03E0_03E0_03E0) << 3)
}

/// Checks in parallel whether all 8 unpacked 5-bit codes (`0..=31` per byte) in `unpacked_u64`
/// are valid `Residue` discriminants (`< 26`).
///
/// Since each byte `b <= 31`, `b + 102` (`0x66`) sets bit 7 (`0x80`) if and only if `b >= 26`,
/// and `31 + 102 = 133 < 256` never overflows into the next byte.
#[inline]
#[must_use]
pub const fn all_8_residues_valid_swar(unpacked_u64: u64) -> bool {
    (unpacked_u64.wrapping_add(0x6666_6666_6666_6666) & 0x8080_8080_8080_8080) == 0
}

/// Decodes 8 consecutive `Residue` values from the low 40 bits of `w` if all 8 5-bit codes are `< 26`.
#[inline]
#[must_use]
pub const fn decode_8_residues_swar(w: u64) -> Option<[Residue; 8]> {
    let unpacked = unpack_5bit_8x_swar(w);
    if !all_8_residues_valid_swar(unpacked) {
        return None;
    }
    let bytes = unpacked.to_le_bytes();
    // SAFETY: `all_8_residues_valid_swar(unpacked)` just proved that every byte `b` in `bytes`
    // satisfies `0 <= b < 26`. `Residue` is `#[repr(u8)]` with contiguous discriminants `0..=25`,
    // so `[u8; 8]` with all elements in `0..26` has the exact layout and valid bit patterns of `[Residue; 8]`.
    Some(unsafe { core::mem::transmute::<[u8; 8], [Residue; 8]>(bytes) })
}

const _: () = assert!(core::mem::size_of::<Residue>() == core::mem::size_of::<u8>());
const _: () = assert!(core::mem::align_of::<Residue>() == core::mem::align_of::<u8>());

/// Zero-copy view of a `&[Residue]` slice as its underlying `#[repr(u8)]` discriminant bytes (`0..=25`).
#[inline]
#[must_use]
pub const fn residue_slice_as_u8(slice: &[Residue]) -> &[u8] {
    // SAFETY: `Residue` is `#[repr(u8)]` with size 1 and alignment 1 (enforced by compile-time assertions above),
    // and every `Residue` value is an initialized `u8` in `0..=25`. Reinterpreting `&[Residue]`
    // of length `slice.len()` as `&[u8]` of the same length and lifetime is sound.
    unsafe { core::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), slice.len()) }
}

const RESIDUE_ASCII_UPPER_LUT: [u8; 32] = {
    let mut lut = [b'X'; 32];
    let mut i = 0usize;
    while i < Residue::COUNT {
        lut[i] = Residue::ALL[i].to_ascii_upper();
        i += 1;
    }
    lut
};

/// Appends the uppercase ASCII representation (`'A'..='Z'`) of `residues` to `out` in a single
/// pass without redundant zero-initialization or per-residue `Vec::push` capacity checks.
///
/// Uses 16-byte vector table lookups on `x86_64` `AVX2` (`_mm_shuffle_epi8` + `_mm_blendv_epi8`)
/// and `aarch64` `NEON` (`vqtbl2q_u8`), with a scalar LUT tail for remaining residues.
#[inline]
#[cfg_attr(
    all(target_arch = "x86_64", target_feature = "avx2"),
    expect(
        clippy::cast_ptr_alignment,
        reason = "_mm_loadu_si128 and _mm_storeu_si128 support arbitrary unaligned byte addresses"
    )
)]
pub fn extend_residues_ascii_upper(out: &mut Vec<u8>, residues: &[Residue]) {
    let n = residues.len();
    if n == 0 {
        return;
    }
    let start = out.len();
    out.reserve(n);
    let src = residue_slice_as_u8(residues);
    // SAFETY: `out.reserve(n)` guarantees `out.capacity() >= start + n`, and `src.len() == n`.
    // Every byte in `dst..dst.add(n)` is initialized before `out.set_len(start + n)`.
    unsafe {
        #[cfg(any(
            all(target_arch = "x86_64", target_feature = "avx2"),
            all(target_arch = "aarch64", target_feature = "neon")
        ))]
        let sp = src.as_ptr();
        let dst = out.as_mut_ptr().add(start);
        let mut i = 0usize;

        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            use core::arch::x86_64::{
                __m128i, _mm_blendv_epi8, _mm_cmpgt_epi8, _mm_loadu_si128, _mm_set1_epi8,
                _mm_shuffle_epi8, _mm_storeu_si128, _mm_sub_epi8,
            };
            let lut_lo = _mm_loadu_si128(RESIDUE_ASCII_UPPER_LUT.as_ptr().cast::<__m128i>());
            let lut_hi =
                _mm_loadu_si128(RESIDUE_ASCII_UPPER_LUT.as_ptr().add(16).cast::<__m128i>());
            let v15 = _mm_set1_epi8(15);
            let v16 = _mm_set1_epi8(16);
            while i + 16 <= n {
                let v = _mm_loadu_si128(sp.add(i).cast::<__m128i>());
                let lo = _mm_shuffle_epi8(lut_lo, v);
                let hi = _mm_shuffle_epi8(lut_hi, _mm_sub_epi8(v, v16));
                let is_hi = _mm_cmpgt_epi8(v, v15);
                let res = _mm_blendv_epi8(lo, hi, is_hi);
                _mm_storeu_si128(dst.add(i).cast::<__m128i>(), res);
                i += 16;
            }
        }

        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            use core::arch::aarch64::{uint8x16x2_t, vld1q_u8, vqtbl2q_u8, vst1q_u8};
            let tbl = uint8x16x2_t(
                vld1q_u8(RESIDUE_ASCII_UPPER_LUT.as_ptr()),
                vld1q_u8(RESIDUE_ASCII_UPPER_LUT.as_ptr().add(16)),
            );
            while i + 16 <= n {
                let v = vld1q_u8(sp.add(i));
                vst1q_u8(dst.add(i), vqtbl2q_u8(tbl, v));
                i += 16;
            }
        }

        while i < n {
            let b = *src.get_unchecked(i);
            *dst.add(i) = RESIDUE_ASCII_UPPER_LUT[usize::from(b & 31)];
            i += 1;
        }
        out.set_len(start + n);
    }
}

/// Visits 5-bit packed residues in 8-residue SWAR blocks (`[Residue; 8]`) while valid 8-byte windows
/// remain, returning the residue index (`0`, `8`, `16`, ...) where block processing stopped so the
/// caller can process the `< 8` residue tail via [`unpack_residue_at`].
#[inline]
pub fn visit_packed_residue_blocks_5bit<B>(packed: &[u8], len: u16, mut on_block: B) -> u16
where
    B: FnMut(u16, [Residue; 8]),
{
    let len_usize = usize::from(len);
    let mut idx = 0usize;
    let mut byte_idx = 0usize;

    while idx + 8 <= len_usize && byte_idx + 8 <= packed.len() {
        // SAFETY: The loop condition guarantees `byte_idx + 8 <= packed.len()`, so reading 8 bytes
        // starting at `packed.as_ptr().add(byte_idx)` is strictly in-bounds of `packed`.
        // `read_unaligned` is sound for arbitrary byte alignment.
        let w =
            u64::from_le(unsafe { packed.as_ptr().add(byte_idx).cast::<u64>().read_unaligned() });
        if let Some(block) = decode_8_residues_swar(w) {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "idx + 8 <= usize::from(len: u16) guarantees idx fits in u16"
            )]
            let base = idx as u16;
            on_block(base, block);
            idx += 8;
            byte_idx += 5;
        } else {
            break;
        }
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "idx <= usize::from(len: u16) guarantees idx fits in u16"
    )]
    (idx as u16)
}

/// Visits up to `len` 5-bit packed residues in `packed` in exact sequential order `0..len`.
///
/// Processes 8 residues (`40 bits` = `5 bytes`) per iteration via an unaligned `u64` load and
/// `decode_8_residues_swar` while at least 8 bytes and 8 residues remain, falling back to
/// `unpack_residue_at` for the `< 8` residue tail or if an invalid 5-bit code (`26..=31`) occurs.
#[inline]
pub fn visit_packed_residues_5bit<F>(
    packed: &[u8],
    len: u16,
    mut visitor: F,
) -> ControlFlow<(), u16>
where
    F: FnMut(u16, Residue) -> ControlFlow<()>,
{
    let len_usize = usize::from(len);
    let mut idx = 0usize;
    let mut byte_idx = 0usize;

    while idx + 8 <= len_usize && byte_idx + 8 <= packed.len() {
        // SAFETY: The loop condition guarantees `byte_idx + 8 <= packed.len()`, so reading 8 bytes
        // starting at `packed.as_ptr().add(byte_idx)` is strictly in-bounds of `packed`.
        // `read_unaligned` is sound for arbitrary byte alignment.
        let w =
            u64::from_le(unsafe { packed.as_ptr().add(byte_idx).cast::<u64>().read_unaligned() });
        if let Some(block) = decode_8_residues_swar(w) {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "idx + 8 <= usize::from(len: u16) guarantees idx and idx + k (k < 8) fit in u16"
            )]
            let base = idx as u16;
            for (k, res) in block.into_iter().enumerate() {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "block has fixed length 8, so k is strictly in 0..8"
                )]
                let k_u16 = k as u16;
                if visitor(base + k_u16, res).is_break() {
                    return ControlFlow::Break(());
                }
            }
            idx += 8;
            byte_idx += 5;
        } else {
            // An invalid 5-bit code (26..=31) exists in this 8-residue block; fall through to the
            // per-residue loop so iteration terminates at the exact first invalid residue index.
            break;
        }
    }

    while idx < len_usize {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "idx < usize::from(len: u16) guarantees idx fits in u16"
        )]
        let pos = idx as u16;
        let Some(res) = unpack_residue_at(packed, CentroidPos(pos)) else {
            return ControlFlow::Continue(pos);
        };
        if visitor(pos, res).is_break() {
            return ControlFlow::Break(());
        }
        idx += 1;
    }

    ControlFlow::Continue(len)
}

/// Unpacks `win_len` (`<= 64`) 5-bit packed residues starting at 0-based `win_start` from `packed`
/// into a stack buffer `out: &mut [Residue; 64]` using bit-shifted 8-residue SWAR (`decode_8_residues_swar`).
#[inline]
#[must_use]
pub fn unpack_packed_window_fixed64(
    packed: &[u8],
    win_start: usize,
    win_len: usize,
    out: &mut [Residue; 64],
) -> bool {
    if win_len > 64 {
        return false;
    }
    let start_bit = win_start * 5;
    let mut byte_idx = start_bit >> 3;
    let bit_shift = start_bit & 7;
    let mut k = 0usize;
    while k + 8 <= win_len && byte_idx + 8 <= packed.len() {
        let mut buf = [0u8; 8];
        buf.copy_from_slice(&packed[byte_idx..byte_idx + 8]);
        let w = (u64::from_le_bytes(buf) >> bit_shift) & 0x0000_00FF_FFFF_FFFF;
        let Some(block) = decode_8_residues_swar(w) else {
            return false;
        };
        out[k..k + 8].copy_from_slice(&block);
        k += 8;
        byte_idx += 5;
    }
    let rem = win_len - k;
    if rem == 0 {
        return true;
    }
    let bit_pos = (win_start + k) * 5;
    if rem <= 8 && k + 8 <= 64 && packed.len() >= 8 && bit_pos + rem * 5 <= packed.len() * 8 {
        let load_off = (bit_pos >> 3).min(packed.len() - 8);
        let shift = bit_pos - (load_off << 3);
        let valid_mask = if rem == 8 {
            0x0000_00FF_FFFF_FFFF
        } else {
            (1u64 << (rem * 5)) - 1
        };
        let mut buf = [0u8; 8];
        buf.copy_from_slice(&packed[load_off..load_off + 8]);
        let w = (u64::from_le_bytes(buf) >> shift) & valid_mask;
        let Some(block) = decode_8_residues_swar(w) else {
            return false;
        };
        out[k..k + 8].copy_from_slice(&block);
        return true;
    }
    for (rel, slot) in out[k..win_len].iter_mut().enumerate() {
        let Ok(pos) = u16::try_from(win_start + k + rel) else {
            return false;
        };
        let Some(res) = unpack_residue_at(packed, CentroidPos(pos)) else {
            return false;
        };
        *slot = res;
    }
    true
}

/// Unpacks `len` 5-bit packed residues starting at 0-based `start_idx` from `packed` into `out`
/// using bit-shifted 8-residue SWAR (`decode_8_residues_swar`), clearing `out` first.
#[inline]
pub fn unpack_packed_residue_window_5bit(
    packed: &[u8],
    start_idx: u16,
    len: u16,
    out: &mut Vec<Residue>,
) -> bool {
    out.clear();
    let start_usize = usize::from(start_idx);
    let len_usize = usize::from(len);
    let Some(end_usize) = start_usize.checked_add(len_usize) else {
        return false;
    };
    if end_usize > usize::from(u16::MAX)
        || packed.len() < crate::packed::packed_5bit_byte_len(end_usize)
    {
        return false;
    }
    out.reserve(len_usize);
    let start_bit = start_usize * 5;
    let mut byte_idx = start_bit >> 3;
    let bit_shift = start_bit & 7;
    let mut k = 0usize;

    while k + 8 <= len_usize && byte_idx + 8 <= packed.len() {
        let mut buf = [0u8; 8];
        buf.copy_from_slice(&packed[byte_idx..byte_idx + 8]);
        let w = (u64::from_le_bytes(buf) >> bit_shift) & 0x0000_00FF_FFFF_FFFF;
        let Some(block) = decode_8_residues_swar(w) else {
            out.clear();
            return false;
        };
        out.extend_from_slice(&block);
        k += 8;
        byte_idx += 5;
    }

    let rem = len_usize - k;
    if rem == 0 {
        return true;
    }
    let bit_pos = (start_usize + k) * 5;
    if rem <= 8 && packed.len() >= 8 && bit_pos + rem * 5 <= packed.len() * 8 {
        let load_off = (bit_pos >> 3).min(packed.len() - 8);
        let shift = bit_pos - (load_off << 3);
        let valid_mask = if rem == 8 {
            0x0000_00FF_FFFF_FFFF
        } else {
            (1u64 << (rem * 5)) - 1
        };
        let mut buf = [0u8; 8];
        buf.copy_from_slice(&packed[load_off..load_off + 8]);
        let w = (u64::from_le_bytes(buf) >> shift) & valid_mask;
        if let Some(block) = decode_8_residues_swar(w) {
            out.extend_from_slice(&block[..rem]);
            return true;
        }
    }

    while k < len_usize {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "start_usize + k < end_usize <= u16::MAX fits in u16"
        )]
        let pos = (start_usize + k) as u16;
        let Some(res) = unpack_residue_at(packed, CentroidPos(pos)) else {
            out.clear();
            return false;
        };
        out.push(res);
        k += 1;
    }
    true
}

/// Checks in parallel whether all 8 unpacked 5-bit codes (`0..=31` per byte) in `unpacked_u64`
/// are valid `State3Di` discriminants (`< 21`, i.e., `0..=20`).
///
/// Since each byte `b <= 31`, `b + 107` (`0x6B`) sets bit 7 (`0x80`) if and only if `b >= 21`
/// (`20 + 107 = 127 < 128`, `21 + 107 = 128`), and `31 + 107 = 138 < 256` never overflows.
#[inline]
#[must_use]
pub const fn all_8_state3di_valid_swar(unpacked_u64: u64) -> bool {
    (unpacked_u64.wrapping_add(0x6B6B_6B6B_6B6B_6B6B) & 0x8080_8080_8080_8080) == 0
}

/// Decodes 8 consecutive `State3Di` values from the low 40 bits of `w` if all 8 5-bit codes are `< 21`.
#[inline]
#[must_use]
pub const fn decode_8_state3di_swar(w: u64) -> Option<[State3Di; 8]> {
    let unpacked = unpack_5bit_8x_swar(w);
    if !all_8_state3di_valid_swar(unpacked) {
        return None;
    }
    let bytes = unpacked.to_le_bytes();
    // SAFETY: `all_8_state3di_valid_swar(unpacked)` just proved that every byte `b` in `bytes`
    // satisfies `0 <= b < 21`. `State3Di` is `#[repr(u8)]` with contiguous discriminants `0..=20`,
    // so `[u8; 8]` with all elements in `0..21` has the exact layout and valid bit patterns of `[State3Di; 8]`.
    Some(unsafe { core::mem::transmute::<[u8; 8], [State3Di; 8]>(bytes) })
}

/// Visits up to `len` 5-bit packed `State3Di` tokens in `packed` in exact sequential order `0..len`.
#[inline]
pub fn visit_packed_3di_5bit<F>(packed: &[u8], len: u16, mut visitor: F) -> ControlFlow<(), u16>
where
    F: FnMut(u16, State3Di) -> ControlFlow<()>,
{
    let len_usize = usize::from(len);
    let mut idx = 0usize;
    let mut byte_idx = 0usize;

    while idx + 8 <= len_usize && byte_idx + 8 <= packed.len() {
        // SAFETY: The loop condition guarantees `byte_idx + 8 <= packed.len()`, so reading 8 bytes
        // starting at `packed.as_ptr().add(byte_idx)` is strictly in-bounds of `packed`.
        // `read_unaligned` is sound for arbitrary byte alignment.
        let w =
            u64::from_le(unsafe { packed.as_ptr().add(byte_idx).cast::<u64>().read_unaligned() });
        if let Some(block) = decode_8_state3di_swar(w) {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "idx + 8 <= usize::from(len: u16) guarantees idx and idx + k (k < 8) fit in u16"
            )]
            let base = idx as u16;
            for (k, st) in block.into_iter().enumerate() {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "block has fixed length 8, so k is strictly in 0..8"
                )]
                let k_u16 = k as u16;
                if visitor(base + k_u16, st).is_break() {
                    return ControlFlow::Break(());
                }
            }
            idx += 8;
            byte_idx += 5;
        } else {
            break;
        }
    }

    while idx < len_usize {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "idx < usize::from(len: u16) guarantees idx fits in u16"
        )]
        let pos = idx as u16;
        let Some(st) = unpack_3di_at(packed, CentroidPos(pos)) else {
            return ControlFlow::Continue(pos);
        };
        if visitor(pos, st).is_break() {
            return ControlFlow::Break(());
        }
        idx += 1;
    }

    ControlFlow::Continue(len)
}

// ============================================================================
// Hardware-Accelerated FIPS 180-4 SHA-256 Block Compression
// ============================================================================

/// FIPS 180-4 SHA-256 round constants `K[0..64]`.
pub const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

/// Portable `const` scalar FIPS 180-4 64-byte block compression reference.
#[inline]
pub const fn sha256_compress_block_scalar(state: &mut [u32; 8], block: &[u8; 64]) {
    let mut sched = [0u32; 64];
    let mut idx = 0usize;
    while idx < 16 {
        let base = idx * 4;
        sched[idx] = u32::from_be_bytes([
            block[base],
            block[base + 1],
            block[base + 2],
            block[base + 3],
        ]);
        idx += 1;
    }
    while idx < 64 {
        let prev15 = sched[idx - 15];
        let prev2 = sched[idx - 2];
        let sig0 = prev15.rotate_right(7) ^ prev15.rotate_right(18) ^ (prev15 >> 3);
        let sig1 = prev2.rotate_right(17) ^ prev2.rotate_right(19) ^ (prev2 >> 10);
        sched[idx] = sched[idx - 16]
            .wrapping_add(sig0)
            .wrapping_add(sched[idx - 7])
            .wrapping_add(sig1);
        idx += 1;
    }

    let mut reg = *state;
    let mut round = 0usize;
    while round < 64 {
        let s1 = reg[4].rotate_right(6) ^ reg[4].rotate_right(11) ^ reg[4].rotate_right(25);
        let ch = (reg[4] & reg[5]) ^ ((!reg[4]) & reg[6]);
        let temp1 = reg[7]
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(SHA256_K[round])
            .wrapping_add(sched[round]);
        let s0 = reg[0].rotate_right(2) ^ reg[0].rotate_right(13) ^ reg[0].rotate_right(22);
        let maj = (reg[0] & reg[1]) ^ (reg[0] & reg[2]) ^ (reg[1] & reg[2]);
        let temp2 = s0.wrapping_add(maj);

        reg[7] = reg[6];
        reg[6] = reg[5];
        reg[5] = reg[4];
        reg[4] = reg[3].wrapping_add(temp1);
        reg[3] = reg[2];
        reg[2] = reg[1];
        reg[1] = reg[0];
        reg[0] = temp1.wrapping_add(temp2);
        round += 1;
    }

    let mut lane = 0usize;
    while lane < 8 {
        state[lane] = state[lane].wrapping_add(reg[lane]);
        lane += 1;
    }
}

/// Compresses `blocks.len() / 64` consecutive 64-byte blocks into `state` using runtime CPU
/// feature dispatch (`x86_64` `SHA-NI` + `SSE4.1`, `aarch64` / AWS Graviton `sha2`, or scalar fallback).
#[inline]
pub fn sha256_compress_blocks(state: &mut [u32; 8], blocks: &[u8]) {
    let full_len = blocks.len() & !63;
    if full_len == 0 {
        return;
    }
    let blocks = &blocks[..full_len];

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("sha")
            && std::arch::is_x86_feature_detected!("sse4.1")
        {
            // SAFETY: Runtime feature detection just confirmed `sha` and `sse4.1` (which implies
            // `ssse3` and `sse2`) are supported by the CPU. `blocks.len()` is a non-zero multiple of 64.
            unsafe {
                sha256_compress_blocks_x86_shani(state, blocks);
            }
            return;
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("sha2") {
            // SAFETY: Runtime feature detection just confirmed ARMv8 `sha2` (and baseline `neon`)
            // are supported by the CPU. `blocks.len()` is a non-zero multiple of 64.
            unsafe {
                sha256_compress_blocks_aarch64_sha2(state, blocks);
            }
            return;
        }
    }

    sha256_compress_blocks_scalar(state, blocks);
}

/// Scalar multi-block helper over a byte slice whose length is a multiple of 64.
#[inline]
pub fn sha256_compress_blocks_scalar(state: &mut [u32; 8], blocks: &[u8]) {
    let mut offset = 0usize;
    while offset + 64 <= blocks.len() {
        let mut block = [0u8; 64];
        block.copy_from_slice(&blocks[offset..offset + 64]);
        sha256_compress_block_scalar(state, &block);
        offset += 64;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sha,sse4.1,ssse3,sse2")]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "_mm_loadu_si128 and _mm_storeu_si128 support arbitrary byte alignment"
)]
unsafe fn sha256_compress_blocks_x86_shani(state: &mut [u32; 8], blocks: &[u8]) {
    use core::arch::x86_64::{
        __m128i, _mm_add_epi32, _mm_alignr_epi8, _mm_blend_epi16, _mm_loadu_si128, _mm_set_epi64x,
        _mm_sha256msg1_epu32, _mm_sha256msg2_epu32, _mm_sha256rnds2_epu32, _mm_shuffle_epi8,
        _mm_shuffle_epi32, _mm_storeu_si128,
    };

    let bswap_mask = _mm_set_epi64x(0x0c0d_0e0f_0809_0a0b, 0x0405_0607_0001_0203);

    // Load initial state: state[0..4] = [A, B, C, D], state[4..8] = [E, F, G, H]
    // SAFETY: `state` is a valid `&mut [u32; 8]` (`32` initialized bytes = two 16-byte `__m128i` vectors).
    let (s0, s1) = unsafe {
        let ptr = state.as_ptr().cast::<__m128i>();
        (_mm_loadu_si128(ptr), _mm_loadu_si128(ptr.add(1)))
    };
    let tmp = _mm_shuffle_epi32(s0, 0xB1); // [B, A, D, C]
    let efgh = _mm_shuffle_epi32(s1, 0x1B); // [H, G, F, E]
    let mut abef = _mm_alignr_epi8(tmp, efgh, 8); // [F, E, B, A]
    let mut cdgh = _mm_blend_epi16(efgh, tmp, 0xF0); // [H, G, D, C]

    let k_base = SHA256_K.as_ptr().cast::<__m128i>();
    let mut offset = 0usize;

    macro_rules! rounds4 {
        ($abef:ident, $cdgh:ident, $msg:ident, $k_idx:expr) => {{
            // SAFETY: `$k_idx` is in `0..16`, so `k_base.add($k_idx)` reads 16 bytes inside `SHA256_K` (`64 * 4 = 256` bytes).
            let k_vec = unsafe { _mm_loadu_si128(k_base.add($k_idx)) };
            let mut wk = _mm_add_epi32($msg, k_vec);
            $cdgh = _mm_sha256rnds2_epu32($cdgh, $abef, wk);
            wk = _mm_shuffle_epi32(wk, 0x0E);
            $abef = _mm_sha256rnds2_epu32($abef, $cdgh, wk);
        }};
    }

    macro_rules! schedule4 {
        ($m0:ident, $m1:ident, $m2:ident, $m3:ident, $abef:ident, $cdgh:ident, $k_idx:expr) => {{
            rounds4!($abef, $cdgh, $m0, $k_idx);
            $m0 = _mm_sha256msg1_epu32($m0, $m1);
            let t = _mm_alignr_epi8($m3, $m2, 4);
            $m0 = _mm_add_epi32($m0, t);
            $m0 = _mm_sha256msg2_epu32($m0, $m3);
        }};
    }

    while offset + 64 <= blocks.len() {
        let abef_save = abef;
        let cdgh_save = cdgh;

        // SAFETY: `offset + 64 <= blocks.len()` guarantees 64 readable bytes (`4 * 16` bytes) at `blk_ptr`.
        let (mut m0, mut m1, mut m2, mut m3) = unsafe {
            let blk_ptr = blocks.as_ptr().add(offset).cast::<__m128i>();
            (
                _mm_shuffle_epi8(_mm_loadu_si128(blk_ptr), bswap_mask),
                _mm_shuffle_epi8(_mm_loadu_si128(blk_ptr.add(1)), bswap_mask),
                _mm_shuffle_epi8(_mm_loadu_si128(blk_ptr.add(2)), bswap_mask),
                _mm_shuffle_epi8(_mm_loadu_si128(blk_ptr.add(3)), bswap_mask),
            )
        };

        schedule4!(m0, m1, m2, m3, abef, cdgh, 0);
        schedule4!(m1, m2, m3, m0, abef, cdgh, 1);
        schedule4!(m2, m3, m0, m1, abef, cdgh, 2);
        schedule4!(m3, m0, m1, m2, abef, cdgh, 3);
        schedule4!(m0, m1, m2, m3, abef, cdgh, 4);
        schedule4!(m1, m2, m3, m0, abef, cdgh, 5);
        schedule4!(m2, m3, m0, m1, abef, cdgh, 6);
        schedule4!(m3, m0, m1, m2, abef, cdgh, 7);
        schedule4!(m0, m1, m2, m3, abef, cdgh, 8);
        schedule4!(m1, m2, m3, m0, abef, cdgh, 9);
        schedule4!(m2, m3, m0, m1, abef, cdgh, 10);
        schedule4!(m3, m0, m1, m2, abef, cdgh, 11);

        rounds4!(abef, cdgh, m0, 12);
        rounds4!(abef, cdgh, m1, 13);
        rounds4!(abef, cdgh, m2, 14);
        rounds4!(abef, cdgh, m3, 15);

        abef = _mm_add_epi32(abef, abef_save);
        cdgh = _mm_add_epi32(cdgh, cdgh_save);
        offset += 64;
    }

    // Unpack [F, E, B, A] and [H, G, D, C] back into [A, B, C, D] and [E, F, G, H]
    let t0 = _mm_shuffle_epi32(abef, 0x1B); // [A, B, E, F]
    let t1 = _mm_shuffle_epi32(cdgh, 0xB1); // [G, H, C, D]
    let out0 = _mm_blend_epi16(t0, t1, 0xF0); // [A, B, C, D]
    let out1 = _mm_alignr_epi8(t1, t0, 8); // [E, F, G, H]

    // SAFETY: `state` is a valid `&mut [u32; 8]` (`32` writable bytes = two 16-byte `__m128i` vectors).
    unsafe {
        let ptr = state.as_mut_ptr().cast::<__m128i>();
        _mm_storeu_si128(ptr, out0);
        _mm_storeu_si128(ptr.add(1), out1);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sha2,neon")]
#[expect(
    clippy::too_many_lines,
    reason = "Unrolled 64-round ARMv8 Cryptography Extension sha2 pipeline keeps message schedule in NEON registers"
)]
unsafe fn sha256_compress_blocks_aarch64_sha2(state: &mut [u32; 8], blocks: &[u8]) {
    use core::arch::aarch64::{
        vaddq_u32, vld1q_u8, vld1q_u32, vreinterpretq_u32_u8, vrev32q_u8, vsha256h2q_u32,
        vsha256hq_u32, vsha256su0q_u32, vsha256su1q_u32, vst1q_u32,
    };

    // SAFETY: `state` has 8 initialized `u32` elements (`32` bytes).
    let (mut abcd, mut efgh) =
        unsafe { (vld1q_u32(state.as_ptr()), vld1q_u32(state.as_ptr().add(4))) };
    let k_ptr = SHA256_K.as_ptr();
    let mut offset = 0usize;

    macro_rules! arm_rounds4 {
        ($abcd:ident, $efgh:ident, $msg:ident, $k_idx:expr) => {{
            // SAFETY: `$k_idx * 4 + 4 <= 64`, so reading 4 `u32`s from `SHA256_K` is strictly in-bounds.
            let k_vec = unsafe { vld1q_u32(k_ptr.add($k_idx * 4)) };
            let wk = vaddq_u32($msg, k_vec);
            let prev_abcd = $abcd;
            $abcd = vsha256hq_u32($abcd, $efgh, wk);
            $efgh = vsha256h2q_u32($efgh, prev_abcd, wk);
        }};
    }

    macro_rules! arm_schedule4 {
        ($m0:ident, $m1:ident, $m2:ident, $m3:ident, $abcd:ident, $efgh:ident, $k_idx:expr) => {{
            arm_rounds4!($abcd, $efgh, $m0, $k_idx);
            $m0 = vsha256su0q_u32($m0, $m1);
            $m0 = vsha256su1q_u32($m0, $m2, $m3);
        }};
    }

    while offset + 64 <= blocks.len() {
        let abcd_save = abcd;
        let efgh_save = efgh;

        // SAFETY: `offset + 64 <= blocks.len()` guarantees 64 readable bytes at `blocks.as_ptr().add(offset)`.
        let (mut m0, mut m1, mut m2, mut m3) = unsafe {
            let p = blocks.as_ptr().add(offset);
            (
                vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p))),
                vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p.add(16)))),
                vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p.add(32)))),
                vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p.add(48)))),
            )
        };

        arm_schedule4!(m0, m1, m2, m3, abcd, efgh, 0);
        arm_schedule4!(m1, m2, m3, m0, abcd, efgh, 1);
        arm_schedule4!(m2, m3, m0, m1, abcd, efgh, 2);
        arm_schedule4!(m3, m0, m1, m2, abcd, efgh, 3);
        arm_schedule4!(m0, m1, m2, m3, abcd, efgh, 4);
        arm_schedule4!(m1, m2, m3, m0, abcd, efgh, 5);
        arm_schedule4!(m2, m3, m0, m1, abcd, efgh, 6);
        arm_schedule4!(m3, m0, m1, m2, abcd, efgh, 7);
        arm_schedule4!(m0, m1, m2, m3, abcd, efgh, 8);
        arm_schedule4!(m1, m2, m3, m0, abcd, efgh, 9);
        arm_schedule4!(m2, m3, m0, m1, abcd, efgh, 10);
        arm_schedule4!(m3, m0, m1, m2, abcd, efgh, 11);

        arm_rounds4!(abcd, efgh, m0, 12);
        arm_rounds4!(abcd, efgh, m1, 13);
        arm_rounds4!(abcd, efgh, m2, 14);
        arm_rounds4!(abcd, efgh, m3, 15);

        abcd = vaddq_u32(abcd, abcd_save);
        efgh = vaddq_u32(efgh, efgh_save);
        offset += 64;
    }

    // SAFETY: `state` has 8 writable `u32` elements (`32` bytes).
    unsafe {
        vst1q_u32(state.as_mut_ptr(), abcd);
        vst1q_u32(state.as_mut_ptr().add(4), efgh);
    }
}

// ============================================================================
// Cross-ISA Pairwise MSA Overlap & Mismatch Counting (`distance.rs`)
// ============================================================================

/// Scalar reference implementation for counting `(mismatches, shared_non_gap)` across two aligned MSA rows.
///
/// Only columns where `row_a[i] != gap_byte && row_b[i] != gap_byte` contribute to `shared`;
/// among those shared columns, `row_a[i] != row_b[i]` increments `mismatches`.
#[inline]
#[must_use]
pub const fn count_pairwise_mismatches_and_shared_scalar(
    row_a: &[u8],
    row_b: &[u8],
    gap_byte: u8,
) -> (u32, u32) {
    let n = if row_a.len() < row_b.len() {
        row_a.len()
    } else {
        row_b.len()
    };
    let mut mismatches = 0u32;
    let mut shared = 0u32;
    let mut i = 0usize;
    while i < n {
        let a = row_a[i];
        let b = row_b[i];
        if a != gap_byte && b != gap_byte {
            shared += 1;
            if a != b {
                mismatches += 1;
            }
        }
        i += 1;
    }
    (mismatches, shared)
}

/// Counts `(mismatches, shared_non_gap)` across two aligned MSA byte slices using `x86_64` `AVX2`
/// (`_mm256_cmpeq_epi8` + `_mm256_movemask_epi8` + hardware `POPCNT`), `aarch64` `NEON`
/// (`vceqq_u8` + `vcntq_u8` + `vaddlvq_u8`), `wasm32` `simd128` (`u8x16_eq` + `u8x16_bitmask`),
/// or `count_pairwise_mismatches_and_shared_scalar`.
#[inline]
#[must_use]
pub fn count_pairwise_mismatches_and_shared(
    row_a: &[u8],
    row_b: &[u8],
    gap_byte: u8,
) -> (u32, u32) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        count_pairwise_mismatches_and_shared_avx2(row_a, row_b, gap_byte)
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        count_pairwise_mismatches_and_shared_neon(row_a, row_b, gap_byte)
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        count_pairwise_mismatches_and_shared_wasm_simd128(row_a, row_b, gap_byte)
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        count_pairwise_mismatches_and_shared_scalar(row_a, row_b, gap_byte)
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
#[must_use]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "_mm256_loadu_si256 supports arbitrary unaligned byte addresses"
)]
fn count_pairwise_mismatches_and_shared_avx2(
    row_a: &[u8],
    row_b: &[u8],
    gap_byte: u8,
) -> (u32, u32) {
    use core::arch::x86_64::{
        __m256i, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_movemask_epi8, _mm256_set1_epi8,
    };

    let n = row_a.len().min(row_b.len());
    let mut mismatches = 0u32;
    let mut shared = 0u32;
    let mut idx = 0usize;

    // SAFETY: `avx2` is enabled on this target. `_mm256_set1_epi8` is a pure register broadcast.
    let v_gap = unsafe { _mm256_set1_epi8(gap_byte.cast_signed()) };
    let pa = row_a.as_ptr();
    let pb = row_b.as_ptr();

    while idx + 32 <= n {
        // SAFETY: `idx + 32 <= n <= row_a.len().min(row_b.len())` guarantees 32 readable bytes
        // at `pa.add(idx)` and `pb.add(idx)`. `_mm256_loadu_si256` allows unaligned addresses.
        let (mask_shared, mask_mismatch) = unsafe {
            let va = _mm256_loadu_si256(pa.add(idx).cast::<__m256i>());
            let vb = _mm256_loadu_si256(pb.add(idx).cast::<__m256i>());
            let gap_a = _mm256_movemask_epi8(_mm256_cmpeq_epi8(va, v_gap)).cast_unsigned();
            let gap_b = _mm256_movemask_epi8(_mm256_cmpeq_epi8(vb, v_gap)).cast_unsigned();
            let eq_ab = _mm256_movemask_epi8(_mm256_cmpeq_epi8(va, vb)).cast_unsigned();
            let sh = !(gap_a | gap_b);
            (sh, sh & !eq_ab)
        };
        shared += mask_shared.count_ones();
        mismatches += mask_mismatch.count_ones();
        idx += 32;
    }

    if idx < n {
        let (rem_mm, rem_sh) =
            count_pairwise_mismatches_and_shared_scalar(&row_a[idx..n], &row_b[idx..n], gap_byte);
        mismatches += rem_mm;
        shared += rem_sh;
    }

    (mismatches, shared)
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
#[must_use]
fn count_pairwise_mismatches_and_shared_neon(
    row_a: &[u8],
    row_b: &[u8],
    gap_byte: u8,
) -> (u32, u32) {
    use core::arch::aarch64::{
        vaddlvq_u8, vbicq_u8, vceqq_u8, vdupq_n_u8, vld1q_u8, vorrq_u8, vshrq_n_u8,
    };

    let n = row_a.len().min(row_b.len());
    let mut mismatches = 0u32;
    let mut shared = 0u32;
    let mut idx = 0usize;

    // SAFETY: `neon` is enabled on `aarch64`. `vdupq_n_u8` broadcasts `gap_byte` across 16 lanes.
    let v_gap = unsafe { vdupq_n_u8(gap_byte) };
    let pa = row_a.as_ptr();
    let pb = row_b.as_ptr();

    while idx + 16 <= n {
        // SAFETY: `idx + 16 <= n` guarantees 16 readable bytes at `pa.add(idx)` and `pb.add(idx)`.
        let (sh_cnt, mm_cnt) = unsafe {
            let va = vld1q_u8(pa.add(idx));
            let vb = vld1q_u8(pb.add(idx));
            let any_gap = vorrq_u8(vceqq_u8(va, v_gap), vceqq_u8(vb, v_gap));
            let eq_ab = vceqq_u8(va, vb);
            // Lanes where neither is gap have 0xFF in ` vmvnq_u8(any_gap)`; shift right by 7 -> 1 per shared lane
            let sh_ones = vshrq_n_u8::<7>(vbicq_u8(vdupq_n_u8(0xFF), any_gap));
            let mm_ones = vbicq_u8(sh_ones, eq_ab);
            (
                u32::from(vaddlvq_u8(sh_ones)),
                u32::from(vaddlvq_u8(mm_ones)),
            )
        };
        shared += sh_cnt;
        mismatches += mm_cnt;
        idx += 16;
    }

    if idx < n {
        let (rem_mm, rem_sh) =
            count_pairwise_mismatches_and_shared_scalar(&row_a[idx..n], &row_b[idx..n], gap_byte);
        mismatches += rem_mm;
        shared += rem_sh;
    }

    (mismatches, shared)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
#[must_use]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "v128_load supports arbitrary unaligned byte addresses"
)]
fn count_pairwise_mismatches_and_shared_wasm_simd128(
    row_a: &[u8],
    row_b: &[u8],
    gap_byte: u8,
) -> (u32, u32) {
    use core::arch::wasm32::{u8x16_bitmask, u8x16_eq, u8x16_splat, v128, v128_load};

    let n = row_a.len().min(row_b.len());
    let mut mismatches = 0u32;
    let mut shared = 0u32;
    let mut idx = 0usize;

    let v_gap = u8x16_splat(gap_byte);
    let pa = row_a.as_ptr();
    let pb = row_b.as_ptr();

    while idx + 16 <= n {
        // SAFETY: `idx + 16 <= n` guarantees 16 readable bytes at `pa.add(idx)` and `pb.add(idx)`.
        let (va, vb) = unsafe {
            (
                v128_load(pa.add(idx).cast::<v128>()),
                v128_load(pb.add(idx).cast::<v128>()),
            )
        };
        let gap_a = u32::from(u8x16_bitmask(u8x16_eq(va, v_gap)));
        let gap_b = u32::from(u8x16_bitmask(u8x16_eq(vb, v_gap)));
        let eq_ab = u32::from(u8x16_bitmask(u8x16_eq(va, vb)));
        let sh = !(gap_a | gap_b) & 0xFFFF;
        let mm = sh & !eq_ab;
        shared += sh.count_ones();
        mismatches += mm.count_ones();
        idx += 16;
    }

    if idx < n {
        let (rem_mm, rem_sh) =
            count_pairwise_mismatches_and_shared_scalar(&row_a[idx..n], &row_b[idx..n], gap_byte);
        mismatches += rem_mm;
        shared += rem_sh;
    }

    (mismatches, shared)
}

// ============================================================================
// Cross-ISA Fast Match-Run Prefix Length (`first_mismatch_offset`)
// ============================================================================

/// Scalar reference implementation returning the index of the first differing byte between `a` and `b`,
/// or `a.len().min(b.len())` if all shared prefix bytes are identical.
#[inline]
#[must_use]
pub const fn first_mismatch_offset_scalar(a: &[u8], b: &[u8]) -> usize {
    let n = if a.len() < b.len() { a.len() } else { b.len() };
    let mut i = 0usize;
    while i < n {
        if a[i] != b[i] {
            return i;
        }
        i += 1;
    }
    n
}

/// Returns the index of the first differing byte between `a` and `b` (or `a.len().min(b.len())`
/// if all bytes match) using 32-byte `AVX2` (`_mm256_cmpeq_epi8` + `trailing_zeros`) and 8-byte
/// `u64` SWAR word comparisons (`(wa ^ wb).trailing_zeros() / 8`).
#[inline]
#[must_use]
#[cfg_attr(
    all(target_arch = "x86_64", target_feature = "avx2"),
    expect(
        clippy::cast_ptr_alignment,
        reason = "_mm256_loadu_si256 supports arbitrary unaligned byte addresses"
    )
)]
pub fn first_mismatch_offset(a: &[u8], b: &[u8]) -> usize {
    let n = a.len().min(b.len());
    let mut idx = 0usize;
    let pa = a.as_ptr();
    let pb = b.as_ptr();

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        use core::arch::x86_64::{
            __m256i, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_movemask_epi8,
        };
        while idx + 32 <= n {
            // SAFETY: `idx + 32 <= n` guarantees 32 readable bytes at `pa.add(idx)` and `pb.add(idx)`.
            let eq_mask = unsafe {
                let va = _mm256_loadu_si256(pa.add(idx).cast::<__m256i>());
                let vb = _mm256_loadu_si256(pb.add(idx).cast::<__m256i>());
                _mm256_movemask_epi8(_mm256_cmpeq_epi8(va, vb)).cast_unsigned()
            };
            if eq_mask != u32::MAX {
                return idx + (!eq_mask).trailing_zeros() as usize;
            }
            idx += 32;
        }
    }

    while idx + 8 <= n {
        // SAFETY: `idx + 8 <= n` guarantees 8 readable bytes at `pa.add(idx)` and `pb.add(idx)`.
        let diff = unsafe {
            let wa = u64::from_le(pa.add(idx).cast::<u64>().read_unaligned());
            let wb = u64::from_le(pb.add(idx).cast::<u64>().read_unaligned());
            wa ^ wb
        };
        if diff != 0 {
            return idx + (diff.trailing_zeros() as usize / 8);
        }
        idx += 8;
    }

    while idx < n {
        if a[idx] != b[idx] {
            return idx;
        }
        idx += 1;
    }
    n
}

/// Returns the index of the first differing `Residue` between `a` and `b` (or `a.len().min(b.len())`
/// if all residues match).
#[inline]
#[must_use]
pub fn first_residue_mismatch_offset(a: &[Residue], b: &[Residue]) -> usize {
    // SAFETY: `Residue` is `#[repr(u8)]` (`size_of::<Residue>() == 1`, `align_of::<Residue>() == 1`)
    // with no uninitialized padding bytes. Reinterpreting `&[Residue]` as `&[u8]` of the exact same
    // length and lifetime is sound.
    let (a_bytes, b_bytes) = unsafe {
        (
            core::slice::from_raw_parts(a.as_ptr().cast::<u8>(), a.len()),
            core::slice::from_raw_parts(b.as_ptr().cast::<u8>(), b.len()),
        )
    };
    first_mismatch_offset(a_bytes, b_bytes)
}

// ============================================================================
// Cross-ISA Cluster Biophysics Envelope Reduction (`minmax_raw_seq_biophys`)
// ============================================================================

/// Computes the element-wise `(min, max)` envelope across a non-empty slice of [`RawSeqBiophys`] records.
#[inline]
#[must_use]
pub fn minmax_raw_seq_biophys(members: &[RawSeqBiophys]) -> (RawSeqBiophys, RawSeqBiophys) {
    let Some(&first) = members.first() else {
        return (RawSeqBiophys::default(), RawSeqBiophys::default());
    };
    let mut min_b = first;
    let mut max_b = first;
    for &b in &members[1..] {
        min_b = min_b.min_elem(b);
        max_b = max_b.max_elem(b);
    }
    (min_b, max_b)
}

// ============================================================================
// Phase 2: 32-Wide AVX2 & 8-Wide SWAR Columnar Biophysics Range Kernels (`INV-P2-SOA-SIMD`)
// ============================================================================

/// Scalar reference implementation evaluating an inclusive unsigned byte interval `[lo, hi]`
/// across up to 64 contiguous bytes of `col`, returning a `u64` bitmask where bit `k` is `1`
/// iff `lo <= col[k] <= hi`.
#[inline]
#[must_use]
pub const fn eval_u8_range_mask64_scalar(col: &[u8], lo: u8, hi: u8) -> u64 {
    if lo > hi {
        return 0;
    }
    let n = if col.len() < 64 { col.len() } else { 64 };
    let mut mask = 0u64;
    let mut i = 0usize;
    while i < n {
        let b = col[i];
        if b >= lo && b <= hi {
            mask |= 1u64 << i;
        }
        i += 1;
    }
    mask
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
#[must_use]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "_mm256_loadu_si256 supports arbitrary unaligned byte addresses"
)]
fn eval_u8_range_mask64_exact_avx2(col: &[u8; 64], lo: u8, hi: u8) -> u64 {
    use core::arch::x86_64::{
        __m256i, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_max_epu8, _mm256_min_epu8,
        _mm256_movemask_epi8, _mm256_set1_epi8,
    };
    let ptr = col.as_ptr();
    // SAFETY: `col` is `&[u8; 64]`, guaranteeing two 32-byte readable spans at `ptr` and `ptr.add(32)`.
    unsafe {
        let raw0 = _mm256_loadu_si256(ptr.cast::<__m256i>());
        let raw1 = _mm256_loadu_si256(ptr.add(32).cast::<__m256i>());
        let (eq0, eq1) = if lo == hi {
            let v_eq = _mm256_set1_epi8(lo.cast_signed());
            (_mm256_cmpeq_epi8(raw0, v_eq), _mm256_cmpeq_epi8(raw1, v_eq))
        } else if lo == 0 {
            let v_hi = _mm256_set1_epi8(hi.cast_signed());
            (
                _mm256_cmpeq_epi8(_mm256_min_epu8(raw0, v_hi), raw0),
                _mm256_cmpeq_epi8(_mm256_min_epu8(raw1, v_hi), raw1),
            )
        } else if hi == u8::MAX {
            let v_lo = _mm256_set1_epi8(lo.cast_signed());
            (
                _mm256_cmpeq_epi8(_mm256_max_epu8(raw0, v_lo), raw0),
                _mm256_cmpeq_epi8(_mm256_max_epu8(raw1, v_lo), raw1),
            )
        } else {
            let v_lo = _mm256_set1_epi8(lo.cast_signed());
            let v_hi = _mm256_set1_epi8(hi.cast_signed());
            (
                _mm256_cmpeq_epi8(_mm256_min_epu8(_mm256_max_epu8(raw0, v_lo), v_hi), raw0),
                _mm256_cmpeq_epi8(_mm256_min_epu8(_mm256_max_epu8(raw1, v_lo), v_hi), raw1),
            )
        };
        let m0 = u64::from(_mm256_movemask_epi8(eq0).cast_unsigned());
        let m1 = u64::from(_mm256_movemask_epi8(eq1).cast_unsigned());
        m0 | (m1 << 32)
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
#[must_use]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "v128_load supports arbitrary unaligned byte addresses"
)]
fn eval_u8_range_mask64_exact_wasm(col: &[u8; 64], lo: u8, hi: u8) -> u64 {
    use core::arch::wasm32::{
        u8x16_bitmask, u8x16_eq, u8x16_ge, u8x16_le, u8x16_max, u8x16_min, u8x16_splat, v128,
        v128_load,
    };
    let ptr = col.as_ptr();
    let v_lo = u8x16_splat(lo);
    let v_hi = u8x16_splat(hi);
    // SAFETY: `col` is `&[u8; 64]`, guaranteeing four 16-byte readable spans starting at `ptr`.
    unsafe {
        let raw0 = v128_load(ptr.cast::<v128>());
        let raw1 = v128_load(ptr.add(16).cast::<v128>());
        let raw2 = v128_load(ptr.add(32).cast::<v128>());
        let raw3 = v128_load(ptr.add(48).cast::<v128>());
        let (c0, c1, c2, c3) = if lo == hi {
            (
                u8x16_eq(raw0, v_lo),
                u8x16_eq(raw1, v_lo),
                u8x16_eq(raw2, v_lo),
                u8x16_eq(raw3, v_lo),
            )
        } else if lo == 0 {
            (
                u8x16_le(raw0, v_hi),
                u8x16_le(raw1, v_hi),
                u8x16_le(raw2, v_hi),
                u8x16_le(raw3, v_hi),
            )
        } else if hi == u8::MAX {
            (
                u8x16_ge(raw0, v_lo),
                u8x16_ge(raw1, v_lo),
                u8x16_ge(raw2, v_lo),
                u8x16_ge(raw3, v_lo),
            )
        } else {
            (
                u8x16_eq(u8x16_min(u8x16_max(raw0, v_lo), v_hi), raw0),
                u8x16_eq(u8x16_min(u8x16_max(raw1, v_lo), v_hi), raw1),
                u8x16_eq(u8x16_min(u8x16_max(raw2, v_lo), v_hi), raw2),
                u8x16_eq(u8x16_min(u8x16_max(raw3, v_lo), v_hi), raw3),
            )
        };
        u64::from(u8x16_bitmask(c0))
            | (u64::from(u8x16_bitmask(c1)) << 16)
            | (u64::from(u8x16_bitmask(c2)) << 32)
            | (u64::from(u8x16_bitmask(c3)) << 48)
    }
}

/// Evaluates a closed byte interval `[lo, hi]` (`lo <= hi`) across an exact 16-byte slice
/// `col: &[u8; 16]`, returning a `u16` bitmask (`bit k == 1` iff `lo <= col[k] <= hi`,
/// `INV-SORT-U8-SIMD16-TAIL-13`).
///
/// Caller precondition: `lo <= hi`.
#[inline]
#[must_use]
#[cfg_attr(
    any(
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    ),
    expect(
        clippy::cast_ptr_alignment,
        reason = "_mm_loadu_si128 and v128_load support arbitrary unaligned byte addresses"
    )
)]
pub fn eval_u8_range_mask16_exact(col: &[u8; 16], lo: u8, hi: u8) -> u16 {
    debug_assert!(lo <= hi);
    if lo == 0 && hi == u8::MAX {
        return u16::MAX;
    }

    #[cfg(target_arch = "x86_64")]
    {
        use core::arch::x86_64::{
            __m128i, _mm_cmpeq_epi8, _mm_loadu_si128, _mm_max_epu8, _mm_min_epu8,
            _mm_movemask_epi8, _mm_set1_epi8,
        };
        // SAFETY: `col` is `&[u8; 16]`, guaranteeing a 16-byte readable span at `col.as_ptr()`.
        let bits = unsafe {
            let raw = _mm_loadu_si128(col.as_ptr().cast::<__m128i>());
            let eq = if lo == hi {
                _mm_cmpeq_epi8(raw, _mm_set1_epi8(lo.cast_signed()))
            } else if lo == 0 {
                _mm_cmpeq_epi8(_mm_min_epu8(raw, _mm_set1_epi8(hi.cast_signed())), raw)
            } else if hi == u8::MAX {
                _mm_cmpeq_epi8(_mm_max_epu8(raw, _mm_set1_epi8(lo.cast_signed())), raw)
            } else {
                let v_lo = _mm_set1_epi8(lo.cast_signed());
                let v_hi = _mm_set1_epi8(hi.cast_signed());
                _mm_cmpeq_epi8(_mm_min_epu8(_mm_max_epu8(raw, v_lo), v_hi), raw)
            };
            _mm_movemask_epi8(eq).cast_unsigned()
        };
        #[expect(
            clippy::cast_possible_truncation,
            reason = "_mm_movemask_epi8 produces a 16-bit bitmask in [0, 0xFFFF]"
        )]
        let mask = bits as u16;
        mask
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::{
            u8x16_bitmask, u8x16_eq, u8x16_ge, u8x16_le, u8x16_max, u8x16_min, u8x16_splat, v128,
            v128_load,
        };
        // SAFETY: `col` is `&[u8; 16]`, guaranteeing a 16-byte readable span at `col.as_ptr()`.
        unsafe {
            let raw = v128_load(col.as_ptr().cast::<v128>());
            let cmp = if lo == hi {
                u8x16_eq(raw, u8x16_splat(lo))
            } else if lo == 0 {
                u8x16_le(raw, u8x16_splat(hi))
            } else if hi == u8::MAX {
                u8x16_ge(raw, u8x16_splat(lo))
            } else {
                u8x16_eq(
                    u8x16_min(u8x16_max(raw, u8x16_splat(lo)), u8x16_splat(hi)),
                    raw,
                )
            };
            u8x16_bitmask(cmp)
        }
    }

    #[cfg(not(any(
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        let span = hi.wrapping_sub(lo);
        let mut mask = 0u16;
        let mut idx = 0usize;
        while idx < 16 {
            if col[idx].wrapping_sub(lo) <= span {
                mask |= 1u16 << idx;
            }
            idx += 1;
        }
        mask
    }
}

/// Evaluates a closed byte interval `[lo, hi]` (`lo <= hi`) across an exact 64-byte slice
/// `col: &[u8; 64]`, returning a `u64` bitmask (`bit k == 1` iff `lo <= col[k] <= hi`,
/// `INV-SOA-CHUNK64-EXACT64-FASTPATH`).
///
/// Specializes exact-equality (`lo == hi`, 1 SIMD op/vec) and one-sided (`lo == 0` / `hi == 255`,
/// 2 SIMD ops/vec) intervals before falling back to two-sided clamping (`3` SIMD ops/vec).
///
/// Caller precondition: `lo <= hi`.
#[inline]
#[must_use]
pub fn eval_u8_range_mask64_exact(col: &[u8; 64], lo: u8, hi: u8) -> u64 {
    debug_assert!(lo <= hi);
    if lo == 0 && hi == u8::MAX {
        return u64::MAX;
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        eval_u8_range_mask64_exact_avx2(col, lo, hi)
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        eval_u8_range_mask64_exact_wasm(col, lo, hi)
    }

    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        let span = hi.wrapping_sub(lo);
        let mut mask = 0u64;
        let mut idx = 0usize;
        while idx < 64 {
            if col[idx].wrapping_sub(lo) <= span {
                mask |= 1u64 << idx;
            }
            idx += 1;
        }
        mask
    }
}

/// Evaluates a closed byte interval `[lo, hi]` across up to 64 contiguous bytes of
/// `col`, returning a `u64` bitmask (`bit k == 1` iff `lo <= col[k] <= hi`).
///
/// On `x86_64` with `avx2`, evaluates 32 bytes per instruction via exact-equality (`lo == hi`),
/// one-sided (`lo == 0` / `hi == 255`), or two-sided unsigned clamping.
#[inline]
#[must_use]
#[cfg_attr(
    all(target_arch = "x86_64", target_feature = "avx2"),
    expect(
        clippy::cast_ptr_alignment,
        reason = "_mm256_loadu_si256 supports arbitrary unaligned byte addresses"
    )
)]
pub fn eval_u8_range_mask64(col: &[u8], lo: u8, hi: u8) -> u64 {
    if lo > hi || col.is_empty() {
        return 0;
    }
    if let Some(chunk) = col.first_chunk::<64>() {
        return eval_u8_range_mask64_exact(chunk, lo, hi);
    }
    let n = col.len().min(64);
    if lo == 0 && hi == u8::MAX {
        return if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
    }
    let mut mask = 0u64;
    let mut idx = 0usize;

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        use core::arch::x86_64::{
            __m256i, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_max_epu8, _mm256_min_epu8,
            _mm256_movemask_epi8, _mm256_set1_epi8,
        };
        // SAFETY: `cfg(target_feature = "avx2")` guarantees AVX2 register broadcast intrinsics are available.
        let (v_lo, v_hi) = unsafe {
            (
                _mm256_set1_epi8(lo.cast_signed()),
                _mm256_set1_epi8(hi.cast_signed()),
            )
        };
        let ptr = col.as_ptr();
        while idx + 32 <= n {
            // SAFETY: `idx + 32 <= n <= col.len()` guarantees 32 readable bytes at `ptr.add(idx)`.
            let chunk_mask = unsafe {
                let raw = _mm256_loadu_si256(ptr.add(idx).cast::<__m256i>());
                let in_range = if lo == hi {
                    _mm256_cmpeq_epi8(raw, v_lo)
                } else if lo == 0 {
                    _mm256_cmpeq_epi8(_mm256_min_epu8(raw, v_hi), raw)
                } else if hi == u8::MAX {
                    _mm256_cmpeq_epi8(_mm256_max_epu8(raw, v_lo), raw)
                } else {
                    _mm256_cmpeq_epi8(_mm256_min_epu8(_mm256_max_epu8(raw, v_lo), v_hi), raw)
                };
                _mm256_movemask_epi8(in_range).cast_unsigned()
            };
            mask |= u64::from(chunk_mask) << idx;
            idx += 32;
        }
    }

    while let Some(chunk16) = col.get(idx..n).and_then(|s| s.first_chunk::<16>()) {
        mask |= u64::from(eval_u8_range_mask16_exact(chunk16, lo, hi)) << idx;
        idx += 16;
    }

    let span = hi.wrapping_sub(lo);
    while idx < n {
        if col[idx].wrapping_sub(lo) <= span {
            mask |= 1u64 << idx;
        }
        idx += 1;
    }
    mask
}

/// Evaluates a closed `u16` interval `[lo, hi]` (`lo <= hi`) across an exact 16-element slice
/// `slice: &[u16; 16]`, returning a `u16` bitmask (`bit k == 1` iff `lo <= slice[k] <= hi`,
/// `INV-SORT-U16-SIMD16-TAIL-14`).
///
/// Caller precondition: `lo <= hi`.
#[inline]
#[must_use]
#[cfg_attr(
    any(
        all(target_arch = "x86_64", target_feature = "sse4.1"),
        all(target_arch = "wasm32", target_feature = "simd128")
    ),
    expect(
        clippy::cast_ptr_alignment,
        reason = "_mm_loadu_si128 and v128_load support arbitrary unaligned byte addresses"
    )
)]
pub fn eval_u16_range_mask16_exact(slice: &[u16; 16], lo: u16, hi: u16) -> u16 {
    debug_assert!(lo <= hi);
    if lo == 0 && hi == u16::MAX {
        return u16::MAX;
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "sse4.1"))]
    {
        use core::arch::x86_64::{
            __m128i, _mm_cmpeq_epi16, _mm_loadu_si128, _mm_max_epu16, _mm_min_epu16,
            _mm_movemask_epi8, _mm_packs_epi16, _mm_set1_epi16,
        };
        let ptr = slice.as_ptr();
        // SAFETY: `slice` is `&[u16; 16]`, guaranteeing two 16-byte (`8 x u16`) readable spans at `ptr` and `ptr.add(8)`.
        let bits = unsafe {
            let v_lo = _mm_set1_epi16(lo.cast_signed());
            let v_hi = _mm_set1_epi16(hi.cast_signed());
            let raw0 = _mm_loadu_si128(ptr.cast::<__m128i>());
            let raw1 = _mm_loadu_si128(ptr.add(8).cast::<__m128i>());
            let (eq0, eq1) = if lo == hi {
                (_mm_cmpeq_epi16(raw0, v_lo), _mm_cmpeq_epi16(raw1, v_lo))
            } else if lo == 0 {
                (
                    _mm_cmpeq_epi16(_mm_min_epu16(raw0, v_hi), raw0),
                    _mm_cmpeq_epi16(_mm_min_epu16(raw1, v_hi), raw1),
                )
            } else if hi == u16::MAX {
                (
                    _mm_cmpeq_epi16(_mm_max_epu16(raw0, v_lo), raw0),
                    _mm_cmpeq_epi16(_mm_max_epu16(raw1, v_lo), raw1),
                )
            } else {
                (
                    _mm_cmpeq_epi16(_mm_min_epu16(_mm_max_epu16(raw0, v_lo), v_hi), raw0),
                    _mm_cmpeq_epi16(_mm_min_epu16(_mm_max_epu16(raw1, v_lo), v_hi), raw1),
                )
            };
            _mm_movemask_epi8(_mm_packs_epi16(eq0, eq1)).cast_unsigned()
        };
        #[expect(
            clippy::cast_possible_truncation,
            reason = "_mm_movemask_epi8 produces a 16-bit bitmask in [0, 0xFFFF]"
        )]
        let mask = bits as u16;
        mask
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::{
            i8x16_bitmask, i8x16_narrow_i16x8, u16x8_eq, u16x8_ge, u16x8_le, u16x8_max, u16x8_min,
            u16x8_splat, v128, v128_load,
        };
        let ptr = slice.as_ptr();
        let v_lo = u16x8_splat(lo);
        let v_hi = u16x8_splat(hi);
        // SAFETY: `slice` is `&[u16; 16]`, guaranteeing two 16-byte (`8 x u16`) readable spans at `ptr` and `ptr.add(8)`.
        unsafe {
            let raw0 = v128_load(ptr.cast::<v128>());
            let raw1 = v128_load(ptr.add(8).cast::<v128>());
            let (eq0, eq1) = if lo == hi {
                (u16x8_eq(raw0, v_lo), u16x8_eq(raw1, v_lo))
            } else if lo == 0 {
                (u16x8_le(raw0, v_hi), u16x8_le(raw1, v_hi))
            } else if hi == u16::MAX {
                (u16x8_ge(raw0, v_lo), u16x8_ge(raw1, v_lo))
            } else {
                (
                    u16x8_eq(u16x8_min(u16x8_max(raw0, v_lo), v_hi), raw0),
                    u16x8_eq(u16x8_min(u16x8_max(raw1, v_lo), v_hi), raw1),
                )
            };
            i8x16_bitmask(i8x16_narrow_i16x8(eq0, eq1))
        }
    }

    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "sse4.1"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        let span = hi.wrapping_sub(lo);
        let mut mask = 0u16;
        let mut i = 0usize;
        while i < 16 {
            if slice[i].wrapping_sub(lo) <= span {
                mask |= 1u16 << i;
            }
            i += 1;
        }
        mask
    }
}

/// Scalar reference implementation for [`eval_u16_range_mask64`].
#[inline]
#[must_use]
pub const fn eval_u16_range_mask64_scalar(slice: &[u16], lo: u16, hi: u16) -> u64 {
    if lo > hi {
        return 0;
    }
    let n = if slice.len() < 64 { slice.len() } else { 64 };
    let span = hi.wrapping_sub(lo);
    let mut mask = 0u64;
    let mut i = 0usize;
    while i < n {
        if slice[i].wrapping_sub(lo) <= span {
            mask |= 1u64 << i;
        }
        i += 1;
    }
    mask
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
#[must_use]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "_mm256_loadu_si256 supports arbitrary unaligned byte addresses"
)]
fn eval_u16_range_mask64_exact_avx2(slice: &[u16; 64], lo: u16, hi: u16) -> u64 {
    use core::arch::x86_64::{
        __m256i, _mm256_cmpeq_epi16, _mm256_loadu_si256, _mm256_max_epu16, _mm256_min_epu16,
        _mm256_movemask_epi8, _mm256_packs_epi16, _mm256_permute4x64_epi64, _mm256_set1_epi16,
    };
    let ptr = slice.as_ptr();
    // SAFETY: `slice` is `&[u16; 64]`, guaranteeing 64 `u16`s (`128` bytes = 4 `__m256i` vectors)
    // are readable starting at `ptr`.
    unsafe {
        let v_lo = _mm256_set1_epi16(lo.cast_signed());
        let v_hi = _mm256_set1_epi16(hi.cast_signed());
        let raw0 = _mm256_loadu_si256(ptr.cast::<__m256i>());
        let raw1 = _mm256_loadu_si256(ptr.add(16).cast::<__m256i>());
        let raw2 = _mm256_loadu_si256(ptr.add(32).cast::<__m256i>());
        let raw3 = _mm256_loadu_si256(ptr.add(48).cast::<__m256i>());

        let (eq0, eq1, eq2, eq3) = if lo == hi {
            (
                _mm256_cmpeq_epi16(raw0, v_lo),
                _mm256_cmpeq_epi16(raw1, v_lo),
                _mm256_cmpeq_epi16(raw2, v_lo),
                _mm256_cmpeq_epi16(raw3, v_lo),
            )
        } else if lo == 0 {
            (
                _mm256_cmpeq_epi16(_mm256_min_epu16(raw0, v_hi), raw0),
                _mm256_cmpeq_epi16(_mm256_min_epu16(raw1, v_hi), raw1),
                _mm256_cmpeq_epi16(_mm256_min_epu16(raw2, v_hi), raw2),
                _mm256_cmpeq_epi16(_mm256_min_epu16(raw3, v_hi), raw3),
            )
        } else if hi == u16::MAX {
            (
                _mm256_cmpeq_epi16(_mm256_max_epu16(raw0, v_lo), raw0),
                _mm256_cmpeq_epi16(_mm256_max_epu16(raw1, v_lo), raw1),
                _mm256_cmpeq_epi16(_mm256_max_epu16(raw2, v_lo), raw2),
                _mm256_cmpeq_epi16(_mm256_max_epu16(raw3, v_lo), raw3),
            )
        } else {
            (
                _mm256_cmpeq_epi16(_mm256_min_epu16(_mm256_max_epu16(raw0, v_lo), v_hi), raw0),
                _mm256_cmpeq_epi16(_mm256_min_epu16(_mm256_max_epu16(raw1, v_lo), v_hi), raw1),
                _mm256_cmpeq_epi16(_mm256_min_epu16(_mm256_max_epu16(raw2, v_lo), v_hi), raw2),
                _mm256_cmpeq_epi16(_mm256_min_epu16(_mm256_max_epu16(raw3, v_lo), v_hi), raw3),
            )
        };

        let p01 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi16(eq0, eq1));
        let p23 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi16(eq2, eq3));
        let m0 = u64::from(_mm256_movemask_epi8(p01).cast_unsigned());
        let m1 = u64::from(_mm256_movemask_epi8(p23).cast_unsigned());
        m0 | (m1 << 32)
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
#[must_use]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "v128_load supports arbitrary unaligned byte addresses"
)]
fn eval_u16_range_mask64_exact_wasm(slice: &[u16; 64], lo: u16, hi: u16) -> u64 {
    use core::arch::wasm32::{
        i8x16_bitmask, i8x16_narrow_i16x8, u16x8_eq, u16x8_ge, u16x8_le, u16x8_max, u16x8_min,
        u16x8_splat, v128, v128_load,
    };
    let ptr = slice.as_ptr();
    let v_lo = u16x8_splat(lo);
    let v_hi = u16x8_splat(hi);
    // SAFETY: `slice` is `&[u16; 64]`, guaranteeing 64 `u16`s (`128` bytes = 8 `v128` vectors)
    // are readable starting at `ptr`.
    unsafe {
        let mut mask = 0u64;
        let mut idx = 0usize;
        while idx < 64 {
            let raw0 = v128_load(ptr.add(idx).cast::<v128>());
            let raw1 = v128_load(ptr.add(idx + 8).cast::<v128>());
            let (eq0, eq1) = if lo == hi {
                (u16x8_eq(raw0, v_lo), u16x8_eq(raw1, v_lo))
            } else if lo == 0 {
                (u16x8_le(raw0, v_hi), u16x8_le(raw1, v_hi))
            } else if hi == u16::MAX {
                (u16x8_ge(raw0, v_lo), u16x8_ge(raw1, v_lo))
            } else {
                (
                    u16x8_eq(u16x8_min(u16x8_max(raw0, v_lo), v_hi), raw0),
                    u16x8_eq(u16x8_min(u16x8_max(raw1, v_lo), v_hi), raw1),
                )
            };
            let m = u64::from(i8x16_bitmask(i8x16_narrow_i16x8(eq0, eq1)));
            mask |= m << idx;
            idx += 16;
        }
        mask
    }
}

/// Evaluates a closed `u16` interval `[lo, hi]` (`lo <= hi`) across an exact 64-element slice
/// `slice: &[u16; 64]`, returning a `u64` bitmask (`bit k == 1` iff `lo <= slice[k] <= hi`,
/// `INV-SOA-CHUNK64-EXACT64-FASTPATH`).
///
/// Specializes exact-equality (`lo == hi`, 1 SIMD op/vec) and one-sided (`lo == 0` / `hi == u16::MAX`,
/// 2 SIMD ops/vec) intervals before falling back to two-sided clamping.
///
/// Caller precondition: `lo <= hi`.
#[inline]
#[must_use]
pub fn eval_u16_range_mask64_exact(slice: &[u16; 64], lo: u16, hi: u16) -> u64 {
    debug_assert!(lo <= hi);
    if lo == 0 && hi == u16::MAX {
        return u64::MAX;
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        eval_u16_range_mask64_exact_avx2(slice, lo, hi)
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        eval_u16_range_mask64_exact_wasm(slice, lo, hi)
    }

    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        eval_u16_range_mask64_scalar(slice, lo, hi)
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "_mm256_loadu_si256 supports arbitrary unaligned byte addresses"
)]
#[inline]
fn eval_u16_range_mask64_avx2_prefix(slice: &[u16], n: usize, lo: u16, hi: u16) -> (u64, usize) {
    use core::arch::x86_64::{
        __m256i, _mm256_cmpeq_epi16, _mm256_loadu_si256, _mm256_max_epu16, _mm256_min_epu16,
        _mm256_movemask_epi8, _mm256_packs_epi16, _mm256_permute4x64_epi64, _mm256_set1_epi16,
    };
    let mut mask = 0u64;
    let mut idx = 0usize;
    // SAFETY: `cfg(target_feature = "avx2")` guarantees AVX2 register broadcast intrinsics are available.
    let (v_lo, v_hi) = unsafe {
        (
            _mm256_set1_epi16(lo.cast_signed()),
            _mm256_set1_epi16(hi.cast_signed()),
        )
    };
    let ptr = slice.as_ptr();
    while idx + 32 <= n {
        // SAFETY: `idx + 32 <= n <= slice.len()` guarantees 32 readable `u16`s (`64` bytes) at `ptr.add(idx)`.
        let chunk_mask = unsafe {
            let raw0 = _mm256_loadu_si256(ptr.add(idx).cast::<__m256i>());
            let raw1 = _mm256_loadu_si256(ptr.add(idx + 16).cast::<__m256i>());
            let (eq0, eq1) = if lo == hi {
                (
                    _mm256_cmpeq_epi16(raw0, v_lo),
                    _mm256_cmpeq_epi16(raw1, v_lo),
                )
            } else if lo == 0 {
                (
                    _mm256_cmpeq_epi16(_mm256_min_epu16(raw0, v_hi), raw0),
                    _mm256_cmpeq_epi16(_mm256_min_epu16(raw1, v_hi), raw1),
                )
            } else if hi == u16::MAX {
                (
                    _mm256_cmpeq_epi16(_mm256_max_epu16(raw0, v_lo), raw0),
                    _mm256_cmpeq_epi16(_mm256_max_epu16(raw1, v_lo), raw1),
                )
            } else {
                (
                    _mm256_cmpeq_epi16(_mm256_min_epu16(_mm256_max_epu16(raw0, v_lo), v_hi), raw0),
                    _mm256_cmpeq_epi16(_mm256_min_epu16(_mm256_max_epu16(raw1, v_lo), v_hi), raw1),
                )
            };
            let p01 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi16(eq0, eq1));
            _mm256_movemask_epi8(p01).cast_unsigned()
        };
        mask |= u64::from(chunk_mask) << idx;
        idx += 32;
    }
    (mask, idx)
}

/// Evaluates a closed `u16` interval `[lo, hi]` across up to 64 contiguous elements of `slice`,
/// returning a `u64` bitmask (`bit k == 1` iff `lo <= slice[k] <= hi`, `INV-SIMD-U16-RANGE-MASK64`).
///
/// - On `x86_64` with `avx2`, evaluates 32 `u16` lanes per iteration via exact-equality (`lo == hi`),
///   one-sided (`lo == 0` / `hi == u16::MAX`), or two-sided unsigned clamping, with a dedicated 64-element fast path.
/// - On `wasm32` with `simd128`, evaluates 16 `u16` lanes per iteration.
#[inline]
#[must_use]
pub fn eval_u16_range_mask64(slice: &[u16], lo: u16, hi: u16) -> u64 {
    if lo > hi || slice.is_empty() {
        return 0;
    }
    if let Some(chunk) = slice.first_chunk::<64>() {
        return eval_u16_range_mask64_exact(chunk, lo, hi);
    }
    let n = slice.len().min(64);
    if lo == 0 && hi == u16::MAX {
        return if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    let (mut mask, mut idx) = eval_u16_range_mask64_avx2_prefix(slice, n, lo, hi);
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    let (mut mask, mut idx) = (0u64, 0usize);

    while let Some(chunk16) = slice.get(idx..n).and_then(|s| s.first_chunk::<16>()) {
        mask |= u64::from(eval_u16_range_mask16_exact(chunk16, lo, hi)) << idx;
        idx += 16;
    }

    let span = hi.wrapping_sub(lo);
    while idx < n {
        if slice[idx].wrapping_sub(lo) <= span {
            mask |= 1u64 << idx;
        }
        idx += 1;
    }
    mask
}

/// Scalar reference implementation for [`eval_u32_adj_diff_range_mask64`].
///
/// Evaluates `lo <= offsets[i + 1].wrapping_sub(offsets[i]) <= hi` for `i in 0..64` (bounded by
/// `offsets.len().saturating_sub(1)`) on active bits of `active_mask` (`INV-SIMD-ADJ-DIFF-64`).
#[inline]
#[must_use]
pub const fn eval_u32_adj_diff_range_mask64_scalar(
    offsets: &[u32],
    lo: u32,
    hi: u32,
    active_mask: u64,
) -> u64 {
    if lo > hi || active_mask == 0 || offsets.len() < 2 {
        return 0;
    }
    let avail = offsets.len() - 1;
    let n = if avail < 64 { avail } else { 64 };
    let valid_mask = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
    let mut rem = active_mask & valid_mask;
    if lo == 0 && hi == u32::MAX {
        return rem;
    }
    let span = hi.wrapping_sub(lo);
    let mut out = 0u64;
    while rem != 0 {
        let i = rem.trailing_zeros() as usize;
        rem &= rem - 1;
        let diff = offsets[i + 1].wrapping_sub(offsets[i]);
        if diff.wrapping_sub(lo) <= span {
            out |= 1u64 << i;
        }
    }
    out
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
#[must_use]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "_mm256_loadu_si256 supports arbitrary unaligned byte addresses"
)]
#[expect(
    clippy::cast_possible_truncation,
    reason = "_mm256_movemask_ps returns an 8-bit mask in 0..=255, which fits losslessly in u8"
)]
fn eval_u32_adj_diff_range_mask64_exact_avx2(
    offsets: &[u32; 65],
    lo: u32,
    hi: u32,
    active_mask: u64,
) -> u64 {
    use core::arch::x86_64::{
        __m256i, _mm256_castsi256_ps, _mm256_cmpgt_epi32, _mm256_loadu_si256, _mm256_movemask_ps,
        _mm256_set1_epi32, _mm256_sub_epi32,
    };

    const SIGN_BIT: u32 = 0x8000_0000;
    let ptr = offsets.as_ptr();
    let span = hi.wrapping_sub(lo);
    // SAFETY: `avx2` is enabled on this target. `offsets` is `&[u32; 65]`, so for every `k in 0..8`
    // (`base = k * 8 <= 56`), `ptr.add(base)` and `ptr.add(base + 1)` each address 8 initialized `u32` lanes.
    unsafe {
        let v_lo_biased = _mm256_set1_epi32((lo ^ SIGN_BIT).cast_signed());
        let v_span_biased = _mm256_set1_epi32((span ^ SIGN_BIT).cast_signed());
        let mut out = 0u64;
        let mut k = 0usize;
        while k < 8 {
            let oct_active = (active_mask >> (k * 8)) as u8;
            if oct_active != 0 {
                let base = k * 8;
                let v_cur = _mm256_loadu_si256(ptr.add(base).cast::<__m256i>());
                let v_next = _mm256_loadu_si256(ptr.add(base + 1).cast::<__m256i>());
                let v_diff = _mm256_sub_epi32(v_next, v_cur);
                let v_u = _mm256_sub_epi32(v_diff, v_lo_biased);
                let v_out = _mm256_cmpgt_epi32(v_u, v_span_biased);
                let out_bits = _mm256_movemask_ps(_mm256_castsi256_ps(v_out)).cast_unsigned() as u8;
                let in_bits = (!out_bits) & oct_active;
                out |= u64::from(in_bits) << (k * 8);
            }
            k += 1;
        }
        out
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
#[must_use]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "v128_load supports arbitrary unaligned byte addresses"
)]
fn eval_u32_adj_diff_range_mask64_exact_wasm(
    offsets: &[u32; 65],
    lo: u32,
    hi: u32,
    active_mask: u64,
) -> u64 {
    use core::arch::wasm32::{i32x4_bitmask, i32x4_sub, u32x4_le, u32x4_splat, v128, v128_load};

    let ptr = offsets.as_ptr();
    let v_lo = u32x4_splat(lo);
    let v_span = u32x4_splat(hi.wrapping_sub(lo));
    let mut out = 0u64;
    let mut q = 0usize;
    // SAFETY: `offsets` is `&[u32; 65]`, so for every `q in 0..16` (`base = q * 4 <= 60`),
    // `ptr.add(base)` and `ptr.add(base + 1)` each address 4 initialized `u32` lanes.
    unsafe {
        while q < 16 {
            let nib_active = ((active_mask >> (q * 4)) as u8) & 0x0F;
            if nib_active != 0 {
                let base = q * 4;
                let v_cur = v128_load(ptr.add(base).cast::<v128>());
                let v_next = v128_load(ptr.add(base + 1).cast::<v128>());
                let v_diff = i32x4_sub(v_next, v_cur);
                let v_u = i32x4_sub(v_diff, v_lo);
                let in_bits = i32x4_bitmask(u32x4_le(v_u, v_span)) & nib_active;
                out |= u64::from(in_bits) << (q * 4);
            }
            q += 1;
        }
    }
    out
}

/// Evaluates `lo <= offsets[i + 1].wrapping_sub(offsets[i]) <= hi` across up to 64 adjacent `u32`
/// pairs in `offsets`, gated by `active_mask` (`INV-SIMD-ADJ-DIFF-64`).
///
/// - On `x86_64` with `avx2`, evaluates 8 adjacent differences per `__m256i` octet, skipping
///   inactive octets where `((active_mask >> (k * 8)) as u8) == 0`.
/// - On `wasm32` with `simd128`, evaluates 4 adjacent differences per `v128` nibble, skipping
///   inactive nibbles.
#[inline]
#[must_use]
pub fn eval_u32_adj_diff_range_mask64(offsets: &[u32], lo: u32, hi: u32, active_mask: u64) -> u64 {
    if lo > hi || active_mask == 0 || offsets.len() < 2 {
        return 0;
    }
    if lo == 0 && hi == u32::MAX {
        let n = (offsets.len() - 1).min(64);
        let valid_mask = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
        return active_mask & valid_mask;
    }
    if let Some(chunk65) = offsets.first_chunk::<65>() {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            return eval_u32_adj_diff_range_mask64_exact_avx2(chunk65, lo, hi, active_mask);
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            return eval_u32_adj_diff_range_mask64_exact_wasm(chunk65, lo, hi, active_mask);
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", target_feature = "avx2"),
            all(target_arch = "wasm32", target_feature = "simd128")
        )))]
        {
            return eval_u32_adj_diff_range_mask64_scalar(chunk65, lo, hi, active_mask);
        }
    }
    eval_u32_adj_diff_range_mask64_scalar(offsets, lo, hi, active_mask)
}

/// Scalar reference implementation for [`eval_u8_coupled_lut32_ge_mask64`].
#[inline]
#[must_use]
pub const fn eval_u8_coupled_lut32_ge_mask64_scalar(
    val_col: &[u8],
    idx_col: &[u8],
    lut32: &[u8; 32],
) -> u64 {
    let min_len = if val_col.len() < idx_col.len() {
        val_col.len()
    } else {
        idx_col.len()
    };
    let n = if min_len < 64 { min_len } else { 64 };
    let mut mask = 0u64;
    let mut i = 0usize;
    while i < n {
        let raw_idx = idx_col[i];
        let clamped = if raw_idx < 31 { raw_idx as usize } else { 31 };
        if val_col[i] >= lut32[clamped] {
            mask |= 1u64 << i;
        }
        i += 1;
    }
    mask
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
#[must_use]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "_mm_loadu_si128 and _mm256_loadu_si256 support arbitrary unaligned byte addresses"
)]
fn eval_u8_coupled_lut32_ge_mask64_exact_avx2(
    val_col: &[u8; 64],
    idx_col: &[u8; 64],
    lut32: &[u8; 32],
) -> u64 {
    use core::arch::x86_64::{
        __m128i, __m256i, _mm_loadu_si128, _mm256_add_epi8, _mm256_broadcastsi128_si256,
        _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_max_epu8, _mm256_min_epu8,
        _mm256_movemask_epi8, _mm256_or_si256, _mm256_set1_epi8, _mm256_shuffle_epi8,
        _mm256_xor_si256,
    };
    let val_ptr = val_col.as_ptr();
    let idx_ptr = idx_col.as_ptr();
    let lut_ptr = lut32.as_ptr();
    // SAFETY: `val_col` and `idx_col` are `&[u8; 64]` (`2 * 32` bytes each) and `lut32` is
    // `&[u8; 32]` (`2 * 16` bytes).
    unsafe {
        let v_lut_lo = _mm256_broadcastsi128_si256(_mm_loadu_si128(lut_ptr.cast::<__m128i>()));
        let v_lut_hi =
            _mm256_broadcastsi128_si256(_mm_loadu_si128(lut_ptr.add(16).cast::<__m128i>()));
        let v_31 = _mm256_set1_epi8(31);
        let v_0x10 = _mm256_set1_epi8(0x10);
        let v_0x70 = _mm256_set1_epi8(0x70);

        let val0 = _mm256_loadu_si256(val_ptr.cast::<__m256i>());
        let val1 = _mm256_loadu_si256(val_ptr.add(32).cast::<__m256i>());
        let w0 = _mm256_min_epu8(_mm256_loadu_si256(idx_ptr.cast::<__m256i>()), v_31);
        let w1 = _mm256_min_epu8(_mm256_loadu_si256(idx_ptr.add(32).cast::<__m256i>()), v_31);

        let req0 = _mm256_or_si256(
            _mm256_shuffle_epi8(v_lut_lo, _mm256_add_epi8(w0, v_0x70)),
            _mm256_shuffle_epi8(
                v_lut_hi,
                _mm256_add_epi8(_mm256_xor_si256(w0, v_0x10), v_0x70),
            ),
        );
        let req1 = _mm256_or_si256(
            _mm256_shuffle_epi8(v_lut_lo, _mm256_add_epi8(w1, v_0x70)),
            _mm256_shuffle_epi8(
                v_lut_hi,
                _mm256_add_epi8(_mm256_xor_si256(w1, v_0x10), v_0x70),
            ),
        );

        let ge0 = _mm256_cmpeq_epi8(_mm256_max_epu8(val0, req0), val0);
        let ge1 = _mm256_cmpeq_epi8(_mm256_max_epu8(val1, req1), val1);
        let m0 = u64::from(_mm256_movemask_epi8(ge0).cast_unsigned());
        let m1 = u64::from(_mm256_movemask_epi8(ge1).cast_unsigned());
        m0 | (m1 << 32)
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
#[must_use]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "v128_load supports arbitrary unaligned byte addresses"
)]
fn eval_u8_coupled_lut32_ge_mask64_exact_wasm(
    val_col: &[u8; 64],
    idx_col: &[u8; 64],
    lut32: &[u8; 32],
) -> u64 {
    use core::arch::wasm32::{
        i8x16_swizzle, u8x16_bitmask, u8x16_ge, u8x16_min, u8x16_splat, v128, v128_load, v128_or,
        v128_xor,
    };
    let val_ptr = val_col.as_ptr();
    let idx_ptr = idx_col.as_ptr();
    let lut_ptr = lut32.as_ptr();
    let v_31 = u8x16_splat(31);
    let v_0x10 = u8x16_splat(0x10);
    // SAFETY: `val_col` and `idx_col` are `&[u8; 64]` and `lut32` is `&[u8; 32]`.
    unsafe {
        let v_lut_lo = v128_load(lut_ptr.cast::<v128>());
        let v_lut_hi = v128_load(lut_ptr.add(16).cast::<v128>());
        let mut mask = 0u64;
        let mut off = 0usize;
        while off < 64 {
            let val_v = v128_load(val_ptr.add(off).cast::<v128>());
            let w = u8x16_min(v128_load(idx_ptr.add(off).cast::<v128>()), v_31);
            let req = v128_or(
                i8x16_swizzle(v_lut_lo, w),
                i8x16_swizzle(v_lut_hi, v128_xor(w, v_0x10)),
            );
            let m = u64::from(u8x16_bitmask(u8x16_ge(val_v, req)));
            mask |= m << off;
            off += 16;
        }
        mask
    }
}

/// Evaluates the coupled 32-entry table threshold `val_col[k] >= lut32[idx_col[k].min(31)]`
/// across exact 64-byte slices `val_col: &[u8; 64]` and `idx_col: &[u8; 64]`, returning a `u64`
/// bitmask (`bit k == 1` iff `val_col[k] >= lut32[idx_col[k].min(31)]`).
///
/// - On `x86_64` with `avx2`, clamps `w = idx.min(31)` via `_mm256_min_epu8` and performs a
///   32-entry in-register lookup across 32 lanes simultaneously using two 128-bit-broadcast
///   `_mm256_shuffle_epi8` tables (`w + 0x70` sets bit 7 iff `w >= 16`, `(w ^ 0x10) + 0x70`
///   sets bit 7 iff `w < 16`).
/// - On `wasm32` with `simd128`, uses `i8x16_swizzle(lut_lo, w) | i8x16_swizzle(lut_hi, w ^ 0x10)`
///   followed by `u8x16_ge` + `u8x16_bitmask`.
#[inline]
#[must_use]
pub fn eval_u8_coupled_lut32_ge_mask64_exact(
    val_col: &[u8; 64],
    idx_col: &[u8; 64],
    lut32: &[u8; 32],
) -> u64 {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        eval_u8_coupled_lut32_ge_mask64_exact_avx2(val_col, idx_col, lut32)
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        eval_u8_coupled_lut32_ge_mask64_exact_wasm(val_col, idx_col, lut32)
    }

    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        eval_u8_coupled_lut32_ge_mask64_scalar(val_col, idx_col, lut32)
    }
}

/// Evaluates the coupled 32-entry table threshold `val_col[k] >= lut32[idx_col[k].min(31)]`
/// across up to 64 contiguous bytes of `val_col` and `idx_col`.
#[inline]
#[must_use]
pub fn eval_u8_coupled_lut32_ge_mask64(val_col: &[u8], idx_col: &[u8], lut32: &[u8; 32]) -> u64 {
    if let (Some(val_chunk), Some(idx_chunk)) =
        (val_col.first_chunk::<64>(), idx_col.first_chunk::<64>())
    {
        return eval_u8_coupled_lut32_ge_mask64_exact(val_chunk, idx_chunk, lut32);
    }
    eval_u8_coupled_lut32_ge_mask64_scalar(val_col, idx_col, lut32)
}

/// Evaluates an arbitrary 256-bit lookup table `lut: &[u64; 4]` across up to 64 contiguous bytes
/// of `col`, returning a `u64` bitmask (`bit k == 1` iff `(lut[col[k] >> 6] >> (col[k] & 63)) & 1 != 0`).
#[inline]
#[must_use]
pub const fn eval_u8_lut_mask64(col: &[u8], lut: &[u64; 4]) -> u64 {
    let n = if col.len() < 64 { col.len() } else { 64 };
    let mut mask = 0u64;
    let mut i = 0usize;
    while i < n {
        let b = col[i];
        if (lut[(b >> 6) as usize] & (1u64 << (b & 63))) != 0 {
            mask |= 1u64 << i;
        }
        i += 1;
    }
    mask
}

/// Issues a non-faulting L1 cache read prefetch hint for the leading byte of `slice` (`_MM_HINT_T0` on `x86_64`).
#[inline]
pub fn prefetch_read_l1(slice: &[u8]) {
    #[cfg(target_arch = "x86_64")]
    if !slice.is_empty() {
        use core::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
        // SAFETY: `_mm_prefetch` is a non-faulting CPU cache hint instruction and `slice` is non-empty.
        unsafe {
            _mm_prefetch(slice.as_ptr().cast::<i8>(), _MM_HINT_T0);
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = slice;
}

// ============================================================================
// Cross-ISA 2-Position SIMD Teddy Nibble-LUT Motif Prefilter (`INV-MOTIF-TEDDY-SIMD-3`)
// ============================================================================

/// High-nibble selector table for 26-code `Residue` (`0..=25`):
/// - High nibble `0` (`c in 0..=15`) selects bit `0` (`0x01`) of `lead_lut[c & 0x0F]`.
/// - High nibble `1` (`c in 16..=25`) selects bit `1` (`0x02`) of `lead_lut[c & 0x0F]`.
/// - High nibbles `2..=15` (`c >= 32`) select `0x00`.
const TEDDY_HI_MASK_LUT: [u8; 16] = [1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

/// Compact, `Copy` bounded code list for character-class anchors with `1..=4` allowed 5-bit residue codes.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct SmallClassCodes {
    pub codes: [u8; 4],
    pub len: u8,
}

impl SmallClassCodes {
    /// Extracts a [`SmallClassCodes`] if `allowed` has between `1` and `4` permitted residues (`None` otherwise).
    #[inline]
    #[must_use]
    pub const fn from_allowed(allowed: &[bool; Residue::COUNT]) -> Option<Self> {
        let mut codes = [0u8; 4];
        let mut count = 0usize;
        let mut idx = 0usize;
        while idx < Residue::COUNT {
            if allowed[idx] {
                if count >= 4 {
                    return None;
                }
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "idx < Residue::COUNT (26), which fits in u8"
                )]
                {
                    codes[count] = idx as u8;
                }
                count += 1;
            }
            idx += 1;
        }
        if count == 0 {
            return None;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "count is in 1..=4, which fits in u8"
        )]
        Some(Self {
            codes,
            len: count as u8,
        })
    }

    /// Computes an exact 12-lane bitmask on a packed 60-bit (`12 x 5-bit` lane) word `w60` where bit
    /// `5 * k + 4` (`k in 0..12`) is `1` if and only if the `k`-th 5-bit lane matches any code in `self`.
    #[inline]
    #[must_use]
    pub const fn lane12_eq_mask(self, w60: u64) -> u64 {
        match self.len {
            0 => 0,
            1 => packed_12x_5bit_lane_eq_mask(w60, self.codes[0]),
            2 => {
                packed_12x_5bit_lane_eq_mask(w60, self.codes[0])
                    | packed_12x_5bit_lane_eq_mask(w60, self.codes[1])
            }
            3 => {
                packed_12x_5bit_lane_eq_mask(w60, self.codes[0])
                    | packed_12x_5bit_lane_eq_mask(w60, self.codes[1])
                    | packed_12x_5bit_lane_eq_mask(w60, self.codes[2])
            }
            _ => {
                packed_12x_5bit_lane_eq_mask(w60, self.codes[0])
                    | packed_12x_5bit_lane_eq_mask(w60, self.codes[1])
                    | packed_12x_5bit_lane_eq_mask(w60, self.codes[2])
                    | packed_12x_5bit_lane_eq_mask(w60, self.codes[3])
            }
        }
    }

    /// Checks in parallel across 12 5-bit lanes (`60 bits`) whether any lane matches any code in `self`.
    #[inline]
    #[must_use]
    pub const fn has_lane12_eq(self, w60: u64) -> bool {
        self.lane12_eq_mask(w60) != 0
    }

    /// Computes an exact 8-lane bitmask on a packed 40-bit (`8 x 5-bit` lane) word `w` where bit
    /// `5 * k + 4` (`k in 0..8`) is `1` if and only if the `k`-th 5-bit lane matches any code in `self`.
    #[inline]
    #[must_use]
    pub const fn lane8_eq_mask(self, w: u64) -> u64 {
        match self.len {
            0 => 0,
            1 => packed_8x_5bit_lane_eq_mask(w, self.codes[0]),
            2 => {
                packed_8x_5bit_lane_eq_mask(w, self.codes[0])
                    | packed_8x_5bit_lane_eq_mask(w, self.codes[1])
            }
            3 => {
                packed_8x_5bit_lane_eq_mask(w, self.codes[0])
                    | packed_8x_5bit_lane_eq_mask(w, self.codes[1])
                    | packed_8x_5bit_lane_eq_mask(w, self.codes[2])
            }
            _ => {
                packed_8x_5bit_lane_eq_mask(w, self.codes[0])
                    | packed_8x_5bit_lane_eq_mask(w, self.codes[1])
                    | packed_8x_5bit_lane_eq_mask(w, self.codes[2])
                    | packed_8x_5bit_lane_eq_mask(w, self.codes[3])
            }
        }
    }

    /// Checks in parallel across 8 5-bit lanes (`40 bits`) whether any lane matches any code in `self`.
    #[inline]
    #[must_use]
    pub const fn has_lane8_eq(self, w: u64) -> bool {
        self.lane8_eq_mask(w) != 0
    }
}

/// Precomputed 16-byte Nibble-LUTs (`_mm256_shuffle_epi8` / `vqtbl1q_u8` / `i8x16_swizzle`) and
/// 32-bit character-class masks for 2-position SIMD Teddy motif prefiltering (`INV-MOTIF-TEDDY-SIMD-3`).
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct TeddyAnchorMasks {
    pub lead_lut: [u8; 16],
    pub trail_lut: [u8; 16],
    pub lead_mask32: u32,
    pub trail_mask32: u32,
    pub delta: u8,
    pub lead_single_code: Option<u8>,
    pub trail_single_code: Option<u8>,
    pub lead_small_class: Option<SmallClassCodes>,
    pub trail_small_class: Option<SmallClassCodes>,
}

impl TeddyAnchorMasks {
    /// Builds `TeddyAnchorMasks` for two residue character classes separated by fixed offset `delta`.
    #[inline]
    #[must_use]
    pub const fn new(
        lead_allowed: &[bool; Residue::COUNT],
        trail_allowed: &[bool; Residue::COUNT],
        delta: u8,
    ) -> Self {
        let mut lead_lut = [0u8; 16];
        let mut trail_lut = [0u8; 16];
        let mut lead_mask32 = 0u32;
        let mut trail_mask32 = 0u32;
        let mut lead_count = 0u8;
        let mut trail_count = 0u8;
        let mut lead_last = 0u8;
        let mut trail_last = 0u8;

        let mut idx = 0usize;
        while idx < Residue::COUNT {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "idx < Residue::COUNT (26), which fits in u8"
            )]
            let code = idx as u8;
            if lead_allowed[idx] {
                lead_mask32 |= 1u32 << idx;
                lead_count += 1;
                lead_last = code;
            }
            if trail_allowed[idx] {
                trail_mask32 |= 1u32 << idx;
                trail_count += 1;
                trail_last = code;
            }
            idx += 1;
        }

        let mut k = 0usize;
        while k < 16 {
            let mut l_bits = if lead_allowed[k] { 1u8 } else { 0u8 };
            let mut t_bits = if trail_allowed[k] { 1u8 } else { 0u8 };
            if k + 16 < Residue::COUNT {
                if lead_allowed[k + 16] {
                    l_bits |= 2u8;
                }
                if trail_allowed[k + 16] {
                    t_bits |= 2u8;
                }
            }
            lead_lut[k] = l_bits;
            trail_lut[k] = t_bits;
            k += 1;
        }

        Self {
            lead_lut,
            trail_lut,
            lead_mask32,
            trail_mask32,
            delta,
            lead_single_code: if lead_count == 1 {
                Some(lead_last)
            } else {
                None
            },
            trail_single_code: if trail_count == 1 {
                Some(trail_last)
            } else {
                None
            },
            lead_small_class: SmallClassCodes::from_allowed(lead_allowed),
            trail_small_class: SmallClassCodes::from_allowed(trail_allowed),
        }
    }
}

/// Scalar reference implementation returning the first index `i` in `0..residues.len() - delta`
/// where `residues[i]` is in `masks.lead_mask32` and `residues[i + delta]` is in `masks.trail_mask32`.
#[inline]
#[must_use]
pub const fn find_teddy_pair_candidates_scalar(
    residues: &[u8],
    masks: &TeddyAnchorMasks,
) -> Option<usize> {
    let delta = masks.delta as usize;
    if residues.len() <= delta {
        return None;
    }
    let limit = residues.len() - delta;
    let mut i = 0usize;
    while i < limit {
        let a = residues[i];
        let b = residues[i + delta];
        if a < 26
            && b < 26
            && (masks.lead_mask32 & (1u32 << a)) != 0
            && (masks.trail_mask32 & (1u32 << b)) != 0
        {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Scans `residues` for the first position `i` where `residues[i]` matches the `lead` character
/// class and `residues[i + masks.delta]` matches the `trail` character class using cross-ISA
/// SIMD Nibble-LUT shuffles (`AVX2`, `SSSE3`, `NEON`, `wasm32 simd128`) or scalar fallback.
#[inline]
#[must_use]
pub fn find_teddy_pair_candidates(residues: &[u8], masks: &TeddyAnchorMasks) -> Option<usize> {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        find_teddy_pair_candidates_avx2(residues, masks)
    }
    #[cfg(all(
        target_arch = "x86_64",
        not(target_feature = "avx2"),
        target_feature = "ssse3"
    ))]
    {
        find_teddy_pair_candidates_ssse3(residues, masks)
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        find_teddy_pair_candidates_neon(residues, masks)
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        find_teddy_pair_candidates_wasm_simd128(residues, masks)
    }
    #[cfg(not(any(
        all(
            target_arch = "x86_64",
            any(target_feature = "avx2", target_feature = "ssse3")
        ),
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        find_teddy_pair_candidates_scalar(residues, masks)
    }
}

/// Zero-copy wrapper around [`find_teddy_pair_candidates`] operating on `&[Residue]`.
#[inline]
#[must_use]
pub fn find_teddy_pair_in_residues(seq: &[Residue], masks: &TeddyAnchorMasks) -> Option<usize> {
    find_teddy_pair_candidates(residue_slice_as_u8(seq), masks)
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
#[must_use]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "_mm256_loadu_si256 and _mm_loadu_si128 support arbitrary unaligned byte addresses"
)]
fn find_teddy_pair_candidates_avx2(residues: &[u8], masks: &TeddyAnchorMasks) -> Option<usize> {
    use core::arch::x86_64::{
        __m128i, __m256i, _mm_loadu_si128, _mm256_and_si256, _mm256_broadcastsi128_si256,
        _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_movemask_epi8, _mm256_or_si256,
        _mm256_set1_epi8, _mm256_setzero_si256, _mm256_shuffle_epi8, _mm256_srli_epi16,
    };

    let delta = masks.delta as usize;
    if residues.len() <= delta {
        return None;
    }
    let limit = residues.len() - delta;
    let mut idx = 0usize;
    let ptr = residues.as_ptr();

    // SAFETY: `avx2` is enabled on this target. `_mm_loadu_si128` reads 16 initialized bytes from
    // `masks.lead_lut`, `masks.trail_lut`, and `TEDDY_HI_MASK_LUT`.
    let (v_lead_lut, v_trail_lut, v_hi_lut, v_0f, v_zero) = unsafe {
        (
            _mm256_broadcastsi128_si256(_mm_loadu_si128(masks.lead_lut.as_ptr().cast::<__m128i>())),
            _mm256_broadcastsi128_si256(_mm_loadu_si128(
                masks.trail_lut.as_ptr().cast::<__m128i>(),
            )),
            _mm256_broadcastsi128_si256(_mm_loadu_si128(
                TEDDY_HI_MASK_LUT.as_ptr().cast::<__m128i>(),
            )),
            _mm256_set1_epi8(0x0F),
            _mm256_setzero_si256(),
        )
    };

    while idx + 32 <= limit {
        // SAFETY: `idx + 32 <= limit == residues.len() - delta` guarantees 32 readable bytes
        // at both `ptr.add(idx)` and `ptr.add(idx + delta)`.
        let hit_mask = unsafe {
            let va = _mm256_loadu_si256(ptr.add(idx).cast::<__m256i>());
            let vb = _mm256_loadu_si256(ptr.add(idx + delta).cast::<__m256i>());

            let va_lo = _mm256_and_si256(va, v_0f);
            let va_hi = _mm256_and_si256(_mm256_srli_epi16(va, 4), v_0f);
            let lead_bits = _mm256_and_si256(
                _mm256_shuffle_epi8(v_lead_lut, va_lo),
                _mm256_shuffle_epi8(v_hi_lut, va_hi),
            );

            let vb_lo = _mm256_and_si256(vb, v_0f);
            let vb_hi = _mm256_and_si256(_mm256_srli_epi16(vb, 4), v_0f);
            let trail_bits = _mm256_and_si256(
                _mm256_shuffle_epi8(v_trail_lut, vb_lo),
                _mm256_shuffle_epi8(v_hi_lut, vb_hi),
            );

            let either_zero = _mm256_or_si256(
                _mm256_cmpeq_epi8(lead_bits, v_zero),
                _mm256_cmpeq_epi8(trail_bits, v_zero),
            );
            !_mm256_movemask_epi8(either_zero).cast_unsigned()
        };
        if hit_mask != 0 {
            return Some(idx + hit_mask.trailing_zeros() as usize);
        }
        idx += 32;
    }

    if idx < limit {
        return find_teddy_pair_candidates_scalar(&residues[idx..], masks).map(|rel| idx + rel);
    }
    None
}

#[cfg(all(
    target_arch = "x86_64",
    not(target_feature = "avx2"),
    target_feature = "ssse3"
))]
#[inline]
#[must_use]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "_mm_loadu_si128 supports arbitrary unaligned byte addresses"
)]
fn find_teddy_pair_candidates_ssse3(residues: &[u8], masks: &TeddyAnchorMasks) -> Option<usize> {
    use core::arch::x86_64::{
        __m128i, _mm_and_si128, _mm_cmpeq_epi8, _mm_loadu_si128, _mm_movemask_epi8, _mm_or_si128,
        _mm_set1_epi8, _mm_setzero_si128, _mm_shuffle_epi8, _mm_srli_epi16,
    };

    let delta = masks.delta as usize;
    if residues.len() <= delta {
        return None;
    }
    let limit = residues.len() - delta;
    let mut idx = 0usize;
    let ptr = residues.as_ptr();

    // SAFETY: `ssse3` (and `sse2`) is enabled on this target. `_mm_loadu_si128` reads 16 bytes
    // from `masks.lead_lut`, `masks.trail_lut`, and `TEDDY_HI_MASK_LUT`.
    let (v_lead_lut, v_trail_lut, v_hi_lut, v_0f, v_zero) = unsafe {
        (
            _mm_loadu_si128(masks.lead_lut.as_ptr().cast::<__m128i>()),
            _mm_loadu_si128(masks.trail_lut.as_ptr().cast::<__m128i>()),
            _mm_loadu_si128(TEDDY_HI_MASK_LUT.as_ptr().cast::<__m128i>()),
            _mm_set1_epi8(0x0F),
            _mm_setzero_si128(),
        )
    };

    while idx + 16 <= limit {
        // SAFETY: `idx + 16 <= limit == residues.len() - delta` guarantees 16 readable bytes
        // at both `ptr.add(idx)` and `ptr.add(idx + delta)`.
        let hit_mask = unsafe {
            let va = _mm_loadu_si128(ptr.add(idx).cast::<__m128i>());
            let vb = _mm_loadu_si128(ptr.add(idx + delta).cast::<__m128i>());

            let va_lo = _mm_and_si128(va, v_0f);
            let va_hi = _mm_and_si128(_mm_srli_epi16(va, 4), v_0f);
            let lead_bits = _mm_and_si128(
                _mm_shuffle_epi8(v_lead_lut, va_lo),
                _mm_shuffle_epi8(v_hi_lut, va_hi),
            );

            let vb_lo = _mm_and_si128(vb, v_0f);
            let vb_hi = _mm_and_si128(_mm_srli_epi16(vb, 4), v_0f);
            let trail_bits = _mm_and_si128(
                _mm_shuffle_epi8(v_trail_lut, vb_lo),
                _mm_shuffle_epi8(v_hi_lut, vb_hi),
            );

            let either_zero = _mm_or_si128(
                _mm_cmpeq_epi8(lead_bits, v_zero),
                _mm_cmpeq_epi8(trail_bits, v_zero),
            );
            (!_mm_movemask_epi8(either_zero).cast_unsigned()) & 0xFFFF
        };
        if hit_mask != 0 {
            return Some(idx + hit_mask.trailing_zeros() as usize);
        }
        idx += 16;
    }

    if idx < limit {
        return find_teddy_pair_candidates_scalar(&residues[idx..], masks).map(|rel| idx + rel);
    }
    None
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
#[must_use]
fn find_teddy_pair_candidates_neon(residues: &[u8], masks: &TeddyAnchorMasks) -> Option<usize> {
    use core::arch::aarch64::{
        vandq_u8, vdupq_n_u8, vld1q_u8, vmaxvq_u8, vqtbl1q_u8, vshrq_n_u8, vst1q_u8, vtstq_u8,
    };

    let delta = masks.delta as usize;
    if residues.len() <= delta {
        return None;
    }
    let limit = residues.len() - delta;
    let mut idx = 0usize;
    let ptr = residues.as_ptr();

    // SAFETY: `neon` is enabled on `aarch64`. `vld1q_u8` reads 16 initialized bytes from each LUT.
    let (v_lead_lut, v_trail_lut, v_hi_lut, v_0f) = unsafe {
        (
            vld1q_u8(masks.lead_lut.as_ptr()),
            vld1q_u8(masks.trail_lut.as_ptr()),
            vld1q_u8(TEDDY_HI_MASK_LUT.as_ptr()),
            vdupq_n_u8(0x0F),
        )
    };

    while idx + 16 <= limit {
        // SAFETY: `idx + 16 <= limit == residues.len() - delta` guarantees 16 readable bytes
        // at both `ptr.add(idx)` and `ptr.add(idx + delta)`.
        let any_hit = unsafe {
            let va = vld1q_u8(ptr.add(idx));
            let vb = vld1q_u8(ptr.add(idx + delta));

            let va_lo = vandq_u8(va, v_0f);
            let va_hi = vshrq_n_u8::<4>(va);
            let lead_ok = vtstq_u8(vqtbl1q_u8(v_lead_lut, va_lo), vqtbl1q_u8(v_hi_lut, va_hi));

            let vb_lo = vandq_u8(vb, v_0f);
            let vb_hi = vshrq_n_u8::<4>(vb);
            let trail_ok = vtstq_u8(vqtbl1q_u8(v_trail_lut, vb_lo), vqtbl1q_u8(v_hi_lut, vb_hi));

            let both_ok = vandq_u8(lead_ok, trail_ok);
            if vmaxvq_u8(both_ok) != 0 {
                let mut lanes = [0u8; 16];
                vst1q_u8(lanes.as_mut_ptr(), both_ok);
                lanes.iter().position(|&b| b != 0)
            } else {
                None
            }
        };
        if let Some(rel) = any_hit {
            return Some(idx + rel);
        }
        idx += 16;
    }

    if idx < limit {
        return find_teddy_pair_candidates_scalar(&residues[idx..], masks).map(|rel| idx + rel);
    }
    None
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
#[must_use]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "v128_load supports arbitrary unaligned byte addresses"
)]
fn find_teddy_pair_candidates_wasm_simd128(
    residues: &[u8],
    masks: &TeddyAnchorMasks,
) -> Option<usize> {
    use core::arch::wasm32::{
        i8x16_swizzle, u8x16_bitmask, u8x16_eq, u8x16_splat, u16x8_shr, v128, v128_and, v128_load,
        v128_or,
    };

    let delta = masks.delta as usize;
    if residues.len() <= delta {
        return None;
    }
    let limit = residues.len() - delta;
    let mut idx = 0usize;
    let ptr = residues.as_ptr();

    // SAFETY: `masks.lead_lut`, `masks.trail_lut`, and `TEDDY_HI_MASK_LUT` are 16-byte arrays.
    let (v_lead_lut, v_trail_lut, v_hi_lut) = unsafe {
        (
            v128_load(masks.lead_lut.as_ptr().cast::<v128>()),
            v128_load(masks.trail_lut.as_ptr().cast::<v128>()),
            v128_load(TEDDY_HI_MASK_LUT.as_ptr().cast::<v128>()),
        )
    };
    let v_0f = u8x16_splat(0x0F);
    let v_zero = u8x16_splat(0);

    while idx + 16 <= limit {
        // SAFETY: `idx + 16 <= limit == residues.len() - delta` guarantees 16 readable bytes
        // at both `ptr.add(idx)` and `ptr.add(idx + delta)`.
        let (va, vb) = unsafe {
            (
                v128_load(ptr.add(idx).cast::<v128>()),
                v128_load(ptr.add(idx + delta).cast::<v128>()),
            )
        };
        let va_lo = v128_and(va, v_0f);
        let va_hi = v128_and(u16x8_shr(va, 4), v_0f);
        let lead_bits = v128_and(
            i8x16_swizzle(v_lead_lut, va_lo),
            i8x16_swizzle(v_hi_lut, va_hi),
        );

        let vb_lo = v128_and(vb, v_0f);
        let vb_hi = v128_and(u16x8_shr(vb, 4), v_0f);
        let trail_bits = v128_and(
            i8x16_swizzle(v_trail_lut, vb_lo),
            i8x16_swizzle(v_hi_lut, vb_hi),
        );

        let either_zero = v128_or(u8x16_eq(lead_bits, v_zero), u8x16_eq(trail_bits, v_zero));
        let hit_mask = u32::from(!u8x16_bitmask(either_zero));
        if hit_mask != 0 {
            return Some(idx + hit_mask.trailing_zeros() as usize);
        }
        idx += 16;
    }

    if idx < limit {
        return find_teddy_pair_candidates_scalar(&residues[idx..], masks).map(|rel| idx + rel);
    }
    None
}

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
unsafe fn kogge_stone_e_scan_avx2(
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
fn step_score_only_row_uniform_avx2(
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
fn step_score_only_row_uniform_wasm_simd128(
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
unsafe fn kogge_stone_e_scan_i16_avx2(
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
struct Avx2RowConstsI16 {
    lut_lo: core::arch::x86_64::__m128i,
    lut_hi: core::arch::x86_64::__m128i,
    v16: core::arch::x86_64::__m128i,
    v_gap_open: core::arch::x86_64::__m256i,
    v_gap_ext: core::arch::x86_64::__m256i,
    v_e_open: core::arch::x86_64::__m256i,
    v_e_ext: core::arch::x86_64::__m256i,
    v_2e_ext: core::arch::x86_64::__m256i,
    v_4e_ext: core::arch::x86_64::__m256i,
    v_8e_ext: core::arch::x86_64::__m256i,
    v_neg_inf: core::arch::x86_64::__m256i,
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
unsafe fn step_avx2_i16_block16(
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
fn step_score_only_row_uniform_i16_avx2(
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
fn step_score_only_row_uniform_i16_wasm_simd128(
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn max_u16_64_matches_scalar_across_all_positions() {
        let mut bins = [0u16; 64];
        assert_eq!(max_u16_64(&bins), 0);
        for pos in 0u16..64 {
            bins.fill(17);
            bins[usize::from(pos)] = 65_000 + pos;
            assert_eq!(max_u16_64(&bins), max_u16_64_scalar(&bins));
        }
    }

    #[test]
    fn count_pairwise_mismatches_and_shared_matches_scalar_on_all_boundary_lengths() {
        let gap = b'-';
        for len in [
            0usize, 1, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129,
        ] {
            let mut row_a = Vec::with_capacity(len);
            let mut row_b = Vec::with_capacity(len);
            for i in 0..len {
                let a = match i % 5 {
                    0 => gap,
                    1 => b'A',
                    2 => b'C',
                    3 => b'D',
                    _ => b'E',
                };
                let b = match i % 7 {
                    0 | 5 => gap,
                    1 => b'A',
                    2 => b'F',
                    3 => b'D',
                    4 => b'G',
                    _ => b'E',
                };
                row_a.push(a);
                row_b.push(b);
            }
            assert_eq!(
                count_pairwise_mismatches_and_shared(&row_a, &row_b, gap),
                count_pairwise_mismatches_and_shared_scalar(&row_a, &row_b, gap),
                "mismatch at len={len}"
            );
        }
    }

    #[test]
    fn first_mismatch_offset_matches_scalar_across_boundaries() {
        for len in [0usize, 1, 7, 8, 9, 15, 16, 31, 32, 33, 64, 65, 100] {
            let a = vec![b'A'; len];
            let mut b = vec![b'A'; len];
            assert_eq!(first_mismatch_offset(&a, &b), len);
            for diff_pos in 0..len {
                b[diff_pos] = b'W';
                assert_eq!(
                    first_mismatch_offset(&a, &b),
                    first_mismatch_offset_scalar(&a, &b),
                    "mismatch at len={len}, diff_pos={diff_pos}"
                );
                b[diff_pos] = b'A';
            }
        }
    }

    #[test]
    fn extend_residues_ascii_upper_matches_per_residue_push() {
        let mut out = b"PREFIX-".to_vec();
        let residues = Residue::ALL;
        extend_residues_ascii_upper(&mut out, &residues);
        let mut expected = b"PREFIX-".to_vec();
        for &r in &residues {
            expected.push(r.to_ascii_upper());
        }
        assert_eq!(out, expected);
    }

    #[test]
    fn packed_8x_5bit_lane_eq_mask_is_exact_without_cross_lane_borrow() {
        // Test adjacent lane values that would trigger cross-lane borrow in naive subtraction:
        // lane 0 = code, lane 1 = code ^ 1, lane 3 = code, lane 7 = code
        for code in 0u8..26 {
            let mut lanes = [0u8; 8];
            lanes[0] = code;
            lanes[1] = code ^ 1;
            lanes[2] = (code + 2) % 26;
            lanes[3] = code;
            lanes[4] = (code + 15) % 26;
            lanes[5] = code ^ 1;
            lanes[6] = (code + 7) % 26;
            lanes[7] = code;
            let mut w = 0u64;
            for (k, &v) in lanes.iter().enumerate() {
                w |= u64::from(v) << (5 * k);
            }
            let mask = packed_8x_5bit_lane_eq_mask(w, code);
            for (k, &v) in lanes.iter().enumerate() {
                let bit_set = (mask & (1u64 << (5 * k + 4))) != 0;
                assert_eq!(bit_set, v == code, "mismatch at code={code}, lane={k}");
            }
        }
    }

    #[test]
    fn find_teddy_pair_candidates_matches_scalar_across_all_residues_and_lengths() {
        let mut lead = [false; Residue::COUNT];
        let mut trail = [false; Residue::COUNT];
        // Include both low-nibble (< 16) and high-nibble (16..26) residues to verify cross-nibble matching:
        lead[Residue::C.as_usize()] = true; // < 16
        lead[Residue::W.as_usize()] = true; // >= 16
        trail[Residue::H.as_usize()] = true; // < 16
        trail[Residue::Y.as_usize()] = true; // >= 16

        for delta in [1u8, 3, 7, 13, 16, 31] {
            let masks = TeddyAnchorMasks::new(&lead, &trail, delta);
            for len in [0usize, 1, 3, 15, 16, 17, 31, 32, 33, 63, 64, 65, 97] {
                let mut buf = vec![Residue::A.as_u8(); len];
                assert_eq!(
                    find_teddy_pair_candidates(&buf, &masks),
                    find_teddy_pair_candidates_scalar(&buf, &masks)
                );
                let d = usize::from(delta);
                if len > d {
                    for pos in 0..(len - d) {
                        // Test low-nibble lead + high-nibble trail, and vice-versa
                        for (l_code, t_code) in [
                            (Residue::C.as_u8(), Residue::Y.as_u8()),
                            (Residue::W.as_u8(), Residue::H.as_u8()),
                        ] {
                            buf[pos] = l_code;
                            buf[pos + d] = t_code;
                            assert_eq!(
                                find_teddy_pair_candidates(&buf, &masks),
                                Some(pos),
                                "failed at delta={delta}, len={len}, pos={pos}"
                            );
                            assert_eq!(
                                find_teddy_pair_candidates(&buf, &masks),
                                find_teddy_pair_candidates_scalar(&buf, &masks)
                            );
                            buf[pos] = Residue::A.as_u8();
                            buf[pos + d] = Residue::A.as_u8();
                        }
                    }
                }
            }
        }

        // Also test delta = 0 (single-position anchor where lead == trail):
        let masks0 = TeddyAnchorMasks::new(&lead, &lead, 0);
        for len in [1usize, 16, 32, 65] {
            let mut buf = vec![Residue::A.as_u8(); len];
            for pos in 0..len {
                buf[pos] = Residue::W.as_u8();
                assert_eq!(find_teddy_pair_candidates(&buf, &masks0), Some(pos));
                buf[pos] = Residue::A.as_u8();
            }
        }
    }

    #[test]
    fn eval_u16_range_mask64_matches_scalar_across_all_lengths_and_boundaries() {
        let mut buf = [0u16; 70];
        for (i, slot) in buf.iter_mut().enumerate() {
            *slot = match i % 7 {
                0 => 0,
                1 => 1,
                2 => 80 + u16::try_from(i).expect("fits"),
                3 => 350,
                4 => 32_767,
                5 => 32_768,
                _ => 65_535,
            };
        }
        let intervals = [
            (0u16, 0u16),
            (350, 350),
            (65_535, 65_535),
            (0, 1),
            (0, 32_767),
            (80, 350),
            (100, 99), // inverted lo > hi
            (32_767, 32_768),
            (32_768, 65_535),
            (0, 65_535),
        ];
        for &(lo, hi) in &intervals {
            for len in 0..=70 {
                let slice = &buf[..len];
                assert_eq!(
                    eval_u16_range_mask64(slice, lo, hi),
                    eval_u16_range_mask64_scalar(slice, lo, hi),
                    "mismatch at len={len}, lo={lo}, hi={hi}"
                );
            }
        }
    }

    #[test]
    fn eval_u8_range_mask64_specializations_match_scalar_across_all_lengths() {
        let mut buf = [0u8; 70];
        for (i, slot) in buf.iter_mut().enumerate() {
            *slot = match i % 7 {
                0 => 0,
                1 => 1,
                2 => 42,
                3 => 127,
                4 => 128,
                5 => 254,
                _ => 255,
            };
        }
        let intervals = [
            (0u8, 0u8),
            (42, 42),
            (128, 128),
            (255, 255),
            (0, 42),
            (0, 127),
            (0, 254),
            (0, 255),
            (1, 255),
            (42, 255),
            (128, 255),
            (1, 254),
            (42, 128),
            (200, 100), // lo > hi
        ];
        for &(lo, hi) in &intervals {
            for len in 0..=70 {
                let slice = &buf[..len];
                let n = len.min(64);
                let mut expected = 0u64;
                if lo <= hi {
                    for (k, &b) in slice.iter().take(n).enumerate() {
                        if b >= lo && b <= hi {
                            expected |= 1u64 << k;
                        }
                    }
                }
                assert_eq!(
                    eval_u8_range_mask64(slice, lo, hi),
                    expected,
                    "mismatch at len={len}, lo={lo}, hi={hi}"
                );
            }
        }
    }

    #[test]
    fn eval_u8_coupled_lut32_ge_mask64_matches_scalar_across_all_lanes() {
        let mut lut32 = [0u8; 32];
        for (w, slot) in lut32.iter_mut().enumerate() {
            *slot = 220u8.saturating_sub(u8::try_from(w * 5).expect("fits"));
        }
        let mut val_col = [0u8; 70];
        let mut idx_col = [0u8; 70];
        for i in 0..70 {
            let w = u8::try_from((i * 3) % 45).expect("fits");
            idx_col[i] = w;
            let req = lut32[usize::from(w).min(31)];
            val_col[i] = match i % 3 {
                0 => req.saturating_sub(1),
                1 => req,
                _ => req.saturating_add(1),
            };
        }
        for len in 0..=70 {
            assert_eq!(
                eval_u8_coupled_lut32_ge_mask64(&val_col[..len], &idx_col[..len], &lut32),
                eval_u8_coupled_lut32_ge_mask64_scalar(&val_col[..len], &idx_col[..len], &lut32),
                "coupled lut32 mismatch at len={len}"
            );
        }
    }

    #[test]
    fn unpack_packed_residue_window_5bit_matches_slice_across_all_alignments() {
        let seq: Vec<Residue> = (0..95)
            .map(|i| Residue::ALL[i % Residue::ALL.len()])
            .collect();
        let packed = crate::packed::pack_residues_5bit(&seq);
        let mut out = Vec::new();
        for start in 0u16..32 {
            for len in 0u16..=64 {
                if usize::from(start + len) <= seq.len() {
                    assert!(unpack_packed_residue_window_5bit(
                        &packed, start, len, &mut out
                    ));
                    assert_eq!(
                        out.as_slice(),
                        &seq[usize::from(start)..usize::from(start + len)],
                        "mismatch at start={start}, len={len}"
                    );
                }
            }
        }
    }

    #[test]
    fn eval_u8_and_u16_range_mask16_exact_match_scalar_across_all_boundaries() {
        let chunk_u8: [u8; 16] = [
            0, 1, 2, 42, 43, 127, 128, 129, 200, 250, 254, 255, 0, 128, 42, 255,
        ];
        let u8_intervals = [
            (0u8, 0u8),
            (42, 42),
            (128, 128),
            (255, 255),
            (0, 42),
            (0, 127),
            (0, 254),
            (0, 255),
            (1, 255),
            (42, 255),
            (128, 255),
            (1, 254),
            (42, 128),
        ];
        for &(lo, hi) in &u8_intervals {
            let mut expected = 0u16;
            for (k, &b) in chunk_u8.iter().enumerate() {
                if b >= lo && b <= hi {
                    expected |= 1u16 << k;
                }
            }
            assert_eq!(
                eval_u8_range_mask16_exact(&chunk_u8, lo, hi),
                expected,
                "u8 mask16 mismatch at lo={lo}, hi={hi}"
            );
        }

        let chunk_u16: [u16; 16] = [
            0, 1, 80, 81, 350, 351, 32_767, 32_768, 32_769, 60_000, 65_534, 65_535, 0, 350, 32_768,
            65_535,
        ];
        let u16_intervals = [
            (0u16, 0u16),
            (350, 350),
            (65_535, 65_535),
            (0, 1),
            (0, 32_767),
            (80, 350),
            (32_767, 32_768),
            (32_768, 65_535),
            (0, 65_535),
        ];
        for &(lo, hi) in &u16_intervals {
            let mut expected = 0u16;
            for (k, &v) in chunk_u16.iter().enumerate() {
                if v >= lo && v <= hi {
                    expected |= 1u16 << k;
                }
            }
            assert_eq!(
                eval_u16_range_mask16_exact(&chunk_u16, lo, hi),
                expected,
                "u16 mask16 mismatch at lo={lo}, hi={hi}"
            );
        }
    }

    #[test]
    fn step_score_only_row_uniform_simd_matches_scalar_across_all_lengths_and_overhangs() {
        const NEG_INF: i32 = -1_000_000_000;
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_u64 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        let gap_configs = [
            (-11, -1, -11, -1),
            (-11, -1, 0, 0),
            (-11, -1, -1, -1),
            (-8, -2, -8, -2),
        ];

        for &(gap_open, gap_ext, e_open, e_ext) in &gap_configs {
            for inner_len in 0usize..=200 {
                let mut centroid = Vec::with_capacity(inner_len);
                for _ in 0..inner_len {
                    let r_idx =
                        usize::try_from(next_u64() % (Residue::COUNT as u64)).expect("fits usize");
                    centroid.push(Residue::ALL[r_idx]);
                }

                let mut scores_q = [0i8; Residue::COUNT];
                for slot in &mut scores_q {
                    *slot = i8::try_from((next_u64() % 28).cast_signed() - 12).expect("fits i8");
                }
                let q_bias = i8::try_from((next_u64() % 13).cast_signed() - 6).expect("fits i8");

                let stride = inner_len + 2;
                let mut h_simd = vec![0i32; stride];
                let mut f_simd = vec![0i32; stride];
                for col in 0..stride {
                    h_simd[col] =
                        i32::try_from((next_u64() % 80).cast_signed() - 40).expect("fits");
                    f_simd[col] = if next_u64().trailing_zeros() >= 2 {
                        NEG_INF
                    } else {
                        i32::try_from((next_u64() % 80).cast_signed() - 50).expect("fits")
                    };
                }
                let mut h_scalar = h_simd.clone();
                let mut f_scalar = f_simd.clone();

                let init_prev_h_diag =
                    i32::try_from((next_u64() % 60).cast_signed() - 30).expect("fits");
                let init_e_val = if (next_u64() & 1) == 0 {
                    NEG_INF
                } else {
                    i32::try_from((next_u64() % 60).cast_signed() - 40).expect("fits")
                };
                let init_h_left = h_simd[0];

                let params = ScoreOnlySimdRowParams {
                    scores_q: &scores_q,
                    q_bias,
                    gap_open,
                    gap_ext,
                    e_open,
                    e_ext,
                    neg_inf: NEG_INF,
                };

                let mut state_simd = ScoreOnlySimdRowState {
                    prev_h_diag: init_prev_h_diag,
                    e_val: init_e_val,
                    h_left: init_h_left,
                    h_row: &mut h_simd,
                    f_row: &mut f_simd,
                };
                step_score_only_row_uniform_simd(&centroid, params, &mut state_simd);

                let mut state_scalar = ScoreOnlySimdRowState {
                    prev_h_diag: init_prev_h_diag,
                    e_val: init_e_val,
                    h_left: init_h_left,
                    h_row: &mut h_scalar,
                    f_row: &mut f_scalar,
                };
                step_score_only_row_uniform_scalar(&centroid, params, &mut state_scalar);

                assert_eq!(state_simd.prev_h_diag, state_scalar.prev_h_diag);
                assert_eq!(state_simd.e_val, state_scalar.e_val);
                assert_eq!(state_simd.h_left, state_scalar.h_left);
                assert_eq!(h_simd, h_scalar);
                assert_eq!(f_simd, f_scalar);
            }
        }
    }

    #[test]
    fn step_score_only_row_uniform_simd_extremal_i8_no_overflow() {
        const NEG_INF: i32 = -1_000_000_000;
        for (score_val, bias_val) in [(i8::MAX, i8::MAX), (i8::MIN, i8::MIN)] {
            let scores_q = [score_val; Residue::COUNT];
            let centroid: Vec<Residue> =
                (0..35).map(|i| Residue::ALL[i % Residue::COUNT]).collect();
            let mut h_simd = vec![0i32; 37];
            let mut f_simd = vec![NEG_INF; 37];
            let mut h_scalar = h_simd.clone();
            let mut f_scalar = f_simd.clone();
            let params = ScoreOnlySimdRowParams {
                scores_q: &scores_q,
                q_bias: bias_val,
                gap_open: -11,
                gap_ext: -1,
                e_open: -11,
                e_ext: -1,
                neg_inf: NEG_INF,
            };
            let mut st_simd = ScoreOnlySimdRowState {
                prev_h_diag: 0,
                e_val: NEG_INF,
                h_left: 0,
                h_row: &mut h_simd,
                f_row: &mut f_simd,
            };
            let mut st_scalar = ScoreOnlySimdRowState {
                prev_h_diag: 0,
                e_val: NEG_INF,
                h_left: 0,
                h_row: &mut h_scalar,
                f_row: &mut f_scalar,
            };
            step_score_only_row_uniform_simd(&centroid, params, &mut st_simd);
            step_score_only_row_uniform_scalar(&centroid, params, &mut st_scalar);
            assert_eq!(h_simd, h_scalar);
            assert_eq!(f_simd, f_scalar);
        }
    }

    #[test]
    fn simd_bitmask_counter_16_accumulates_all_lanes_and_bit_patterns() {
        let mut counter = SimdBitmaskCounter16::new();
        let mut expected = [0u16; 16];
        let mut out = [0u16; 16];
        counter.store_into(&mut out);
        assert_eq!(out, expected);

        let masks = [
            0u16, 0xFFFF, 0x5555, 0xAAAA, 0x00FF, 0xFF00, 0x8001, 0x0001, 0x8000,
        ];
        for &m in &masks {
            counter.accumulate_mask(m);
            for (lane, slot) in expected.iter_mut().enumerate() {
                if (m & (1u16 << lane)) != 0 {
                    *slot += 1;
                }
            }
        }
        for (lane, slot) in expected.iter_mut().enumerate() {
            for _ in 0..=lane {
                counter.accumulate_mask(1u16 << lane);
                *slot += 1;
            }
        }
        counter.store_into(&mut out);
        assert_eq!(out, expected);
    }

    #[test]
    fn step_score_only_row_uniform_i16_simd_matches_scalar_and_i32_across_lengths() {
        const NEG_INF_32: i32 = -1_000_000_000;
        let mut scores_q = [0i8; Residue::COUNT];
        for (i, slot) in scores_q.iter_mut().enumerate() {
            *slot = i8::try_from((i % 19).cast_signed() - 9).unwrap_or(0);
        }
        for len in [0usize, 1, 7, 8, 15, 16, 17, 31, 32, 33, 64, 97, 256] {
            let centroid: Vec<Residue> = (0..len)
                .map(|i| Residue::ALL[(i * 7 + 3) % Residue::COUNT])
                .collect();
            for q_bias in [-3i8, 0, 2] {
                let mut h_i16_simd = vec![0i16; len + 1];
                let mut f_i16_simd = vec![NEG_INF_I16; len + 1];
                for (c, slot) in h_i16_simd.iter_mut().enumerate().skip(1) {
                    *slot = -11 - i16::try_from(c - 1).unwrap_or(0);
                }
                let mut h_i16_scalar = h_i16_simd.clone();
                let mut f_i16_scalar = f_i16_simd.clone();
                let mut h_i32_scalar: Vec<i32> = h_i16_simd.iter().map(|&v| i32::from(v)).collect();
                let mut f_i32_scalar = vec![NEG_INF_32; len + 1];

                let params16 = ScoreOnlySimdRowParamsI16 {
                    scores_q: &scores_q,
                    q_bias,
                    gap_open: -11,
                    gap_ext: -1,
                    e_open: -11,
                    e_ext: -1,
                    neg_inf: NEG_INF_I16,
                };
                let mut st16_simd = ScoreOnlySimdRowStateI16 {
                    prev_h_diag: 0,
                    e_val: NEG_INF_I16,
                    h_left: -1,
                    h_row: &mut h_i16_simd,
                    f_row: &mut f_i16_simd,
                };
                let mut st16_scalar = ScoreOnlySimdRowStateI16 {
                    prev_h_diag: 0,
                    e_val: NEG_INF_I16,
                    h_left: -1,
                    h_row: &mut h_i16_scalar,
                    f_row: &mut f_i16_scalar,
                };
                let params32 = ScoreOnlySimdRowParams {
                    scores_q: &scores_q,
                    q_bias,
                    gap_open: -11,
                    gap_ext: -1,
                    e_open: -11,
                    e_ext: -1,
                    neg_inf: NEG_INF_32,
                };
                let mut st32_scalar = ScoreOnlySimdRowState {
                    prev_h_diag: 0,
                    e_val: NEG_INF_32,
                    h_left: -1,
                    h_row: &mut h_i32_scalar,
                    f_row: &mut f_i32_scalar,
                };

                step_score_only_row_uniform_i16_simd(&centroid, params16, &mut st16_simd);
                step_score_only_row_uniform_i16_scalar(&centroid, params16, &mut st16_scalar);
                step_score_only_row_uniform_scalar(&centroid, params32, &mut st32_scalar);

                let exp_diag = st16_scalar.prev_h_diag;
                let exp_e = st16_scalar.e_val;
                let exp_h_left = st16_scalar.h_left;
                assert_eq!(st16_simd.prev_h_diag, exp_diag);
                assert_eq!(st16_simd.e_val, exp_e);
                assert_eq!(st16_simd.h_left, exp_h_left);
                assert_eq!(h_i16_simd, h_i16_scalar);
                assert_eq!(f_i16_simd, f_i16_scalar);
                for c in 1..=len {
                    assert_eq!(i32::from(h_i16_simd[c]), h_i32_scalar[c]);
                    assert_eq!(i32::from(f_i16_simd[c]), f_i32_scalar[c]);
                }

                // Also verify the +16 padded AVX2 tail path (INV-DP-AVX2-PADDED-TAIL) preserves
                // exact state, columns 1..=len, and sentinel column len + 1.
                let mut h_padded = vec![-123i16; len + 18];
                let mut f_padded = vec![-456i16; len + 18];
                h_padded[0] = 0;
                f_padded[0] = NEG_INF_I16;
                for c in 1..=len {
                    h_padded[c] = -11 - i16::try_from(c - 1).unwrap_or(0);
                    f_padded[c] = NEG_INF_I16;
                }
                let mut st16_padded = ScoreOnlySimdRowStateI16 {
                    prev_h_diag: 0,
                    e_val: NEG_INF_I16,
                    h_left: -1,
                    h_row: &mut h_padded,
                    f_row: &mut f_padded,
                };
                step_score_only_row_uniform_i16_simd(&centroid, params16, &mut st16_padded);
                assert_eq!(st16_padded.prev_h_diag, exp_diag);
                assert_eq!(st16_padded.e_val, exp_e);
                assert_eq!(st16_padded.h_left, exp_h_left);
                assert_eq!(&h_padded[..=len], &h_i16_scalar[..=len]);
                assert_eq!(&f_padded[..=len], &f_i16_scalar[..=len]);
                assert_eq!(h_padded[len + 1], -123i16);
                assert_eq!(f_padded[len + 1], -456i16);
            }
        }
    }

    #[test]
    fn eval_u32_adj_diff_range_mask64_matches_scalar_across_bounds_and_active_masks() {
        let mut offsets = [0u32; 65];
        let mut acc = 0u32;
        for (i, slot) in offsets.iter_mut().enumerate() {
            *slot = acc;
            let step = u32::try_from((i * 7 + 1) % 23).unwrap_or(1);
            acc = acc.wrapping_add(step);
        }
        let masks = [
            0u64,
            u64::MAX,
            0x5555_5555_5555_5555,
            0x00FF_0000_FF00_00FF,
            0x8000_0000_0000_0001,
        ];
        let bounds = [
            (0u32, u32::MAX),
            (0, 0),
            (1, 1),
            (5, 15),
            (10, 10),
            (20, u32::MAX),
            (15, 5),
        ];
        for &(lo, hi) in &bounds {
            for &active in &masks {
                let got = eval_u32_adj_diff_range_mask64(&offsets, lo, hi, active);
                let exp = eval_u32_adj_diff_range_mask64_scalar(&offsets, lo, hi, active);
                assert_eq!(
                    got, exp,
                    "mismatch for lo={lo}, hi={hi}, active={active:#x}"
                );

                // Partial slice (< 65 elements)
                let got_short = eval_u32_adj_diff_range_mask64(&offsets[..37], lo, hi, active);
                let exp_short =
                    eval_u32_adj_diff_range_mask64_scalar(&offsets[..37], lo, hi, active);
                assert_eq!(got_short, exp_short);
            }
        }
    }
}
