//! Cross-ISA 2-position SIMD Teddy nibble-LUT motif prefilter (`INV-MOTIF-TEDDY-SIMD-3`).

#[cfg(any(
    all(target_arch = "x86_64", target_feature = "ssse3"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
use super::residue_slice_as_u8;
use super::{Residue, packed_8x_5bit_lane_eq_mask, packed_12x_5bit_lane_eq_mask};

// ============================================================================
// Cross-ISA 2-Position SIMD Teddy Nibble-LUT Motif Prefilter (`INV-MOTIF-TEDDY-SIMD-3`)
// ============================================================================

/// High-nibble selector table for 26-code `Residue` (`0..=25`):
/// - High nibble `0` (`c in 0..=15`) selects bit `0` (`0x01`) of `lead_lut[c & 0x0F]`.
/// - High nibble `1` (`c in 16..=25`) selects bit `1` (`0x02`) of `lead_lut[c & 0x0F]`.
/// - High nibbles `2..=15` (`c >= 32`) select `0x00`.
#[cfg(any(
    all(target_arch = "x86_64", target_feature = "ssse3"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
pub(super) const TEDDY_HI_MASK_LUT: [u8; 16] = [1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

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
pub(super) fn find_teddy_pair_candidates_avx2(
    residues: &[u8],
    masks: &TeddyAnchorMasks,
) -> Option<usize> {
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
pub(super) fn find_teddy_pair_candidates_ssse3(
    residues: &[u8],
    masks: &TeddyAnchorMasks,
) -> Option<usize> {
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
pub(super) fn find_teddy_pair_candidates_neon(
    residues: &[u8],
    masks: &TeddyAnchorMasks,
) -> Option<usize> {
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
pub(super) fn find_teddy_pair_candidates_wasm_simd128(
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
