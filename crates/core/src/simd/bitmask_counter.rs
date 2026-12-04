//! Branchless 16-Lane `u16` Bitmask Hit Accumulator (`pvault_core::simd::bitmask_counter`,
//! `INV-KMER-MULTISCORER-L1-1`).
//!
//! Accumulates per-scorer exact 3-mer hit counts across 16 queries simultaneously using a
//! 256-bit `AVX2` register (`16 x u16`), two 128-bit `aarch64` `NEON` registers (`2 x 8 x u16`),
//! two 128-bit `wasm32` `simd128` registers (`2 x 8 x u16`), or a `[u16; 16]` scalar fallback,
//! eliminating data-dependent branch mispredictions in `kmer_prefilter`.

/// Branchless 16-lane `u16` bitmask hit accumulator (`INV-KMER-MULTISCORER-L1-1`).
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
