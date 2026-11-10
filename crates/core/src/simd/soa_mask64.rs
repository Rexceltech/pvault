//! Cross-ISA pairwise MSA mismatch counting and 64-sequence `SoA` bitmask filters.

use super::RawSeqBiophys;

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
pub(super) fn count_pairwise_mismatches_and_shared_avx2(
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
pub(super) fn count_pairwise_mismatches_and_shared_neon(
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
pub(super) fn count_pairwise_mismatches_and_shared_wasm_simd128(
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

/// Counts `(shared_non_gap, matches)` across two `.a3m` reference-column slices (using `b'-'` as gap)
/// via cross-ISA SIMD [`count_pairwise_mismatches_and_shared`] (`INV-W5-SIMD-A3M-SLAB-1`).
#[inline]
#[must_use]
pub fn count_shared_non_gap_and_matches(a: &[u8], b: &[u8]) -> (usize, usize) {
    let (mismatches, shared) = count_pairwise_mismatches_and_shared(a, b, b'-');
    let shared_usize = shared as usize;
    let matches_usize = shared.saturating_sub(mismatches) as usize;
    (shared_usize, matches_usize)
}

/// Computes the rounded-down percentage identity (`0..=100`) of two `.a3m` reference-column slices
/// normalized by the shorter sequence's non-gap length `min(non_gap_a, non_gap_b)` (canonical
/// Steinegger et al. 2019 `hhfilter` denominator, `INV-W5-SIMD-A3M-SLAB-1`).
#[inline]
#[must_use]
pub fn a3m_match_identity_pct(a: &[u8], b: &[u8]) -> u8 {
    let len = a.len().min(b.len());
    let a = &a[..len];
    let b = &b[..len];
    let (_shared, matches) = count_shared_non_gap_and_matches(a, b);
    let non_gap_a = count_pairwise_mismatches_and_shared(a, a, b'-').1 as usize;
    let non_gap_b = count_pairwise_mismatches_and_shared(b, b, b'-').1 as usize;
    let denom = non_gap_a.min(non_gap_b);
    (matches * 100)
        .checked_div(denom)
        .map_or(0, |pct| u8::try_from(pct.min(100)).unwrap_or(100))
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

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
#[must_use]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "_mm256_loadu_si256 supports arbitrary unaligned byte addresses"
)]
pub(super) fn eval_u8_range_mask64_exact_avx2(col: &[u8; 64], lo: u8, hi: u8) -> u64 {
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
pub(super) fn eval_u8_range_mask64_exact_wasm(col: &[u8; 64], lo: u8, hi: u8) -> u64 {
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
pub(super) fn eval_u16_range_mask64_exact_avx2(slice: &[u16; 64], lo: u16, hi: u16) -> u64 {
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
pub(super) fn eval_u16_range_mask64_exact_wasm(slice: &[u16; 64], lo: u16, hi: u16) -> u64 {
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
pub(super) fn eval_u16_range_mask64_avx2_prefix(
    slice: &[u16],
    n: usize,
    lo: u16,
    hi: u16,
) -> (u64, usize) {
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
pub(super) fn eval_u32_adj_diff_range_mask64_exact_avx2(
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
pub(super) fn eval_u32_adj_diff_range_mask64_exact_wasm(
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
pub(super) fn eval_u8_coupled_lut32_ge_mask64_exact_avx2(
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
pub(super) fn eval_u8_coupled_lut32_ge_mask64_exact_wasm(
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
