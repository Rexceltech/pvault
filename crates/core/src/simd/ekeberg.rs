//! Cross-ISA SIMD (`AVX2`, `SSE2`, `NEON`, `wasm32 simd128`, scalar) Ekeberg et al. (2013)
//! 80%-identity (`4/5`) symmetric non-gap Jaccard pair comparison kernel
//! (`pvault_core::simd::ekeberg`).
//!
//! Classifies each aligned column byte strictly as canonical amino acid (`b < 20`) vs.
//! gap/non-canonical (`b >= 20`, unsigned across all `0..=255`), accumulating `matches` and
//! `disagreements` with exact overflow-free `u64` early-reject (`4 * D > min(u_a, u_b)`) and
//! early-accept (`9 * M >= 4 * (u_a + u_b)`) exits (`INV-EKEBERG-SIMD-1`).

/// Canonical amino-acid exclusive upper bound (`0..20` canonical AA, `>= 20` gap/non-canonical).
pub const EKEBERG_CANONICAL_AA_BOUND: u8 = 20;

const EKEBERG_NUMERATOR: u64 = 4;
const EKEBERG_DENOMINATOR: u64 = 5;
const EKEBERG_ACCEPT_MULT: u64 = EKEBERG_NUMERATOR + EKEBERG_DENOMINATOR;

#[inline]
const fn finalize_ekeberg_pair(
    row_a: &[u8],
    row_b: &[u8],
    start: usize,
    n: usize,
    mut matches: u32,
    mut disagreements: u32,
) -> bool {
    let mut i = start;
    while i < n {
        let a = row_a[i];
        let b = row_b[i];
        let a_ok = a < EKEBERG_CANONICAL_AA_BOUND;
        let b_ok = b < EKEBERG_CANONICAL_AA_BOUND;
        if a_ok && b_ok && a == b {
            matches += 1;
        } else if a_ok || b_ok {
            disagreements += 1;
        }
        i += 1;
    }
    let union = (matches as u64) + (disagreements as u64);
    union > 0 && (matches as u64) * EKEBERG_DENOMINATOR >= union * EKEBERG_NUMERATOR
}

/// Scalar reference implementation of the exact Ekeberg et al. (2013) `80%` (`4/5`) symmetric
/// non-gap Jaccard identity predicate (`matches / union_non_gap >= 4/5`).
///
/// Precondition: `u_a` and `u_b` are the exact counts of bytes `< 20` in `row_a[..len]` and
/// `row_b[..len]` (`len = min(row_a.len(), row_b.len())`).
#[inline]
#[must_use]
pub const fn ekeberg_pair_ge_80pct_scalar(row_a: &[u8], row_b: &[u8], u_a: u32, u_b: u32) -> bool {
    let len = if row_a.len() < row_b.len() {
        row_a.len()
    } else {
        row_b.len()
    };
    if len == 0 || u_a == 0 || u_b == 0 {
        return false;
    }
    let (u_min, u_max) = if u_a <= u_b { (u_a, u_b) } else { (u_b, u_a) };
    let u_min64 = u_min as u64;
    if u_min64 * EKEBERG_DENOMINATOR < (u_max as u64) * EKEBERG_NUMERATOR {
        return false;
    }
    let accept_rhs = ((u_a as u64) + (u_b as u64)) * EKEBERG_NUMERATOR;

    let mut matches = 0u32;
    let mut disagreements = 0u32;
    let mut idx = 0usize;
    while idx + 8 <= len {
        let mut lane = 0usize;
        while lane < 8 {
            let aa_a = row_a[idx + lane];
            let aa_b = row_b[idx + lane];
            let a_ok = aa_a < EKEBERG_CANONICAL_AA_BOUND;
            let b_ok = aa_b < EKEBERG_CANONICAL_AA_BOUND;
            if a_ok && b_ok && aa_a == aa_b {
                matches += 1;
            } else if a_ok || b_ok {
                disagreements += 1;
            }
            lane += 1;
        }
        if (disagreements as u64) * EKEBERG_NUMERATOR > u_min64 {
            return false;
        }
        if (matches as u64) * EKEBERG_ACCEPT_MULT >= accept_rhs {
            return true;
        }
        idx += 8;
    }
    finalize_ekeberg_pair(row_a, row_b, idx, len, matches, disagreements)
}

/// Evaluates whether two aligned canonical-AA rows (`0..20` AA, `>= 20` gap/non-canonical) share
/// `>= 80%` (`4/5`) symmetric non-gap Jaccard identity using cross-ISA SIMD (`x86_64` `AVX2`
/// 32-wide / `SSE2` 16-wide, `aarch64` `NEON` 16-wide, `wasm32` `simd128` 16-wide, or scalar).
///
/// Precondition: `u_a` and `u_b` are the exact counts of bytes `< 20` in `row_a[..n]` and
/// `row_b[..n]` (`n = min(row_a.len(), row_b.len())`). Produces bit-identical results to
/// [`ekeberg_pair_ge_80pct_scalar`] across all byte values `0..=255` and arbitrary lengths
/// (`INV-EKEBERG-SIMD-1`).
#[inline]
#[must_use]
pub fn ekeberg_pair_ge_80pct(row_a: &[u8], row_b: &[u8], u_a: u32, u_b: u32) -> bool {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        ekeberg_pair_ge_80pct_avx2(row_a, row_b, u_a, u_b)
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    {
        ekeberg_pair_ge_80pct_sse2(row_a, row_b, u_a, u_b)
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        ekeberg_pair_ge_80pct_neon(row_a, row_b, u_a, u_b)
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        ekeberg_pair_ge_80pct_wasm_simd128(row_a, row_b, u_a, u_b)
    }
    #[cfg(not(any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        ekeberg_pair_ge_80pct_scalar(row_a, row_b, u_a, u_b)
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
#[must_use]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "_mm256_loadu_si256 supports arbitrary unaligned byte addresses"
)]
pub(super) fn ekeberg_pair_ge_80pct_avx2(row_a: &[u8], row_b: &[u8], u_a: u32, u_b: u32) -> bool {
    use core::arch::x86_64::{
        __m256i, _mm256_and_si256, _mm256_andnot_si256, _mm256_cmpeq_epi8, _mm256_cmpgt_epi8,
        _mm256_loadu_si256, _mm256_movemask_epi8, _mm256_or_si256, _mm256_set1_epi8,
        _mm256_xor_si256,
    };

    let n = row_a.len().min(row_b.len());
    if n == 0 || u_a == 0 || u_b == 0 {
        return false;
    }
    let u_min64 = u64::from(u_a.min(u_b));
    let u_max64 = u64::from(u_a.max(u_b));
    if u_min64 * EKEBERG_DENOMINATOR < u_max64 * EKEBERG_NUMERATOR {
        return false;
    }
    let accept_rhs = (u64::from(u_a) + u64::from(u_b)) * EKEBERG_NUMERATOR;

    // Unsigned `x < 20` via sign-bit bias XOR 0x80:
    // `(20 ^ 0x80) as i8 > (x ^ 0x80) as i8  <=>  x < 20` across all `x in 0..=255`.
    // SAFETY: `avx2` is enabled at compile time; `_mm256_set1_epi8` is a pure register broadcast.
    let (v_sign, v_thresh) = unsafe {
        (
            _mm256_set1_epi8(0x80u8.cast_signed()),
            _mm256_set1_epi8((EKEBERG_CANONICAL_AA_BOUND ^ 0x80).cast_signed()),
        )
    };

    let pa = row_a.as_ptr();
    let pb = row_b.as_ptr();
    let mut matches = 0u32;
    let mut disagreements = 0u32;
    let mut idx = 0usize;

    while idx + 32 <= n {
        // SAFETY: `idx + 32 <= n <= row_a.len().min(row_b.len())` guarantees 32 readable bytes at
        // `pa.add(idx)` and `pb.add(idx)`. `_mm256_loadu_si256` supports unaligned byte addresses.
        let (m_cnt, d_cnt) = unsafe {
            let va = _mm256_loadu_si256(pa.add(idx).cast::<__m256i>());
            let vb = _mm256_loadu_si256(pb.add(idx).cast::<__m256i>());
            let a_ok = _mm256_cmpgt_epi8(v_thresh, _mm256_xor_si256(va, v_sign));
            let b_ok = _mm256_cmpgt_epi8(v_thresh, _mm256_xor_si256(vb, v_sign));
            let eq = _mm256_cmpeq_epi8(va, vb);
            let match_v = _mm256_and_si256(_mm256_and_si256(a_ok, b_ok), eq);
            let union_v = _mm256_or_si256(a_ok, b_ok);
            // `_mm256_andnot_si256(a, b)` computes `(!a) & b` == `(!match_v) & union_v`.
            let disagree_v = _mm256_andnot_si256(match_v, union_v);
            (
                _mm256_movemask_epi8(match_v).cast_unsigned().count_ones(),
                _mm256_movemask_epi8(disagree_v)
                    .cast_unsigned()
                    .count_ones(),
            )
        };
        matches += m_cnt;
        disagreements += d_cnt;
        if u64::from(disagreements) * EKEBERG_NUMERATOR > u_min64 {
            return false;
        }
        if u64::from(matches) * EKEBERG_ACCEPT_MULT >= accept_rhs {
            return true;
        }
        idx += 32;
    }

    finalize_ekeberg_pair(row_a, row_b, idx, n, matches, disagreements)
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[inline]
#[must_use]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "_mm_loadu_si128 supports arbitrary unaligned byte addresses"
)]
pub(super) fn ekeberg_pair_ge_80pct_sse2(row_a: &[u8], row_b: &[u8], u_a: u32, u_b: u32) -> bool {
    use core::arch::x86_64::{
        __m128i, _mm_and_si128, _mm_andnot_si128, _mm_cmpeq_epi8, _mm_cmpgt_epi8, _mm_loadu_si128,
        _mm_movemask_epi8, _mm_or_si128, _mm_set1_epi8, _mm_xor_si128,
    };

    let n = row_a.len().min(row_b.len());
    if n == 0 || u_a == 0 || u_b == 0 {
        return false;
    }
    let u_min64 = u64::from(u_a.min(u_b));
    let u_max64 = u64::from(u_a.max(u_b));
    if u_min64 * EKEBERG_DENOMINATOR < u_max64 * EKEBERG_NUMERATOR {
        return false;
    }
    let accept_rhs = (u64::from(u_a) + u64::from(u_b)) * EKEBERG_NUMERATOR;

    // SAFETY: `SSE2` is guaranteed enabled on all `x86_64` targets.
    let (v_sign, v_thresh) = unsafe {
        (
            _mm_set1_epi8(0x80u8.cast_signed()),
            _mm_set1_epi8((EKEBERG_CANONICAL_AA_BOUND ^ 0x80).cast_signed()),
        )
    };

    let pa = row_a.as_ptr();
    let pb = row_b.as_ptr();
    let mut matches = 0u32;
    let mut disagreements = 0u32;
    let mut idx = 0usize;

    while idx + 16 <= n {
        // SAFETY: `idx + 16 <= n <= row_a.len().min(row_b.len())` guarantees 16 readable bytes at
        // `pa.add(idx)` and `pb.add(idx)`. `_mm_loadu_si128` supports unaligned byte addresses.
        let (m_cnt, d_cnt) = unsafe {
            let va = _mm_loadu_si128(pa.add(idx).cast::<__m128i>());
            let vb = _mm_loadu_si128(pb.add(idx).cast::<__m128i>());
            let a_ok = _mm_cmpgt_epi8(v_thresh, _mm_xor_si128(va, v_sign));
            let b_ok = _mm_cmpgt_epi8(v_thresh, _mm_xor_si128(vb, v_sign));
            let eq = _mm_cmpeq_epi8(va, vb);
            let match_v = _mm_and_si128(_mm_and_si128(a_ok, b_ok), eq);
            let union_v = _mm_or_si128(a_ok, b_ok);
            let disagree_v = _mm_andnot_si128(match_v, union_v);
            (
                _mm_movemask_epi8(match_v).cast_unsigned().count_ones(),
                _mm_movemask_epi8(disagree_v).cast_unsigned().count_ones(),
            )
        };
        matches += m_cnt;
        disagreements += d_cnt;
        if u64::from(disagreements) * EKEBERG_NUMERATOR > u_min64 {
            return false;
        }
        if u64::from(matches) * EKEBERG_ACCEPT_MULT >= accept_rhs {
            return true;
        }
        idx += 16;
    }

    finalize_ekeberg_pair(row_a, row_b, idx, n, matches, disagreements)
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
#[must_use]
pub(super) fn ekeberg_pair_ge_80pct_neon(row_a: &[u8], row_b: &[u8], u_a: u32, u_b: u32) -> bool {
    use core::arch::aarch64::{
        vaddlvq_u8, vandq_u8, vbicq_u8, vceqq_u8, vcltq_u8, vdupq_n_u8, vld1q_u8, vorrq_u8,
        vshrq_n_u8,
    };

    let n = row_a.len().min(row_b.len());
    if n == 0 || u_a == 0 || u_b == 0 {
        return false;
    }
    let u_min64 = u64::from(u_a.min(u_b));
    let u_max64 = u64::from(u_a.max(u_b));
    if u_min64 * EKEBERG_DENOMINATOR < u_max64 * EKEBERG_NUMERATOR {
        return false;
    }
    let accept_rhs = (u64::from(u_a) + u64::from(u_b)) * EKEBERG_NUMERATOR;

    // SAFETY: `neon` is enabled on `aarch64`; `vdupq_n_u8` broadcasts the unsigned bound `20`.
    let v_bound = unsafe { vdupq_n_u8(EKEBERG_CANONICAL_AA_BOUND) };
    let pa = row_a.as_ptr();
    let pb = row_b.as_ptr();
    let mut matches = 0u32;
    let mut disagreements = 0u32;
    let mut idx = 0usize;

    while idx + 16 <= n {
        // SAFETY: `idx + 16 <= n` guarantees 16 readable bytes at `pa.add(idx)` and `pb.add(idx)`.
        let (m_cnt, d_cnt) = unsafe {
            let va = vld1q_u8(pa.add(idx));
            let vb = vld1q_u8(pb.add(idx));
            let a_ok = vcltq_u8(va, v_bound);
            let b_ok = vcltq_u8(vb, v_bound);
            let eq = vceqq_u8(va, vb);
            let match_v = vandq_u8(vandq_u8(a_ok, b_ok), eq);
            let union_v = vorrq_u8(a_ok, b_ok);
            // `vbicq_u8(a, b)` computes `a & (!b)` == `union_v & (!match_v)`.
            let disagree_v = vbicq_u8(union_v, match_v);
            (
                u32::from(vaddlvq_u8(vshrq_n_u8::<7>(match_v))),
                u32::from(vaddlvq_u8(vshrq_n_u8::<7>(disagree_v))),
            )
        };
        matches += m_cnt;
        disagreements += d_cnt;
        if u64::from(disagreements) * EKEBERG_NUMERATOR > u_min64 {
            return false;
        }
        if u64::from(matches) * EKEBERG_ACCEPT_MULT >= accept_rhs {
            return true;
        }
        idx += 16;
    }

    finalize_ekeberg_pair(row_a, row_b, idx, n, matches, disagreements)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
#[must_use]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "v128_load supports arbitrary unaligned byte addresses"
)]
pub(super) fn ekeberg_pair_ge_80pct_wasm_simd128(
    row_a: &[u8],
    row_b: &[u8],
    u_a: u32,
    u_b: u32,
) -> bool {
    use core::arch::wasm32::{
        u8x16_bitmask, u8x16_eq, u8x16_lt, u8x16_splat, v128, v128_and, v128_andnot, v128_load,
        v128_or,
    };

    let n = row_a.len().min(row_b.len());
    if n == 0 || u_a == 0 || u_b == 0 {
        return false;
    }
    let u_min64 = u64::from(u_a.min(u_b));
    let u_max64 = u64::from(u_a.max(u_b));
    if u_min64 * EKEBERG_DENOMINATOR < u_max64 * EKEBERG_NUMERATOR {
        return false;
    }
    let accept_rhs = (u64::from(u_a) + u64::from(u_b)) * EKEBERG_NUMERATOR;

    let v_bound = u8x16_splat(EKEBERG_CANONICAL_AA_BOUND);
    let pa = row_a.as_ptr();
    let pb = row_b.as_ptr();
    let mut matches = 0u32;
    let mut disagreements = 0u32;
    let mut idx = 0usize;

    while idx + 16 <= n {
        // SAFETY: `idx + 16 <= n` guarantees 16 readable bytes at `pa.add(idx)` and `pb.add(idx)`.
        let (va, vb) = unsafe {
            (
                v128_load(pa.add(idx).cast::<v128>()),
                v128_load(pb.add(idx).cast::<v128>()),
            )
        };
        let a_ok = u8x16_lt(va, v_bound);
        let b_ok = u8x16_lt(vb, v_bound);
        let eq = u8x16_eq(va, vb);
        let match_v = v128_and(v128_and(a_ok, b_ok), eq);
        let union_v = v128_or(a_ok, b_ok);
        // `v128_andnot(a, b)` computes `a & (!b)` == `union_v & (!match_v)`.
        let disagree_v = v128_andnot(union_v, match_v);
        matches += u8x16_bitmask(match_v).count_ones();
        disagreements += u8x16_bitmask(disagree_v).count_ones();
        if u64::from(disagreements) * EKEBERG_NUMERATOR > u_min64 {
            return false;
        }
        if u64::from(matches) * EKEBERG_ACCEPT_MULT >= accept_rhs {
            return true;
        }
        idx += 16;
    }

    finalize_ekeberg_pair(row_a, row_b, idx, n, matches, disagreements)
}
