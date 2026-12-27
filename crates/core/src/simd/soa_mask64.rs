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

/// Single-pass `(non_gap_a, non_gap_b, matches)` tallies for `.a3m` pairwise identity (`D3-M2`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct A3mIdentityCounts {
    non_gap_a: u32,
    non_gap_b: u32,
    matches: u32,
}

#[inline]
const fn is_a3m_gap_byte(b: u8) -> bool {
    b == b'-' || b == b'.'
}

/// Returns `true` for unknown/ambiguous/stop amino-acid symbols (`X/x`, `B/b`, `Z/z`, `J/j`, `*`)
/// that count as non-gap positions in the sequence length denominator but must NEVER count as an
/// identity match even when equal across both sequences (`D3-M2`).
#[inline]
const fn is_a3m_ambiguous_or_stop_byte(b: u8) -> bool {
    matches!(b & !0x20, b'X' | b'B' | b'Z' | b'J') || b == b'*'
}

#[inline]
const fn count_a3m_non_gap_and_matches_scalar(a: &[u8], b: &[u8]) -> A3mIdentityCounts {
    let n = if a.len() < b.len() { a.len() } else { b.len() };
    let mut non_gap_a = 0u32;
    let mut non_gap_b = 0u32;
    let mut matches = 0u32;
    let mut i = 0usize;
    while i < n {
        let ca = a[i];
        let cb = b[i];
        let ga = is_a3m_gap_byte(ca);
        let gb = is_a3m_gap_byte(cb);
        if !ga {
            non_gap_a += 1;
        }
        if !gb {
            non_gap_b += 1;
        }
        if !ga && ca == cb && !is_a3m_ambiguous_or_stop_byte(ca) {
            matches += 1;
        }
        i += 1;
    }
    A3mIdentityCounts {
        non_gap_a,
        non_gap_b,
        matches,
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
#[must_use]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "_mm256_loadu_si256 supports arbitrary unaligned byte addresses"
)]
fn count_a3m_non_gap_and_matches_avx2(a: &[u8], b: &[u8]) -> A3mIdentityCounts {
    use core::arch::x86_64::{
        __m256i, _mm256_and_si256, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_movemask_epi8,
        _mm256_or_si256, _mm256_set1_epi8,
    };

    let n = a.len().min(b.len());
    let mut non_gap_a = 0u32;
    let mut non_gap_b = 0u32;
    let mut matches = 0u32;
    let mut idx = 0usize;

    // SAFETY: `avx2` is enabled on this target. `_mm256_set1_epi8` broadcasts constants in registers.
    let (v_dash, v_dot, v_case, v_x, v_b, v_z, v_j, v_star) = unsafe {
        (
            _mm256_set1_epi8(b'-'.cast_signed()),
            _mm256_set1_epi8(b'.'.cast_signed()),
            _mm256_set1_epi8((!0x20u8).cast_signed()),
            _mm256_set1_epi8(b'X'.cast_signed()),
            _mm256_set1_epi8(b'B'.cast_signed()),
            _mm256_set1_epi8(b'Z'.cast_signed()),
            _mm256_set1_epi8(b'J'.cast_signed()),
            _mm256_set1_epi8(b'*'.cast_signed()),
        )
    };
    let pa = a.as_ptr();
    let pb = b.as_ptr();

    while idx + 32 <= n {
        // SAFETY: `idx + 32 <= n <= a.len().min(b.len())` guarantees 32 readable bytes at
        // `pa.add(idx)` and `pb.add(idx)`. `_mm256_loadu_si256` supports unaligned addresses.
        let (ng_a, ng_b, m) = unsafe {
            let va = _mm256_loadu_si256(pa.add(idx).cast::<__m256i>());
            let vb = _mm256_loadu_si256(pb.add(idx).cast::<__m256i>());
            let gap_a = _mm256_movemask_epi8(_mm256_or_si256(
                _mm256_cmpeq_epi8(va, v_dash),
                _mm256_cmpeq_epi8(va, v_dot),
            ))
            .cast_unsigned();
            let gap_b = _mm256_movemask_epi8(_mm256_or_si256(
                _mm256_cmpeq_epi8(vb, v_dash),
                _mm256_cmpeq_epi8(vb, v_dot),
            ))
            .cast_unsigned();
            let eq_ab = _mm256_movemask_epi8(_mm256_cmpeq_epi8(va, vb)).cast_unsigned();
            let up_a = _mm256_and_si256(va, v_case);
            let ambig = _mm256_or_si256(
                _mm256_or_si256(
                    _mm256_or_si256(_mm256_cmpeq_epi8(up_a, v_x), _mm256_cmpeq_epi8(up_a, v_b)),
                    _mm256_or_si256(_mm256_cmpeq_epi8(up_a, v_z), _mm256_cmpeq_epi8(up_a, v_j)),
                ),
                _mm256_cmpeq_epi8(va, v_star),
            );
            let ambig_m = _mm256_movemask_epi8(ambig).cast_unsigned();
            let ng_a = !gap_a;
            let ng_b = !gap_b;
            (ng_a, ng_b, eq_ab & ng_a & !ambig_m)
        };
        non_gap_a += ng_a.count_ones();
        non_gap_b += ng_b.count_ones();
        matches += m.count_ones();
        idx += 32;
    }

    if idx < n {
        let rem = count_a3m_non_gap_and_matches_scalar(&a[idx..n], &b[idx..n]);
        non_gap_a += rem.non_gap_a;
        non_gap_b += rem.non_gap_b;
        matches += rem.matches;
    }

    A3mIdentityCounts {
        non_gap_a,
        non_gap_b,
        matches,
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
#[must_use]
fn count_a3m_non_gap_and_matches_neon(a: &[u8], b: &[u8]) -> A3mIdentityCounts {
    use core::arch::aarch64::{
        vaddlvq_u8, vandq_u8, vbicq_u8, vceqq_u8, vdupq_n_u8, vld1q_u8, vorrq_u8, vshrq_n_u8,
    };

    let n = a.len().min(b.len());
    let mut non_gap_a = 0u32;
    let mut non_gap_b = 0u32;
    let mut matches = 0u32;
    let mut idx = 0usize;

    // SAFETY: `neon` is enabled on `aarch64`. `vdupq_n_u8` broadcasts constants in registers.
    let (v_dash, v_dot, v_case, v_x, v_b, v_z, v_j, v_star, v_ff) = unsafe {
        (
            vdupq_n_u8(b'-'),
            vdupq_n_u8(b'.'),
            vdupq_n_u8(!0x20u8),
            vdupq_n_u8(b'X'),
            vdupq_n_u8(b'B'),
            vdupq_n_u8(b'Z'),
            vdupq_n_u8(b'J'),
            vdupq_n_u8(b'*'),
            vdupq_n_u8(0xFF),
        )
    };
    let pa = a.as_ptr();
    let pb = b.as_ptr();

    while idx + 16 <= n {
        // SAFETY: `idx + 16 <= n` guarantees 16 readable bytes at `pa.add(idx)` and `pb.add(idx)`.
        let (ng_a, ng_b, m) = unsafe {
            let va = vld1q_u8(pa.add(idx));
            let vb = vld1q_u8(pb.add(idx));
            let gap_a = vorrq_u8(vceqq_u8(va, v_dash), vceqq_u8(va, v_dot));
            let gap_b = vorrq_u8(vceqq_u8(vb, v_dash), vceqq_u8(vb, v_dot));
            let ng_a_ones = vshrq_n_u8::<7>(vbicq_u8(v_ff, gap_a));
            let ng_b_ones = vshrq_n_u8::<7>(vbicq_u8(v_ff, gap_b));
            let up_a = vandq_u8(va, v_case);
            let ambig = vorrq_u8(
                vorrq_u8(
                    vorrq_u8(vceqq_u8(up_a, v_x), vceqq_u8(up_a, v_b)),
                    vorrq_u8(vceqq_u8(up_a, v_z), vceqq_u8(up_a, v_j)),
                ),
                vceqq_u8(va, v_star),
            );
            let m_ones = vbicq_u8(vandq_u8(ng_a_ones, vceqq_u8(va, vb)), ambig);
            (
                u32::from(vaddlvq_u8(ng_a_ones)),
                u32::from(vaddlvq_u8(ng_b_ones)),
                u32::from(vaddlvq_u8(m_ones)),
            )
        };
        non_gap_a += ng_a;
        non_gap_b += ng_b;
        matches += m;
        idx += 16;
    }

    if idx < n {
        let rem = count_a3m_non_gap_and_matches_scalar(&a[idx..n], &b[idx..n]);
        non_gap_a += rem.non_gap_a;
        non_gap_b += rem.non_gap_b;
        matches += rem.matches;
    }

    A3mIdentityCounts {
        non_gap_a,
        non_gap_b,
        matches,
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
#[must_use]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "v128_load supports arbitrary unaligned byte addresses"
)]
fn count_a3m_non_gap_and_matches_wasm_simd128(a: &[u8], b: &[u8]) -> A3mIdentityCounts {
    use core::arch::wasm32::{
        u8x16_bitmask, u8x16_eq, u8x16_splat, v128, v128_and, v128_load, v128_or,
    };

    let n = a.len().min(b.len());
    let mut non_gap_a = 0u32;
    let mut non_gap_b = 0u32;
    let mut matches = 0u32;
    let mut idx = 0usize;

    let v_dash = u8x16_splat(b'-');
    let v_dot = u8x16_splat(b'.');
    let v_case = u8x16_splat(!0x20u8);
    let v_x = u8x16_splat(b'X');
    let v_b = u8x16_splat(b'B');
    let v_z = u8x16_splat(b'Z');
    let v_j = u8x16_splat(b'J');
    let v_star = u8x16_splat(b'*');
    let pa = a.as_ptr();
    let pb = b.as_ptr();

    while idx + 16 <= n {
        // SAFETY: `idx + 16 <= n` guarantees 16 readable bytes at `pa.add(idx)` and `pb.add(idx)`.
        let (va, vb) = unsafe {
            (
                v128_load(pa.add(idx).cast::<v128>()),
                v128_load(pb.add(idx).cast::<v128>()),
            )
        };
        let gap_a = u32::from(u8x16_bitmask(v128_or(
            u8x16_eq(va, v_dash),
            u8x16_eq(va, v_dot),
        )));
        let gap_b = u32::from(u8x16_bitmask(v128_or(
            u8x16_eq(vb, v_dash),
            u8x16_eq(vb, v_dot),
        )));
        let eq_ab = u32::from(u8x16_bitmask(u8x16_eq(va, vb)));
        let up_a = v128_and(va, v_case);
        let ambig = v128_or(
            v128_or(
                v128_or(u8x16_eq(up_a, v_x), u8x16_eq(up_a, v_b)),
                v128_or(u8x16_eq(up_a, v_z), u8x16_eq(up_a, v_j)),
            ),
            u8x16_eq(va, v_star),
        );
        let ambig_m = u32::from(u8x16_bitmask(ambig));
        let ng_a = !gap_a & 0xFFFF;
        let ng_b = !gap_b & 0xFFFF;
        let m = eq_ab & ng_a & !ambig_m;
        non_gap_a += ng_a.count_ones();
        non_gap_b += ng_b.count_ones();
        matches += m.count_ones();
        idx += 16;
    }

    if idx < n {
        let rem = count_a3m_non_gap_and_matches_scalar(&a[idx..n], &b[idx..n]);
        non_gap_a += rem.non_gap_a;
        non_gap_b += rem.non_gap_b;
        matches += rem.matches;
    }

    A3mIdentityCounts {
        non_gap_a,
        non_gap_b,
        matches,
    }
}

#[inline]
#[must_use]
fn count_a3m_non_gap_and_matches(a: &[u8], b: &[u8]) -> A3mIdentityCounts {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        count_a3m_non_gap_and_matches_avx2(a, b)
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        count_a3m_non_gap_and_matches_neon(a, b)
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        count_a3m_non_gap_and_matches_wasm_simd128(a, b)
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        count_a3m_non_gap_and_matches_scalar(a, b)
    }
}

/// Computes the rounded-down percentage identity (`0..=100`) of two `.a3m` reference-column slices
/// normalized by the shorter sequence's non-gap length `min(non_gap_a, non_gap_b)` (canonical
/// Steinegger et al. 2019 `hhfilter` denominator, `INV-W5-SIMD-A3M-SLAB-1`, `D3-M2`).
///
/// Treats `'.'` identically to `'-'` as a gap/padding symbol (excluded from both `non_gap` counts
/// and matches) and never counts unknown/ambiguous/stop symbols (`X`/`x`, `B`/`b`, `Z`/`z`,
/// `J`/`j`, `*`) as identity matches while keeping them in the non-gap length denominator.
#[inline]
#[must_use]
pub fn a3m_match_identity_pct(a: &[u8], b: &[u8]) -> u8 {
    let counts = count_a3m_non_gap_and_matches(a, b);
    let denom = counts.non_gap_a.min(counts.non_gap_b);
    if denom == 0 {
        return 0;
    }
    let pct = (u64::from(counts.matches) * 100) / u64::from(denom);
    u8::try_from(pct.min(100)).unwrap_or(100)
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
/// if all bytes match) using 32-byte `AVX2` (`_mm256_cmpeq_epi8` + `trailing_zeros`), 16-byte
/// `aarch64` `NEON` (`veorq_u8` + `vmaxvq_u32`), 16-byte `wasm32` `simd128` (`i8x16_eq` +
/// `i8x16_bitmask`), and 8-byte `u64` SWAR word comparisons (`(wa ^ wb).trailing_zeros() / 8`).
#[inline]
#[must_use]
#[cfg_attr(
    any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "wasm32", target_feature = "simd128")
    ),
    expect(
        clippy::cast_ptr_alignment,
        reason = "_mm256_loadu_si256 and v128_load support arbitrary unaligned byte addresses"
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

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        use core::arch::aarch64::{
            veorq_u8, vgetq_lane_u64, vld1q_u8, vmaxvq_u32, vreinterpretq_u32_u8,
            vreinterpretq_u64_u8,
        };
        while idx + 16 <= n {
            // SAFETY: `idx + 16 <= n` guarantees 16 readable bytes at `pa.add(idx)` and `pb.add(idx)`,
            // and `neon` is enabled on `aarch64`.
            let mismatch_rel = unsafe {
                let va = vld1q_u8(pa.add(idx));
                let vb = vld1q_u8(pb.add(idx));
                let diff = veorq_u8(va, vb);
                if vmaxvq_u32(vreinterpretq_u32_u8(diff)) != 0 {
                    let diff_u64 = vreinterpretq_u64_u8(diff);
                    let lo = u64::from_le(vgetq_lane_u64::<0>(diff_u64));
                    if lo != 0 {
                        Some(lo.trailing_zeros() as usize / 8)
                    } else {
                        let hi = u64::from_le(vgetq_lane_u64::<1>(diff_u64));
                        Some(8 + (hi.trailing_zeros() as usize / 8))
                    }
                } else {
                    None
                }
            };
            if let Some(rel) = mismatch_rel {
                return idx + rel;
            }
            idx += 16;
        }
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::{i8x16_bitmask, i8x16_eq, v128, v128_load};
        while idx + 16 <= n {
            // SAFETY: `idx + 16 <= n` guarantees 16 readable bytes at `pa.add(idx)` and `pb.add(idx)`.
            let eq_mask = unsafe {
                let va = v128_load(pa.add(idx).cast::<v128>());
                let vb = v128_load(pb.add(idx).cast::<v128>());
                i8x16_bitmask(i8x16_eq(va, vb))
            };
            if eq_mask != u16::MAX {
                return idx + (!eq_mask).trailing_zeros() as usize;
            }
            idx += 16;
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

#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
const _: () = {
    assert!(core::mem::size_of::<RawSeqBiophys>() == 14);
    assert!(core::mem::align_of::<RawSeqBiophys>() == 1);
    assert!(core::mem::offset_of!(RawSeqBiophys, pi_q) == 0);
    assert!(core::mem::offset_of!(RawSeqBiophys, gravy_q) == 1);
    assert!(core::mem::offset_of!(RawSeqBiophys, charge_q) == 2);
    assert!(core::mem::offset_of!(RawSeqBiophys, entropy_q) == 3);
    assert!(core::mem::offset_of!(RawSeqBiophys, ai_q) == 4);
    assert!(core::mem::offset_of!(RawSeqBiophys, cys) == 5);
    assert!(core::mem::offset_of!(RawSeqBiophys, pro) == 6);
    assert!(core::mem::offset_of!(RawSeqBiophys, trp_tyr) == 7);
    assert!(core::mem::offset_of!(RawSeqBiophys, aromatic_pct_q) == 8);
    assert!(core::mem::offset_of!(RawSeqBiophys, fcr_q) == 9);
    assert!(core::mem::offset_of!(RawSeqBiophys, a280_q) == 10);
    assert!(core::mem::offset_of!(RawSeqBiophys, max_hydro_19_q) == 11);
    assert!(core::mem::offset_of!(RawSeqBiophys, topology_q) == 12);
    assert!(core::mem::offset_of!(RawSeqBiophys, longest_idr) == 13);
};

// Fan `topology_q` (byte 12) out into spare lanes 14 and 15 so `tm` (`0x0F`), `cc` (`0x70`),
// and `sp` (`0x80`) reduce independently alongside all 13 scalar fields in one 16-byte SIMD lane.
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
const BIOPHYS_SHUF_TOPO: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 12, 12];

#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
const BIOPHYS_MASK_TOPO: [u8; 16] = [
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x0F, 0xFF, 0x70, 0x80,
];

// Order-preserving `i8 -> u8` bias (`^ 0x80`) on signed lanes `1 (gravy_q)`, `2 (charge_q)`,
// and `11 (max_hydro_19_q)`.
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
const BIOPHYS_SIGN_FLIP: [u8; 16] = [0, 0x80, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0x80, 0, 0, 0, 0];

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
#[must_use]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "_mm_loadu_si128 and _mm_storeu_si128 support arbitrary unaligned byte addresses"
)]
unsafe fn minmax_raw_seq_biophys_avx2(members: &[RawSeqBiophys]) -> (RawSeqBiophys, RawSeqBiophys) {
    use core::arch::x86_64::{
        __m128i, _mm_loadu_si128, _mm_max_epu8, _mm_min_epu8, _mm_storeu_si128, _mm_xor_si128,
        _mm256_and_si256, _mm256_broadcastsi128_si256, _mm256_castsi128_si256,
        _mm256_castsi256_si128, _mm256_extracti128_si256, _mm256_inserti128_si256, _mm256_max_epu8,
        _mm256_min_epu8, _mm256_shuffle_epi8, _mm256_xor_si256,
    };

    let n = members.len();
    debug_assert!(n >= 3);
    let base = members.as_ptr().cast::<u8>();
    let mut min_buf = [0u8; 16];
    let mut max_buf = [0u8; 16];
    let mut i = 2usize;

    // SAFETY: Caller guarantees `target_feature = "avx2"` and `n >= 3`, so `members` spans
    // `14 * n >= 42` contiguous initialized bytes. For every pair `(k, k + 1)` with `k + 2 < n`,
    // `(k + 1) * 14 + 16 <= (n - 2) * 14 + 16 = 14 * n - 12 < 14 * n`, so both 16-byte unaligned
    // loads (`base.add(k * 14)` and `base.add((k + 1) * 14)`) are strictly in-bounds.
    unsafe {
        let v_shuf128 = _mm_loadu_si128(BIOPHYS_SHUF_TOPO.as_ptr().cast::<__m128i>());
        let v_mask128 = _mm_loadu_si128(BIOPHYS_MASK_TOPO.as_ptr().cast::<__m128i>());
        let v_sign128 = _mm_loadu_si128(BIOPHYS_SIGN_FLIP.as_ptr().cast::<__m128i>());
        let v_shuf256 = _mm256_broadcastsi128_si256(v_shuf128);
        let v_mask256 = _mm256_broadcastsi128_si256(v_mask128);
        let v_sign256 = _mm256_broadcastsi128_si256(v_sign128);

        let lo0 = _mm_loadu_si128(base.cast::<__m128i>());
        let hi0 = _mm_loadu_si128(base.add(14).cast::<__m128i>());
        let pair0 = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo0), hi0);
        let first = _mm256_xor_si256(
            _mm256_and_si256(_mm256_shuffle_epi8(pair0, v_shuf256), v_mask256),
            v_sign256,
        );
        let mut v_min = first;
        let mut v_max = first;

        while i + 2 < n {
            let lo = _mm_loadu_si128(base.add(i * 14).cast::<__m128i>());
            let hi = _mm_loadu_si128(base.add((i + 1) * 14).cast::<__m128i>());
            let pair = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi);
            let cur = _mm256_xor_si256(
                _mm256_and_si256(_mm256_shuffle_epi8(pair, v_shuf256), v_mask256),
                v_sign256,
            );
            v_min = _mm256_min_epu8(v_min, cur);
            v_max = _mm256_max_epu8(v_max, cur);
            i += 2;
        }

        let min_128 = _mm_xor_si128(
            _mm_min_epu8(
                _mm256_castsi256_si128(v_min),
                _mm256_extracti128_si256::<1>(v_min),
            ),
            v_sign128,
        );
        let max_128 = _mm_xor_si128(
            _mm_max_epu8(
                _mm256_castsi256_si128(v_max),
                _mm256_extracti128_si256::<1>(v_max),
            ),
            v_sign128,
        );
        _mm_storeu_si128(min_buf.as_mut_ptr().cast::<__m128i>(), min_128);
        _mm_storeu_si128(max_buf.as_mut_ptr().cast::<__m128i>(), max_128);
    }

    min_buf[12] |= min_buf[14] | min_buf[15];
    max_buf[12] |= max_buf[14] | max_buf[15];
    let mut min_b: RawSeqBiophys = bytemuck::pod_read_unaligned(&min_buf[..14]);
    let mut max_b: RawSeqBiophys = bytemuck::pod_read_unaligned(&max_buf[..14]);
    for &tail in &members[i..] {
        min_b = min_b.min_elem(tail);
        max_b = max_b.max_elem(tail);
    }
    (min_b, max_b)
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
#[must_use]
fn minmax_raw_seq_biophys_neon(members: &[RawSeqBiophys]) -> (RawSeqBiophys, RawSeqBiophys) {
    use core::arch::aarch64::{
        vandq_u8, veorq_u8, vld1q_u8, vmaxq_u8, vminq_u8, vqtbl1q_u8, vst1q_u8,
    };

    let n = members.len();
    debug_assert!(n >= 2);
    let base = members.as_ptr().cast::<u8>();
    let mut min_buf = [0u8; 16];
    let mut max_buf = [0u8; 16];

    // SAFETY: `n >= 2` guarantees `members` spans `n * 14 >= 28` contiguous initialized bytes.
    // For every `i in 0..(n - 1)`, `i * 14 + 16 <= (n - 2) * 14 + 16 = n * 14 - 12 < n * 14`,
    // so every 16-byte `vld1q_u8` read at `base.add(i * 14)` is strictly in-bounds.
    unsafe {
        let v_shuf = vld1q_u8(BIOPHYS_SHUF_TOPO.as_ptr());
        let v_mask = vld1q_u8(BIOPHYS_MASK_TOPO.as_ptr());
        let v_sign = vld1q_u8(BIOPHYS_SIGN_FLIP.as_ptr());

        let first = veorq_u8(vandq_u8(vqtbl1q_u8(vld1q_u8(base), v_shuf), v_mask), v_sign);
        let mut v_min = first;
        let mut v_max = first;

        let mut i = 1usize;
        while i + 1 < n {
            let cur = veorq_u8(
                vandq_u8(vqtbl1q_u8(vld1q_u8(base.add(i * 14)), v_shuf), v_mask),
                v_sign,
            );
            v_min = vminq_u8(v_min, cur);
            v_max = vmaxq_u8(v_max, cur);
            i += 1;
        }

        vst1q_u8(min_buf.as_mut_ptr(), veorq_u8(v_min, v_sign));
        vst1q_u8(max_buf.as_mut_ptr(), veorq_u8(v_max, v_sign));
    }

    min_buf[12] |= min_buf[14] | min_buf[15];
    max_buf[12] |= max_buf[14] | max_buf[15];
    let min_b: RawSeqBiophys = bytemuck::pod_read_unaligned(&min_buf[..14]);
    let max_b: RawSeqBiophys = bytemuck::pod_read_unaligned(&max_buf[..14]);
    let last = members[n - 1];
    (min_b.min_elem(last), max_b.max_elem(last))
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
#[must_use]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "v128_load and v128_store support arbitrary unaligned byte addresses"
)]
fn minmax_raw_seq_biophys_wasm_simd128(
    members: &[RawSeqBiophys],
) -> (RawSeqBiophys, RawSeqBiophys) {
    use core::arch::wasm32::{
        i8x16_swizzle, u8x16_max, u8x16_min, v128, v128_and, v128_load, v128_store, v128_xor,
    };

    let n = members.len();
    debug_assert!(n >= 2);
    let base = members.as_ptr().cast::<u8>();
    let mut min_buf = [0u8; 16];
    let mut max_buf = [0u8; 16];

    // SAFETY: `n >= 2` guarantees `members` spans `n * 14 >= 28` contiguous initialized bytes.
    // For every `i in 0..(n - 1)`, `i * 14 + 16 <= (n - 2) * 14 + 16 = n * 14 - 12 < n * 14`,
    // so every 16-byte `v128_load` read at `base.add(i * 14)` is strictly in-bounds.
    unsafe {
        let v_shuf = v128_load(BIOPHYS_SHUF_TOPO.as_ptr().cast::<v128>());
        let v_mask = v128_load(BIOPHYS_MASK_TOPO.as_ptr().cast::<v128>());
        let v_sign = v128_load(BIOPHYS_SIGN_FLIP.as_ptr().cast::<v128>());

        let first = v128_xor(
            v128_and(
                i8x16_swizzle(v128_load(base.cast::<v128>()), v_shuf),
                v_mask,
            ),
            v_sign,
        );
        let mut v_min = first;
        let mut v_max = first;

        let mut i = 1usize;
        while i + 1 < n {
            let cur = v128_xor(
                v128_and(
                    i8x16_swizzle(v128_load(base.add(i * 14).cast::<v128>()), v_shuf),
                    v_mask,
                ),
                v_sign,
            );
            v_min = u8x16_min(v_min, cur);
            v_max = u8x16_max(v_max, cur);
            i += 1;
        }

        v128_store(min_buf.as_mut_ptr().cast::<v128>(), v128_xor(v_min, v_sign));
        v128_store(max_buf.as_mut_ptr().cast::<v128>(), v128_xor(v_max, v_sign));
    }

    min_buf[12] |= min_buf[14] | min_buf[15];
    max_buf[12] |= max_buf[14] | max_buf[15];
    let min_b: RawSeqBiophys = bytemuck::pod_read_unaligned(&min_buf[..14]);
    let max_b: RawSeqBiophys = bytemuck::pod_read_unaligned(&max_buf[..14]);
    let last = members[n - 1];
    (min_b.min_elem(last), max_b.max_elem(last))
}

/// Scalar reference implementation for computing the element-wise `(min, max)` envelope across a
/// slice of [`RawSeqBiophys`] records.
#[inline]
#[must_use]
pub fn minmax_raw_seq_biophys_scalar(members: &[RawSeqBiophys]) -> (RawSeqBiophys, RawSeqBiophys) {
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

/// Computes the element-wise `(min, max)` envelope across a non-empty slice of [`RawSeqBiophys`]
/// records using `x86_64` `AVX2`, `aarch64` `NEON`, `wasm32` `simd128`, or scalar reduction.
#[inline]
#[must_use]
pub fn minmax_raw_seq_biophys(members: &[RawSeqBiophys]) -> (RawSeqBiophys, RawSeqBiophys) {
    if members.is_empty() {
        return (RawSeqBiophys::default(), RawSeqBiophys::default());
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    if members.len() >= 3 {
        // SAFETY: `target_feature = "avx2"` is enabled on this build and `members.len() >= 3`.
        return unsafe { minmax_raw_seq_biophys_avx2(members) };
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    if members.len() >= 3 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: Runtime `avx2` support verified via `is_x86_feature_detected!` and `members.len() >= 3`.
        return unsafe { minmax_raw_seq_biophys_avx2(members) };
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if members.len() >= 2 {
        return minmax_raw_seq_biophys_neon(members);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if members.len() >= 2 {
        return minmax_raw_seq_biophys_wasm_simd128(members);
    }
    minmax_raw_seq_biophys_scalar(members)
}

// ============================================================================
// Shared `aarch64` NEON Branchless Bitmask Helpers (`INV-SIMD-AARCH64-PARITY`)
// ============================================================================

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
const NEON_MOVEMASK_BIT_WEIGHTS: [u8; 16] =
    [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
#[must_use]
pub(super) unsafe fn neon_movemask_u8(cmp: core::arch::aarch64::uint8x16_t) -> u16 {
    use core::arch::aarch64::{
        vandq_u8, vgetq_lane_u16, vld1q_u8, vpaddq_u8, vreinterpretq_u16_u8,
    };
    const _: () = assert!(cfg!(target_endian = "little"));
    // SAFETY: `neon` is enabled on `aarch64`, and `NEON_MOVEMASK_BIT_WEIGHTS` has 16 bytes.
    unsafe {
        let weights = vld1q_u8(NEON_MOVEMASK_BIT_WEIGHTS.as_ptr());
        let masked = vandq_u8(cmp, weights);
        let p1 = vpaddq_u8(masked, masked);
        let p2 = vpaddq_u8(p1, p1);
        let p3 = vpaddq_u8(p2, p2);
        vgetq_lane_u16::<0>(vreinterpretq_u16_u8(p3))
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
#[must_use]
unsafe fn neon_movemask64_u8(
    c0: core::arch::aarch64::uint8x16_t,
    c1: core::arch::aarch64::uint8x16_t,
    c2: core::arch::aarch64::uint8x16_t,
    c3: core::arch::aarch64::uint8x16_t,
) -> u64 {
    use core::arch::aarch64::{
        vandq_u8, vgetq_lane_u64, vld1q_u8, vpaddq_u8, vreinterpretq_u64_u8,
    };
    const _: () = assert!(cfg!(target_endian = "little"));
    // SAFETY: `neon` is enabled on `aarch64`, and `NEON_MOVEMASK_BIT_WEIGHTS` has 16 bytes.
    unsafe {
        let weights = vld1q_u8(NEON_MOVEMASK_BIT_WEIGHTS.as_ptr());
        let m0 = vandq_u8(c0, weights);
        let m1 = vandq_u8(c1, weights);
        let m2 = vandq_u8(c2, weights);
        let m3 = vandq_u8(c3, weights);
        let p01 = vpaddq_u8(m0, m1);
        let p23 = vpaddq_u8(m2, m3);
        let p0123 = vpaddq_u8(p01, p23);
        let packed = vpaddq_u8(p0123, p0123);
        vgetq_lane_u64::<0>(vreinterpretq_u64_u8(packed))
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
#[must_use]
unsafe fn neon_movemask_u16(
    eq0: core::arch::aarch64::uint16x8_t,
    eq1: core::arch::aarch64::uint16x8_t,
) -> u16 {
    use core::arch::aarch64::{vreinterpretq_u8_u16, vuzp1q_u8};
    // SAFETY: `neon` is enabled on `aarch64`; `vuzp1q_u8` narrows 16 `0x0000`/`0xFFFF` `u16`
    // comparison lanes to 16 `0x00`/`0xFF` `u8` lanes in a single instruction.
    unsafe {
        let narrowed = vuzp1q_u8(vreinterpretq_u8_u16(eq0), vreinterpretq_u8_u16(eq1));
        neon_movemask_u8(narrowed)
    }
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

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
#[must_use]
pub(super) fn eval_u8_range_mask64_exact_neon(col: &[u8; 64], lo: u8, hi: u8) -> u64 {
    use core::arch::aarch64::{vceqq_u8, vcgeq_u8, vcleq_u8, vdupq_n_u8, vld1q_u8, vsubq_u8};
    let ptr = col.as_ptr();
    // SAFETY: `col` is `&[u8; 64]`, guaranteeing four 16-byte readable spans at offsets 0, 16, 32, 48,
    // and `neon` is enabled on `aarch64`.
    unsafe {
        let raw0 = vld1q_u8(ptr);
        let raw1 = vld1q_u8(ptr.add(16));
        let raw2 = vld1q_u8(ptr.add(32));
        let raw3 = vld1q_u8(ptr.add(48));
        let (c0, c1, c2, c3) = if lo == hi {
            let v_eq = vdupq_n_u8(lo);
            (
                vceqq_u8(raw0, v_eq),
                vceqq_u8(raw1, v_eq),
                vceqq_u8(raw2, v_eq),
                vceqq_u8(raw3, v_eq),
            )
        } else if lo == 0 {
            let v_hi = vdupq_n_u8(hi);
            (
                vcleq_u8(raw0, v_hi),
                vcleq_u8(raw1, v_hi),
                vcleq_u8(raw2, v_hi),
                vcleq_u8(raw3, v_hi),
            )
        } else if hi == u8::MAX {
            let v_lo = vdupq_n_u8(lo);
            (
                vcgeq_u8(raw0, v_lo),
                vcgeq_u8(raw1, v_lo),
                vcgeq_u8(raw2, v_lo),
                vcgeq_u8(raw3, v_lo),
            )
        } else {
            let v_lo = vdupq_n_u8(lo);
            let v_span = vdupq_n_u8(hi.wrapping_sub(lo));
            (
                vcleq_u8(vsubq_u8(raw0, v_lo), v_span),
                vcleq_u8(vsubq_u8(raw1, v_lo), v_span),
                vcleq_u8(vsubq_u8(raw2, v_lo), v_span),
                vcleq_u8(vsubq_u8(raw3, v_lo), v_span),
            )
        };
        neon_movemask64_u8(c0, c1, c2, c3)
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

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        use core::arch::aarch64::{vceqq_u8, vcgeq_u8, vcleq_u8, vdupq_n_u8, vld1q_u8, vsubq_u8};
        // SAFETY: `col` is `&[u8; 16]`, guaranteeing a 16-byte readable span at `col.as_ptr()`,
        // and `neon` is enabled on `aarch64`.
        unsafe {
            let raw = vld1q_u8(col.as_ptr());
            let cmp = if lo == hi {
                vceqq_u8(raw, vdupq_n_u8(lo))
            } else if lo == 0 {
                vcleq_u8(raw, vdupq_n_u8(hi))
            } else if hi == u8::MAX {
                vcgeq_u8(raw, vdupq_n_u8(lo))
            } else {
                vcleq_u8(
                    vsubq_u8(raw, vdupq_n_u8(lo)),
                    vdupq_n_u8(hi.wrapping_sub(lo)),
                )
            };
            neon_movemask_u8(cmp)
        }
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
        all(target_arch = "aarch64", target_feature = "neon"),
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

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        eval_u8_range_mask64_exact_neon(col, lo, hi)
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        eval_u8_range_mask64_exact_wasm(col, lo, hi)
    }

    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "aarch64", target_feature = "neon"),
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

#[cfg(all(target_arch = "x86_64", target_feature = "sse4.1"))]
#[inline]
#[must_use]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "_mm_loadu_si128 supports arbitrary unaligned byte addresses"
)]
#[expect(
    clippy::cast_possible_truncation,
    reason = "_mm_movemask_epi8 produces a 16-bit bitmask in [0, 0xFFFF]"
)]
fn eval_u16_range_mask16_exact_sse41(slice: &[u16; 16], lo: u16, hi: u16) -> u16 {
    use core::arch::x86_64::{
        __m128i, _mm_cmpeq_epi16, _mm_loadu_si128, _mm_max_epu16, _mm_min_epu16, _mm_movemask_epi8,
        _mm_packs_epi16, _mm_set1_epi16,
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
    bits as u16
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
#[must_use]
fn eval_u16_range_mask16_exact_neon(slice: &[u16; 16], lo: u16, hi: u16) -> u16 {
    use core::arch::aarch64::{vceqq_u16, vcgeq_u16, vcleq_u16, vdupq_n_u16, vld1q_u16, vsubq_u16};
    let ptr = slice.as_ptr();
    // SAFETY: `slice` is `&[u16; 16]`, guaranteeing two 16-byte (`8 x u16`) readable spans
    // at `ptr` and `ptr.add(8)`, and `neon` is enabled on `aarch64`.
    unsafe {
        let raw0 = vld1q_u16(ptr);
        let raw1 = vld1q_u16(ptr.add(8));
        let (eq0, eq1) = if lo == hi {
            let v_eq = vdupq_n_u16(lo);
            (vceqq_u16(raw0, v_eq), vceqq_u16(raw1, v_eq))
        } else if lo == 0 {
            let v_hi = vdupq_n_u16(hi);
            (vcleq_u16(raw0, v_hi), vcleq_u16(raw1, v_hi))
        } else if hi == u16::MAX {
            let v_lo = vdupq_n_u16(lo);
            (vcgeq_u16(raw0, v_lo), vcgeq_u16(raw1, v_lo))
        } else {
            let v_lo = vdupq_n_u16(lo);
            let v_span = vdupq_n_u16(hi.wrapping_sub(lo));
            (
                vcleq_u16(vsubq_u16(raw0, v_lo), v_span),
                vcleq_u16(vsubq_u16(raw1, v_lo), v_span),
            )
        };
        neon_movemask_u16(eq0, eq1)
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
#[must_use]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "v128_load supports arbitrary unaligned byte addresses"
)]
fn eval_u16_range_mask16_exact_wasm(slice: &[u16; 16], lo: u16, hi: u16) -> u16 {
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

/// Evaluates a closed `u16` interval `[lo, hi]` (`lo <= hi`) across an exact 16-element slice
/// `slice: &[u16; 16]`, returning a `u16` bitmask (`bit k == 1` iff `lo <= slice[k] <= hi`,
/// `INV-SORT-U16-SIMD16-TAIL-14`).
///
/// Caller precondition: `lo <= hi`.
#[inline]
#[must_use]
pub fn eval_u16_range_mask16_exact(slice: &[u16; 16], lo: u16, hi: u16) -> u16 {
    debug_assert!(lo <= hi);
    if lo == 0 && hi == u16::MAX {
        return u16::MAX;
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "sse4.1"))]
    {
        eval_u16_range_mask16_exact_sse41(slice, lo, hi)
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        eval_u16_range_mask16_exact_neon(slice, lo, hi)
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        eval_u16_range_mask16_exact_wasm(slice, lo, hi)
    }

    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "sse4.1"),
        all(target_arch = "aarch64", target_feature = "neon"),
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

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
#[must_use]
pub(super) fn eval_u16_range_mask64_exact_neon(slice: &[u16; 64], lo: u16, hi: u16) -> u64 {
    use core::arch::aarch64::{
        vceqq_u16, vcgeq_u16, vcleq_u16, vdupq_n_u8, vdupq_n_u16, vld1q_u16, vreinterpretq_u8_u16,
        vsubq_u16, vuzp1q_u8,
    };
    let ptr = slice.as_ptr();
    // SAFETY: `slice` is `&[u16; 64]`, guaranteeing 64 `u16`s (`8 x 8` NEON vectors) are readable
    // starting at `ptr`, and `neon` is enabled on `aarch64`.
    unsafe {
        let mut narrowed = [vdupq_n_u8(0); 4];
        let mut g = 0usize;
        while g < 4 {
            let base = g * 16;
            let raw0 = vld1q_u16(ptr.add(base));
            let raw1 = vld1q_u16(ptr.add(base + 8));
            let (eq0, eq1) = if lo == hi {
                let v_eq = vdupq_n_u16(lo);
                (vceqq_u16(raw0, v_eq), vceqq_u16(raw1, v_eq))
            } else if lo == 0 {
                let v_hi = vdupq_n_u16(hi);
                (vcleq_u16(raw0, v_hi), vcleq_u16(raw1, v_hi))
            } else if hi == u16::MAX {
                let v_lo = vdupq_n_u16(lo);
                (vcgeq_u16(raw0, v_lo), vcgeq_u16(raw1, v_lo))
            } else {
                let v_lo = vdupq_n_u16(lo);
                let v_span = vdupq_n_u16(hi.wrapping_sub(lo));
                (
                    vcleq_u16(vsubq_u16(raw0, v_lo), v_span),
                    vcleq_u16(vsubq_u16(raw1, v_lo), v_span),
                )
            };
            narrowed[g] = vuzp1q_u8(vreinterpretq_u8_u16(eq0), vreinterpretq_u8_u16(eq1));
            g += 1;
        }
        neon_movemask64_u8(narrowed[0], narrowed[1], narrowed[2], narrowed[3])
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

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        eval_u16_range_mask64_exact_neon(slice, lo, hi)
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        eval_u16_range_mask64_exact_wasm(slice, lo, hi)
    }

    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "aarch64", target_feature = "neon"),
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

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "active_mask shift masked by & 0x0F and vaddvq_u32 over {1,2,4,8} are strictly in 0..=15, fitting losslessly in u8"
)]
pub(super) fn eval_u32_adj_diff_range_mask64_exact_neon(
    offsets: &[u32; 65],
    lo: u32,
    hi: u32,
    active_mask: u64,
) -> u64 {
    use core::arch::aarch64::{
        vaddvq_u32, vandq_u32, vcleq_u32, vdupq_n_u32, vld1q_u32, vsubq_u32,
    };

    const BIT_WEIGHTS_U32: [u32; 4] = [1, 2, 4, 8];
    let ptr = offsets.as_ptr();
    let mut out = 0u64;
    let mut q = 0usize;
    // SAFETY: `offsets` is `&[u32; 65]`, so for every `q in 0..16` (`base = q * 4 <= 60`),
    // `ptr.add(base)` and `ptr.add(base + 1)` each address 4 initialized `u32` lanes,
    // and `neon` is enabled on `aarch64`.
    unsafe {
        let v_lo = vdupq_n_u32(lo);
        let v_span = vdupq_n_u32(hi.wrapping_sub(lo));
        let v_bits = vld1q_u32(BIT_WEIGHTS_U32.as_ptr());
        while q < 16 {
            let nib_active = u8::try_from((active_mask >> (q * 4)) & 0x0F).unwrap_or(0);
            if nib_active != 0 {
                let base = q * 4;
                let v_cur = vld1q_u32(ptr.add(base));
                let v_next = vld1q_u32(ptr.add(base + 1));
                let v_diff = vsubq_u32(v_next, v_cur);
                let v_u = vsubq_u32(v_diff, v_lo);
                let cmp = vcleq_u32(v_u, v_span);
                let in_bits = (vaddvq_u32(vandq_u32(cmp, v_bits)) as u8) & nib_active;
                out |= u64::from(in_bits) << (q * 4);
            }
            q += 1;
        }
    }
    out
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
            let nib_active = u8::try_from((active_mask >> (q * 4)) & 0x0F).unwrap_or(0);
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
/// - On `aarch64` with `neon`, evaluates 4 adjacent differences per `uint32x4_t` nibble, skipping
///   inactive nibbles.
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
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            return eval_u32_adj_diff_range_mask64_exact_neon(chunk65, lo, hi, active_mask);
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            return eval_u32_adj_diff_range_mask64_exact_wasm(chunk65, lo, hi, active_mask);
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", target_feature = "avx2"),
            all(target_arch = "aarch64", target_feature = "neon"),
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

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
#[must_use]
pub(super) fn eval_u8_coupled_lut32_ge_mask64_exact_neon(
    val_col: &[u8; 64],
    idx_col: &[u8; 64],
    lut32: &[u8; 32],
) -> u64 {
    use core::arch::aarch64::{uint8x16x2_t, vcgeq_u8, vdupq_n_u8, vld1q_u8, vminq_u8, vqtbl2q_u8};
    let val_ptr = val_col.as_ptr();
    let idx_ptr = idx_col.as_ptr();
    let lut_ptr = lut32.as_ptr();
    // SAFETY: `val_col` and `idx_col` are `&[u8; 64]` (`4 x 16` bytes each), `lut32` is
    // `&[u8; 32]` (`2 x 16` bytes), and `neon` is enabled on `aarch64`.
    unsafe {
        let tbl = uint8x16x2_t(vld1q_u8(lut_ptr), vld1q_u8(lut_ptr.add(16)));
        let v_31 = vdupq_n_u8(31);
        let ge0 = vcgeq_u8(
            vld1q_u8(val_ptr),
            vqtbl2q_u8(tbl, vminq_u8(vld1q_u8(idx_ptr), v_31)),
        );
        let ge1 = vcgeq_u8(
            vld1q_u8(val_ptr.add(16)),
            vqtbl2q_u8(tbl, vminq_u8(vld1q_u8(idx_ptr.add(16)), v_31)),
        );
        let ge2 = vcgeq_u8(
            vld1q_u8(val_ptr.add(32)),
            vqtbl2q_u8(tbl, vminq_u8(vld1q_u8(idx_ptr.add(32)), v_31)),
        );
        let ge3 = vcgeq_u8(
            vld1q_u8(val_ptr.add(48)),
            vqtbl2q_u8(tbl, vminq_u8(vld1q_u8(idx_ptr.add(48)), v_31)),
        );
        neon_movemask64_u8(ge0, ge1, ge2, ge3)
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
/// - On `aarch64` with `neon`, clamps `w = idx.min(31)` via `vminq_u8` and performs a single-instruction
///   32-entry lookup via `vqtbl2q_u8` followed by `vcgeq_u8` and branchless `vpaddq_u8` movemask.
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

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        eval_u8_coupled_lut32_ge_mask64_exact_neon(val_col, idx_col, lut32)
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        eval_u8_coupled_lut32_ge_mask64_exact_wasm(val_col, idx_col, lut32)
    }

    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "aarch64", target_feature = "neon"),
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
