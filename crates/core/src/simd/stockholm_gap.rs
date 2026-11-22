//! Cross-ISA SIMD (`AVX2`, `SSE2`, `NEON`, `wasm32 simd128`, scalar) Stockholm non-gap
//! residue extractor (`pvault_core::simd::stockholm_gap`).
//!
//! Pfam `Pfam-A.full.gz` alignment rows are `85–98%` `'.'` and `'-'` gap characters.
//! This module skips 16/32-byte all-gap vector spans in a single SIMD compare + movemask
//! check and iterates via `trailing_zeros` strictly over occupied residues, hoisting the
//! `row.len() <= u32::MAX` bounds check once per row.

use crate::types::Residue;

/// Scalar reference implementation appending `(col: u32, Residue)` for every byte
/// `b != b'-' && b != b'.'` in `row`, mapping unknown ASCII/non-ASCII bytes to [`Residue::X`].
///
/// Hoists `u32::try_from(row.len())` once per row so every emitted column index is guaranteed
/// to fit losslessly in `u32`.
#[inline]
pub fn extract_stockholm_non_gap_positions_scalar(
    row: &[u8],
    col_out: &mut Vec<u32>,
    res_out: &mut Vec<Residue>,
) -> anyhow::Result<()> {
    let _ = u32::try_from(row.len())?;
    push_scalar_tail(row, 0, col_out, res_out);
    Ok(())
}

/// Appends `(col: u32, Residue)` for every non-gap byte (`b != b'-' && b != b'.'`) in `row`
/// using cross-ISA SIMD (`x86_64` `AVX2` 32-wide / `SSE2` 16-wide, `aarch64` `NEON` 16-wide,
/// `wasm32` `simd128` 16-wide, or scalar fallback).
///
/// Produces bit-for-bit identical output to [`extract_stockholm_non_gap_positions_scalar`] across
/// all byte values `0..=255` and arbitrary unaligned lengths (`INV-SIMD-AARCH64-PARITY`).
#[inline]
pub fn extract_stockholm_non_gap_positions(
    row: &[u8],
    col_out: &mut Vec<u32>,
    res_out: &mut Vec<Residue>,
) -> anyhow::Result<()> {
    let _ = u32::try_from(row.len())?;

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        extract_stockholm_non_gap_avx2(row, col_out, res_out);
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    {
        extract_stockholm_non_gap_sse2(row, col_out, res_out);
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        extract_stockholm_non_gap_neon(row, col_out, res_out);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        extract_stockholm_non_gap_wasm_simd128(row, col_out, res_out);
    }
    #[cfg(not(any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        push_scalar_tail(row, 0, col_out, res_out);
    }
    Ok(())
}

#[inline]
fn push_scalar_tail(
    row: &[u8],
    start_idx: usize,
    col_out: &mut Vec<u32>,
    res_out: &mut Vec<Residue>,
) {
    for (rel, &b) in row[start_idx..].iter().enumerate() {
        if b != b'-' && b != b'.' {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "Caller hoisted u32::try_from(row.len())?; start_idx + rel < row.len() <= u32::MAX"
            )]
            let col = (start_idx + rel) as u32;
            col_out.push(col);
            res_out.push(Residue::from_ascii(b).unwrap_or(Residue::X));
        }
    }
}

#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[inline]
fn push_masked_residues(
    row: &[u8],
    base_col: u32,
    mut non_gap_mask: u32,
    col_out: &mut Vec<u32>,
    res_out: &mut Vec<Residue>,
) {
    while non_gap_mask != 0 {
        let lane = non_gap_mask.trailing_zeros();
        let col = base_col + lane;
        let b = row[col as usize];
        col_out.push(col);
        res_out.push(Residue::from_ascii(b).unwrap_or(Residue::X));
        non_gap_mask &= non_gap_mask - 1;
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "_mm256_loadu_si256 supports arbitrary unaligned byte addresses"
)]
fn extract_stockholm_non_gap_avx2(row: &[u8], col_out: &mut Vec<u32>, res_out: &mut Vec<Residue>) {
    use core::arch::x86_64::{
        __m256i, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_movemask_epi8, _mm256_or_si256,
        _mm256_set1_epi8,
    };

    let n = row.len();
    let ptr = row.as_ptr();
    // SAFETY: `avx2` is enabled at compile time; `_mm256_set1_epi8` is a pure register broadcast.
    let (v_dash, v_dot) = unsafe {
        (
            _mm256_set1_epi8(b'-'.cast_signed()),
            _mm256_set1_epi8(b'.'.cast_signed()),
        )
    };

    let mut idx = 0usize;
    while idx + 32 <= n {
        // SAFETY: `idx + 32 <= n == row.len()` guarantees 32 readable bytes at `ptr.add(idx)`.
        let non_gap_mask = unsafe {
            let va = _mm256_loadu_si256(ptr.add(idx).cast::<__m256i>());
            let is_gap =
                _mm256_or_si256(_mm256_cmpeq_epi8(va, v_dash), _mm256_cmpeq_epi8(va, v_dot));
            !_mm256_movemask_epi8(is_gap).cast_unsigned()
        };
        if non_gap_mask != 0 {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "Caller hoisted u32::try_from(row.len())?; idx < n <= u32::MAX"
            )]
            let base_col = idx as u32;
            push_masked_residues(row, base_col, non_gap_mask, col_out, res_out);
        }
        idx += 32;
    }

    if idx < n {
        push_scalar_tail(row, idx, col_out, res_out);
    }
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[inline]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "_mm_loadu_si128 supports arbitrary unaligned byte addresses"
)]
fn extract_stockholm_non_gap_sse2(row: &[u8], col_out: &mut Vec<u32>, res_out: &mut Vec<Residue>) {
    use core::arch::x86_64::{
        __m128i, _mm_cmpeq_epi8, _mm_loadu_si128, _mm_movemask_epi8, _mm_or_si128, _mm_set1_epi8,
    };

    let n = row.len();
    let ptr = row.as_ptr();
    // SAFETY: `SSE2` is guaranteed enabled on all `x86_64` targets.
    let (v_dash, v_dot) = unsafe {
        (
            _mm_set1_epi8(b'-'.cast_signed()),
            _mm_set1_epi8(b'.'.cast_signed()),
        )
    };

    let mut idx = 0usize;
    while idx + 16 <= n {
        // SAFETY: `idx + 16 <= n == row.len()` guarantees 16 readable bytes at `ptr.add(idx)`.
        let non_gap_mask = unsafe {
            let va = _mm_loadu_si128(ptr.add(idx).cast::<__m128i>());
            let is_gap = _mm_or_si128(_mm_cmpeq_epi8(va, v_dash), _mm_cmpeq_epi8(va, v_dot));
            (!_mm_movemask_epi8(is_gap).cast_unsigned()) & 0xFFFF
        };
        if non_gap_mask != 0 {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "Caller hoisted u32::try_from(row.len())?; idx < n <= u32::MAX"
            )]
            let base_col = idx as u32;
            push_masked_residues(row, base_col, non_gap_mask, col_out, res_out);
        }
        idx += 16;
    }

    if idx < n {
        push_scalar_tail(row, idx, col_out, res_out);
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
fn extract_stockholm_non_gap_neon(row: &[u8], col_out: &mut Vec<u32>, res_out: &mut Vec<Residue>) {
    use core::arch::aarch64::{vceqq_u8, vdupq_n_u8, vld1q_u8, vminvq_u8, vorrq_u8};

    let n = row.len();
    let ptr = row.as_ptr();
    // SAFETY: `neon` is enabled on `aarch64`; `vdupq_n_u8` broadcasts constants into registers.
    let (v_dash, v_dot) = unsafe { (vdupq_n_u8(b'-'), vdupq_n_u8(b'.')) };

    let mut idx = 0usize;
    while idx + 16 <= n {
        // SAFETY: `idx + 16 <= n == row.len()` guarantees 16 readable bytes at `ptr.add(idx)`.
        let non_gap_mask = unsafe {
            let va = vld1q_u8(ptr.add(idx));
            let is_gap = vorrq_u8(vceqq_u8(va, v_dash), vceqq_u8(va, v_dot));
            if vminvq_u8(is_gap) != 0 {
                0u32
            } else {
                u32::from(!super::soa_mask64::neon_movemask_u8(is_gap))
            }
        };
        if non_gap_mask != 0 {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "Caller hoisted u32::try_from(row.len())?; idx < n <= u32::MAX"
            )]
            let base_col = idx as u32;
            push_masked_residues(row, base_col, non_gap_mask, col_out, res_out);
        }
        idx += 16;
    }

    if idx < n {
        push_scalar_tail(row, idx, col_out, res_out);
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "v128_load supports arbitrary unaligned byte addresses"
)]
fn extract_stockholm_non_gap_wasm_simd128(
    row: &[u8],
    col_out: &mut Vec<u32>,
    res_out: &mut Vec<Residue>,
) {
    use core::arch::wasm32::{u8x16_bitmask, u8x16_eq, u8x16_splat, v128, v128_load, v128_or};

    let n = row.len();
    let ptr = row.as_ptr();
    let v_dash = u8x16_splat(b'-');
    let v_dot = u8x16_splat(b'.');

    let mut idx = 0usize;
    while idx + 16 <= n {
        // SAFETY: `idx + 16 <= n == row.len()` guarantees 16 readable bytes at `ptr.add(idx)`.
        let va = unsafe { v128_load(ptr.add(idx).cast::<v128>()) };
        let is_gap = v128_or(u8x16_eq(va, v_dash), u8x16_eq(va, v_dot));
        let non_gap_mask = u32::from(!u8x16_bitmask(is_gap));
        if non_gap_mask != 0 {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "Caller hoisted u32::try_from(row.len())?; idx < n <= u32::MAX"
            )]
            let base_col = idx as u32;
            push_masked_residues(row, base_col, non_gap_mask, col_out, res_out);
        }
        idx += 16;
    }

    if idx < n {
        push_scalar_tail(row, idx, col_out, res_out);
    }
}
