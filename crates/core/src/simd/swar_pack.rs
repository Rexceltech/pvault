//! 64-bit SWAR 5-bit residue/3Di unpacking and lane match kernels.

use super::{
    CentroidCol0, ControlFlow, ModelAtomIdx0, Residue, State3Di, unpack_3di_at, unpack_residue_at,
};

pub(super) const LANE_LSB_5BIT: u64 = 0x0000_0008_4210_8421;
pub(super) const LANE_MSB_5BIT: u64 = 0x0000_0084_2108_4210;
pub(super) const LANE_LOW4_5BIT: u64 = 0x0000_007B_DEF7_BDEF;

pub(super) const LANE12_LSB_5BIT: u64 = 0x0084_2108_4210_8421;
pub(super) const LANE12_MSB_5BIT: u64 = 0x0842_1084_2108_4210;
pub(super) const LANE12_LOW4_5BIT: u64 = 0x07BD_EF7B_DEF7_BDEF;
/// 60-bit mask covering 12 packed 5-bit residue lanes (`12 * 5 = 60` bits) inside a `u64`.
pub(crate) const MASK_60BIT_12LANES: u64 = 0x0FFF_FFFF_FFFF_FFFF;

/// Checks in parallel directly on a packed 40-bit (8 x 5-bit lane) word `w` whether all 8 lanes
/// hold valid `Residue` discriminants (`< 26`) without butterfly unpacking.
///
/// A 5-bit code is `>= 26` (`11010_2 ..= 11111_2`) if and only if bit 4 (`16`) and bit 3 (`8`)
/// are both `1`, and at least one of bit 2 (`4`) or bit 1 (`2`) is `1`.
#[inline]
#[must_use]
pub(crate) const fn packed_8x_5bit_all_below_26(w: u64) -> bool {
    ((w & (w << 1) & ((w << 2) | (w << 3))) & LANE_MSB_5BIT) == 0
}

/// Checks in parallel directly on a packed 40-bit (8 x 5-bit lane) word `w` whether any of the 8
/// 5-bit lanes equals `code` (`0..32`) without butterfly unpacking.
#[inline]
#[must_use]
pub(crate) const fn packed_8x_5bit_has_lane_eq(w: u64, code: u8) -> bool {
    let x = w ^ (code as u64).wrapping_mul(LANE_LSB_5BIT);
    (x.wrapping_sub(LANE_LSB_5BIT) & !x & LANE_MSB_5BIT) != 0
}

/// Computes an exact 8-lane bitmask on a packed 40-bit (8 x 5-bit lane) word `w` where bit
/// `5 * k + 4` (`k in 0..8`) is `1` if and only if the `k`-th 5-bit lane equals `code` (`0..32`),
/// with zero cross-lane borrow.
#[inline]
#[must_use]
pub(crate) const fn packed_8x_5bit_lane_eq_mask(w: u64, code: u8) -> u64 {
    let x = w ^ (code as u64).wrapping_mul(LANE_LSB_5BIT);
    !(x | ((x & LANE_LOW4_5BIT).wrapping_add(LANE_LOW4_5BIT))) & LANE_MSB_5BIT
}

/// Checks in parallel across 8 5-bit lanes whether ANY lane `k in 0..8` simultaneously satisfies
/// `lane_k(w_lead) == lead_code` AND `lane_k(w_trail) == trail_code` without unpacking.
#[inline]
#[must_use]
pub(crate) const fn packed_8x_5bit_has_pair_eq(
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
pub(crate) const fn packed_8x_5bit_pair_eq_mask(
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
pub(crate) const fn packed_12x_5bit_has_lane_eq(w60: u64, code: u8) -> bool {
    let x = w60 ^ (code as u64).wrapping_mul(LANE12_LSB_5BIT);
    (x.wrapping_sub(LANE12_LSB_5BIT) & !x & LANE12_MSB_5BIT) != 0
}

/// Computes an exact 12-lane bitmask on a packed 60-bit (`12 x 5-bit` lane) word `w60` where bit
/// `5 * k + 4` (`k in 0..12`) is `1` if and only if the `k`-th 5-bit lane equals `code` (`0..32`),
/// with zero cross-lane borrow (`INV-SWAR12-5BIT-SAFETY`).
#[inline]
#[must_use]
pub(crate) const fn packed_12x_5bit_lane_eq_mask(w60: u64, code: u8) -> u64 {
    let x = w60 ^ (code as u64).wrapping_mul(LANE12_LSB_5BIT);
    !(x | ((x & LANE12_LOW4_5BIT).wrapping_add(LANE12_LOW4_5BIT))) & LANE12_MSB_5BIT
}

/// Checks in parallel across 12 5-bit lanes (`60 bits`) whether ANY lane `k in 0..12`
/// simultaneously satisfies `lane_k(w_lead60) == lead_code` AND `lane_k(w_trail60) == trail_code`
/// without unpacking (`INV-SWAR12-5BIT-SAFETY`).
#[inline]
#[must_use]
pub(crate) const fn packed_12x_5bit_has_pair_eq(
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
pub(crate) const fn packed_12x_5bit_pair_eq_mask(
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
const fn unpack_5bit_8x_swar(w: u64) -> u64 {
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
const fn all_8_residues_valid_swar(unpacked_u64: u64) -> bool {
    (unpacked_u64.wrapping_add(0x6666_6666_6666_6666) & 0x8080_8080_8080_8080) == 0
}

/// Decodes 8 consecutive `Residue` values from the low 40 bits of `w` if all 8 5-bit codes are `< 26`.
#[inline]
#[must_use]
pub(crate) const fn decode_8_residues_swar(w: u64) -> Option<[Residue; 8]> {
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
const _: () = assert!(core::mem::size_of::<State3Di>() == core::mem::size_of::<u8>());
const _: () = assert!(core::mem::align_of::<State3Di>() == core::mem::align_of::<u8>());

/// Zero-copy view of a `&[Residue]` slice as its underlying `#[repr(u8)]` discriminant bytes (`0..=25`).
#[inline]
#[must_use]
pub const fn residue_slice_as_u8(slice: &[Residue]) -> &[u8] {
    // SAFETY: `Residue` is `#[repr(u8)]` with size 1 and alignment 1 (enforced by compile-time assertions above),
    // and every `Residue` value is an initialized `u8` in `0..=25`. Reinterpreting `&[Residue]`
    // of length `slice.len()` as `&[u8]` of the same length and lifetime is sound.
    unsafe { core::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), slice.len()) }
}

/// Zero-copy view of a `&[State3Di]` slice as its underlying `#[repr(u8)]` discriminant bytes (`0..=20`).
#[inline]
#[must_use]
pub(crate) const fn state3di_slice_as_u8(slice: &[State3Di]) -> &[u8] {
    // SAFETY: `State3Di` is `#[repr(u8)]` with size 1 and alignment 1 (enforced by compile-time assertions above),
    // and every `State3Di` value is an initialized `u8` in `0..=20`. Reinterpreting `&[State3Di]`
    // of length `slice.len()` as `&[u8]` of the same length and lifetime is sound.
    unsafe { core::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), slice.len()) }
}

pub(super) const RESIDUE_ASCII_UPPER_LUT: [u8; 32] = {
    let mut lut = [b'X'; 32];
    let mut i = 0usize;
    while i < Residue::COUNT {
        lut[i] = Residue::ALL[i].to_ascii_upper();
        i += 1;
    }
    lut
};

pub(super) const RESIDUE_ASCII_LOWER_LUT: [u8; 32] = {
    let mut lut = [b'x'; 32];
    let mut i = 0usize;
    while i < Residue::COUNT {
        lut[i] = Residue::ALL[i].to_ascii_lower();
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
pub fn extend_residues_ascii_upper(out: &mut Vec<u8>, residues: &[Residue]) {
    extend_residues_with_lut32(out, residues, &RESIDUE_ASCII_UPPER_LUT);
}

/// Appends the lowercase ASCII representation (`'a'..='z'`) of `residues` to `out` in a single
/// pass without redundant zero-initialization or per-residue `Vec::push` capacity checks.
///
/// Uses 16-byte vector table lookups on `x86_64` `AVX2` (`_mm_shuffle_epi8` + `_mm_blendv_epi8`)
/// and `aarch64` `NEON` (`vqtbl2q_u8`), with a scalar LUT tail for remaining residues.
#[inline]
pub fn extend_residues_ascii_lower(out: &mut Vec<u8>, residues: &[Residue]) {
    extend_residues_with_lut32(out, residues, &RESIDUE_ASCII_LOWER_LUT);
}

#[inline]
#[cfg_attr(
    all(target_arch = "x86_64", target_feature = "avx2"),
    expect(
        clippy::cast_ptr_alignment,
        reason = "_mm_loadu_si128 and _mm_storeu_si128 support arbitrary unaligned byte addresses"
    )
)]
fn extend_residues_with_lut32(out: &mut Vec<u8>, residues: &[Residue], lut: &[u8; 32]) {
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
            let lut_lo = _mm_loadu_si128(lut.as_ptr().cast::<__m128i>());
            let lut_hi = _mm_loadu_si128(lut.as_ptr().add(16).cast::<__m128i>());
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
            let tbl = uint8x16x2_t(vld1q_u8(lut.as_ptr()), vld1q_u8(lut.as_ptr().add(16)));
            while i + 16 <= n {
                let v = vld1q_u8(sp.add(i));
                vst1q_u8(dst.add(i), vqtbl2q_u8(tbl, v));
                i += 16;
            }
        }

        while i < n {
            let b = *src.get_unchecked(i);
            *dst.add(i) = lut[usize::from(b & 31)];
            i += 1;
        }
        out.set_len(start + n);
    }
}

/// Visits 5-bit packed residues in 8-residue SWAR blocks (`[Residue; 8]`) while valid 8-byte windows
/// remain, returning the residue index (`0`, `8`, `16`, ...) where block processing stopped so the
/// caller can process the `< 8` residue tail via [`unpack_residue_at`].
#[inline]
pub(crate) fn visit_packed_residue_blocks_5bit<B>(packed: &[u8], len: u16, mut on_block: B) -> u16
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
        let Some(res) = CentroidCol0::new(pos).and_then(|p| unpack_residue_at(packed, p)) else {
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
pub(crate) fn unpack_packed_window_fixed64(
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
        let Some(pos) = CentroidCol0::try_from_usize(win_start + k + rel) else {
            return false;
        };
        let Some(res) = unpack_residue_at(packed, pos) else {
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
        let Some(res) = CentroidCol0::new(pos).and_then(|p| unpack_residue_at(packed, p)) else {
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
const fn all_8_state3di_valid_swar(unpacked_u64: u64) -> bool {
    (unpacked_u64.wrapping_add(0x6B6B_6B6B_6B6B_6B6B) & 0x8080_8080_8080_8080) == 0
}

/// Decodes 8 consecutive `State3Di` values from the low 40 bits of `w` if all 8 5-bit codes are `< 21`.
#[inline]
#[must_use]
pub(crate) const fn decode_8_state3di_swar(w: u64) -> Option<[State3Di; 8]> {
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
pub(crate) fn visit_packed_3di_5bit<F>(
    packed: &[u8],
    len: u16,
    mut visitor: F,
) -> ControlFlow<(), u16>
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
        let Some(st) = ModelAtomIdx0::new(pos).and_then(|p| unpack_3di_at(packed, p)) else {
            return ControlFlow::Continue(pos);
        };
        if visitor(pos, st).is_break() {
            return ControlFlow::Break(());
        }
        idx += 1;
    }

    ControlFlow::Continue(len)
}

#[cfg(any(
    all(target_arch = "x86_64", target_feature = "avx2"),
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
const SHUF_5BIT_TO_U16_16B: [u8; 16] = [
    0, 1, // k=0: bits  0..5  (shift 0)
    0, 1, // k=1: bits  5..10 (shift 5)
    1, 2, // k=2: bits 10..15 (shift 2)
    1, 2, // k=3: bits 15..20 (shift 7)
    2, 3, // k=4: bits 20..25 (shift 4)
    3, 4, // k=5: bits 25..30 (shift 1)
    3, 4, // k=6: bits 30..35 (shift 6)
    4, 0x80, // k=7: bits 35..40 (byte 4 bits 3..8, high byte zeroed)
];

#[cfg(any(
    all(target_arch = "x86_64", target_feature = "avx2"),
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
const MUL_5BIT_SHIFT_U16: [u16; 8] = [
    1 << 11, // s=0
    1 << 6,  // s=5
    1 << 9,  // s=2
    1 << 4,  // s=7
    1 << 7,  // s=4
    1 << 10, // s=1
    1 << 5,  // s=6
    1 << 8,  // s=3
];

/// Scalar reference unpacker for 5-bit packed residue/3Di streams (`0..=31` per output byte).
///
/// Returns `false` without reading out of bounds if `packed.len() < (out.len() * 5).div_ceil(8)`.
#[inline]
pub(crate) fn unpack_5bit_to_u8_scalar(packed: &[u8], out: &mut [u8]) -> bool {
    let req_bytes = (out.len().saturating_mul(5)).div_ceil(8);
    if packed.len() < req_bytes {
        return false;
    }
    let mut res_idx = 0usize;
    let mut byte_idx = 0usize;
    while res_idx + 8 <= out.len() && byte_idx + 5 <= packed.len() {
        let b = &packed[byte_idx..byte_idx + 5];
        let w = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], 0, 0, 0]);
        let unpacked = unpack_5bit_8x_swar(w).to_le_bytes();
        out[res_idx..res_idx + 8].copy_from_slice(&unpacked);
        res_idx += 8;
        byte_idx += 5;
    }
    let rem = out.len() - res_idx;
    if rem > 0 {
        let rem_bytes = (rem * 5).div_ceil(8);
        let mut tail = [0u8; 8];
        tail[..rem_bytes].copy_from_slice(&packed[byte_idx..byte_idx + rem_bytes]);
        let unpacked = unpack_5bit_8x_swar(u64::from_le_bytes(tail)).to_le_bytes();
        out[res_idx..].copy_from_slice(&unpacked[..rem]);
    }
    true
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "Unaligned AVX2 intrinsics (_mm_loadl_epi64, _mm_loadu_si128, _mm256_storeu_si256) support arbitrary byte alignment"
)]
fn unpack_5bit_to_u8_avx2(packed: &[u8], out: &mut [u8]) -> (usize, usize) {
    use core::arch::x86_64::{
        __m128i, __m256i, _mm_loadl_epi64, _mm_loadu_si128, _mm256_broadcastsi128_si256,
        _mm256_mullo_epi16, _mm256_packus_epi16, _mm256_set_m128i, _mm256_shuffle_epi8,
        _mm256_srli_epi16, _mm256_storeu_si256,
    };
    let mut res_idx = 0usize;
    let mut byte_idx = 0usize;
    let out_len = out.len();
    let in_ptr = packed.as_ptr();
    let out_ptr = out.as_mut_ptr();
    // SAFETY: `avx2` is enabled on this target. Both constant tables are 16 bytes wide.
    let (v_shuf, v_mul) = unsafe {
        (
            _mm256_broadcastsi128_si256(_mm_loadu_si128(
                SHUF_5BIT_TO_U16_16B.as_ptr().cast::<__m128i>(),
            )),
            _mm256_broadcastsi128_si256(_mm_loadu_si128(
                MUL_5BIT_SHIFT_U16.as_ptr().cast::<__m128i>(),
            )),
        )
    };
    while res_idx + 32 <= out_len && byte_idx + 23 <= packed.len() {
        // SAFETY: `byte_idx + 23 <= packed.len()` guarantees 8 readable bytes at offsets
        // `+0`, `+5`, `+10`, `+15`, and `res_idx + 32 <= out_len` guarantees 32 writable bytes.
        unsafe {
            let lo0 = _mm_loadl_epi64(in_ptr.add(byte_idx).cast::<__m128i>());
            let lo1 = _mm_loadl_epi64(in_ptr.add(byte_idx + 5).cast::<__m128i>());
            let hi0 = _mm_loadl_epi64(in_ptr.add(byte_idx + 10).cast::<__m128i>());
            let hi1 = _mm_loadl_epi64(in_ptr.add(byte_idx + 15).cast::<__m128i>());
            let a_raw = _mm256_set_m128i(hi0, lo0);
            let b_raw = _mm256_set_m128i(hi1, lo1);
            let a_u16 = _mm256_srli_epi16(
                _mm256_mullo_epi16(_mm256_shuffle_epi8(a_raw, v_shuf), v_mul),
                11,
            );
            let b_u16 = _mm256_srli_epi16(
                _mm256_mullo_epi16(_mm256_shuffle_epi8(b_raw, v_shuf), v_mul),
                11,
            );
            let res32 = _mm256_packus_epi16(a_u16, b_u16);
            _mm256_storeu_si256(out_ptr.add(res_idx).cast::<__m256i>(), res32);
        }
        res_idx += 32;
        byte_idx += 20;
    }
    (res_idx, byte_idx)
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
fn unpack_5bit_to_u8_neon(packed: &[u8], out: &mut [u8]) -> (usize, usize) {
    use core::arch::aarch64::{
        vcombine_u8, vdup_n_u8, vld1_u8, vld1q_u8, vld1q_u16, vmovn_u16, vmulq_u16, vqtbl1q_u8,
        vreinterpretq_u16_u8, vshrq_n_u16, vst1q_u8,
    };
    let mut res_idx = 0usize;
    let mut byte_idx = 0usize;
    let out_len = out.len();
    let in_ptr = packed.as_ptr();
    let out_ptr = out.as_mut_ptr();
    // SAFETY: `neon` is enabled on `aarch64`. Both constant tables are 16 bytes wide.
    let (v_shuf, v_mul, v_zero8) = unsafe {
        (
            vld1q_u8(SHUF_5BIT_TO_U16_16B.as_ptr()),
            vld1q_u16(MUL_5BIT_SHIFT_U16.as_ptr()),
            vdup_n_u8(0),
        )
    };
    while res_idx + 16 <= out_len && byte_idx + 13 <= packed.len() {
        // SAFETY: `byte_idx + 13 <= packed.len()` guarantees 8 readable bytes at `+0` and `+5`,
        // and `res_idx + 16 <= out_len` guarantees 16 writable bytes.
        unsafe {
            let raw0 = vcombine_u8(vld1_u8(in_ptr.add(byte_idx)), v_zero8);
            let raw1 = vcombine_u8(vld1_u8(in_ptr.add(byte_idx + 5)), v_zero8);
            let u16_0 = vshrq_n_u16::<11>(vmulq_u16(
                vreinterpretq_u16_u8(vqtbl1q_u8(raw0, v_shuf)),
                v_mul,
            ));
            let u16_1 = vshrq_n_u16::<11>(vmulq_u16(
                vreinterpretq_u16_u8(vqtbl1q_u8(raw1, v_shuf)),
                v_mul,
            ));
            let res16 = vcombine_u8(vmovn_u16(u16_0), vmovn_u16(u16_1));
            vst1q_u8(out_ptr.add(res_idx), res16);
        }
        res_idx += 16;
        byte_idx += 10;
    }
    (res_idx, byte_idx)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "Unaligned wasm32 SIMD128 load/store intrinsics (v128_load, v128_load64_zero, v128_store) support arbitrary byte alignment"
)]
fn unpack_5bit_to_u8_wasm_simd128(packed: &[u8], out: &mut [u8]) -> (usize, usize) {
    use core::arch::wasm32::{
        i8x16_swizzle, i16x8_mul, u8x16_narrow_i16x8, u16x8_shr, v128, v128_load, v128_load64_zero,
        v128_store,
    };
    let mut res_idx = 0usize;
    let mut byte_idx = 0usize;
    let out_len = out.len();
    let in_ptr = packed.as_ptr();
    let out_ptr = out.as_mut_ptr();
    // SAFETY: Both constant tables are 16 bytes wide.
    let (v_shuf, v_mul) = unsafe {
        (
            v128_load(SHUF_5BIT_TO_U16_16B.as_ptr().cast::<v128>()),
            v128_load(MUL_5BIT_SHIFT_U16.as_ptr().cast::<v128>()),
        )
    };
    while res_idx + 16 <= out_len && byte_idx + 13 <= packed.len() {
        // SAFETY: `byte_idx + 13 <= packed.len()` guarantees 8 readable bytes at `+0` and `+5`,
        // and `res_idx + 16 <= out_len` guarantees 16 writable bytes.
        unsafe {
            let raw0 = v128_load64_zero(in_ptr.add(byte_idx).cast::<u64>());
            let raw1 = v128_load64_zero(in_ptr.add(byte_idx + 5).cast::<u64>());
            let u16_0 = u16x8_shr(i16x8_mul(i8x16_swizzle(raw0, v_shuf), v_mul), 11);
            let u16_1 = u16x8_shr(i16x8_mul(i8x16_swizzle(raw1, v_shuf), v_mul), 11);
            let res16 = u8x16_narrow_i16x8(u16_0, u16_1);
            v128_store(out_ptr.add(res_idx).cast::<v128>(), res16);
        }
        res_idx += 16;
        byte_idx += 10;
    }
    (res_idx, byte_idx)
}

/// Unpacks `out.len()` consecutive 5-bit codes (`0..=31`) from `packed` into `out` using
/// cross-ISA SIMD shuffles (`x86_64` AVX2 32-lane, `aarch64` NEON 16-lane, `wasm32` SIMD128
/// 16-lane) with 8-lane SWAR and scalar tail fallbacks (`INV-MOTIF-SIMD-PACKED-5BIT-TEDDY-9`).
///
/// Returns `false` without reading out of bounds if `packed.len() < (out.len() * 5).div_ceil(8)`.
#[inline]
pub(crate) fn unpack_5bit_to_u8(packed: &[u8], out: &mut [u8]) -> bool {
    let req_bytes = (out.len().saturating_mul(5)).div_ceil(8);
    if packed.len() < req_bytes {
        return false;
    }
    if out.is_empty() {
        return true;
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    let (res_idx, byte_idx) = unpack_5bit_to_u8_avx2(packed, out);
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    let (res_idx, byte_idx) = unpack_5bit_to_u8_neon(packed, out);
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let (res_idx, byte_idx) = unpack_5bit_to_u8_wasm_simd128(packed, out);
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    let (res_idx, byte_idx) = (0usize, 0usize);

    if res_idx < out.len() {
        return unpack_5bit_to_u8_scalar(&packed[byte_idx..], &mut out[res_idx..]);
    }
    true
}
