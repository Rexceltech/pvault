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
