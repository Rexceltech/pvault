//! Solid Bit-Packed Centroid & Entropy Profile Encoding (`pvault_core::packed`).
//!
//! Invariant: Centroid sequences MUST be stored in solid bit-packed form
//! (5 bits/residue)—never 8-bit ASCII FASTA with headers interspersed.
//! Also provides 5-bit `State3Di` packing and 2-bit per-column Shannon entropy packing.

use std::sync::LazyLock;

use crate::simd::{decode_8_residues_swar, decode_8_state3di_swar};
use crate::types::coords::Pos0;
use crate::types::{EntropyBin, Residue, State3Di};

/// Number of precomputed `c * log2(c)` entries in [`C_LOG2_C_SMALL_LUT`] (`16 KiB` L1d-resident
/// power-of-two prefix table covering `< 2,048`-member columns and all `<= 1,024`-row bitmask MI counts).
pub const C_LOG2_C_SMALL_LUT_LEN: usize = 2_048;

/// Number of precomputed `c * log2(c)` entries in [`C_LOG2_C_F64_LUT`] (`64 Ki` entries, covers all `u16` counts with zero bounds checks).
const C_LOG2_C_LUT_LEN: usize = 65_536;

/// L1d-resident `16 KiB` (`[f64; 2_048]`) `c * log2(c)` lookup table shared between small-cluster
/// entropy quantization (`< 2,048` members; `< 256`-member columns touch only the first `2 KiB`)
/// and bitmask MI evaluation (`0..=1,024`, touching only the first `8.2 KiB`) without initializing
/// the `512 KiB` ingest-only [`C_LOG2_C_F64_LUT`].
static C_LOG2_C_SMALL_LUT: LazyLock<[f64; C_LOG2_C_SMALL_LUT_LEN]> = LazyLock::new(|| {
    let mut lut = [0.0f64; C_LOG2_C_SMALL_LUT_LEN];
    for (k, slot) in lut.iter_mut().enumerate().skip(2) {
        let kf = k as f64;
        *slot = kf * kf.log2();
    }
    lut
});

/// Returns a `'static` reference to the canonical `16 KiB` L1d-resident `c * log2(c)` (`f64`)
/// lookup table covering `0..2_048` (`0.0` at indices `0` and `1`).
#[inline]
#[must_use]
pub fn c_log2_c_f64_lut() -> &'static [f64; C_LOG2_C_SMALL_LUT_LEN] {
    &C_LOG2_C_SMALL_LUT
}

/// Precomputed `c * log2(c)` lookup table for branchless MSA column Shannon entropy
/// calculation (`H = (N * log2(N) - sum(c_i * log2(c_i))) / N`) on large clusters (`2,048..65_536` members).
/// Entries `0` and `1` are `0.0`, eliminating `if c > 0` branches and `libm::__log2_fma` calls
/// across all 26 amino acid counts whenever `total < 65_536`. Strictly lazy and ingest-only.
static C_LOG2_C_F64_LUT: LazyLock<Box<[f64; C_LOG2_C_LUT_LEN]>> = LazyLock::new(|| {
    let mut lut = vec![0.0f64; C_LOG2_C_LUT_LEN].into_boxed_slice();
    let small = c_log2_c_f64_lut();
    lut[..C_LOG2_C_SMALL_LUT_LEN].copy_from_slice(small);
    for (offset, slot) in lut[C_LOG2_C_SMALL_LUT_LEN..].iter_mut().enumerate() {
        let kf = (C_LOG2_C_SMALL_LUT_LEN + offset) as f64;
        *slot = kf * kf.log2();
    }
    lut.try_into()
        .unwrap_or_else(|_| unreachable!("C_LOG2_C_F64_LUT length is C_LOG2_C_LUT_LEN"))
});

/// Returns the byte length required to store `len` 5-bit symbols: `ceil(len * 5 / 8)`.
#[inline]
#[must_use]
pub const fn packed_5bit_byte_len(len: usize) -> usize {
    (len * 5).div_ceil(8)
}

/// Returns the byte length required to store `len` 2-bit symbols: `ceil(len * 2 / 8)`.
#[inline]
#[must_use]
pub const fn packed_2bit_byte_len(len: usize) -> usize {
    (len * 2).div_ceil(8)
}

/// Trait unifying 5-bit alphabet symbols (`Residue` and `State3Di`) for zero-cost generic
/// 8-symbol (`40-bit` inside a `u64` register -> 5 bytes) branchless word packing/unpacking.
trait PackedSymbol5Bit: Copy {
    const ZERO: Self;
    fn to_u5(self) -> u8;
    fn from_u5(code: u8) -> Option<Self>;
    fn decode_8_swar(w: u64) -> Option<[Self; 8]>;
}

impl PackedSymbol5Bit for Residue {
    const ZERO: Self = Self::A;

    #[inline]
    fn to_u5(self) -> u8 {
        self.as_u8()
    }

    #[inline]
    fn from_u5(code: u8) -> Option<Self> {
        Self::from_u8(code)
    }

    #[inline]
    fn decode_8_swar(w: u64) -> Option<[Self; 8]> {
        decode_8_residues_swar(w)
    }
}

impl PackedSymbol5Bit for State3Di {
    const ZERO: Self = Self::S0;

    #[inline]
    fn to_u5(self) -> u8 {
        self.as_u8()
    }

    #[inline]
    fn from_u5(code: u8) -> Option<Self> {
        Self::from_u8(code)
    }

    #[inline]
    fn decode_8_swar(w: u64) -> Option<[Self; 8]> {
        decode_8_state3di_swar(w)
    }
}

#[inline]
fn pack_5bit_symbols_into<T: PackedSymbol5Bit>(seq: &[T], out: &mut [u8]) {
    let needed = packed_5bit_byte_len(seq.len());
    assert!(out.len() >= needed);
    let (chunks, rem) = seq.as_chunks::<8>();
    let full_bytes = chunks.len() * 5;
    let (out_chunks, _) = out[..full_bytes].as_chunks_mut::<5>();
    for (chunk, dst) in chunks.iter().zip(out_chunks.iter_mut()) {
        let w: u64 = u64::from(chunk[0].to_u5() & 0x1F)
            | (u64::from(chunk[1].to_u5() & 0x1F) << 5)
            | (u64::from(chunk[2].to_u5() & 0x1F) << 10)
            | (u64::from(chunk[3].to_u5() & 0x1F) << 15)
            | (u64::from(chunk[4].to_u5() & 0x1F) << 20)
            | (u64::from(chunk[5].to_u5() & 0x1F) << 25)
            | (u64::from(chunk[6].to_u5() & 0x1F) << 30)
            | (u64::from(chunk[7].to_u5() & 0x1F) << 35);
        let le = w.to_le_bytes();
        *dst = [le[0], le[1], le[2], le[3], le[4]];
    }
    if !rem.is_empty() {
        pack_5bit_symbols_tail(rem, &mut out[full_bytes..needed]);
    }
}

#[cold]
#[inline(never)]
fn pack_5bit_symbols_tail<T: PackedSymbol5Bit>(rem: &[T], tail_out: &mut [u8]) {
    let mut w: u64 = 0;
    for (i, &sym) in rem.iter().enumerate() {
        w |= u64::from(sym.to_u5() & 0x1F) << (i * 5);
    }
    let le = w.to_le_bytes();
    let tail_bytes = packed_5bit_byte_len(rem.len());
    tail_out[..tail_bytes].copy_from_slice(&le[..tail_bytes]);
}

#[inline]
fn unpack_5bit_symbol_at<T: PackedSymbol5Bit, S>(packed: &[u8], pos: Pos0<S>) -> Option<T> {
    let bit_offset = pos.as_usize() * 5;
    let byte_idx = bit_offset >> 3;
    let bit_shift = bit_offset & 7;
    if byte_idx >= packed.len() {
        return None;
    }
    let mut val = packed[byte_idx] >> bit_shift;
    if bit_shift > 3 {
        if byte_idx + 1 >= packed.len() {
            return None;
        }
        val |= packed[byte_idx + 1] << (8 - bit_shift);
    }
    T::from_u5(val & 0x1F)
}

#[inline]
fn unpack_5bit_symbols_into<T: PackedSymbol5Bit>(
    packed: &[u8],
    len: usize,
    out: &mut Vec<T>,
) -> bool {
    let needed = packed_5bit_byte_len(len);
    if packed.len() < needed {
        return false;
    }
    let full_groups = len / 8;
    let full_syms = full_groups * 8;
    let full_bytes = full_groups * 5;
    out.clear();
    out.resize(full_syms, T::ZERO);

    let (src_chunks, _) = packed[..full_bytes].as_chunks::<5>();
    let (dst_chunks, _) = out.as_chunks_mut::<8>();
    for (b, dst) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
        let w = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], 0, 0, 0]);
        let Some(block) = T::decode_8_swar(w) else {
            out.clear();
            return false;
        };
        *dst = block;
    }
    let rem = len % 8;
    if rem > 0 && !unpack_5bit_symbols_tail(&packed[full_bytes..needed], rem, out) {
        out.clear();
        return false;
    }
    true
}

#[cold]
#[inline(never)]
fn unpack_5bit_symbols_tail<T: PackedSymbol5Bit>(
    tail_packed: &[u8],
    rem: usize,
    out: &mut Vec<T>,
) -> bool {
    let mut buf = [0u8; 8];
    buf[..tail_packed.len()].copy_from_slice(tail_packed);
    let w = u64::from_le_bytes(buf);
    for i in 0..rem {
        let code = ((w >> (i * 5)) & 0x1F) as u8;
        let Some(sym) = T::from_u5(code) else {
            return false;
        };
        out.push(sym);
    }
    true
}

/// Packs a slice of `Residue` into a solid 5-bit/residue byte buffer.
#[must_use]
pub fn pack_residues_5bit(seq: &[Residue]) -> Vec<u8> {
    let mut out = vec![0u8; packed_5bit_byte_len(seq.len())];
    pack_residues_5bit_into(seq, &mut out);
    out
}

/// Packs a slice of `Residue` into a pre-allocated byte buffer of length `>= packed_5bit_byte_len(seq.len())`.
///
/// Uses an 8-symbol (`40-bit` inside a `u64` register -> 5 bytes) branchless word loop
/// with a `#[cold]` scalar tail for the final `< 8` residues.
pub fn pack_residues_5bit_into(seq: &[Residue], out: &mut [u8]) {
    pack_5bit_symbols_into(seq, out);
}

/// Resizes `out` to `packed_5bit_byte_len(seq.len())` and packs `seq` into `out` at 5 bits/residue.
#[inline]
pub fn pack_residues_5bit_into_vec(seq: &[Residue], out: &mut Vec<u8>) {
    let needed = packed_5bit_byte_len(seq.len());
    out.resize(needed, 0);
    pack_residues_5bit_into(seq, out);
}

/// Unpacks `seq_len` residues from a 5-bit packed slice into `out`, returning structured
/// diagnostics on truncation or invalid 5-bit discriminants (`26..=31`).
#[inline]
pub fn unpack_residues_5bit_into_checked(
    packed: &[u8],
    seq_len: usize,
    out: &mut Vec<Residue>,
) -> anyhow::Result<()> {
    let expected_bytes = packed_5bit_byte_len(seq_len);
    if packed.len() < expected_bytes {
        anyhow::bail!(
            "Truncated 5-bit sequence slice: expected {expected_bytes} bytes for {seq_len} residues, got {}",
            packed.len()
        );
    }
    if !unpack_residues_5bit_into(packed, seq_len, out) {
        anyhow::bail!("Invalid 5-bit residue discriminant in packed sequence slice");
    }
    Ok(())
}

/// Unpacks a single `Residue` at `pos` in O(1) time with zero allocation from a 5-bit packed buffer.
#[inline]
#[must_use]
pub fn unpack_residue_at<S>(packed: &[u8], pos: Pos0<S>) -> Option<Residue> {
    unpack_5bit_symbol_at(packed, pos)
}

/// Unpacks `len` residues from a 5-bit packed byte slice into `out` using an 8-symbol (`5-byte -> 40-bit`)
/// branchless word loop. Returns `false` if `packed` is shorter than `packed_5bit_byte_len(len)`
/// or contains an invalid 5-bit code (`26..=31`).
pub fn unpack_residues_5bit_into(packed: &[u8], len: usize, out: &mut Vec<Residue>) -> bool {
    unpack_5bit_symbols_into(packed, len, out)
}

/// Appends `len` residues unpacked from `packed` onto the end of `out` without clearing existing
/// elements (`INV-PVPACK-OVERHANG-1`). Rolls back `out` to its original length and returns `false`
/// if `packed` is shorter than `packed_5bit_byte_len(len)` or contains an invalid 5-bit code (`26..=31`).
pub fn append_unpacked_residues_5bit_into(
    packed: &[u8],
    len: usize,
    out: &mut Vec<Residue>,
) -> bool {
    if len == 0 {
        return true;
    }
    let needed = packed_5bit_byte_len(len);
    if packed.len() < needed {
        return false;
    }
    let orig_len = out.len();
    let full_groups = len / 8;
    let full_syms = full_groups * 8;
    let full_bytes = full_groups * 5;
    out.reserve(len);
    out.resize(orig_len + full_syms, Residue::A);

    let (src_chunks, _) = packed[..full_bytes].as_chunks::<5>();
    let (dst_chunks, _) = out[orig_len..orig_len + full_syms].as_chunks_mut::<8>();
    for (b, dst) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
        let w = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], 0, 0, 0]);
        let Some(block) = decode_8_residues_swar(w) else {
            out.truncate(orig_len);
            return false;
        };
        *dst = block;
    }
    let rem = len % 8;
    if rem > 0 && !unpack_5bit_symbols_tail(&packed[full_bytes..needed], rem, out) {
        out.truncate(orig_len);
        return false;
    }
    true
}

/// Extracts a single 5-bit packed [`Residue`] at 0-based index `pos` in $O(1)$ without unpacking.
/// Returns `None` if `packed` is too short for `pos + 1` residues or the 5-bit code is invalid (`26..=31`).
#[inline]
#[must_use]
pub fn unpack_5bit_residue_at(packed: &[u8], pos: usize) -> Option<Residue> {
    let bit_pos = pos.checked_mul(5)?;
    let byte_idx = bit_pos >> 3;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "masked with 7, so bit_shift is strictly in 0..=7"
    )]
    let bit_shift = (bit_pos & 7) as u32;
    let b0 = u16::from(*packed.get(byte_idx)?);
    let b1 = if bit_shift > 3 {
        u16::from(*packed.get(byte_idx + 1)?)
    } else {
        0
    };
    let code = (((b0 | (b1 << 8)) >> bit_shift) & 0x1F) as u8;
    Residue::from_u5(code)
}

/// Validates and accumulates `len` 5-bit packed residues from `packed` into an [`crate::biophysics::AaComposition`]
/// (`0` heap allocations, `INV-PVPACK-OVERHANG-1`). Returns `false` if `packed` is shorter than
/// `packed_5bit_byte_len(len)` or contains any invalid 5-bit residue code (`26..=31`).
pub fn accumulate_packed_5bit_into_aa_composition(
    packed: &[u8],
    len: usize,
    comp: &mut crate::biophysics::AaComposition,
) -> bool {
    if len == 0 {
        return true;
    }
    let needed = packed_5bit_byte_len(len);
    if packed.len() < needed {
        return false;
    }
    let mut bins = [0u32; 32];
    let full_groups = len / 8;
    let full_bytes = full_groups * 5;
    for b in packed[..full_bytes].as_chunks::<5>().0 {
        let w = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], 0, 0, 0]);
        bins[(w & 0x1F) as usize] += 1;
        bins[((w >> 5) & 0x1F) as usize] += 1;
        bins[((w >> 10) & 0x1F) as usize] += 1;
        bins[((w >> 15) & 0x1F) as usize] += 1;
        bins[((w >> 20) & 0x1F) as usize] += 1;
        bins[((w >> 25) & 0x1F) as usize] += 1;
        bins[((w >> 30) & 0x1F) as usize] += 1;
        bins[((w >> 35) & 0x1F) as usize] += 1;
    }
    let rem = len % 8;
    if rem > 0 {
        let mut tail_buf = [0u8; 8];
        let tail_slice = &packed[full_bytes..needed];
        tail_buf[..tail_slice.len()].copy_from_slice(tail_slice);
        let w = u64::from_le_bytes(tail_buf);
        for i in 0..rem {
            bins[((w >> (i * 5)) & 0x1F) as usize] += 1;
        }
    }
    if (bins[26] | bins[27] | bins[28] | bins[29] | bins[30] | bins[31]) != 0 {
        return false;
    }
    comp.add_code_histogram_u32(&bins);
    true
}

/// Unpacks `len` residues from a 5-bit packed byte slice into `Vec<Residue>`.
#[must_use]
pub fn unpack_residues_5bit(packed: &[u8], len: usize) -> Option<Vec<Residue>> {
    let mut out = Vec::with_capacity(len);
    unpack_residues_5bit_into(packed, len, &mut out).then_some(out)
}

/// Unpacks the inclusive residue sub-slice `start..=end_inclusive` from a 5-bit packed buffer of
/// total length `seq_len` into `out` (aligned down to the nearest 8-residue / 5-byte group boundary)
/// and returns the exact sub-slice `&out[start - aligned_start..=end_inclusive - aligned_start]`.
///
/// Returns `None` if `start > end_inclusive`, `end_inclusive >= seq_len`, `packed` is shorter than
/// `packed_5bit_byte_len(seq_len)`, or the window contains an invalid 5-bit residue code.
#[inline]
pub fn unpack_residues_5bit_window<'a>(
    packed: &[u8],
    seq_len: usize,
    start: usize,
    end_inclusive: usize,
    out: &'a mut Vec<Residue>,
) -> Option<&'a [Residue]> {
    if start > end_inclusive
        || end_inclusive >= seq_len
        || packed.len() < packed_5bit_byte_len(seq_len)
    {
        return None;
    }
    let aligned_start = start & !7;
    let byte_start = (aligned_start >> 3) * 5;
    let window_len = (end_inclusive + 1) - aligned_start;
    if !unpack_residues_5bit_into(&packed[byte_start..], window_len, out) {
        return None;
    }
    let rel_start = start - aligned_start;
    let rel_end = end_inclusive - aligned_start;
    out.get(rel_start..=rel_end)
}

/// Packs a slice of `State3Di` into a solid 5-bit/residue byte buffer.
#[must_use]
pub fn pack_3di_5bit(states: &[State3Di]) -> Vec<u8> {
    let mut out = vec![0u8; packed_5bit_byte_len(states.len())];
    pack_3di_5bit_into(states, &mut out);
    out
}

/// Packs a slice of `State3Di` into a pre-allocated byte buffer of length `>= packed_5bit_byte_len(states.len())`
/// using an 8-symbol (`40-bit` inside a `u64` register -> 5 bytes) branchless word loop.
pub fn pack_3di_5bit_into(states: &[State3Di], out: &mut [u8]) {
    pack_5bit_symbols_into(states, out);
}

/// Unpacks a single `State3Di` at `pos` in O(1) time from a 5-bit packed buffer.
#[inline]
#[must_use]
pub fn unpack_3di_at<S>(packed: &[u8], pos: Pos0<S>) -> Option<State3Di> {
    unpack_5bit_symbol_at(packed, pos)
}

/// Unpacks `len` `State3Di` states from a 5-bit packed byte slice into `out` using an 8-symbol (`5-byte -> 40-bit`)
/// branchless word loop.
pub fn unpack_3di_5bit_into(packed: &[u8], len: usize, out: &mut Vec<State3Di>) -> bool {
    unpack_5bit_symbols_into(packed, len, out)
}

/// Unpacks `len` `State3Di` states from a 5-bit packed byte slice.
#[must_use]
pub fn unpack_3di_5bit(packed: &[u8], len: usize) -> Option<Vec<State3Di>> {
    let mut out = Vec::with_capacity(len);
    unpack_3di_5bit_into(packed, len, &mut out).then_some(out)
}

/// Packs 2-bit quantized column `EntropyBin`s (`0..=3` per column) into a byte buffer.
#[must_use]
pub fn pack_entropy_2bit(bins: &[EntropyBin]) -> Vec<u8> {
    let mut out = vec![0u8; packed_2bit_byte_len(bins.len())];
    for (i, &b) in bins.iter().enumerate() {
        let byte_idx = i >> 2;
        let shift = (i & 3) * 2;
        out[byte_idx] |= (b.as_u8() & 0x03) << shift;
    }
    out
}

const ENTROPY_2BIT_BYTE_LUT: [[EntropyBin; 4]; 256] = {
    let mut table = [[EntropyBin::Conserved; 4]; 256];
    let mut b = 0usize;
    while b < 256 {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "Loop invariant guarantees b < 256"
        )]
        let u = b as u8;
        table[b] = [
            EntropyBin::from_u2(u & 0x03),
            EntropyBin::from_u2((u >> 2) & 0x03),
            EntropyBin::from_u2((u >> 4) & 0x03),
            EntropyBin::from_u2((u >> 6) & 0x03),
        ];
        b += 1;
    }
    table
};

/// Unpacks `len` 2-bit column `EntropyBin`s into a reusable `Vec<EntropyBin>` buffer (`0` heap allocations after warmup).
pub fn unpack_entropy_2bit_into(packed: &[u8], len: usize, out: &mut Vec<EntropyBin>) {
    out.resize(len, EntropyBin::Conserved);
    let (chunks, tail) = out.as_chunks_mut::<4>();
    let full_bytes = chunks.len().min(packed.len());
    for (dst, &b) in chunks[..full_bytes].iter_mut().zip(&packed[..full_bytes]) {
        *dst = ENTROPY_2BIT_BYTE_LUT[b as usize];
    }
    if !tail.is_empty()
        && full_bytes == chunks.len()
        && let Some(&last_b) = packed.get(full_bytes)
    {
        let lut_entry = &ENTROPY_2BIT_BYTE_LUT[last_b as usize];
        tail.copy_from_slice(&lut_entry[..tail.len()]);
    }
}

/// Unpacks `len` 2-bit column `EntropyBin`s.
#[must_use]
pub fn unpack_entropy_2bit(packed: &[u8], len: usize) -> Vec<EntropyBin> {
    let mut out = Vec::with_capacity(len);
    unpack_entropy_2bit_into(packed, len, &mut out);
    out
}

/// Counts how many columns in `0..len` have `EntropyBin::Conserved` (`0b00`, $H < 0.25\text{ bits}$)
/// in $O(L / 32)$ time using 64-bit SWAR bit-parallel masking + hardware `POPCNT` (`0` heap allocations).
#[inline]
#[must_use]
pub fn count_conserved_entropy_2bit(packed: &[u8], len: usize) -> u32 {
    if len == 0 {
        return 0;
    }
    let needed = packed_2bit_byte_len(len);
    if packed.len() < needed {
        return 0;
    }
    let full_words = len / 32;
    let mut count = 0u32;
    for chunk_idx in 0..full_words {
        let off = chunk_idx * 8;
        let b = &packed[off..off + 8];
        let w = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
        let non_zero = (w | (w >> 1)) & 0x5555_5555_5555_5555;
        let conserved_mask = (!non_zero) & 0x5555_5555_5555_5555;
        count += conserved_mask.count_ones();
    }
    let rem_start = full_words * 32;
    for i in rem_start..len {
        let byte_idx = i >> 2;
        let shift = (i & 3) * 2;
        if EntropyBin::from_u2((packed[byte_idx] >> shift) & 0x03) == EntropyBin::Conserved {
            count += 1;
        }
    }
    count
}

#[inline]
fn quantize_entropy_bin_from_bits(h: f64) -> EntropyBin {
    if h < 0.25 {
        EntropyBin::Conserved
    } else if h < 1.0 {
        EntropyBin::Low
    } else if h < 2.2 {
        EntropyBin::Medium
    } else {
        EntropyBin::High
    }
}

#[inline]
fn sum_and_max_u16_20(canon: &[u16]) -> (u32, u16) {
    let mut s = [0u32; 4];
    let mut m = [0u16; 4];
    for chunk in canon.as_chunks::<4>().0 {
        s[0] += u32::from(chunk[0]);
        s[1] += u32::from(chunk[1]);
        s[2] += u32::from(chunk[2]);
        s[3] += u32::from(chunk[3]);
        m[0] = m[0].max(chunk[0]);
        m[1] = m[1].max(chunk[1]);
        m[2] = m[2].max(chunk[2]);
        m[3] = m[3].max(chunk[3]);
    }
    let total = (s[0] + s[1]) + (s[2] + s[3]);
    let max_count = m[0].max(m[1]).max(m[2].max(m[3]));
    (total, max_count)
}

#[inline]
fn sum_and_max_u32_20(canon: &[u32]) -> (u32, u32) {
    let mut s = [0u32; 4];
    let mut m = [0u32; 4];
    for chunk in canon.as_chunks::<4>().0 {
        s[0] += chunk[0];
        s[1] += chunk[1];
        s[2] += chunk[2];
        s[3] += chunk[3];
        m[0] = m[0].max(chunk[0]);
        m[1] = m[1].max(chunk[1]);
        m[2] = m[2].max(chunk[2]);
        m[3] = m[3].max(chunk[3]);
    }
    let total = (s[0] + s[1]) + (s[2] + s[3]);
    let max_count = m[0].max(m[1]).max(m[2].max(m[3]));
    (total, max_count)
}

/// Computes the 2-bit quantized Shannon `EntropyBin` for each centroid column across a cluster
/// from compact `[u16; 26]` column counts (used when cluster member count `< 65,535`),
/// reusing `out_bins` (`0` per-cluster heap allocations after warmup) and indexing
/// `C_LOG2_C_F64_LUT` (`[f64; 65_536]`) with `usize::from(c: u16)` for zero inner-loop bounds checks.
pub fn compute_column_entropy_bins_u16_into(
    centroid_len: usize,
    col_counts: &[[u16; 26]],
    out_bins: &mut Vec<EntropyBin>,
) {
    assert_eq!(centroid_len, col_counts.len());
    out_bins.resize(centroid_len, EntropyBin::Conserved);
    let small_lut: &[f64; C_LOG2_C_SMALL_LUT_LEN] = &C_LOG2_C_SMALL_LUT;
    for (dst, counts) in out_bins.iter_mut().zip(col_counts) {
        let (canon_counts, non_canon_counts) = counts.split_at(20);
        let has_non_canon = (non_canon_counts[0]
            | non_canon_counts[1]
            | non_canon_counts[2]
            | non_canon_counts[3]
            | non_canon_counts[4]
            | non_canon_counts[5])
            != 0;
        let (mut total, mut max_count) = sum_and_max_u16_20(canon_counts);
        if has_non_canon {
            for &c in non_canon_counts {
                total += u32::from(c);
                max_count = max_count.max(c);
            }
        }
        if total <= 1 || u32::from(max_count) == total {
            *dst = EntropyBin::Conserved;
            continue;
        }
        let total_usize = total as usize;
        let h = if total_usize < C_LOG2_C_SMALL_LUT_LEN {
            let mut sum_c_log2_c = 0.0f64;
            for &c in canon_counts {
                sum_c_log2_c += small_lut[usize::from(c) & (C_LOG2_C_SMALL_LUT_LEN - 1)];
            }
            if has_non_canon {
                for &c in non_canon_counts {
                    sum_c_log2_c += small_lut[usize::from(c) & (C_LOG2_C_SMALL_LUT_LEN - 1)];
                }
            }
            ((small_lut[total_usize] - sum_c_log2_c) / f64::from(total)).max(0.0)
        } else {
            let lut: &[f64; C_LOG2_C_LUT_LEN] = &C_LOG2_C_F64_LUT;
            let mut sum_c_log2_c = 0.0f64;
            for &c in canon_counts {
                sum_c_log2_c += lut[usize::from(c)];
            }
            if has_non_canon {
                for &c in non_canon_counts {
                    sum_c_log2_c += lut[usize::from(c)];
                }
            }
            let total_log2_total = if total_usize < C_LOG2_C_LUT_LEN {
                lut[total_usize]
            } else {
                let tf = f64::from(total);
                tf * tf.log2()
            };
            ((total_log2_total - sum_c_log2_c) / f64::from(total)).max(0.0)
        };
        *dst = quantize_entropy_bin_from_bits(h);
    }
}

/// Computes the 2-bit quantized Shannon `EntropyBin` for each centroid column across a cluster,
/// reusing the caller-supplied `out_bins` buffer (`0` per-cluster heap allocations after warmup)
/// and short-circuiting 100%-conserved columns (`total <= 1` or `max_count == total` $\implies H \equiv 0.0\text{ bits}$)
/// without invoking floating-point division or `f64::log2`.
///
/// - `EntropyBin::Conserved`: Conserved (`H < 0.25` bits)
/// - `EntropyBin::Low`: Low diversity (`0.25 <= H < 1.0` bits)
/// - `EntropyBin::Medium`: Medium diversity (`1.0 <= H < 2.2` bits)
/// - `EntropyBin::High`: High diversity / hypervariable (`H >= 2.2` bits)
pub fn compute_column_entropy_bins_into(
    centroid_len: usize,
    col_counts: &[[u32; 26]],
    out_bins: &mut Vec<EntropyBin>,
) {
    assert_eq!(centroid_len, col_counts.len());
    out_bins.resize(centroid_len, EntropyBin::Conserved);
    let small_lut: &[f64; C_LOG2_C_SMALL_LUT_LEN] = &C_LOG2_C_SMALL_LUT;
    for (dst, counts) in out_bins.iter_mut().zip(col_counts) {
        let (canon_counts, non_canon_counts) = counts.split_at(20);
        let has_non_canon = (non_canon_counts[0]
            | non_canon_counts[1]
            | non_canon_counts[2]
            | non_canon_counts[3]
            | non_canon_counts[4]
            | non_canon_counts[5])
            != 0;
        let (mut total, mut max_count) = sum_and_max_u32_20(canon_counts);
        if has_non_canon {
            for &c in non_canon_counts {
                total += c;
                max_count = max_count.max(c);
            }
        }
        if total <= 1 || max_count == total {
            *dst = EntropyBin::Conserved;
            continue;
        }
        let active_slice = if has_non_canon {
            &counts[..]
        } else {
            canon_counts
        };
        let total_usize = total as usize;
        let h = if total_usize < C_LOG2_C_SMALL_LUT_LEN {
            let mut sum_c_log2_c = 0.0f64;
            for &c in active_slice {
                sum_c_log2_c += small_lut[(c as usize) & (C_LOG2_C_SMALL_LUT_LEN - 1)];
            }
            ((small_lut[total_usize] - sum_c_log2_c) / f64::from(total)).max(0.0)
        } else if total_usize < C_LOG2_C_LUT_LEN {
            let lut: &[f64; C_LOG2_C_LUT_LEN] = &C_LOG2_C_F64_LUT;
            let mut sum_c_log2_c = 0.0f64;
            for &c in active_slice {
                sum_c_log2_c += lut[(c as usize) & (C_LOG2_C_LUT_LEN - 1)];
            }
            ((lut[total_usize] - sum_c_log2_c) / f64::from(total)).max(0.0)
        } else {
            let lut: &[f64; C_LOG2_C_LUT_LEN] = &C_LOG2_C_F64_LUT;
            let total_f64 = f64::from(total);
            let mut sum_c_log2_c = 0.0f64;
            for &c in active_slice {
                let c_usize = c as usize;
                if c_usize < C_LOG2_C_LUT_LEN {
                    sum_c_log2_c += lut[c_usize];
                } else {
                    let cf = f64::from(c);
                    sum_c_log2_c += cf * cf.log2();
                }
            }
            ((total_f64 * total_f64.log2() - sum_c_log2_c) / total_f64).max(0.0)
        };
        *dst = quantize_entropy_bin_from_bits(h);
    }
}

/// Computes the 2-bit quantized Shannon `EntropyBin` for each centroid column across a cluster.
/// - `EntropyBin::Conserved`: Conserved (`H < 0.25` bits)
/// - `EntropyBin::Low`: Low diversity (`0.25 <= H < 1.0` bits)
/// - `EntropyBin::Medium`: Medium diversity (`1.0 <= H < 2.2` bits)
/// - `EntropyBin::High`: High diversity / hypervariable (`H >= 2.2` bits)
#[must_use]
pub fn compute_column_entropy_bins(
    centroid_len: usize,
    col_counts: &[[u32; 26]],
) -> Vec<EntropyBin> {
    let mut bins = Vec::with_capacity(centroid_len);
    compute_column_entropy_bins_into(centroid_len, col_counts, &mut bins);
    bins
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_compute_column_entropy_bins_into_short_circuit_and_reuse() {
        let mut col_counts = vec![[0u32; 26]; 5];
        // Col 0: Singleton (total = 1) -> Conserved
        col_counts[0][0] = 1;
        // Col 1: 100% conserved across 500 members (max_count == total) -> Conserved
        col_counts[1][3] = 500;
        // Col 2: Low entropy (90% A, 10% C -> H ≈ 0.469 bits) -> Low
        col_counts[2][0] = 9;
        col_counts[2][1] = 1;
        // Col 3: Medium entropy (50% A, 50% C -> H = 1.0 bits) -> Medium
        col_counts[3][0] = 10;
        col_counts[3][1] = 10;
        // Col 4: High entropy (8 equiprobable residues -> H = 3.0 bits) -> High
        col_counts[4][..8].fill(5);

        let mut scratch = Vec::new();
        compute_column_entropy_bins_into(5, &col_counts, &mut scratch);
        assert_eq!(
            scratch,
            vec![
                EntropyBin::Conserved,
                EntropyBin::Conserved,
                EntropyBin::Low,
                EntropyBin::Medium,
                EntropyBin::High,
            ]
        );
        assert_eq!(compute_column_entropy_bins(5, &col_counts), scratch);

        // Verify singleton cluster all-Conserved packing equals zeroed byte buffer
        let singleton_counts = vec![
            [
                1u32, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
            ];
            37
        ];
        compute_column_entropy_bins_into(37, &singleton_counts, &mut scratch);
        let packed = pack_entropy_2bit(&scratch);
        assert_eq!(packed, vec![0u8; packed_2bit_byte_len(37)]);

        // Verify fallback path when total >= 4096 matches LUT path
        let mut deep_counts = vec![[0u32; 26]; 2];
        deep_counts[0][0] = 4500;
        deep_counts[0][1] = 500;
        deep_counts[1][..8].fill(600);
        compute_column_entropy_bins_into(2, &deep_counts, &mut scratch);
        assert_eq!(scratch, vec![EntropyBin::Low, EntropyBin::High]);
    }

    #[test]
    fn test_pack_unpack_residues_5bit_word_and_tail_roundtrip() {
        for len in 0..=135usize {
            let seq: Vec<Residue> = (0..len)
                .map(|i| {
                    let code = u8::try_from(i % Residue::COUNT).unwrap();
                    Residue::from_u8(code).unwrap()
                })
                .collect();
            let packed = pack_residues_5bit(&seq);
            assert_eq!(packed.len(), packed_5bit_byte_len(len));
            for (pos, &expected) in seq.iter().enumerate() {
                assert_eq!(
                    unpack_residue_at(
                        &packed,
                        crate::types::CentroidCol0::try_from_usize(pos).unwrap()
                    ),
                    Some(expected)
                );
            }
            let unpacked = unpack_residues_5bit(&packed, len).expect("valid 5-bit residue buffer");
            assert_eq!(unpacked, seq);
        }

        // Verify windowed 5-bit unpacking across 8-residue / 5-byte boundaries and out-of-bounds guards
        let full_seq: Vec<Residue> = (0..73usize)
            .map(|i| Residue::from_u8(u8::try_from(i % Residue::COUNT).unwrap()).unwrap())
            .collect();
        let packed = pack_residues_5bit(&full_seq);
        let mut scratch = Vec::new();
        for start in [0usize, 1, 7, 8, 9, 15, 16, 31, 32, 72] {
            for end in [start, (start + 3).min(72), (start + 17).min(72), 72] {
                let win = unpack_residues_5bit_window(&packed, 73, start, end, &mut scratch)
                    .expect("valid window");
                assert_eq!(win, &full_seq[start..=end]);
            }
        }
        assert!(unpack_residues_5bit_window(&packed, 73, 10, 9, &mut scratch).is_none());
        assert!(unpack_residues_5bit_window(&packed, 73, 0, 73, &mut scratch).is_none());
        assert!(
            unpack_residues_5bit_window(&packed[..packed.len() - 1], 73, 0, 10, &mut scratch)
                .is_none()
        );
    }

    #[test]
    fn test_pack_unpack_3di_5bit_word_and_tail_roundtrip() {
        for len in 0..=135usize {
            let states: Vec<State3Di> = (0..len)
                .map(|i| {
                    let code = u8::try_from(i % State3Di::COUNT).unwrap();
                    State3Di::from_u8(code).unwrap()
                })
                .collect();
            let packed = pack_3di_5bit(&states);
            assert_eq!(packed.len(), packed_5bit_byte_len(len));
            for (pos, &expected) in states.iter().enumerate() {
                assert_eq!(
                    unpack_3di_at(
                        &packed,
                        crate::types::ModelAtomIdx0::try_from_usize(pos).unwrap()
                    ),
                    Some(expected)
                );
            }
            let unpacked = unpack_3di_5bit(&packed, len).expect("valid 5-bit 3Di buffer");
            assert_eq!(unpacked, states);
        }
    }

    #[test]
    fn test_c_log2_c_f64_lut_zero_ulp_parity() {
        let lut = c_log2_c_f64_lut();
        assert_eq!(lut[0].to_bits(), 0.0f64.to_bits());
        assert_eq!(lut[1].to_bits(), 0.0f64.to_bits());
        for (k, &entry) in lut.iter().enumerate().skip(2) {
            let kf = k as f64;
            let expected = kf * kf.log2();
            assert_eq!(
                entry.to_bits(),
                expected.to_bits(),
                "0-ULP mismatch at k={k}"
            );
        }
    }
}
