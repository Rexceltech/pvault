//! Branchless 32-bit rANS (Range Asymmetric Numeral Systems) Engine (`pvault_codec::rans`).
//!
//! Uses 12-bit fixed-point cumulative frequency tables (`PROB_BITS = 12`, `PROB_SCALE = 4096`)
//! and 16-bit renormalization (`RANS_L = 1 << 16`) so that decoding requires zero division
//! instructions and operates in a single forward streaming pass.

pub const PROB_BITS: u32 = 12;
pub const PROB_SCALE: u32 = 1 << PROB_BITS; // 4096
pub const PROB_MASK: u32 = PROB_SCALE - 1; // 0x0FFF
pub const RANS_L: u32 = 1 << 16; // 65536

/// Precomputed per-symbol encoding and decoding metadata for a probability distribution
/// of up to `N` symbols (`N <= 64`), normalized so `sum(freq) == 4096` and every valid
/// symbol has `freq >= 1`.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct RansModel<const N: usize> {
    /// Cumulative frequency `start[sym]` in `0..4096`.
    pub start: [u16; N],
    /// Symbol frequency `freq[sym]` in `1..=4096`.
    pub freq: [u16; N],
}

#[expect(
    unsafe_code,
    reason = "bytemuck::Zeroable is an unsafe trait; RansModel<N> is #[repr(C)] containing two [u16; N] arrays with zero padding"
)]
// SAFETY: `RansModel<N>` is `#[repr(C)]` containing two `[u16; N]` arrays with zero padding
// between or within fields for any `N`.
unsafe impl<const N: usize> bytemuck::Zeroable for RansModel<N> {}

#[expect(
    unsafe_code,
    reason = "bytemuck::Pod is an unsafe trait; RansModel<N> is #[repr(C)] containing two [u16; N] arrays where all bit patterns are valid"
)]
// SAFETY: `RansModel<N>` is `#[repr(C)]` containing two `[u16; N]` arrays; every bit pattern is valid.
unsafe impl<const N: usize> bytemuck::Pod for RansModel<N> {}

impl<const N: usize> RansModel<N> {
    /// Normalizes raw counts (with Laplace +1 smoothing so zero-count symbols have `freq >= 1`)
    /// into a 12-bit fixed-point `RansModel<N>` summing to exactly `4096`.
    #[must_use]
    pub fn from_counts(counts: &[u64; N]) -> Self {
        assert!(N > 0 && N <= 64);
        let mut smoothed = [0u64; N];
        let mut total: u64 = 0;
        for i in 0..N {
            let c = counts[i].saturating_add(1);
            smoothed[i] = c;
            total += c;
        }

        let mut freq = [1u16; N];
        let mut assigned: i32 = 0;
        for i in 0..N {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "smoothed[i] <= total and PROB_SCALE == 4096, so the quotient is strictly in 0..=4096 and fits in u16"
            )]
            let scaled =
                ((u128::from(smoothed[i]) * u128::from(PROB_SCALE)) / u128::from(total)) as u16;
            let f = scaled.max(1);
            freq[i] = f;
            assigned += i32::from(f);
        }

        // Distribute rounding residual `4096 - assigned` across the highest-count symbols
        let mut diff = PROB_SCALE.cast_signed() - assigned;
        while diff != 0 {
            if diff > 0 {
                // Add 1 to the symbol with largest count
                let mut best = 0;
                for i in 1..N {
                    if smoothed[i] > smoothed[best] {
                        best = i;
                    }
                }
                freq[best] += 1;
                diff -= 1;
            } else {
                // Subtract 1 from the symbol with largest freq > 1
                let mut best = 0;
                for i in 1..N {
                    if freq[i] > freq[best] {
                        best = i;
                    }
                }
                assert!(freq[best] > 1);
                freq[best] -= 1;
                diff += 1;
            }
        }

        let mut start = [0u16; N];
        let mut cum = 0u16;
        for i in 0..N {
            start[i] = cum;
            cum += freq[i];
        }
        debug_assert_eq!(u32::from(cum), PROB_SCALE);

        Self { start, freq }
    }

    /// Decodes the symbol corresponding to cumulative slot `slot in 0..4096`
    /// and returns `(symbol_index, start, freq)` using branchless `cmov` narrowing.
    #[inline]
    #[must_use]
    pub fn lookup_slot(&self, slot: u32) -> (usize, u32, u32) {
        let s = (slot & PROB_MASK) as u16;
        let mut lo = 0usize;
        let mut hi = N;
        while lo + 1 < hi {
            let mid = usize::midpoint(lo, hi);
            let le = self.start[mid] <= s;
            lo = if le { mid } else { lo };
            hi = if le { hi } else { mid };
        }
        (lo, u32::from(self.start[lo]), u32::from(self.freq[lo]))
    }

    /// Direct $O(1)$ slot lookup using a precomputed 4,096-entry `RansDecodeLut`.
    #[inline]
    #[must_use]
    pub fn lookup_slot_with_lut(&self, lut: &RansDecodeLut, slot: u32) -> (usize, u32, u32) {
        let sym = usize::from(lut.sym_by_slot[(slot & PROB_MASK) as usize]);
        (sym, u32::from(self.start[sym]), u32::from(self.freq[sym]))
    }
}

/// Direct $O(1)$ 12-bit (`PROB_SCALE = 4096`) slot-to-symbol lookup table.
///
/// Maps every cumulative slot `s in 0..4096` directly to its symbol index `sym in 0..N` in a
/// single L1/L2-resident byte load, replacing the 5–6 step binary search in `RansDecoder`.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct RansDecodeLut {
    pub sym_by_slot: [u8; PROB_SCALE as usize],
}

impl RansDecodeLut {
    /// Builds a direct 4,096-entry slot-to-symbol table from a normalized `RansModel<N>`.
    #[must_use]
    pub fn from_model<const N: usize>(model: &RansModel<N>) -> Self {
        let mut sym_by_slot = [0u8; PROB_SCALE as usize];
        for sym in 0..N {
            let start = usize::from(model.start[sym]);
            let end = start
                .saturating_add(usize::from(model.freq[sym]))
                .min(PROB_SCALE as usize);
            if start < end {
                let sym_u8 = u8::try_from(sym).unwrap_or(u8::MAX);
                sym_by_slot[start..end].fill(sym_u8);
            }
        }
        Self { sym_by_slot }
    }
}

/// LIFO 32-bit rANS Encoder.
///
/// Symbols are pushed in reverse order (`L-1 -> 0`); renormalized 16-bit words are appended
/// to `words_rev`, and `finish()` produces the forward byte stream `[state_le: 4B][renorm_words...]`.
pub struct RansEncoder {
    state: u32,
    words_rev: Vec<u16>,
}

impl RansEncoder {
    #[inline]
    #[must_use]
    pub fn with_capacity(cap_words: usize) -> Self {
        Self {
            state: RANS_L,
            words_rev: Vec::with_capacity(cap_words),
        }
    }

    /// Encodes `sym` using `model` into an explicit `(state, words_rev)` pair, reusing `words_rev`'s
    /// heap allocation across records.
    #[inline]
    pub fn put_with_scratch<const N: usize>(
        state: &mut u32,
        words_rev: &mut Vec<u16>,
        model: &RansModel<N>,
        sym: usize,
    ) {
        let start = u32::from(model.start[sym]);
        let freq = u32::from(model.freq[sym]);
        debug_assert!(freq > 0);

        // Renormalize while state >= (RANS_L >> PROB_BITS) * 65536 * freq = 16 * 65536 * freq
        let x_max = ((RANS_L >> PROB_BITS) << 16) * freq;
        if *state >= x_max {
            words_rev.push((*state & 0xFFFF) as u16);
            *state >>= 16;
        }

        *state = ((*state / freq) << PROB_BITS) + (*state % freq) + start;
    }

    /// Flushes `state` and reverses the emitted 16-bit renormalization `words_rev` into `out`
    /// so a forward `RansDecoder` reads sequentially from index 0.
    #[inline]
    pub fn finish_scratch_into(state: u32, words_rev: &[u16], out: &mut Vec<u8>) {
        out.reserve(4 + words_rev.len() * 2);
        out.extend_from_slice(&state.to_le_bytes());
        for &w in words_rev.iter().rev() {
            out.extend_from_slice(&w.to_le_bytes());
        }
    }

    /// Encodes `sym` using `model`.
    #[inline]
    pub fn put<const N: usize>(&mut self, model: &RansModel<N>, sym: usize) {
        Self::put_with_scratch(&mut self.state, &mut self.words_rev, model, sym);
    }

    /// Flushes the final 32-bit state and reverses the emitted 16-bit renormalization words
    /// into `out` so a forward `RansDecoder` reads sequentially from index 0.
    #[inline]
    pub fn finish_into(self, out: &mut Vec<u8>) {
        Self::finish_scratch_into(self.state, &self.words_rev, out);
    }
}

/// Forward-streaming 32-bit rANS Decoder with zero division instructions.
pub struct RansDecoder<'a> {
    state: u32,
    bytes: &'a [u8],
    cursor: usize,
}

impl<'a> RansDecoder<'a> {
    #[inline]
    pub fn new(bytes: &'a [u8]) -> anyhow::Result<Self> {
        if bytes.len() < 4 {
            anyhow::bail!("rANS bitstream too short (< 4 bytes)");
        }
        let state = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        Ok(Self {
            state,
            bytes,
            cursor: 4,
        })
    }

    /// Decodes the next symbol using `model` with zero division instructions.
    #[inline]
    pub fn get<const N: usize>(&mut self, model: &RansModel<N>) -> anyhow::Result<usize> {
        let slot = self.state & PROB_MASK;
        let (sym, start, freq) = model.lookup_slot(slot);

        // Advance rANS state: x' = freq * (x >> PROB_BITS) + (x & PROB_MASK) - start
        self.state = freq * (self.state >> PROB_BITS) + slot - start;

        // Renormalize if state < RANS_L
        if self.state < RANS_L {
            if self.cursor + 2 > self.bytes.len() {
                anyhow::bail!("rANS bitstream truncated during renormalization");
            }
            let word = u32::from(u16::from_le_bytes([
                self.bytes[self.cursor],
                self.bytes[self.cursor + 1],
            ]));
            self.cursor += 2;
            self.state = (self.state << 16) | word;
        }

        Ok(sym)
    }

    /// Decodes the next symbol using `model` and its precomputed 4,096-entry `RansDecodeLut`
    /// in $O(1)$ time with zero division instructions and zero binary-search branches.
    #[inline]
    pub fn get_with_lut<const N: usize>(
        &mut self,
        model: &RansModel<N>,
        lut: &RansDecodeLut,
    ) -> anyhow::Result<usize> {
        let slot = self.state & PROB_MASK;
        let (sym, start, freq) = model.lookup_slot_with_lut(lut, slot);

        // Advance rANS state: x' = freq * (x >> PROB_BITS) + (x & PROB_MASK) - start
        self.state = freq * (self.state >> PROB_BITS) + slot - start;

        // Renormalize if state < RANS_L
        if self.state < RANS_L {
            if self.cursor + 2 > self.bytes.len() {
                anyhow::bail!("rANS bitstream truncated during renormalization");
            }
            let word = u32::from(u16::from_le_bytes([
                self.bytes[self.cursor],
                self.bytes[self.cursor + 1],
            ]));
            self.cursor += 2;
            self.state = (self.state << 16) | word;
        }

        Ok(sym)
    }
}
