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
        let mut remainders = [0u64; N];
        let mut assigned: i32 = 0;
        let total_u128 = u128::from(total);
        for i in 0..N {
            let prod = u128::from(smoothed[i]) * u128::from(PROB_SCALE);
            #[expect(
                clippy::cast_possible_truncation,
                reason = "smoothed[i] <= total and PROB_SCALE == 4096, so the quotient is strictly in 0..=4096 and remainder < total <= u64::MAX"
            )]
            let (scaled, rem) = ((prod / total_u128) as u16, (prod % total_u128) as u64);
            remainders[i] = rem;
            let f = scaled.max(1);
            freq[i] = f;
            assigned += i32::from(f);
        }

        // Distribute rounding residual `4096 - assigned` via Largest-Remainder (Hamilton's) method:
        // descending fractional remainder `(smoothed[s] * PROB_SCALE) % total`, tie-broken by
        // higher `counts[s]` and then lower symbol index `s`.
        let mut diff = PROB_SCALE.cast_signed() - assigned;
        if diff > 0 {
            let mut order: [usize; N] = core::array::from_fn(|i| i);
            order.sort_unstable_by(|&a, &b| {
                remainders[b]
                    .cmp(&remainders[a])
                    .then_with(|| counts[b].cmp(&counts[a]))
                    .then_with(|| a.cmp(&b))
            });
            let mut cur = 0usize;
            while diff > 0 {
                freq[order[cur % N]] += 1;
                cur += 1;
                diff -= 1;
            }
        } else if diff < 0 {
            let mut order: [usize; N] = core::array::from_fn(|i| i);
            order.sort_unstable_by(|&a, &b| {
                remainders[a]
                    .cmp(&remainders[b])
                    .then_with(|| counts[a].cmp(&counts[b]))
                    .then_with(|| b.cmp(&a))
            });
            while diff < 0 {
                let mut progressed = false;
                for &sym in &order {
                    if diff == 0 {
                        break;
                    }
                    if freq[sym] > 1 {
                        freq[sym] -= 1;
                        diff += 1;
                        progressed = true;
                    }
                }
                assert!(
                    progressed,
                    "Unable to reduce rANS frequencies to PROB_SCALE"
                );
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
    rem: &'a [u8],
}

impl<'a> RansDecoder<'a> {
    #[inline]
    pub fn new(bytes: &'a [u8]) -> anyhow::Result<Self> {
        let Some((&head, rem)) = bytes.split_first_chunk::<4>() else {
            anyhow::bail!("rANS bitstream too short (< 4 bytes)");
        };
        let state = u32::from_le_bytes(head);
        Ok(Self { state, rem })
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
            let Some((&pair, rest)) = self.rem.split_first_chunk::<2>() else {
                anyhow::bail!("rANS bitstream truncated during renormalization");
            };
            self.rem = rest;
            self.state = (self.state << 16) | u32::from(u16::from_le_bytes(pair));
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
            let Some((&pair, rest)) = self.rem.split_first_chunk::<2>() else {
                anyhow::bail!("rANS bitstream truncated during renormalization");
            };
            self.rem = rest;
            self.state = (self.state << 16) | u32::from(u16::from_le_bytes(pair));
        }

        Ok(sym)
    }
}

#[cfg(test)]
mod tests {
    use super::{PROB_SCALE, RansModel};

    #[test]
    fn from_counts_largest_remainder_distributes_quota_without_spiking_single_symbol() {
        // Uniform 20-symbol distribution: 4096 / 20 = 204 remainder 16.
        // Largest-remainder rounding must assign 205 to the first 16 symbols (0..16) and 204 to the last 4 (16..20),
        // rather than dumping +16 onto symbol 0 (`220`).
        let uniform = [100u64; 20];
        let model = RansModel::from_counts(&uniform);
        let sum: u32 = model.freq.iter().map(|&f| u32::from(f)).sum();
        assert_eq!(sum, PROB_SCALE);
        for (s, &freq) in model.freq.iter().enumerate().take(16) {
            assert_eq!(freq, 205, "Expected symbol {s} to receive 205");
        }
        for (s, &freq) in model.freq.iter().enumerate().take(20).skip(16) {
            assert_eq!(freq, 204, "Expected symbol {s} to receive 204");
        }

        // Near-uniform distribution where symbols with larger fractional remainders receive +1 first.
        let mut near_uniform = [100u64; 20];
        near_uniform[5] = 101;
        near_uniform[12] = 101;
        let model_nu = RansModel::from_counts(&near_uniform);
        let sum_nu: u32 = model_nu.freq.iter().map(|&f| u32::from(f)).sum();
        assert_eq!(sum_nu, PROB_SCALE);
        let max_freq = *model_nu.freq.iter().max().expect("non-empty");
        let min_freq = *model_nu.freq.iter().min().expect("non-empty");
        assert!(
            max_freq - min_freq <= 3,
            "Near-uniform distribution frequencies must remain tightly clustered: min={min_freq}, max={max_freq}"
        );
    }
}
