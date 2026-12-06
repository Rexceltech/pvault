//! Deterministic, zero-allocation 64-bit FNV-1a streaming hasher (`pvault_core::hash`).
//!
//! Provides a single canonical implementation for both `const fn` fingerprints and runtime
//! row/candidate/reservoir deduplication hashes across `pvault-core` and `pvault-query`.
//! Explicitly distinguishes byte-streamed little-endian scalar updates (`update_u16_le`,
//! `update_u32_le`, `update_u64_le`) from single-step whole-word XOR-multiply updates
//! (`update_word`) and seeded initial bases (`with_basis`) so persisted join keys (`SeqHash64`)
//! and deterministic min-hash reservoir keys remain bit-for-bit stable.

use core::hash::Hasher;

/// Standard `SplitMix64` Weyl sequence increment (`floor(2^64 / phi)`).
pub const SPLITMIX64_GAMMA: u64 = 0x9e37_79b9_7f4a_7c15;

/// Deterministic 64-bit `SplitMix64` / `MurmurHash3` avalanche finalizer (`const fn`).
///
/// Mixes all 64 bits uniformly without adding [`SPLITMIX64_GAMMA`]. Callers needing a full
/// `SplitMix64` PRNG step compute `splitmix64(state.wrapping_add(SPLITMIX64_GAMMA))`.
#[inline]
#[must_use]
pub const fn splitmix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Zero-allocation deterministic 64-bit FNV-1a streaming hasher (`8 bytes`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct Fnv1a64(u64);

impl Fnv1a64 {
    /// Standard 64-bit FNV-1a offset basis (`14695981039346656037`).
    pub const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;

    /// Standard 64-bit FNV-1a prime (`1099511628211`).
    pub const PRIME: u64 = 0x0000_0100_0000_01b3;

    /// Creates a new hasher initialized with the standard FNV-1a offset basis.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self(Self::OFFSET_BASIS)
    }

    /// Creates a new hasher initialized with an explicit basis (e.g. `OFFSET_BASIS ^ len`).
    #[inline]
    #[must_use]
    pub const fn with_basis(basis: u64) -> Self {
        Self(basis)
    }

    /// Mixes a single byte into the hash state (`const fn`).
    #[inline]
    #[must_use]
    pub const fn with_byte(self, byte: u8) -> Self {
        Self((self.0 ^ (byte as u64)).wrapping_mul(Self::PRIME))
    }

    /// Mixes a byte slice into the hash state (`const fn`).
    #[inline]
    #[must_use]
    pub const fn with_bytes(mut self, bytes: &[u8]) -> Self {
        let mut i = 0usize;
        while i < bytes.len() {
            self = self.with_byte(bytes[i]);
            i += 1;
        }
        self
    }

    /// Mixes a single whole 64-bit word via one XOR-multiply step (`(h ^ word) * PRIME`).
    #[inline]
    #[must_use]
    pub const fn with_word(self, word: u64) -> Self {
        Self((self.0 ^ word).wrapping_mul(Self::PRIME))
    }

    /// Updates the hash state in place with a single byte.
    #[inline]
    pub fn update_byte(&mut self, byte: u8) {
        *self = self.with_byte(byte);
    }

    /// Updates the hash state in place with a byte slice.
    #[inline]
    pub fn update_bytes(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(Self::PRIME);
        }
        self.0 = h;
    }

    /// Updates the hash state in place with the little-endian bytes of `val`.
    #[inline]
    pub fn update_u16_le(&mut self, val: u16) {
        self.update_bytes(&val.to_le_bytes());
    }

    /// Updates the hash state in place with the little-endian bytes of `val`.
    #[inline]
    pub fn update_u32_le(&mut self, val: u32) {
        self.update_bytes(&val.to_le_bytes());
    }

    /// Updates the hash state in place with the little-endian bytes of `val`.
    #[inline]
    pub fn update_u64_le(&mut self, val: u64) {
        self.update_bytes(&val.to_le_bytes());
    }

    /// Updates the hash state in place with a single whole-word XOR-multiply step (`(h ^ word) * PRIME`).
    #[inline]
    pub fn update_word(&mut self, word: u64) {
        *self = self.with_word(word);
    }

    /// Returns the finalized 64-bit FNV-1a digest.
    #[inline]
    #[must_use]
    pub const fn finish(self) -> u64 {
        self.0
    }

    /// Convenience one-shot FNV-1a hash of `bytes` (`const fn`).
    #[inline]
    #[must_use]
    pub const fn hash_bytes(bytes: &[u8]) -> u64 {
        Self::new().with_bytes(bytes).finish()
    }
}

impl Default for Fnv1a64 {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl Hasher for Fnv1a64 {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        self.update_bytes(bytes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::hash::Hash;

    #[test]
    fn fnv1a64_matches_official_test_vectors() {
        assert_eq!(Fnv1a64::hash_bytes(b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(Fnv1a64::hash_bytes(b"a"), 0xaf63_dc4c_8601_ec8c);
        assert_eq!(Fnv1a64::hash_bytes(b"foobar"), 0x8594_4171_f739_67e8);
    }

    #[test]
    fn fnv1a64_streaming_le_word_and_basis_variants() {
        // Multi-chunk byte streaming matches one-shot.
        let mut h = Fnv1a64::new();
        h.update_bytes(b"foo");
        h.update_byte(b'b');
        h.update_bytes(b"ar");
        assert_eq!(h.finish(), Fnv1a64::hash_bytes(b"foobar"));

        // LE integer streaming matches explicit `to_le_bytes()`.
        let mut h_le = Fnv1a64::new();
        h_le.update_u16_le(0x1234);
        h_le.update_u32_le(0x89ab_cdef);
        h_le.update_u64_le(0x0102_0304_0506_0708);
        let mut expected_bytes = Vec::new();
        expected_bytes.extend_from_slice(&0x1234u16.to_le_bytes());
        expected_bytes.extend_from_slice(&0x89ab_cdefu32.to_le_bytes());
        expected_bytes.extend_from_slice(&0x0102_0304_0506_0708u64.to_le_bytes());
        assert_eq!(h_le.finish(), Fnv1a64::hash_bytes(&expected_bytes));

        // Whole-word single-step XOR-multiply differs from LE byte streaming and matches manual step.
        let mut h_word = Fnv1a64::new();
        h_word.update_word(0x1234);
        let expected_word = (Fnv1a64::OFFSET_BASIS ^ 0x1234u64).wrapping_mul(Fnv1a64::PRIME);
        assert_eq!(h_word.finish(), expected_word);
        assert_ne!(h_word.finish(), {
            let mut h2 = Fnv1a64::new();
            h2.update_u16_le(0x1234);
            h2.finish()
        });

        // Explicit seeded basis matches length-XOR initialization.
        let seeded = Fnv1a64::with_basis(Fnv1a64::OFFSET_BASIS ^ 3)
            .with_bytes(b"abc")
            .finish();
        let mut manual = Fnv1a64::OFFSET_BASIS ^ 3;
        for &b in b"abc" {
            manual ^= u64::from(b);
            manual = manual.wrapping_mul(Fnv1a64::PRIME);
        }
        assert_eq!(seeded, manual);

        // `core::hash::Hasher` produces deterministic hash matching `write`.
        let mut hasher = Fnv1a64::default();
        b"foobar".hash(&mut hasher);
        let mut hasher2 = Fnv1a64::new();
        b"foobar".hash(&mut hasher2);
        assert_eq!(Hasher::finish(&hasher), Hasher::finish(&hasher2));
    }

    #[test]
    fn seq_hash64_preserves_persisted_length_xor_fnv1a_plus_splitmix64_vectors() {
        use crate::types::{Residue, SeqHash64};

        let manual_seq_hash = |residues: &[Residue]| -> u64 {
            let mut h = 0xcbf2_9ce4_8422_2325u64 ^ (residues.len() as u64);
            for &r in residues {
                h ^= u64::from(r.as_u8());
                h = h.wrapping_mul(0x0000_0100_0000_01b3u64);
            }
            h ^= h >> 30;
            h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
            h ^= h >> 27;
            h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
            h ^= h >> 31;
            if h == 0 { 1 } else { h }
        };

        assert_eq!(SeqHash64::compute(&[]).get(), manual_seq_hash(&[]));
        let canon: Vec<Residue> = b"ACDEFGHIKLMNPQRSTVWY"
            .iter()
            .filter_map(|&b| Residue::from_ascii(b))
            .collect();
        assert_eq!(SeqHash64::compute(&canon).get(), manual_seq_hash(&canon));
    }

    #[test]
    fn splitmix64_preserves_avalanche_and_weyl_step_vectors() {
        let check_avalanche = |mut h: u64| -> u64 {
            h ^= h >> 30;
            h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
            h ^= h >> 27;
            h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
            h ^ (h >> 31)
        };
        for seed in [
            0u64,
            1,
            42,
            0xcbf2_9ce4_8422_2325,
            0x517c_c1b7_2722_0a95,
            u64::MAX,
        ] {
            assert_eq!(splitmix64(seed), check_avalanche(seed));
            let step = splitmix64(seed.wrapping_add(SPLITMIX64_GAMMA));
            assert_eq!(
                step,
                check_avalanche(seed.wrapping_add(0x9e37_79b9_7f4a_7c15))
            );
        }
    }
}
