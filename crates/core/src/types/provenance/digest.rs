//! Niche-Optimized 256-Bit Cryptographic & Biological Digests (`pvault_core::types::provenance::digest`).

use crate::sha256::{format_hex_32, parse_hex_32};
use crate::types::{Residue, SeqHash64, SequenceTermini, TaxId};
use core::fmt;
use core::num::NonZeroU64;
use serde::{Deserialize, Serialize};

#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct NonZeroDigest256 {
    head: NonZeroU64,
    tail: [u64; 3],
}

impl NonZeroDigest256 {
    #[inline]
    #[must_use]
    const fn from_raw_bytes(bytes: [u8; 32]) -> Option<Self> {
        let mut i = 0usize;
        let mut any_non_zero = false;
        while i < 32 {
            if bytes[i] != 0 {
                any_non_zero = true;
                break;
            }
            i += 1;
        }
        if !any_non_zero {
            return None;
        }
        Some(Self::from_bytes_lossless_non_zero(bytes))
    }

    #[inline]
    #[must_use]
    const fn from_bytes_lossless_non_zero(bytes: [u8; 32]) -> Self {
        let w0 = u64::from_be_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]);
        let w1 = u64::from_be_bytes([
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]);
        let w2 = u64::from_be_bytes([
            bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
        ]);
        let w3 = u64::from_be_bytes([
            bytes[24], bytes[25], bytes[26], bytes[27], bytes[28], bytes[29], bytes[30], bytes[31],
        ]);
        let non_zero = if w0 == 0 { 1 } else { w0 };
        match NonZeroU64::new(non_zero) {
            Some(head) => Self {
                head,
                tail: [w1, w2, w3],
            },
            None => unreachable!(),
        }
    }

    #[inline]
    #[must_use]
    const fn to_bytes(self) -> [u8; 32] {
        let b0 = self.head.get().to_be_bytes();
        let b1 = self.tail[0].to_be_bytes();
        let b2 = self.tail[1].to_be_bytes();
        let b3 = self.tail[2].to_be_bytes();
        [
            b0[0], b0[1], b0[2], b0[3], b0[4], b0[5], b0[6], b0[7], b1[0], b1[1], b1[2], b1[3],
            b1[4], b1[5], b1[6], b1[7], b2[0], b2[1], b2[2], b2[3], b2[4], b2[5], b2[6], b2[7],
            b3[0], b3[1], b3[2], b3[3], b3[4], b3[5], b3[6], b3[7],
        ]
    }

    #[must_use]
    fn to_hex(self) -> String {
        format_hex_32(&self.to_bytes())
    }

    #[must_use]
    fn from_hex(s: &str) -> Option<Self> {
        let bytes = parse_hex_32(s)?;
        Self::from_raw_bytes(bytes)
    }
}

macro_rules! define_nonzero_digest256 {
    (
        $(#[$meta:meta])*
        pub struct $name:ident;
        de_error = $de_err:literal;
    ) => {
        $(#[$meta])*
        #[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub struct $name(NonZeroDigest256);

        impl $name {
            /// Converts a raw 32-byte array into `Option<Self>`, treating `[0u8; 32]` as `None`.
            #[inline]
            #[must_use]
            pub const fn from_raw_bytes(bytes: [u8; 32]) -> Option<Self> {
                match NonZeroDigest256::from_raw_bytes(bytes) {
                    Some(inner) => Some(Self(inner)),
                    None => None,
                }
            }

            /// Converts a computed 256-bit digest into `Self`, folding a theoretical all-zero first
            /// 8-byte lane to `1` so `NonZeroU64` is always inhabited.
            #[inline]
            #[must_use]
            pub const fn from_bytes_lossless_non_zero(bytes: [u8; 32]) -> Self {
                Self(NonZeroDigest256::from_bytes_lossless_non_zero(bytes))
            }

            #[inline]
            #[must_use]
            pub const fn to_bytes(self) -> [u8; 32] {
                self.0.to_bytes()
            }

            #[must_use]
            pub fn to_hex(self) -> String {
                self.0.to_hex()
            }

            #[must_use]
            pub fn from_hex(s: &str) -> Option<Self> {
                NonZeroDigest256::from_hex(s).map(Self)
            }
        }

        impl fmt::Debug for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, concat!(stringify!($name), "({})"), self.to_hex())
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(&self.to_hex())
            }
        }

        impl Serialize for $name {
            fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                serializer.serialize_str(&self.to_hex())
            }
        }

        impl<'de> Deserialize<'de> for $name {
            fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                let s = String::deserialize(deserializer)?;
                Self::from_hex(&s).ok_or_else(|| serde::de::Error::custom($de_err))
            }
        }
    };
}

define_nonzero_digest256! {
    /// 256-bit SHA-256 file or Merkle digest with a `NonZeroU64` leading-lane niche
    /// (`size_of::<Sha256Digest>() == 32`, `size_of::<Option<Sha256Digest>>() == 32`).
    pub struct Sha256Digest;
    de_error = "Invalid 64-char SHA-256 hex";
}

define_nonzero_digest256! {
    /// Format-, compression-, and shard-order-independent 256-bit biological content fingerprint
    /// reduced across `(SeqHash64, TaxId, Accession, SeqLen)` (`size_of::<Option<BiologicalContentDigest>>() == 32`).
    pub struct BiologicalContentDigest;
    de_error = "Invalid 64-char biological digest hex";
}

const _: () = {
    assert!(core::mem::size_of::<Sha256Digest>() == 32);
    assert!(core::mem::size_of::<Option<Sha256Digest>>() == 32);
    assert!(core::mem::size_of::<BiologicalContentDigest>() == 32);
    assert!(core::mem::size_of::<Option<BiologicalContentDigest>>() == 32);
};

#[inline]
const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
const fn fnv1a_bytes(bytes: &[u8]) -> u64 {
    let h =
        crate::hash::Fnv1a64::with_basis(crate::hash::Fnv1a64::OFFSET_BASIS ^ (bytes.len() as u64))
            .with_bytes(bytes)
            .finish();
    splitmix64(h)
}

#[inline]
const fn fnv1a_residues(residues: &[Residue]) -> u64 {
    if residues.is_empty() {
        return 0;
    }
    let mut hasher = crate::hash::Fnv1a64::with_basis(
        crate::hash::Fnv1a64::OFFSET_BASIS ^ (residues.len() as u64),
    );
    let mut i = 0usize;
    while i < residues.len() {
        hasher = hasher.with_byte(residues[i].as_u8());
        i += 1;
    }
    splitmix64(hasher.finish())
}

#[inline]
const fn fnv1a_packed_overhang(packed: &[u8], residue_len: u16) -> u64 {
    if residue_len == 0 {
        return 0;
    }
    // Hash unpacked residue codes deterministically so `fnv1a_residues` and `fnv1a_packed_overhang`
    // produce bit-identical hashes across unpacked (`VaultWriter`) and 5-bit staged (`cigar_batch`) paths!
    let mut hasher =
        crate::hash::Fnv1a64::with_basis(crate::hash::Fnv1a64::OFFSET_BASIS ^ (residue_len as u64));
    let mut i = 0usize;
    let n = residue_len as usize;
    while i < n {
        let bit_offset = i * 5;
        let byte_idx = bit_offset >> 3;
        let bit_shift = bit_offset & 7;
        let mut val = if byte_idx < packed.len() {
            packed[byte_idx] >> bit_shift
        } else {
            0
        };
        if bit_shift > 3 && byte_idx + 1 < packed.len() {
            val |= packed[byte_idx + 1] << (8 - bit_shift);
        }
        hasher = hasher.with_byte(val & 0x1F);
        i += 1;
    }
    splitmix64(hasher.finish())
}

/// Cohesive indexed-member biological digest input incorporating `SequenceTermini` and optional
/// unaligned overhang residue hashes (`0` when empty).
#[derive(Copy, Clone, Debug)]
pub struct IndexedBioEntry<'a> {
    pub centroid_hash: SeqHash64,
    pub tax_id: Option<TaxId>,
    pub accession: &'a str,
    pub seq_len: u16,
    pub pct_id: u8,
    pub cov: u8,
    pub termini: SequenceTermini,
    pub n_prefix_hash: u64,
    pub c_suffix_hash: u64,
}

impl<'a> IndexedBioEntry<'a> {
    /// Constructs a base [`IndexedBioEntry`] with zeroed overhang hashes.
    #[inline]
    #[must_use]
    pub const fn new(
        centroid_hash: SeqHash64,
        tax_id: Option<TaxId>,
        accession: &'a str,
        seq_len: u16,
        pct_id: u8,
        cov: u8,
        termini: SequenceTermini,
    ) -> Self {
        Self {
            centroid_hash,
            tax_id,
            accession,
            seq_len,
            pct_id,
            cov,
            termini,
            n_prefix_hash: 0,
            c_suffix_hash: 0,
        }
    }

    /// Attaches deterministic overhang hashes computed from unpacked `n_prefix` and `c_suffix` slices.
    #[inline]
    #[must_use]
    pub const fn with_unpacked_overhangs(
        mut self,
        n_prefix: &[Residue],
        c_suffix: &[Residue],
    ) -> Self {
        self.n_prefix_hash = fnv1a_residues(n_prefix);
        self.c_suffix_hash = fnv1a_residues(c_suffix);
        self
    }

    /// Attaches bit-identical overhang hashes computed directly from 5-bit packed `n_prefix_5bit`
    /// and `c_suffix_5bit` slices.
    #[inline]
    #[must_use]
    pub const fn with_packed_overhangs(
        mut self,
        n_prefix_5bit: &[u8],
        n_prefix_len: u16,
        c_suffix_5bit: &[u8],
        c_suffix_len: u16,
    ) -> Self {
        self.n_prefix_hash = fnv1a_packed_overhang(n_prefix_5bit, n_prefix_len);
        self.c_suffix_hash = fnv1a_packed_overhang(c_suffix_5bit, c_suffix_len);
        self
    }
}

/// Order-independent commutative 256-bit accumulator for `BiologicalContentDigest`.
///
/// Combines per-record `(SeqHash64, TaxId, Accession, seq_len, SequenceTermini, Overhangs)` tuples
/// via 4 orthogonal `SplitMix64` bijective streams reduced with wrapping 64-bit addition so Rayon
/// worker scheduling order never alters the resulting digest.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct BiologicalContentAccumulator {
    lanes: [u64; 4],
    record_count: u64,
}

impl BiologicalContentAccumulator {
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            lanes: [0; 4],
            record_count: 0,
        }
    }

    /// Incorporates a biological sequence/chain record (defaulting to `SequenceTermini::BOTH_INTACT`) into the commutative accumulator.
    #[inline]
    pub const fn record_sequence(
        &mut self,
        seq_hash: SeqHash64,
        tax_id: Option<TaxId>,
        accession: &str,
        seq_len: u16,
    ) {
        self.record_sequence_with_termini(
            seq_hash,
            tax_id,
            accession,
            seq_len,
            SequenceTermini::BOTH_INTACT,
        );
    }

    /// Incorporates a biological sequence/chain record and its [`SequenceTermini`] into the commutative accumulator.
    #[inline]
    pub const fn record_sequence_with_termini(
        &mut self,
        seq_hash: SeqHash64,
        tax_id: Option<TaxId>,
        accession: &str,
        seq_len: u16,
        termini: SequenceTermini,
    ) {
        let h_seq = seq_hash.get();
        let h_acc = fnv1a_bytes(accession.as_bytes());
        let tax_raw = match tax_id {
            Some(t) => t.get() as u64,
            None => 0,
        };
        let term_mix = splitmix64(0x7465_726d_696e_6900 ^ (termini.bits() as u64));
        let meta = (tax_raw << 16) | (seq_len as u64);
        let l0 = splitmix64(h_seq ^ h_acc.rotate_left(17) ^ meta ^ term_mix);
        let l1 = splitmix64(
            h_acc
                ^ h_seq.rotate_left(31)
                ^ meta.wrapping_mul(0x517c_c1b7_2722_0a95)
                ^ term_mix.rotate_left(23),
        );
        let l2 = splitmix64(
            meta ^ h_seq.wrapping_add(h_acc) ^ 0xd6e8_feb8_6659_fd93 ^ term_mix.rotate_left(41),
        );
        let l3 = splitmix64(
            h_seq
                .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                .wrapping_add(h_acc)
                ^ tax_raw
                ^ term_mix.rotate_left(11),
        );
        self.lanes[0] = self.lanes[0].wrapping_add(l0);
        self.lanes[1] = self.lanes[1].wrapping_add(l1);
        self.lanes[2] = self.lanes[2].wrapping_add(l2);
        self.lanes[3] = self.lanes[3].wrapping_add(l3);
        self.record_count = self.record_count.wrapping_add(1);
    }

    /// Incorporates a summary record (`SequenceTermini::BOTH_INTACT`, empty overhangs) into the accumulator.
    #[inline]
    pub const fn record_indexed_entry(
        &mut self,
        centroid_hash: SeqHash64,
        tax_id: Option<TaxId>,
        accession: &str,
        seq_len: u16,
        pct_id: u8,
        cov: u8,
    ) {
        self.record_indexed_bio_entry(IndexedBioEntry {
            centroid_hash,
            tax_id,
            accession,
            seq_len,
            pct_id,
            cov,
            termini: SequenceTermini::BOTH_INTACT,
            n_prefix_hash: 0,
            c_suffix_hash: 0,
        });
    }

    /// Incorporates an [`IndexedBioEntry`] (including `SequenceTermini` and `n_prefix` / `c_suffix` hashes)
    /// into the commutative accumulator.
    #[inline]
    pub const fn record_indexed_bio_entry(&mut self, entry: IndexedBioEntry<'_>) {
        let overhang_mix = entry
            .n_prefix_hash
            .rotate_left(13)
            .wrapping_add(entry.c_suffix_hash.rotate_left(37));
        let synthetic_seed = entry.centroid_hash.get()
            ^ ((entry.pct_id as u64) << 40)
            ^ ((entry.cov as u64) << 48)
            ^ ((entry.seq_len as u64) << 24)
            ^ overhang_mix;
        let folded = if synthetic_seed == 0 {
            1
        } else {
            synthetic_seed
        };
        let Some(hash) = SeqHash64::from_raw(folded) else {
            return;
        };
        self.record_sequence_with_termini(
            hash,
            entry.tax_id,
            entry.accession,
            entry.seq_len,
            entry.termini,
        );
    }

    /// Commutatively merges another worker's accumulator into `self`.
    #[inline]
    pub const fn merge(&mut self, other: Self) {
        self.lanes[0] = self.lanes[0].wrapping_add(other.lanes[0]);
        self.lanes[1] = self.lanes[1].wrapping_add(other.lanes[1]);
        self.lanes[2] = self.lanes[2].wrapping_add(other.lanes[2]);
        self.lanes[3] = self.lanes[3].wrapping_add(other.lanes[3]);
        self.record_count = self.record_count.wrapping_add(other.record_count);
    }

    #[inline]
    #[must_use]
    pub const fn finalize(self) -> Option<BiologicalContentDigest> {
        if self.record_count == 0
            && self.lanes[0] == 0
            && self.lanes[1] == 0
            && self.lanes[2] == 0
            && self.lanes[3] == 0
        {
            return None;
        }
        let w0 = splitmix64(self.lanes[0] ^ self.record_count);
        let w1 = splitmix64(self.lanes[1] ^ w0);
        let w2 = splitmix64(self.lanes[2] ^ w1);
        let w3 = splitmix64(self.lanes[3] ^ w2);
        let b0 = w0.to_be_bytes();
        let b1 = w1.to_be_bytes();
        let b2 = w2.to_be_bytes();
        let b3 = w3.to_be_bytes();
        let raw = [
            b0[0], b0[1], b0[2], b0[3], b0[4], b0[5], b0[6], b0[7], b1[0], b1[1], b1[2], b1[3],
            b1[4], b1[5], b1[6], b1[7], b2[0], b2[1], b2[2], b2[3], b2[4], b2[5], b2[6], b2[7],
            b3[0], b3[1], b3[2], b3[3], b3[4], b3[5], b3[6], b3[7],
        ];
        Some(BiologicalContentDigest::from_bytes_lossless_non_zero(raw))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nonzero_digest256_roundtrip_folding_and_serde_errors() {
        assert_eq!(Sha256Digest::from_raw_bytes([0u8; 32]), None);
        assert_eq!(BiologicalContentDigest::from_raw_bytes([0u8; 32]), None);

        // Leading 8-byte lane all-zero with non-zero tail folds w0 to 1.
        let mut leading_zero = [0u8; 32];
        leading_zero[31] = 0xAB;
        let sha = Sha256Digest::from_raw_bytes(leading_zero).expect("non-zero tail");
        let bio = BiologicalContentDigest::from_raw_bytes(leading_zero).expect("non-zero tail");
        let mut expected = leading_zero;
        expected[7] = 1;
        assert_eq!(sha.to_bytes(), expected);
        assert_eq!(bio.to_bytes(), expected);
        assert_eq!(Sha256Digest::from_hex(&sha.to_hex()), Some(sha));
        assert_eq!(BiologicalContentDigest::from_hex(&bio.to_hex()), Some(bio));

        // Distinct Debug prefixes and Deserialize error messages.
        assert!(format!("{sha:?}").starts_with("Sha256Digest("));
        assert!(format!("{bio:?}").starts_with("BiologicalContentDigest("));
        assert_eq!(format!("{sha}"), sha.to_hex());
        assert_eq!(format!("{bio}"), bio.to_hex());

        let sha_err = serde_json::from_str::<Sha256Digest>("\"bad\"").expect_err("invalid sha");
        assert!(sha_err.to_string().contains("Invalid 64-char SHA-256 hex"));
        let bio_err = serde_json::from_str::<BiologicalContentDigest>("\"bad\"")
            .expect_err("invalid bio digest");
        assert!(
            bio_err
                .to_string()
                .contains("Invalid 64-char biological digest hex")
        );
    }
}
