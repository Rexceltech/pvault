//! Clean-Room FIPS 180-4 Streaming SHA-256 Hasher & Hex Codec (`pvault_core::sha256`).
//!
//! Used during streaming ingestion to compute exact per-file SHA-256 and Merkle lineage digests
//! over compressed input streams on background reader threads.

use crate::simd::{sha256_compress_block_scalar, sha256_compress_blocks};
use crate::types::Sha256Digest;

const H0: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

/// Streaming FIPS 180-4 SHA-256 state machine with zero heap allocations and hardware
/// `SHA-NI` (`x86_64`) / `ARMv8` Cryptography Extension `sha2` (`aarch64`) acceleration.
#[derive(Copy, Clone, Debug)]
pub struct Sha256Hasher {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bytes: u64,
}

impl Default for Sha256Hasher {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256Hasher {
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            state: H0,
            buf: [0u8; 64],
            buf_len: 0,
            total_bytes: 0,
        }
    }

    #[inline]
    #[must_use]
    pub const fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bytes = self.total_bytes.wrapping_add(data.len() as u64);

        if self.buf_len > 0 {
            let need = 64 - self.buf_len;
            if data.len() < need {
                self.buf[self.buf_len..self.buf_len + data.len()].copy_from_slice(data);
                self.buf_len += data.len();
                return;
            }
            self.buf[self.buf_len..64].copy_from_slice(&data[..need]);
            sha256_compress_blocks(&mut self.state, &self.buf);
            self.buf_len = 0;
            data = &data[need..];
        }

        let full_bytes = data.len() & !63;
        if full_bytes > 0 {
            sha256_compress_blocks(&mut self.state, &data[..full_bytes]);
            data = &data[full_bytes..];
        }

        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    #[must_use]
    pub const fn finalize_raw(mut self) -> [u8; 32] {
        let bit_len = self.total_bytes.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;

        if self.buf_len > 56 {
            let mut i = self.buf_len;
            while i < 64 {
                self.buf[i] = 0;
                i += 1;
            }
            sha256_compress_block_scalar(&mut self.state, &self.buf);
            self.buf_len = 0;
        }

        let mut i = self.buf_len;
        while i < 56 {
            self.buf[i] = 0;
            i += 1;
        }
        let len_be = bit_len.to_be_bytes();
        let mut j = 0usize;
        while j < 8 {
            self.buf[56 + j] = len_be[j];
            j += 1;
        }
        sha256_compress_block_scalar(&mut self.state, &self.buf);

        let mut out = [0u8; 32];
        let mut w_idx = 0usize;
        while w_idx < 8 {
            let word_bytes = self.state[w_idx].to_be_bytes();
            let base = w_idx * 4;
            out[base] = word_bytes[0];
            out[base + 1] = word_bytes[1];
            out[base + 2] = word_bytes[2];
            out[base + 3] = word_bytes[3];
            w_idx += 1;
        }
        out
    }

    #[inline]
    #[must_use]
    pub const fn finalize(self) -> Sha256Digest {
        Sha256Digest::from_bytes_lossless_non_zero(self.finalize_raw())
    }

    #[inline]
    #[must_use]
    pub fn digest(data: &[u8]) -> Sha256Digest {
        let mut h = Self::new();
        h.update(data);
        h.finalize()
    }
}

/// Formats a 32-byte digest into a lowercase 64-character hexadecimal string.
#[must_use]
pub fn format_hex_32(bytes: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in bytes {
        out.push(char::from(HEX[usize::from(b >> 4)]));
        out.push(char::from(HEX[usize::from(b & 0x0f)]));
    }
    out
}

#[inline]
const fn decode_hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Parses a 64-character hexadecimal string (with optional `"sha256:"` or `"0x"` prefix) into `[u8; 32]`.
#[must_use]
pub fn parse_hex_32(s: &str) -> Option<[u8; 32]> {
    let trimmed = s.trim();
    let stripped = trimmed
        .strip_prefix("sha256:")
        .or_else(|| trimmed.strip_prefix("SHA256:"))
        .or_else(|| trimmed.strip_prefix("0x"))
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);
    let raw = stripped.as_bytes();
    if raw.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    let mut i = 0usize;
    while i < 32 {
        let hi = decode_hex_nibble(raw[i * 2])?;
        let lo = decode_hex_nibble(raw[i * 2 + 1])?;
        out[i] = (hi << 4) | lo;
        i += 1;
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::sha256_compress_blocks_scalar;
    use proptest::prelude::*;

    #[test]
    fn sha256_matches_nist_fips_180_4_vectors() {
        let empty = Sha256Hasher::digest(b"");
        assert_eq!(
            empty.to_hex(),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );

        let abc = Sha256Hasher::digest(b"abc");
        assert_eq!(
            abc.to_hex(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );

        let multi =
            Sha256Hasher::digest(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq");
        assert_eq!(
            multi.to_hex(),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );

        let mut chunked = Sha256Hasher::new();
        for chunk in b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq".chunks(7) {
            chunked.update(chunk);
        }
        assert_eq!(chunked.finalize(), multi);
    }

    #[test]
    fn hex_roundtrip_and_prefix_parsing() {
        let d = Sha256Hasher::digest(b"pvault_provenance_test");
        let hex = d.to_hex();
        assert_eq!(Sha256Digest::from_hex(&hex), Some(d));
        assert_eq!(Sha256Digest::from_hex(&format!("sha256:{hex}")), Some(d));
    }

    proptest! {
        #[test]
        fn hardware_sha256_compress_blocks_matches_scalar_reference(
            raw in prop::collection::vec(any::<u8>(), 0..2048),
            split_idx in 0usize..2048,
        ) {
            let full_len = raw.len() & !63;
            let mut hw_state = H0;
            let mut scalar_state = H0;
            sha256_compress_blocks(&mut hw_state, &raw[..full_len]);
            sha256_compress_blocks_scalar(&mut scalar_state, &raw[..full_len]);
            prop_assert_eq!(hw_state, scalar_state);

            // Also verify streaming chunked updates vs single-shot digest
            let split = split_idx.min(raw.len());
            let mut h_split = Sha256Hasher::new();
            h_split.update(&raw[..split]);
            h_split.update(&raw[split..]);
            prop_assert_eq!(h_split.finalize(), Sha256Hasher::digest(&raw));
        }
    }
}
