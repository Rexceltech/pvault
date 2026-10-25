//! Structured Dataset Provenance, License Guardrails, & Multi-File Input Lineage Digests
//! (`pvault_core::types::provenance`).
//!
//! Enforces:
//! - `Sha256Digest` and `BiologicalContentDigest` are distinct 32-byte types with a `NonZeroU64`
//!   leading-lane niche (`size_of::<Option<Sha256Digest>>() == 32`).
//! - `LicenseKind` (`#[repr(u8)]`, non-zero discriminants `1..=255`) has a 1-byte `Option` niche
//!   (`size_of::<Option<LicenseKind>>() == 1`), and `LicensePolicy<'a>` ties legal obligations
//!   (e.g. mandatory `citation` and `modification_notice` for `CC-BY-4.0`) to enum variants at compile time.
//! - `InputLineageTopology<'a>` models single-stream, paired-file, 3/4-file `ColabFold` TSV quartet,
//!   and multi-shard structure directory ingests as a closed sum type.
//! - `RawProvenanceBlock` is a fixed `1,024`-byte (`16` cache lines) `#[repr(C)]` `Pod + Zeroable`
//!   descriptor stored at offset `31,744..32,768` (`HEADER_PAGE_BYTES - 1024`) of Section 0 in both
//!   `.pvault` and `.p3d` containers, protected by `block_crc32c` and decoded zero-copy via `ProvenanceView<'a>`.

use crate::sha256::{Sha256Hasher, format_hex_32, parse_hex_32};
use crate::types::{SeqHash64, TaxId};
use core::fmt;
use core::num::{NonZeroU32, NonZeroU64};
use serde::{Deserialize, Serialize};

/// 8-byte magic signature identifying a stamped `RawProvenanceBlock` in Section 0 (`31,744..32,768`).
pub const PROVENANCE_MAGIC: [u8; 8] = *b"PVPROV01";
/// Current `RawProvenanceBlock` wire version (`1`).
pub const PROVENANCE_VERSION: u8 = 1;
/// Exact byte size of `RawProvenanceBlock` (`1,024` bytes = `16` CPU cache lines).
pub const PROVENANCE_BLOCK_BYTES: usize = 1024;
/// Byte offset of `RawProvenanceBlock` inside the `32,768`-byte Section 0 header page (`31,744`).
pub const PROVENANCE_BLOCK_OFFSET: usize = 32 * 1024 - PROVENANCE_BLOCK_BYTES;
/// Maximum inline input artifact slots stored in `RawProvenanceBlock` (`5`).
pub const MAX_PROVENANCE_ARTIFACTS: usize = 5;
/// Inline UTF-8 string table capacity inside `RawProvenanceBlock` (`648` bytes).
pub const PROVENANCE_STRING_ARENA_BYTES: usize = 648;

// ============================================================================
// 1. Niche-Optimized 256-Bit Cryptographic & Biological Digests
// ============================================================================

/// 256-bit SHA-256 file or Merkle digest with a `NonZeroU64` leading-lane niche
/// (`size_of::<Sha256Digest>() == 32`, `size_of::<Option<Sha256Digest>>() == 32`).
#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Sha256Digest {
    head: NonZeroU64,
    tail: [u64; 3],
}

impl Sha256Digest {
    /// Converts a raw 32-byte array into `Option<Sha256Digest>`, treating `[0u8; 32]` as `None`.
    #[inline]
    #[must_use]
    pub const fn from_raw_bytes(bytes: [u8; 32]) -> Option<Self> {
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

    /// Converts a computed SHA-256 digest into `Sha256Digest`, folding a theoretical all-zero first
    /// 8-byte lane to `1` so `NonZeroU64` is always inhabited.
    #[inline]
    #[must_use]
    pub const fn from_bytes_lossless_non_zero(bytes: [u8; 32]) -> Self {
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
    pub const fn to_bytes(self) -> [u8; 32] {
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
    pub fn to_hex(self) -> String {
        format_hex_32(&self.to_bytes())
    }

    #[must_use]
    pub fn from_hex(s: &str) -> Option<Self> {
        let bytes = parse_hex_32(s)?;
        Self::from_raw_bytes(bytes)
    }
}

impl fmt::Debug for Sha256Digest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Sha256Digest({})", self.to_hex())
    }
}

impl fmt::Display for Sha256Digest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex())
    }
}

impl Serialize for Sha256Digest {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.to_hex())
    }
}

impl<'de> Deserialize<'de> for Sha256Digest {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        Self::from_hex(&s).ok_or_else(|| serde::de::Error::custom("Invalid 64-char SHA-256 hex"))
    }
}

/// Format-, compression-, and shard-order-independent 256-bit biological content fingerprint
/// reduced across `(SeqHash64, TaxId, Accession, SeqLen)` (`size_of::<Option<BiologicalContentDigest>>() == 32`).
#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BiologicalContentDigest {
    head: NonZeroU64,
    tail: [u64; 3],
}

impl BiologicalContentDigest {
    #[inline]
    #[must_use]
    pub const fn from_raw_bytes(bytes: [u8; 32]) -> Option<Self> {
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
    pub const fn from_bytes_lossless_non_zero(bytes: [u8; 32]) -> Self {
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
    pub const fn to_bytes(self) -> [u8; 32] {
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
    pub fn to_hex(self) -> String {
        format_hex_32(&self.to_bytes())
    }

    #[must_use]
    pub fn from_hex(s: &str) -> Option<Self> {
        let bytes = parse_hex_32(s)?;
        Self::from_raw_bytes(bytes)
    }
}

impl fmt::Debug for BiologicalContentDigest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BiologicalContentDigest({})", self.to_hex())
    }
}

impl fmt::Display for BiologicalContentDigest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex())
    }
}

impl Serialize for BiologicalContentDigest {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.to_hex())
    }
}

impl<'de> Deserialize<'de> for BiologicalContentDigest {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        Self::from_hex(&s)
            .ok_or_else(|| serde::de::Error::custom("Invalid 64-char biological digest hex"))
    }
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
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ (bytes.len() as u64);
    let mut i = 0usize;
    while i < bytes.len() {
        h ^= bytes[i] as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
        i += 1;
    }
    splitmix64(h)
}

/// Order-independent commutative 256-bit accumulator for `BiologicalContentDigest`.
///
/// Combines per-record `(SeqHash64, TaxId, Accession, seq_len)` tuples via 4 orthogonal
/// `SplitMix64` bijective streams reduced with wrapping 64-bit addition so Rayon worker
/// scheduling order never alters the resulting digest.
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

    /// Incorporates a biological sequence/chain record into the commutative accumulator.
    #[inline]
    pub const fn record_sequence(
        &mut self,
        seq_hash: SeqHash64,
        tax_id: Option<TaxId>,
        accession: &str,
        seq_len: u16,
    ) {
        let h_seq = seq_hash.get();
        let h_acc = fnv1a_bytes(accession.as_bytes());
        let tax_raw = match tax_id {
            Some(t) => t.get() as u64,
            None => 0,
        };
        let meta = (tax_raw << 16) | (seq_len as u64);
        let l0 = splitmix64(h_seq ^ h_acc.rotate_left(17) ^ meta);
        let l1 =
            splitmix64(h_acc ^ h_seq.rotate_left(31) ^ meta.wrapping_mul(0x517c_c1b7_2722_0a95));
        let l2 = splitmix64(meta ^ h_seq.wrapping_add(h_acc) ^ 0xd6e8_feb8_6659_fd93);
        let l3 = splitmix64(
            h_seq
                .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                .wrapping_add(h_acc)
                ^ tax_raw,
        );
        self.lanes[0] = self.lanes[0].wrapping_add(l0);
        self.lanes[1] = self.lanes[1].wrapping_add(l1);
        self.lanes[2] = self.lanes[2].wrapping_add(l2);
        self.lanes[3] = self.lanes[3].wrapping_add(l3);
        self.record_count = self.record_count.wrapping_add(1);
    }

    /// Incorporates a fast summary record when stamping an existing vault from its pinned index
    /// without decoding every member delta (`(centroid_hash, member_seq_len, pct_id, cov, tax_id, accession)`).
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
        let synthetic_seed = centroid_hash.get()
            ^ ((pct_id as u64) << 40)
            ^ ((cov as u64) << 48)
            ^ ((seq_len as u64) << 24);
        let folded = if synthetic_seed == 0 {
            1
        } else {
            synthetic_seed
        };
        let Some(hash) = SeqHash64::from_raw(folded) else {
            return;
        };
        self.record_sequence(hash, tax_id, accession, seq_len);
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

// ============================================================================
// 2. License Kind Niche & Closed LicensePolicy Sum Type
// ============================================================================

/// SPDX-aligned dataset license classification with non-zero discriminants (`1..=255`)
/// so `size_of::<Option<LicenseKind>>() == 1`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum LicenseKind {
    /// Public Domain Dedication (`CC0-1.0`, e.g. wwPDB, Pfam-A / `InterPro`).
    Cc0PublicDomain = 1,
    /// Creative Commons Attribution 4.0 (`CC-BY-4.0`, e.g. UniProtKB/UniRef, `AlphaFold` DB, `MGnify`).
    CcBy4Attribution = 2,
    /// Permissive Open Source (`MIT` or `Apache-2.0`, e.g. Boltz-1 / `OpenFold` predictions).
    PermissiveOpenSource = 3,
    /// Customer-owned private vault in commercial `SaaS`.
    ProprietaryCustomer = 4,
    /// Non-Commercial Restricted (`CC-BY-NC-4.0` / `CC-BY-NC-SA-4.0`, e.g. `AlphaFold` 3 outputs).
    NonCommercialRestricted = 255,
}

const _: () = assert!(core::mem::size_of::<Option<LicenseKind>>() == 1);

impl LicenseKind {
    #[inline]
    #[must_use]
    pub const fn from_raw(val: u8) -> Option<Self> {
        match val {
            1 => Some(Self::Cc0PublicDomain),
            2 => Some(Self::CcBy4Attribution),
            3 => Some(Self::PermissiveOpenSource),
            4 => Some(Self::ProprietaryCustomer),
            255 => Some(Self::NonCommercialRestricted),
            _ => None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn default_spdx_id(self) -> &'static str {
        match self {
            Self::Cc0PublicDomain => "CC0-1.0",
            Self::CcBy4Attribution => "CC-BY-4.0",
            Self::PermissiveOpenSource => "Apache-2.0 OR MIT",
            Self::ProprietaryCustomer => "LicenseRef-Proprietary-Customer",
            Self::NonCommercialRestricted => "CC-BY-NC-SA-4.0",
        }
    }

    #[inline]
    #[must_use]
    pub const fn default_license_url(self) -> &'static str {
        match self {
            Self::Cc0PublicDomain => "https://creativecommons.org/publicdomain/zero/1.0/",
            Self::CcBy4Attribution => "https://creativecommons.org/licenses/by/4.0/",
            Self::PermissiveOpenSource => "https://opensource.org/licenses/Apache-2.0",
            Self::ProprietaryCustomer => "",
            Self::NonCommercialRestricted => "https://creativecommons.org/licenses/by-nc-sa/4.0/",
        }
    }
}

/// Closed borrowed sum type where legal obligations are enforced by the enum variant.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum LicensePolicy<'a> {
    /// `CC0-1.0` Public Domain Dedication (no attribution legally required).
    PublicDomainCc0 { license_url: &'a str },
    /// `CC-BY-4.0` Attribution (`citation` and `modification_notice` mandatory).
    AttributionCcBy4 {
        license_url: &'a str,
        citation: &'a str,
        modification_notice: &'a str,
    },
    /// Permissive open-source (`MIT` / `Apache-2.0`).
    PermissiveOpenSource {
        spdx_id: &'a str,
        license_url: &'a str,
    },
    /// Customer-owned or private vault.
    ProprietaryCustomer { tenant_scope: &'a str },
    /// Non-commercial restricted dataset (`CC-BY-NC-4.0` / `CC-BY-NC-SA-4.0`, e.g. `AlphaFold` 3 outputs).
    NonCommercialRestricted {
        spdx_id: &'a str,
        restriction_reason: &'a str,
    },
}

impl<'a> LicensePolicy<'a> {
    #[inline]
    #[must_use]
    pub const fn kind(self) -> LicenseKind {
        match self {
            Self::PublicDomainCc0 { .. } => LicenseKind::Cc0PublicDomain,
            Self::AttributionCcBy4 { .. } => LicenseKind::CcBy4Attribution,
            Self::PermissiveOpenSource { .. } => LicenseKind::PermissiveOpenSource,
            Self::ProprietaryCustomer { .. } => LicenseKind::ProprietaryCustomer,
            Self::NonCommercialRestricted { .. } => LicenseKind::NonCommercialRestricted,
        }
    }

    #[inline]
    #[must_use]
    pub const fn spdx_id(self) -> &'a str {
        match self {
            Self::PublicDomainCc0 { .. } => "CC0-1.0",
            Self::AttributionCcBy4 { .. } => "CC-BY-4.0",
            Self::PermissiveOpenSource { spdx_id, .. }
            | Self::NonCommercialRestricted { spdx_id, .. } => {
                if spdx_id.is_empty() {
                    self.kind().default_spdx_id()
                } else {
                    spdx_id
                }
            }
            Self::ProprietaryCustomer { .. } => "LicenseRef-Proprietary-Customer",
        }
    }

    #[inline]
    #[must_use]
    pub const fn license_url(self) -> &'a str {
        match self {
            Self::PublicDomainCc0 { license_url }
            | Self::AttributionCcBy4 { license_url, .. }
            | Self::PermissiveOpenSource { license_url, .. } => license_url,
            Self::ProprietaryCustomer { .. } => "",
            Self::NonCommercialRestricted { .. } => {
                "https://creativecommons.org/licenses/by-nc-sa/4.0/"
            }
        }
    }

    #[inline]
    #[must_use]
    pub const fn citation(self) -> &'a str {
        match self {
            Self::AttributionCcBy4 { citation, .. } => citation,
            _ => "",
        }
    }

    #[inline]
    #[must_use]
    pub const fn modification_notice(self) -> &'a str {
        match self {
            Self::AttributionCcBy4 {
                modification_notice,
                ..
            } => modification_notice,
            Self::NonCommercialRestricted {
                restriction_reason, ..
            } => restriction_reason,
            _ => "",
        }
    }

    #[must_use]
    pub fn to_owned_policy(self) -> OwnedLicensePolicy {
        match self {
            Self::PublicDomainCc0 { license_url } => OwnedLicensePolicy::PublicDomainCc0 {
                license_url: license_url.to_owned(),
            },
            Self::AttributionCcBy4 {
                license_url,
                citation,
                modification_notice,
            } => OwnedLicensePolicy::AttributionCcBy4 {
                license_url: license_url.to_owned(),
                citation: citation.to_owned(),
                modification_notice: modification_notice.to_owned(),
            },
            Self::PermissiveOpenSource {
                spdx_id,
                license_url,
            } => OwnedLicensePolicy::PermissiveOpenSource {
                spdx_id: spdx_id.to_owned(),
                license_url: license_url.to_owned(),
            },
            Self::ProprietaryCustomer { tenant_scope } => OwnedLicensePolicy::ProprietaryCustomer {
                tenant_scope: tenant_scope.to_owned(),
            },
            Self::NonCommercialRestricted {
                spdx_id,
                restriction_reason,
            } => OwnedLicensePolicy::NonCommercialRestricted {
                spdx_id: spdx_id.to_owned(),
                restriction_reason: restriction_reason.to_owned(),
            },
        }
    }
}

/// Owned counterpart of [`LicensePolicy`] for builders, CLI configuration, and JSON serialization.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "policy_kind", rename_all = "snake_case")]
pub enum OwnedLicensePolicy {
    PublicDomainCc0 {
        license_url: String,
    },
    AttributionCcBy4 {
        license_url: String,
        citation: String,
        modification_notice: String,
    },
    PermissiveOpenSource {
        spdx_id: String,
        license_url: String,
    },
    ProprietaryCustomer {
        tenant_scope: String,
    },
    NonCommercialRestricted {
        spdx_id: String,
        restriction_reason: String,
    },
}

impl OwnedLicensePolicy {
    #[inline]
    #[must_use]
    pub fn as_borrowed(&self) -> LicensePolicy<'_> {
        match self {
            Self::PublicDomainCc0 { license_url } => LicensePolicy::PublicDomainCc0 { license_url },
            Self::AttributionCcBy4 {
                license_url,
                citation,
                modification_notice,
            } => LicensePolicy::AttributionCcBy4 {
                license_url,
                citation,
                modification_notice,
            },
            Self::PermissiveOpenSource {
                spdx_id,
                license_url,
            } => LicensePolicy::PermissiveOpenSource {
                spdx_id,
                license_url,
            },
            Self::ProprietaryCustomer { tenant_scope } => {
                LicensePolicy::ProprietaryCustomer { tenant_scope }
            }
            Self::NonCommercialRestricted {
                spdx_id,
                restriction_reason,
            } => LicensePolicy::NonCommercialRestricted {
                spdx_id,
                restriction_reason,
            },
        }
    }
}

// ============================================================================
// 3. Multi-File Input Lineage Topology Sum Type
// ============================================================================

/// Distinguishes 2-file paired ingestion formats (`Fasta + cluster.tsv` vs `MMseqs2 .ffdata + .ffindex`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PairedInputKind {
    FastaAndClusterTsv = 1,
    FfdataAndFfindex = 2,
}

/// Borrowed descriptor for a single input file artifact (`byte_len` is `NonZeroU64`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct InputArtifact<'a> {
    pub file_name: &'a str,
    pub byte_len: NonZeroU64,
    pub sha256: Option<Sha256Digest>,
}

/// Owned counterpart of [`InputArtifact`] for builders and serialization.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OwnedInputArtifact {
    pub file_name: String,
    pub byte_len: NonZeroU64,
    pub sha256: Option<Sha256Digest>,
}

impl OwnedInputArtifact {
    #[must_use]
    pub fn new(file_name: impl Into<String>, byte_len: u64, sha256: Option<Sha256Digest>) -> Self {
        let nz = NonZeroU64::new(byte_len.max(1)).unwrap_or(NonZeroU64::MIN);
        Self {
            file_name: file_name.into(),
            byte_len: nz,
            sha256,
        }
    }

    #[inline]
    #[must_use]
    pub fn as_borrowed(&self) -> InputArtifact<'_> {
        InputArtifact {
            file_name: &self.file_name,
            byte_len: self.byte_len,
            sha256: self.sha256,
        }
    }
}

/// Closed borrowed sum type modeling how raw input files fed the vault ingestion pipeline.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum InputLineageTopology<'a> {
    /// Single monolithic input stream (`.sto[.gz]`, `.a3m[.gz]`, `.a3m.tar.gz`, single `.tsv[.gz]`).
    SingleStream(InputArtifact<'a>),
    /// Two-file paired input (`Fasta + cluster.tsv`, or `MMseqs2` `.ffdata + .ffindex`).
    PairedFiles {
        kind: PairedInputKind,
        primary: InputArtifact<'a>,
        companion: InputArtifact<'a>,
    },
    /// Multi-file `ColabFold` TSV quartet (`uniref30_2302`, `colabfold_envdb_202108`).
    ColabFoldQuartet {
        seq_tsv: InputArtifact<'a>,
        header_tsv: InputArtifact<'a>,
        aln_tsv: InputArtifact<'a>,
        cluster_tsv: Option<InputArtifact<'a>>,
        parent_tarball: Option<InputArtifact<'a>>,
    },
    /// Directory or multi-tarball collection of 3D structures (`pdb100`, `afdb_rep`).
    StructureShards {
        file_count: NonZeroU32,
        total_bytes: NonZeroU64,
        merkle_root: Option<Sha256Digest>,
    },
}

/// Owned counterpart of [`InputLineageTopology`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "topology_kind", rename_all = "snake_case")]
pub enum OwnedInputLineageTopology {
    SingleStream(OwnedInputArtifact),
    PairedFiles {
        kind: PairedInputKind,
        primary: OwnedInputArtifact,
        companion: OwnedInputArtifact,
    },
    ColabFoldQuartet {
        seq_tsv: OwnedInputArtifact,
        header_tsv: OwnedInputArtifact,
        aln_tsv: OwnedInputArtifact,
        cluster_tsv: Option<OwnedInputArtifact>,
        parent_tarball: Option<OwnedInputArtifact>,
    },
    StructureShards {
        file_count: NonZeroU32,
        total_bytes: NonZeroU64,
        merkle_root: Option<Sha256Digest>,
    },
}

impl OwnedInputLineageTopology {
    #[must_use]
    pub fn as_borrowed(&self) -> InputLineageTopology<'_> {
        match self {
            Self::SingleStream(a) => InputLineageTopology::SingleStream(a.as_borrowed()),
            Self::PairedFiles {
                kind,
                primary,
                companion,
            } => InputLineageTopology::PairedFiles {
                kind: *kind,
                primary: primary.as_borrowed(),
                companion: companion.as_borrowed(),
            },
            Self::ColabFoldQuartet {
                seq_tsv,
                header_tsv,
                aln_tsv,
                cluster_tsv,
                parent_tarball,
            } => InputLineageTopology::ColabFoldQuartet {
                seq_tsv: seq_tsv.as_borrowed(),
                header_tsv: header_tsv.as_borrowed(),
                aln_tsv: aln_tsv.as_borrowed(),
                cluster_tsv: cluster_tsv.as_ref().map(OwnedInputArtifact::as_borrowed),
                parent_tarball: parent_tarball.as_ref().map(OwnedInputArtifact::as_borrowed),
            },
            Self::StructureShards {
                file_count,
                total_bytes,
                merkle_root,
            } => InputLineageTopology::StructureShards {
                file_count: *file_count,
                total_bytes: *total_bytes,
                merkle_root: *merkle_root,
            },
        }
    }

    #[must_use]
    pub fn file_count(&self) -> u32 {
        match self {
            Self::SingleStream(_) => 1,
            Self::PairedFiles { .. } => 2,
            Self::ColabFoldQuartet {
                cluster_tsv,
                parent_tarball,
                ..
            } => 3 + u32::from(cluster_tsv.is_some()) + u32::from(parent_tarball.is_some()),
            Self::StructureShards { file_count, .. } => file_count.get(),
        }
    }

    #[must_use]
    pub fn total_bytes(&self) -> u64 {
        match self {
            Self::SingleStream(a) => a.byte_len.get(),
            Self::PairedFiles {
                primary, companion, ..
            } => primary
                .byte_len
                .get()
                .saturating_add(companion.byte_len.get()),
            Self::ColabFoldQuartet {
                seq_tsv,
                header_tsv,
                aln_tsv,
                cluster_tsv,
                parent_tarball,
            } => seq_tsv
                .byte_len
                .get()
                .saturating_add(header_tsv.byte_len.get())
                .saturating_add(aln_tsv.byte_len.get())
                .saturating_add(cluster_tsv.as_ref().map_or(0, |a| a.byte_len.get()))
                .saturating_add(parent_tarball.as_ref().map_or(0, |a| a.byte_len.get())),
            Self::StructureShards { total_bytes, .. } => total_bytes.get(),
        }
    }

    #[must_use]
    pub fn artifacts(&self) -> Vec<OwnedInputArtifact> {
        match self {
            Self::SingleStream(a) => vec![a.clone()],
            Self::PairedFiles {
                primary, companion, ..
            } => vec![primary.clone(), companion.clone()],
            Self::ColabFoldQuartet {
                seq_tsv,
                header_tsv,
                aln_tsv,
                cluster_tsv,
                parent_tarball,
            } => {
                let mut out = vec![seq_tsv.clone(), header_tsv.clone(), aln_tsv.clone()];
                if let Some(c) = cluster_tsv {
                    out.push(c.clone());
                }
                if let Some(p) = parent_tarball {
                    out.push(p.clone());
                }
                out
            }
            Self::StructureShards { .. } => Vec::new(),
        }
    }

    /// Computes a deterministic SHA-256 Merkle root across all artifacts in the topology.
    #[must_use]
    pub fn compute_merkle_root(&self) -> Option<Sha256Digest> {
        match self {
            Self::SingleStream(a) => a.sha256,
            Self::StructureShards { merkle_root, .. } => *merkle_root,
            Self::PairedFiles { .. } | Self::ColabFoldQuartet { .. } => {
                let list = self.artifacts();
                if list.iter().all(|a| a.sha256.is_none()) {
                    return None;
                }
                let mut hasher = Sha256Hasher::new();
                for art in &list {
                    hasher.update(art.file_name.as_bytes());
                    hasher.update(&art.byte_len.get().to_le_bytes());
                    if let Some(d) = art.sha256 {
                        hasher.update(&d.to_bytes());
                    } else {
                        hasher.update(&[0u8; 32]);
                    }
                }
                Some(hasher.finalize())
            }
        }
    }
}

// ============================================================================
// 4. Canonical Provenance Presets & Provenance Origin
// ============================================================================

/// Canonical upstream dataset presets with pre-populated URLs, licenses, and academic citations.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProvenancePreset {
    PfamA = 1,
    UniRef30 = 2,
    UniProtSwissProt = 3,
    ColabFoldEnvDb = 4,
    WwPdb = 5,
    AlphaFoldDbV4 = 6,
    Custom = 254,
}

impl ProvenancePreset {
    #[inline]
    #[must_use]
    pub const fn from_raw(val: u8) -> Option<Self> {
        match val {
            1 => Some(Self::PfamA),
            2 => Some(Self::UniRef30),
            3 => Some(Self::UniProtSwissProt),
            4 => Some(Self::ColabFoldEnvDb),
            5 => Some(Self::WwPdb),
            6 => Some(Self::AlphaFoldDbV4),
            254 => Some(Self::Custom),
            _ => None,
        }
    }

    #[must_use]
    pub fn parse_cli(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "pfam" | "pfam-a" | "pfam_a" => Some(Self::PfamA),
            "uniref30" | "uniref" => Some(Self::UniRef30),
            "swissprot" | "uniprot-swissprot" | "uniprot" => Some(Self::UniProtSwissProt),
            "colabfold-envdb" | "colabfold_envdb" | "envdb" | "mgnify" => {
                Some(Self::ColabFoldEnvDb)
            }
            "pdb" | "wwpdb" | "pdb100" | "pdb70" | "pdb-cc0" => Some(Self::WwPdb),
            "afdb" | "afdb-v4" | "alphafold" | "afdb-cc-by-4.0" => Some(Self::AlphaFoldDbV4),
            "custom" => Some(Self::Custom),
            _ => None,
        }
    }

    /// Infers a `(ProvenancePreset, default_release_version)` from a vault filename or path stem.
    #[must_use]
    pub fn infer_from_filename(file_name: &str) -> Option<(Self, &'static str)> {
        let lower = file_name.to_ascii_lowercase();
        if lower.contains("pfam") {
            Some((Self::PfamA, "37.0"))
        } else if lower.contains("uniref30_2302") {
            Some((Self::UniRef30, "2023_02"))
        } else if lower.contains("uniref") {
            Some((Self::UniRef30, "latest"))
        } else if lower.contains("swissprot") {
            Some((Self::UniProtSwissProt, "latest"))
        } else if lower.contains("colabfold_envdb_202108") || lower.contains("envdb") {
            Some((Self::ColabFoldEnvDb, "2021_08"))
        } else if lower.contains("afdb") || lower.contains("alphafold") {
            Some((Self::AlphaFoldDbV4, "v4"))
        } else if lower.contains("pdb100") || lower.contains("pdb70") || lower.starts_with("pdb") {
            Some((Self::WwPdb, "pdb100"))
        } else {
            None
        }
    }

    #[inline]
    #[must_use]
    pub const fn default_source_name(self) -> &'static str {
        match self {
            Self::PfamA => "Pfam-A / InterPro (EMBL-EBI)",
            Self::UniRef30 => "UniRef30 / UniProt Reference Clusters",
            Self::UniProtSwissProt => "UniProtKB/Swiss-Prot",
            Self::ColabFoldEnvDb => "ColabFold EnvDB (BFD / MGnify / SMAG / MetaEuk)",
            Self::WwPdb => "Worldwide Protein Data Bank (wwPDB)",
            Self::AlphaFoldDbV4 => {
                "AlphaFold Protein Structure Database (EMBL-EBI / Google DeepMind)"
            }
            Self::Custom => "Custom Biological Vault",
        }
    }

    #[inline]
    #[must_use]
    pub const fn default_source_url(self) -> &'static str {
        match self {
            Self::PfamA => "https://www.ebi.ac.uk/interpro/",
            Self::UniRef30 | Self::UniProtSwissProt => "https://www.uniprot.org/",
            Self::ColabFoldEnvDb => "https://colabfold.mmseqs.com/",
            Self::WwPdb => "https://www.wwpdb.org/",
            Self::AlphaFoldDbV4 => "https://alphafold.ebi.ac.uk/",
            Self::Custom => "",
        }
    }

    #[must_use]
    pub fn default_license_policy(self) -> OwnedLicensePolicy {
        match self {
            Self::PfamA | Self::WwPdb => OwnedLicensePolicy::PublicDomainCc0 {
                license_url: "https://creativecommons.org/publicdomain/zero/1.0/".to_owned(),
            },
            Self::UniRef30 | Self::UniProtSwissProt => OwnedLicensePolicy::AttributionCcBy4 {
                license_url: "https://creativecommons.org/licenses/by/4.0/".to_owned(),
                citation: "The UniProt Consortium (2023) Nucleic Acids Res. 51(D1):D523-D531"
                    .to_owned(),
                modification_notice:
                    "Sequences clustered and rANS-delta encoded into .pvault format by pvault."
                        .to_owned(),
            },
            Self::ColabFoldEnvDb => OwnedLicensePolicy::AttributionCcBy4 {
                license_url: "https://creativecommons.org/licenses/by/4.0/".to_owned(),
                citation: "Mirdita et al. (2022) Nature Methods 19:679-682; Mitchell et al. (2020) NAR"
                    .to_owned(),
                modification_notice:
                    "Metagenomic clusters indexed and rANS-delta encoded into .pvault format by pvault."
                        .to_owned(),
            },
            Self::AlphaFoldDbV4 => OwnedLicensePolicy::AttributionCcBy4 {
                license_url: "https://creativecommons.org/licenses/by/4.0/".to_owned(),
                citation:
                    "Jumper et al. (2021) Nature 596:583-589; Varadi et al. (2024) NAR 52:D368-D375"
                        .to_owned(),
                modification_notice:
                    "3D coordinates quantized into .p3d NeRF torsion format (<=0.10 A RMSD) and State3Di alphabet by pvault."
                        .to_owned(),
            },
            Self::Custom => OwnedLicensePolicy::ProprietaryCustomer {
                tenant_scope: "local".to_owned(),
            },
        }
    }
}

/// Identifies that a vault's provenance was read from an embedded Section 0 `RawProvenanceBlock`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProvenanceOrigin {
    /// Verified `RawProvenanceBlock` (`magic == *b"PVPROV01"`) embedded in Section 0 at ingest.
    #[default]
    EmbeddedSection0,
}

impl ProvenanceOrigin {
    #[inline]
    #[must_use]
    pub const fn to_raw_tag(self) -> u8 {
        match self {
            Self::EmbeddedSection0 => 1,
        }
    }

    #[inline]
    #[must_use]
    pub const fn from_raw_tag(tag: u8) -> Option<Self> {
        match tag {
            0..=2 => Some(Self::EmbeddedSection0),
            _ => None,
        }
    }
}

/// Complete owned dataset provenance descriptor for `.pvault` and `.p3d` containers.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DatasetProvenance {
    pub origin: ProvenanceOrigin,
    pub preset: ProvenancePreset,
    pub source_name: String,
    pub release_version: String,
    pub source_url: String,
    pub license_policy: OwnedLicensePolicy,
    pub ingested_at_unix_secs: u64,
    pub topology: Option<OwnedInputLineageTopology>,
    pub merkle_root_sha256: Option<Sha256Digest>,
    pub biological_content_digest: Option<BiologicalContentDigest>,
}

impl Default for DatasetProvenance {
    fn default() -> Self {
        Self::from_preset(ProvenancePreset::Custom, "1.0")
    }
}

impl DatasetProvenance {
    /// Builds a `DatasetProvenance` from a canonical [`ProvenancePreset`] and release tag.
    #[must_use]
    pub fn from_preset(preset: ProvenancePreset, release_version: impl Into<String>) -> Self {
        Self {
            origin: ProvenanceOrigin::EmbeddedSection0,
            preset,
            source_name: preset.default_source_name().to_owned(),
            release_version: release_version.into(),
            source_url: preset.default_source_url().to_owned(),
            license_policy: preset.default_license_policy(),
            ingested_at_unix_secs: 0,
            topology: None,
            merkle_root_sha256: None,
            biological_content_digest: None,
        }
    }

    /// Formats a single-line `# pvault-provenance: ...` header comment for `.a3m` / `.fasta` exports.
    #[must_use]
    pub fn format_export_comment_line(&self) -> String {
        let pol = self.license_policy.as_borrowed();
        let bio_hex = self
            .biological_content_digest
            .map_or_else(|| "unstamped".to_owned(), BiologicalContentDigest::to_hex);
        if pol.citation().is_empty() {
            format!(
                "# pvault-provenance: source=\"{}\" release=\"{}\" url=\"{}\" license=\"{}\" ({}) bio_sha256={}",
                self.source_name,
                self.release_version,
                self.source_url,
                pol.spdx_id(),
                pol.license_url(),
                bio_hex
            )
        } else {
            format!(
                "# pvault-provenance: source=\"{}\" release=\"{}\" url=\"{}\" license=\"{}\" ({}) citation=\"{}\" notice=\"{}\" bio_sha256={}",
                self.source_name,
                self.release_version,
                self.source_url,
                pol.spdx_id(),
                pol.license_url(),
                pol.citation(),
                pol.modification_notice(),
                bio_hex
            )
        }
    }
}

// ============================================================================
// 5. Section 0 Fixed 1,024-Byte `RawProvenanceBlock` & Zero-Copy `ProvenanceView<'a>`
// ============================================================================

/// 4-byte inline string span `(offset, len)` indexing `RawProvenanceBlock::string_arena`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawStringSpan {
    pub offset: u16,
    pub len: u16,
}

/// 48-byte fixed POD descriptor for one input file artifact inside `RawProvenanceBlock`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawArtifactSlot {
    pub byte_len: u64,
    pub sha256: [u8; 32],
    pub name_offset: u16,
    pub name_len: u16,
    pub role_tag: u8,
    pub pad: [u8; 3],
}

const _: () = assert!(core::mem::size_of::<RawArtifactSlot>() == 48);

/// Fixed `1,024`-byte (`16` cache lines) provenance descriptor stored at offset `31,744..32,768`
/// of Section 0 in both `.pvault` and `.p3d` containers.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawProvenanceBlock {
    pub magic: [u8; 8],
    pub version: u8,
    pub preset_tag: u8,
    pub license_kind: u8,
    pub topology_tag: u8,
    pub block_crc32c: u32,
    pub ingested_at_unix_secs: u64,
    pub input_file_count: u32,
    pub artifact_slot_count: u8,
    pub origin_tag: u8,
    pub header_pad: [u8; 2],
    pub input_total_bytes: u64,
    pub merkle_root_sha256: [u8; 32],
    pub biological_content_digest: [u8; 32],
    pub source_name_span: RawStringSpan,
    pub release_version_span: RawStringSpan,
    pub source_url_span: RawStringSpan,
    pub license_url_span: RawStringSpan,
    pub spdx_or_scope_span: RawStringSpan,
    pub citation_span: RawStringSpan,
    pub modification_or_reason_span: RawStringSpan,
    pub spans_pad: u32,
    pub artifacts: [RawArtifactSlot; MAX_PROVENANCE_ARTIFACTS],
    pub string_arena: [u8; PROVENANCE_STRING_ARENA_BYTES],
}

const _: () = {
    assert!(core::mem::size_of::<RawProvenanceBlock>() == PROVENANCE_BLOCK_BYTES);
    assert!(core::mem::align_of::<RawProvenanceBlock>() <= 64);
};

impl Default for RawProvenanceBlock {
    fn default() -> Self {
        bytemuck::Zeroable::zeroed()
    }
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum RawTopologyTag {
    SingleStream = 1,
    PairedFastaClusterTsv = 2,
    PairedFfdataFfindex = 3,
    ColabFoldQuartet = 4,
    StructureShards = 5,
}

fn alloc_arena_str(
    s: &str,
    arena: &mut [u8; PROVENANCE_STRING_ARENA_BYTES],
    cursor: &mut usize,
) -> RawStringSpan {
    let bytes = s.as_bytes();
    let avail = PROVENANCE_STRING_ARENA_BYTES.saturating_sub(*cursor);
    let mut take = bytes.len().min(avail);
    while take > 0 && std::str::from_utf8(&bytes[..take]).is_err() {
        take -= 1;
    }
    if take == 0 {
        return RawStringSpan { offset: 0, len: 0 };
    }
    let start = *cursor;
    arena[start..start + take].copy_from_slice(&bytes[..take]);
    *cursor += take;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "PROVENANCE_STRING_ARENA_BYTES is 648 (<= u16::MAX)"
    )]
    RawStringSpan {
        offset: start as u16,
        len: take as u16,
    }
}

fn push_artifact_slot(
    block: &mut RawProvenanceBlock,
    cursor: &mut usize,
    idx: usize,
    role: u8,
    art: &OwnedInputArtifact,
) {
    if idx >= MAX_PROVENANCE_ARTIFACTS {
        return;
    }
    let span = alloc_arena_str(&art.file_name, &mut block.string_arena, cursor);
    block.artifacts[idx] = RawArtifactSlot {
        byte_len: art.byte_len.get(),
        sha256: art.sha256.map_or([0u8; 32], Sha256Digest::to_bytes),
        name_offset: span.offset,
        name_len: span.len,
        role_tag: role,
        pad: [0; 3],
    };
}

impl RawProvenanceBlock {
    /// Returns `true` if the Section 0 provenance region is all-zero (`Unstamped`).
    #[inline]
    #[must_use]
    pub fn is_unstamped(&self) -> bool {
        self.magic == [0u8; 8]
    }

    /// Computes the hardware CRC32C of `self` with `block_crc32c` zeroed.
    #[must_use]
    pub fn compute_crc32c(&self) -> u32 {
        let mut copy = *self;
        copy.block_crc32c = 0;
        crc32c::crc32c(bytemuck::bytes_of(&copy))
    }

    fn encode_topology(&mut self, topo: &OwnedInputLineageTopology, cursor: &mut usize) {
        self.input_file_count = topo.file_count();
        self.input_total_bytes = topo.total_bytes();
        match topo {
            OwnedInputLineageTopology::SingleStream(a) => {
                self.topology_tag = RawTopologyTag::SingleStream as u8;
                self.artifact_slot_count = 1;
                push_artifact_slot(self, cursor, 0, 1, a);
            }
            OwnedInputLineageTopology::PairedFiles {
                kind,
                primary,
                companion,
            } => {
                self.topology_tag = match kind {
                    PairedInputKind::FastaAndClusterTsv => {
                        RawTopologyTag::PairedFastaClusterTsv as u8
                    }
                    PairedInputKind::FfdataAndFfindex => RawTopologyTag::PairedFfdataFfindex as u8,
                };
                self.artifact_slot_count = 2;
                push_artifact_slot(self, cursor, 0, 1, primary);
                push_artifact_slot(self, cursor, 1, 2, companion);
            }
            OwnedInputLineageTopology::ColabFoldQuartet {
                seq_tsv,
                header_tsv,
                aln_tsv,
                cluster_tsv,
                parent_tarball,
            } => {
                self.topology_tag = RawTopologyTag::ColabFoldQuartet as u8;
                push_artifact_slot(self, cursor, 0, 1, seq_tsv);
                push_artifact_slot(self, cursor, 1, 2, header_tsv);
                push_artifact_slot(self, cursor, 2, 3, aln_tsv);
                let mut count = 3u8;
                if let Some(c) = cluster_tsv {
                    push_artifact_slot(self, cursor, usize::from(count), 4, c);
                    count += 1;
                }
                if let Some(p) = parent_tarball {
                    push_artifact_slot(self, cursor, usize::from(count), 5, p);
                    count += 1;
                }
                self.artifact_slot_count = count;
            }
            OwnedInputLineageTopology::StructureShards { .. } => {
                self.topology_tag = RawTopologyTag::StructureShards as u8;
                self.artifact_slot_count = 0;
            }
        }
    }

    /// Encodes a domain [`DatasetProvenance`] into a self-checksummed `1,024`-byte `RawProvenanceBlock`.
    pub fn encode(prov: &DatasetProvenance) -> anyhow::Result<Self> {
        let pol = prov.license_policy.as_borrowed();
        let mut block = Self {
            magic: PROVENANCE_MAGIC,
            version: PROVENANCE_VERSION,
            preset_tag: prov.preset as u8,
            license_kind: pol.kind() as u8,
            ingested_at_unix_secs: prov.ingested_at_unix_secs,
            origin_tag: prov.origin.to_raw_tag(),
            ..Self::default()
        };

        let mut cursor = 0usize;
        block.source_name_span =
            alloc_arena_str(&prov.source_name, &mut block.string_arena, &mut cursor);
        block.release_version_span =
            alloc_arena_str(&prov.release_version, &mut block.string_arena, &mut cursor);
        block.source_url_span =
            alloc_arena_str(&prov.source_url, &mut block.string_arena, &mut cursor);
        block.license_url_span =
            alloc_arena_str(pol.license_url(), &mut block.string_arena, &mut cursor);

        let spdx_or_scope = match pol {
            LicensePolicy::ProprietaryCustomer { tenant_scope } => tenant_scope,
            _ => pol.spdx_id(),
        };
        block.spdx_or_scope_span =
            alloc_arena_str(spdx_or_scope, &mut block.string_arena, &mut cursor);
        block.citation_span = alloc_arena_str(pol.citation(), &mut block.string_arena, &mut cursor);
        block.modification_or_reason_span = alloc_arena_str(
            pol.modification_notice(),
            &mut block.string_arena,
            &mut cursor,
        );

        let merkle = prov.merkle_root_sha256.or_else(|| {
            prov.topology
                .as_ref()
                .and_then(OwnedInputLineageTopology::compute_merkle_root)
        });
        if let Some(m) = merkle {
            block.merkle_root_sha256 = m.to_bytes();
        }
        if let Some(ref topo) = prov.topology {
            block.encode_topology(topo, &mut cursor);
        }
        if let Some(bio) = prov.biological_content_digest {
            block.biological_content_digest = bio.to_bytes();
        }

        block.block_crc32c = block.compute_crc32c();
        Ok(block)
    }
}

/// Zero-copy borrowed view over a validated Section 0 [`RawProvenanceBlock`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ProvenanceView<'a> {
    pub origin: ProvenanceOrigin,
    pub preset: ProvenancePreset,
    pub source_name: &'a str,
    pub release_version: &'a str,
    pub source_url: &'a str,
    pub license_policy: LicensePolicy<'a>,
    pub ingested_at_unix_secs: u64,
    pub topology: Option<InputLineageTopology<'a>>,
    pub merkle_root_sha256: Option<Sha256Digest>,
    pub biological_content_digest: Option<BiologicalContentDigest>,
}

impl<'a> ProvenanceView<'a> {
    fn slice_span(arena: &'a [u8], span: RawStringSpan, field: &str) -> anyhow::Result<&'a str> {
        let start = usize::from(span.offset);
        let end = start
            .checked_add(usize::from(span.len))
            .ok_or_else(|| anyhow::anyhow!("Provenance string span overflow in {field}"))?;
        let bytes = arena.get(start..end).ok_or_else(|| {
            anyhow::anyhow!("Provenance string span out of bounds in {field} ({start}..{end})")
        })?;
        std::str::from_utf8(bytes)
            .map_err(|e| anyhow::anyhow!("Invalid UTF-8 in provenance {field}: {e}"))
    }

    fn decode_artifact(
        arena: &'a [u8],
        slot: &RawArtifactSlot,
    ) -> anyhow::Result<InputArtifact<'a>> {
        let file_name = Self::slice_span(
            arena,
            RawStringSpan {
                offset: slot.name_offset,
                len: slot.name_len,
            },
            "artifact.file_name",
        )?;
        let byte_len = NonZeroU64::new(slot.byte_len.max(1)).unwrap_or(NonZeroU64::MIN);
        let sha256 = Sha256Digest::from_raw_bytes(slot.sha256);
        Ok(InputArtifact {
            file_name,
            byte_len,
            sha256,
        })
    }

    fn decode_topology(
        block: &'a RawProvenanceBlock,
        merkle_root_sha256: Option<Sha256Digest>,
    ) -> anyhow::Result<Option<InputLineageTopology<'a>>> {
        let arena = &block.string_arena[..];
        match block.topology_tag {
            0 => Ok(None),
            1 => Ok(Some(InputLineageTopology::SingleStream(
                Self::decode_artifact(arena, &block.artifacts[0])?,
            ))),
            2 | 3 => {
                let kind = if block.topology_tag == 2 {
                    PairedInputKind::FastaAndClusterTsv
                } else {
                    PairedInputKind::FfdataAndFfindex
                };
                Ok(Some(InputLineageTopology::PairedFiles {
                    kind,
                    primary: Self::decode_artifact(arena, &block.artifacts[0])?,
                    companion: Self::decode_artifact(arena, &block.artifacts[1])?,
                }))
            }
            4 => {
                let seq_tsv = Self::decode_artifact(arena, &block.artifacts[0])?;
                let header_tsv = Self::decode_artifact(arena, &block.artifacts[1])?;
                let aln_tsv = Self::decode_artifact(arena, &block.artifacts[2])?;
                let mut cluster_tsv = None;
                let mut parent_tarball = None;
                let slot_cnt = usize::from(block.artifact_slot_count).min(MAX_PROVENANCE_ARTIFACTS);
                for slot in &block.artifacts[3..slot_cnt] {
                    if slot.role_tag == 4 {
                        cluster_tsv = Some(Self::decode_artifact(arena, slot)?);
                    } else if slot.role_tag == 5 {
                        parent_tarball = Some(Self::decode_artifact(arena, slot)?);
                    }
                }
                Ok(Some(InputLineageTopology::ColabFoldQuartet {
                    seq_tsv,
                    header_tsv,
                    aln_tsv,
                    cluster_tsv,
                    parent_tarball,
                }))
            }
            5 => {
                let file_count =
                    NonZeroU32::new(block.input_file_count.max(1)).unwrap_or(NonZeroU32::MIN);
                let total_bytes =
                    NonZeroU64::new(block.input_total_bytes.max(1)).unwrap_or(NonZeroU64::MIN);
                Ok(Some(InputLineageTopology::StructureShards {
                    file_count,
                    total_bytes,
                    merkle_root: merkle_root_sha256,
                }))
            }
            other => anyhow::bail!("Invalid InputLineageTopology tag {other}"),
        }
    }

    /// Validates magic, version, CRC32C, and UTF-8 string spans on a Section 0 `RawProvenanceBlock`.
    /// Returns `Ok(None)` when the block is unstamped (`magic == [0u8; 8]`).
    pub fn parse_and_validate(block: &'a RawProvenanceBlock) -> anyhow::Result<Option<Self>> {
        if block.is_unstamped() {
            return Ok(None);
        }
        if block.magic != PROVENANCE_MAGIC {
            anyhow::bail!(
                "Invalid Section 0 RawProvenanceBlock magic: expected {:?}, got {:?}",
                PROVENANCE_MAGIC,
                block.magic
            );
        }
        if block.version != PROVENANCE_VERSION {
            anyhow::bail!(
                "Unsupported Section 0 RawProvenanceBlock version: {}",
                block.version
            );
        }
        let expected_crc = block.compute_crc32c();
        if block.block_crc32c != expected_crc {
            anyhow::bail!(
                "Section 0 RawProvenanceBlock CRC32C mismatch: expected 0x{expected_crc:08x}, got 0x{:08x}",
                block.block_crc32c
            );
        }

        let origin = ProvenanceOrigin::from_raw_tag(block.origin_tag)
            .ok_or_else(|| anyhow::anyhow!("Invalid ProvenanceOrigin tag {}", block.origin_tag))?;
        let preset = ProvenancePreset::from_raw(block.preset_tag)
            .ok_or_else(|| anyhow::anyhow!("Invalid ProvenancePreset tag {}", block.preset_tag))?;
        let license_kind = LicenseKind::from_raw(block.license_kind).ok_or_else(|| {
            anyhow::anyhow!("Invalid LicenseKind discriminant {}", block.license_kind)
        })?;

        let arena = &block.string_arena[..];
        let source_name = Self::slice_span(arena, block.source_name_span, "source_name")?;
        let release_version =
            Self::slice_span(arena, block.release_version_span, "release_version")?;
        let source_url = Self::slice_span(arena, block.source_url_span, "source_url")?;
        let license_url = Self::slice_span(arena, block.license_url_span, "license_url")?;
        let spdx_or_scope = Self::slice_span(arena, block.spdx_or_scope_span, "spdx_or_scope")?;
        let citation = Self::slice_span(arena, block.citation_span, "citation")?;
        let modification_or_reason = Self::slice_span(
            arena,
            block.modification_or_reason_span,
            "modification_or_reason",
        )?;

        let license_policy = match license_kind {
            LicenseKind::Cc0PublicDomain => LicensePolicy::PublicDomainCc0 { license_url },
            LicenseKind::CcBy4Attribution => LicensePolicy::AttributionCcBy4 {
                license_url,
                citation,
                modification_notice: modification_or_reason,
            },
            LicenseKind::PermissiveOpenSource => LicensePolicy::PermissiveOpenSource {
                spdx_id: spdx_or_scope,
                license_url,
            },
            LicenseKind::ProprietaryCustomer => LicensePolicy::ProprietaryCustomer {
                tenant_scope: spdx_or_scope,
            },
            LicenseKind::NonCommercialRestricted => LicensePolicy::NonCommercialRestricted {
                spdx_id: spdx_or_scope,
                restriction_reason: modification_or_reason,
            },
        };

        let merkle_root_sha256 = Sha256Digest::from_raw_bytes(block.merkle_root_sha256);
        let biological_content_digest =
            BiologicalContentDigest::from_raw_bytes(block.biological_content_digest);
        let topology = Self::decode_topology(block, merkle_root_sha256)?;

        Ok(Some(Self {
            origin,
            preset,
            source_name,
            release_version,
            source_url,
            license_policy,
            ingested_at_unix_secs: block.ingested_at_unix_secs,
            topology,
            merkle_root_sha256,
            biological_content_digest,
        }))
    }

    /// Converts this borrowed zero-copy view into an owned [`DatasetProvenance`].
    #[must_use]
    pub fn to_owned_provenance(self) -> DatasetProvenance {
        let to_owned_art = |a: InputArtifact<'a>| OwnedInputArtifact {
            file_name: a.file_name.to_owned(),
            byte_len: a.byte_len,
            sha256: a.sha256,
        };
        let topology = self.topology.map(|t| match t {
            InputLineageTopology::SingleStream(a) => {
                OwnedInputLineageTopology::SingleStream(to_owned_art(a))
            }
            InputLineageTopology::PairedFiles {
                kind,
                primary,
                companion,
            } => OwnedInputLineageTopology::PairedFiles {
                kind,
                primary: to_owned_art(primary),
                companion: to_owned_art(companion),
            },
            InputLineageTopology::ColabFoldQuartet {
                seq_tsv,
                header_tsv,
                aln_tsv,
                cluster_tsv,
                parent_tarball,
            } => OwnedInputLineageTopology::ColabFoldQuartet {
                seq_tsv: to_owned_art(seq_tsv),
                header_tsv: to_owned_art(header_tsv),
                aln_tsv: to_owned_art(aln_tsv),
                cluster_tsv: cluster_tsv.map(to_owned_art),
                parent_tarball: parent_tarball.map(to_owned_art),
            },
            InputLineageTopology::StructureShards {
                file_count,
                total_bytes,
                merkle_root,
            } => OwnedInputLineageTopology::StructureShards {
                file_count,
                total_bytes,
                merkle_root,
            },
        });

        DatasetProvenance {
            origin: self.origin,
            preset: self.preset,
            source_name: self.source_name.to_owned(),
            release_version: self.release_version.to_owned(),
            source_url: self.source_url.to_owned(),
            license_policy: self.license_policy.to_owned_policy(),
            ingested_at_unix_secs: self.ingested_at_unix_secs,
            topology,
            merkle_root_sha256: self.merkle_root_sha256,
            biological_content_digest: self.biological_content_digest,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Residue;

    #[test]
    fn raw_provenance_block_roundtrips_colabfold_quartet_zero_copy() {
        let mut prov = DatasetProvenance::from_preset(ProvenancePreset::UniRef30, "2023_02");
        prov.ingested_at_unix_secs = 1_729_660_000;
        let seq_sha = Sha256Hasher::digest(b"seq_tsv_payload");
        let hdr_sha = Sha256Hasher::digest(b"hdr_tsv_payload");
        let aln_sha = Sha256Hasher::digest(b"aln_tsv_payload");
        let tar_sha = Sha256Hasher::digest(b"uniref30_2302.tar.gz");

        let topo = OwnedInputLineageTopology::ColabFoldQuartet {
            seq_tsv: OwnedInputArtifact::new("uniref30_2302_seq.tsv.gz", 12_345_678, Some(seq_sha)),
            header_tsv: OwnedInputArtifact::new("uniref30_2302_h.tsv.gz", 4_567_890, Some(hdr_sha)),
            aln_tsv: OwnedInputArtifact::new("uniref30_2302_aln.tsv.gz", 23_456_789, Some(aln_sha)),
            cluster_tsv: None,
            parent_tarball: Some(OwnedInputArtifact::new(
                "uniref30_2302.tar.gz",
                49_000_000_000,
                Some(tar_sha),
            )),
        };
        prov.merkle_root_sha256 = topo.compute_merkle_root();
        prov.topology = Some(topo);

        let mut acc = BiologicalContentAccumulator::new();
        acc.record_sequence(
            SeqHash64::compute(&[Residue::A, Residue::C, Residue::D]),
            TaxId::new(9606),
            "UniRef100_P12345",
            3,
        );
        prov.biological_content_digest = acc.finalize();

        let raw = RawProvenanceBlock::encode(&prov).unwrap();
        let view = ProvenanceView::parse_and_validate(&raw).unwrap().unwrap();
        assert_eq!(view.preset, ProvenancePreset::UniRef30);
        assert_eq!(view.release_version, "2023_02");
        assert_eq!(view.license_policy.spdx_id(), "CC-BY-4.0");
        assert_eq!(view.to_owned_provenance(), prov);
    }

    #[test]
    fn biological_content_accumulator_is_order_independent() {
        let h1 = SeqHash64::compute(&[Residue::M, Residue::A]);
        let h2 = SeqHash64::compute(&[Residue::W, Residue::F, Residue::Y]);

        let mut a = BiologicalContentAccumulator::new();
        a.record_sequence(h1, TaxId::new(9606), "P00001", 2);
        a.record_sequence(h2, TaxId::new(562), "P00002", 3);

        let mut b = BiologicalContentAccumulator::new();
        b.record_sequence(h2, TaxId::new(562), "P00002", 3);
        b.record_sequence(h1, TaxId::new(9606), "P00001", 2);

        assert_eq!(a.finalize(), b.finalize());
    }

    #[test]
    fn corrupted_provenance_block_fails_crc32c_validation() {
        let prov = DatasetProvenance::from_preset(ProvenancePreset::PfamA, "37.0");
        let mut raw = RawProvenanceBlock::encode(&prov).unwrap();
        raw.string_arena[0] ^= 0xFF;
        assert!(ProvenanceView::parse_and_validate(&raw).is_err());
    }
}
