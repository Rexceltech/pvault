//! Section 4: Zero-Copy Flat Metadata, Front-Coded Accession Index & `RoaringBitmap` Engine (`pvault_storage::metadata`).
//!
//! Decomposed into focused domain submodules:
//! - [`accession`]: Lossless `<STEM>[_<SPECIES>][/<START>-<END>]` decomposition and 128-entry front-coding.
//! - [`io`]: Unified 64-bit (`V2Csr64`) binary `std::io::Write` and byte-slice reader primitives.
//! - [`merge`]: Generic `ExternalKWayMerger<T>` and 16-bit radix + 64-bit word multi-key quicksort.
//! - [`page_builder`]: Co-located `"{accession}\t{normalized_description}\n"` 128-sequence page spooler with parallel compression.
//! - [`facet_builder`]: External-merge `TaxId` and `FamilyId` bitmap & `TaxId -> OrganismName` CSR builders.
//! - [`builder`]: Bounded-memory ($O(1)$ per-sequence and per-cluster RAM) `StreamingMetadataBuilder`.
//! - [`index`]: Read-only `MetadataIndex` query engine with $O(\log(N/128))$ bucket search, $O(1)$ page-co-located header lookup, and zero-allocation CSR string views.

pub mod accession;
pub mod builder;
pub mod csr;
pub mod facet_builder;
pub mod index;
pub mod io;
pub mod merge;
pub mod page_builder;
pub mod page_slot_codec;
pub mod uniprot_ref;

pub use crate::spool::CrcFileWriter;
pub use builder::{
    ExternalRunBudget, MonotonicRunBitmap, StreamingMetadataBuilder, insert_range_non_run,
};
pub use csr::{CsrStringSpool, ZeroCopyStringTable};
pub use index::{
    DecodedAccessionStemEntry, DescriptionScanTerm, MetadataIndex, MetadataMadviseSpans,
    RoaringKeyRange, SeqTaxRankCache, SortedStemJoinCursor, SpeciesNamespacePresence, TaxRankCount,
    TaxonSummaryEntry, TaxonomicSummary, UniProtPipePrefixPresence, UniRef100PrefixPresence,
};
pub use merge::{
    ExternalKWayMerger, ExternalRunItem, RadixBucket16, sort_accessions_radix_multikey,
};
pub use page_builder::{PreDecomposedHeaderInput, PreDecomposedMemberMeta};
use pvault_core::types::TaxId;
pub use uniprot_ref::{
    P3dChainTerminiInput, UniProtRefRecord, UniProtReferenceTable, enrich_borrowed_header,
    enrich_member_header_in_place, global_uniprot_reference, has_fragment_flag_in_description,
    is_afdb_multi_window_tile, resolve_p3d_chain_termini, resolve_sequence_termini,
    set_global_uniprot_reference,
};

use std::fs::File;

/// Number of sorted accessions packed into each front-coded bucket.
pub const ACC_BUCKET_SIZE: usize = 128;

/// Number of front-coded 128-accession buckets grouped into each superblock (`8,192` accessions,
/// `RM-65` Part 1).
pub const SUPERBLOCK_BUCKETS: usize = 64;

/// High-bit tag flag on the Section 4 `HeaderPageCodec` header byte indicating `V2Csr64`
/// (64-bit internal arena offsets + zero-copy CSR string tables).
pub const SECTION4_V2_CSR64_FLAG: u8 = 0x80;

/// Section 4 header flag (`1 << 9`, encoded in bit 2 of `fam_mode_byte`) indicating that
/// a 64-bit case-insensitive ASCII trigram Bloom filter array (`[u64; bucket_count]`) is
/// persisted immediately after `acc_bucket_fences` (`RM-99`, `INV-ACC-TRIGRAM-BLOOM`).
pub const META_FLAG_ACC_TRIGRAM_BLOOM: u16 = 1 << 9;

/// Section 4 header flag (`1 << 10`, encoded in bit 3 of `fam_mode_byte`) indicating that
/// a 256-bit dual-hash case-insensitive ASCII trigram Bloom filter array
/// (`[HeaderPageTrigramBloom256; header_page_count]`) is persisted immediately after
/// `page_arena` (`RM-100`, `INV-HEADER-PAGE-TRIGRAM-BLOOM`).
pub const META_FLAG_PAGE_TRIGRAM_BLOOM: u16 = 1 << 10;

/// Section 4 (`MetadataArena`) feature flag (`1 << 11` = `0x0800`): `tax_dir` is sorted by
/// `(dfs_rank(ncbi_tax_id), ncbi_tax_id)` and accompanied by `tax_dir_dfs_ranks: [u32; U]` (`RM-101`,
/// `INV-PVTAX-DFS-RANK-JOIN`).
pub const META_FLAG_DFS_RANK_ORDERED_TAX: u16 = 1 << 11;

/// Section 4 (`MetadataArena`) feature flag (`1 << 12` = `0x1000`): `tax_rank_to_species_id: [u32; U]`
/// is persisted after `tax_organism_names` for $O(1)$ species normalization (`RM-103`,
/// `INV-MULTIMER-SPECIES-LUT`).
pub const META_FLAG_TAX_SPECIES_LUT: u16 = 1 << 12;

/// Computes the single-bit 64-bit Bloom signature (`1u64 << (((u0 * 31 + u1) * 31 + u2) & 63)`)
/// for a 3-byte ASCII trigram `(b0, b1, b2)` using case-insensitive uppercase base-31 hashing
/// (`RM-99`, `INV-ACC-TRIGRAM-BLOOM`).
#[inline]
#[must_use]
pub const fn ascii_upper_trigram_bit(b0: u8, b1: u8, b2: u8) -> u64 {
    let u0 = b0.to_ascii_uppercase() as u64;
    let u1 = b1.to_ascii_uppercase() as u64;
    let u2 = b2.to_ascii_uppercase() as u64;
    let h = ((u0.wrapping_mul(31).wrapping_add(u1))
        .wrapping_mul(31)
        .wrapping_add(u2))
        & 63;
    1u64 << h
}

/// Accumulates the 64-bit case-insensitive ASCII trigram Bloom mask over all contiguous
/// 3-byte windows in `bytes` (`0` when `bytes.len() < 3`, `RM-99`, `INV-ACC-TRIGRAM-BLOOM`).
#[inline]
#[must_use]
pub fn ascii_upper_trigram_mask_64(bytes: &[u8]) -> u64 {
    if bytes.len() < 3 {
        return 0;
    }
    let mut mask = 0u64;
    for w in bytes.windows(3) {
        mask |= ascii_upper_trigram_bit(w[0], w[1], w[2]);
    }
    mask
}

/// 256-bit (`32 B = [u64; 4]`) dual-hash case-insensitive ASCII trigram Bloom signature
/// for a 128-sequence `HeaderPage` (`RM-100`, `INV-HEADER-PAGE-TRIGRAM-BLOOM`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, bytemuck::Pod, bytemuck::Zeroable)]
pub struct HeaderPageTrigramBloom256 {
    pub words: [u64; 4],
}

impl HeaderPageTrigramBloom256 {
    /// Empty 256-bit Bloom mask (`[0u64; 4]`).
    pub const ZERO: Self = Self { words: [0; 4] };

    /// Full 256-bit Bloom mask (`[u64::MAX; 4]`, fail-open sentinel).
    pub const ALL_ONES: Self = Self {
        words: [u64::MAX; 4],
    };

    /// Constructs a `HeaderPageTrigramBloom256` from four raw `u64` words.
    #[inline]
    #[must_use]
    pub const fn from_words(words: [u64; 4]) -> Self {
        Self { words }
    }

    /// Computes the 256-bit dual-hash case-insensitive ASCII trigram Bloom signature for `bytes`
    /// (`ZERO` when `bytes.len() < 3`).
    #[inline]
    #[must_use]
    pub fn from_ascii_bytes(bytes: &[u8]) -> Self {
        ascii_upper_trigram_mask_256(bytes)
    }

    /// Inserts all 3-byte uppercase ASCII trigrams from `bytes` into `self` using two independent
    /// multiplicative mixers (`h1 = ((u0 * 31 + u1) * 31 + u2) & 255` and
    /// `h2 = ((u0 * 131 + u1) * 131 + u2) & 255`).
    #[inline]
    pub fn insert_ascii_bytes(&mut self, bytes: &[u8]) {
        if bytes.len() < 3 {
            return;
        }
        for w in bytes.windows(3) {
            let u0 = u32::from(w[0].to_ascii_uppercase());
            let u1 = u32::from(w[1].to_ascii_uppercase());
            let u2 = u32::from(w[2].to_ascii_uppercase());
            let h1 = ((u0.wrapping_mul(31).wrapping_add(u1))
                .wrapping_mul(31)
                .wrapping_add(u2))
                & 255;
            let h2 = ((u0.wrapping_mul(131).wrapping_add(u1))
                .wrapping_mul(131)
                .wrapping_add(u2))
                & 255;
            self.words[(h1 >> 6) as usize] |= 1u64 << (h1 & 63);
            self.words[(h2 >> 6) as usize] |= 1u64 << (h2 & 63);
        }
    }

    /// Returns `true` if all 256 bits are zero.
    #[inline]
    #[must_use]
    pub const fn is_zero(&self) -> bool {
        (self.words[0] | self.words[1] | self.words[2] | self.words[3]) == 0
    }

    /// Bitwise `OR`s `other` into `self` in place.
    #[inline]
    pub const fn union_with(&mut self, other: Self) {
        self.words[0] |= other.words[0];
        self.words[1] |= other.words[1];
        self.words[2] |= other.words[2];
        self.words[3] |= other.words[3];
    }

    /// Bitwise `AND`s `other` into `self` in place.
    #[inline]
    pub const fn intersect_with(&mut self, other: Self) {
        self.words[0] &= other.words[0];
        self.words[1] &= other.words[1];
        self.words[2] &= other.words[2];
        self.words[3] &= other.words[3];
    }

    /// Returns `true` if every bit set in `mask` is also set in `self` (`(self & mask) == mask`).
    #[inline]
    #[must_use]
    pub const fn contains_mask(&self, mask: Self) -> bool {
        ((self.words[0] & mask.words[0]) == mask.words[0])
            && ((self.words[1] & mask.words[1]) == mask.words[1])
            && ((self.words[2] & mask.words[2]) == mask.words[2])
            && ((self.words[3] & mask.words[3]) == mask.words[3])
    }
}

/// Computes the 256-bit dual-hash case-insensitive ASCII trigram Bloom signature for `bytes`
/// (`HeaderPageTrigramBloom256::ZERO` when `bytes.len() < 3`, `RM-100`, `INV-HEADER-PAGE-TRIGRAM-BLOOM`).
#[inline]
#[must_use]
pub fn ascii_upper_trigram_mask_256(bytes: &[u8]) -> HeaderPageTrigramBloom256 {
    let mut bloom = HeaderPageTrigramBloom256::ZERO;
    bloom.insert_ascii_bytes(bytes);
    bloom
}

/// Big-endian 8-byte ASCII suffix fence packed into a native `u64` (`RM-65` Part 1).
///
/// Comparing two [`AsciiFenceKey64`] values with `<` / `>` / `Ord` performs a single-cycle
/// 64-bit integer comparison equivalent to `memcmp` on the 8-byte NUL-padded suffix after the
/// enclosing 64-bucket superblock's longest common prefix (`sb_lcp_lens`).
#[repr(transparent)]
#[derive(
    Copy,
    Clone,
    Debug,
    Default,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    bytemuck::Pod,
    bytemuck::Zeroable,
)]
pub struct AsciiFenceKey64(u64);

impl AsciiFenceKey64 {
    #[inline]
    #[must_use]
    pub const fn from_raw(raw: u64) -> Self {
        Self(raw)
    }

    #[inline]
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }

    #[inline]
    #[must_use]
    pub fn from_suffix(bytes: &[u8]) -> Self {
        let mut buf = [0u8; 8];
        let n = bytes.len().min(8);
        buf[..n].copy_from_slice(&bytes[..n]);
        Self(u64::from_be_bytes(buf))
    }

    /// Returns `(diff_byte_idx, self_byte_at_diff)` (`0..8`) for the first differing byte
    /// between `self` and `rhs`, or `None` if all 8 bytes are equal.
    #[inline]
    #[must_use]
    pub const fn first_diff_byte_and_lhs(self, rhs: Self) -> Option<(usize, u8)> {
        let xor = self.0 ^ rhs.0;
        if xor == 0 {
            return None;
        }
        let diff_idx = (xor.leading_zeros() / 8) as usize;
        let lhs_byte = ((self.0 >> ((7 - diff_idx) * 8)) & 0xFF) as u8;
        Some((diff_idx, lhs_byte))
    }
}

/// Shared prefix byte length (`0..=255`) across all 64 bucket slot-0 stems in a superblock (`RM-65` Part 1).
#[repr(transparent)]
#[derive(
    Copy,
    Clone,
    Debug,
    Default,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    bytemuck::Pod,
    bytemuck::Zeroable,
)]
pub struct LcpSkipLen(pub u8);

impl LcpSkipLen {
    #[inline]
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }
}

/// Strongly typed index of a 64-bucket superblock (`8,192` accessions) in Section 4 (`RM-65` Part 1).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SuperblockIdx(pub u32);

impl SuperblockIdx {
    #[inline]
    #[must_use]
    pub const fn from_bucket_idx(bucket_idx: usize) -> Self {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "bucket_idx / 64 fits in u32 for <= 2^32 sequences"
        )]
        Self((bucket_idx / SUPERBLOCK_BUCKETS) as u32)
    }

    #[inline]
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }

    #[inline]
    #[must_use]
    pub const fn first_bucket_idx(self) -> usize {
        (self.0 as usize) * SUPERBLOCK_BUCKETS
    }

    #[inline]
    #[must_use]
    pub fn bucket_range(self, total_buckets: usize) -> core::ops::Range<usize> {
        let start = self.first_bucket_idx().min(total_buckets);
        let end = (start + SUPERBLOCK_BUCKETS).min(total_buckets);
        start..end
    }
}

/// Closed sum type for evaluating a query key against a superblock's shared LCP prefix (`RM-65` Part 1).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SuperblockProbeOutcome {
    /// Query key matches all `lcp_len` shared prefix bytes of the superblock; `target_fence`
    /// holds the next 8 bytes of the query key at `target[lcp_len..]`.
    Matched {
        lcp_len: LcpSkipLen,
        target_fence: AsciiFenceKey64,
        target_suffix_len: usize,
    },
    /// Query key diverged from the superblock's shared prefix before `lcp_len`.
    /// `ordering` is `sb_prefix.cmp(target)` (`Less` means `sb_prefix < target`,
    /// `Greater` means `sb_prefix > target`).
    DivergedBeforeLcp {
        ordering: core::cmp::Ordering,
        sb_starts_with_target: bool,
    },
}

impl SuperblockProbeOutcome {
    #[inline]
    #[must_use]
    pub fn evaluate(sb_prefix: &[u8], target: &[u8], lcp_len: LcpSkipLen) -> Self {
        let common = sb_prefix.len().min(target.len());
        match sb_prefix[..common].cmp(&target[..common]) {
            core::cmp::Ordering::Less => Self::DivergedBeforeLcp {
                ordering: core::cmp::Ordering::Less,
                sb_starts_with_target: false,
            },
            core::cmp::Ordering::Greater => Self::DivergedBeforeLcp {
                ordering: core::cmp::Ordering::Greater,
                sb_starts_with_target: false,
            },
            core::cmp::Ordering::Equal => {
                if target.len() < sb_prefix.len() {
                    Self::DivergedBeforeLcp {
                        ordering: core::cmp::Ordering::Greater,
                        sb_starts_with_target: true,
                    }
                } else {
                    let suffix = &target[sb_prefix.len()..];
                    Self::Matched {
                        lcp_len,
                        target_fence: AsciiFenceKey64::from_suffix(suffix),
                        target_suffix_len: suffix.len(),
                    }
                }
            }
        }
    }
}

/// Closed domain discriminator for cluster-to-family mapping and Section 4 storage elision.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum FamilyMappingMode {
    /// Every cluster $k$ maps 1:1 to `FamilyId(k + 1)` and its family name is identical to the
    /// cluster's centroid accession (`uniref30_2302`, `colabfold_envdb`). Both `family_dir`
    /// bitmaps and `family_names` CSR are elided (`0 B`).
    IdentityClusterCentroid = 0,
    /// Every cluster $k$ maps 1:1 to `FamilyId(k + 1)` with an explicit family name in
    /// `family_names` CSR (`Pfam` Stockholm). `family_dir` bitmaps are elided (`0 B`), while
    /// `family_names` CSR + $O(\log N)$ `family_name_order` are retained.
    ExplicitFamilyNames = 1,
    /// General many-to-many or partial family mapping: full `family_dir` bitmaps + `family_names` CSR
    /// + $O(\log N)$ `family_name_order` are serialized.
    #[default]
    GeneralDisjointBitmaps = 2,
}

impl FamilyMappingMode {
    #[must_use]
    #[inline]
    pub const fn from_u8(val: u8) -> Option<Self> {
        match val {
            0 => Some(Self::IdentityClusterCentroid),
            1 => Some(Self::ExplicitFamilyNames),
            2 => Some(Self::GeneralDisjointBitmaps),
            _ => None,
        }
    }

    #[must_use]
    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

/// Output of `StreamingMetadataBuilder::finish_spooled`, representing Section 4 either in RAM
/// or as a pre-checksummed anonymous (`O_TMPFILE`) temporary spool file on disk.
pub enum MetadataSectionOutput {
    Bytes(Vec<u8>),
    Spooled {
        file: File,
        byte_len: u64,
        crc32c: u32,
    },
}

impl MetadataSectionOutput {
    #[must_use]
    pub fn byte_len(&self) -> usize {
        match self {
            Self::Bytes(b) => b.len(),
            #[expect(
                clippy::cast_possible_truncation,
                reason = "Section 4 spooled byte length fits in 64-bit usize"
            )]
            Self::Spooled { byte_len, .. } => *byte_len as usize,
        }
    }
}

/// Compression codec for Section 4's 128-sequence header pages and front-coded accession bucket tails.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum HeaderPageCodec {
    /// Uncompressed UTF-8 pages (zero CPU overhead, fastest ingest & lookup).
    None = 0,
    /// Pure-Rust `lz4_flex` LZ77 block compression (~5 GB/s decode, sub-microsecond page lookup).
    #[default]
    Lz4 = 1,
    /// `zstd` level-3 compression (highest compression ratio on verbose prose descriptions).
    Zstd = 2,
}

impl HeaderPageCodec {
    #[must_use]
    #[inline]
    pub const fn from_u8(val: u8) -> Option<Self> {
        match val {
            0 => Some(Self::None),
            1 => Some(Self::Lz4),
            2 => Some(Self::Zstd),
            _ => None,
        }
    }

    /// Decodes `HeaderPageCodec` from the 1-byte Section 4 versioned header tag (`SECTION4_V2_CSR64_FLAG`).
    #[must_use]
    #[inline]
    pub const fn decode_versioned_tag(tag: u8) -> Option<Self> {
        if (tag & SECTION4_V2_CSR64_FLAG) == 0 {
            return None;
        }
        Self::from_u8(tag & !SECTION4_V2_CSR64_FLAG)
    }

    #[must_use]
    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    #[must_use]
    #[inline]
    pub const fn as_v2_tag_u8(self) -> u8 {
        (self as u8) | SECTION4_V2_CSR64_FLAG
    }

    /// Compresses `raw` using `self`.
    pub fn compress(self, raw: &[u8]) -> anyhow::Result<Vec<u8>> {
        match self {
            Self::None => Ok(raw.to_vec()),
            Self::Lz4 => Ok(lz4_flex::block::compress_prepend_size(raw)),
            Self::Zstd => Ok(zstd::bulk::compress(raw, 3)?),
        }
    }

    /// Decompresses `payload` using `self`, borrowing directly when `Self::None`.
    pub fn decompress(
        self,
        payload: &[u8],
        zstd_capacity: usize,
    ) -> anyhow::Result<std::borrow::Cow<'_, [u8]>> {
        match self {
            Self::None => Ok(std::borrow::Cow::Borrowed(payload)),
            Self::Lz4 => Ok(std::borrow::Cow::Owned(
                lz4_flex::block::decompress_size_prepended(payload)?,
            )),
            Self::Zstd => Ok(std::borrow::Cow::Owned(zstd::bulk::decompress(
                payload,
                zstd_capacity,
            )?)),
        }
    }

    /// Decompresses `payload` into `out` in-place, reusing `out`'s existing heap capacity
    /// and avoiding redundant zero-fills over already-initialized prefix bytes.
    pub fn decompress_into(
        self,
        payload: &[u8],
        zstd_capacity: usize,
        out: &mut Vec<u8>,
    ) -> anyhow::Result<()> {
        match self {
            Self::None => {
                out.clear();
                out.extend_from_slice(payload);
                Ok(())
            }
            Self::Lz4 => {
                let (uncompressed_size, block) = lz4_flex::block::uncompressed_size(payload)?;
                out.resize(uncompressed_size, 0);
                match lz4_flex::block::decompress_into(block, out) {
                    Ok(written) => {
                        out.truncate(written);
                        Ok(())
                    }
                    Err(e) => {
                        out.clear();
                        Err(e.into())
                    }
                }
            }
            Self::Zstd => {
                out.resize(zstd_capacity, 0);
                match zstd::bulk::decompress_to_buffer(payload, out) {
                    Ok(written) => {
                        out.truncate(written);
                        Ok(())
                    }
                    Err(e) => {
                        out.clear();
                        Err(e.into())
                    }
                }
            }
        }
    }
}

/// `V2Csr64` 16-byte `#[repr(C)]` sorted inverted-bitmap directory entry with 64-bit `offset`.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct BitmapIndexEntryV2 {
    pub offset: u64,
    pub key_id: u32,
    pub byte_len: u32,
}

/// Base offset (`100_000_000`) added to base-36 encoded 1..=5 char `UniProt` species mnemonics
/// when synthesizing deterministic fallback `TaxId`s.
pub const SYNTHETIC_MNEMONIC_TAX_ID_BASE: u32 = 100_000_000;

/// Single canonical table of 29 reference-organism (`UniProt` mnemonic, NCBI `TaxId`, scientific name)
/// entries, shared by both Stockholm ingestion and display resolution.
pub const CANONICAL_UNIPROT_ORGANISMS: [(&str, u32, &str); 29] = [
    ("HUMAN", 9606, "Homo sapiens"),
    ("MOUSE", 10090, "Mus musculus"),
    ("RAT", 10116, "Rattus norvegicus"),
    ("YEAST", 559_292, "Saccharomyces cerevisiae"),
    ("ECOLI", 83333, "Escherichia coli"),
    ("BACSU", 224_308, "Bacillus subtilis"),
    ("DROME", 7227, "Drosophila melanogaster"),
    ("CAEEL", 6239, "Caenorhabditis elegans"),
    ("ARATH", 3702, "Arabidopsis thaliana"),
    ("DANRE", 7955, "Danio rerio"),
    ("SCHPO", 284_812, "Schizosaccharomyces pombe"),
    ("MYCTU", 83332, "Mycobacterium tuberculosis"),
    ("PSEAE", 208_964, "Pseudomonas aeruginosa"),
    ("BOVIN", 9913, "Bos taurus"),
    ("CHICK", 9031, "Gallus gallus"),
    ("XENLA", 8355, "Xenopus laevis"),
    ("PIG", 9823, "Sus scrofa"),
    ("MAIZE", 4577, "Zea mays"),
    ("RICCO", 3988, "Ricinus communis"),
    ("DICPU", 5786, "Dictyostelium purpureum"),
    ("WHEAT", 4565, "Triticum aestivum"),
    ("ORYSJ", 39947, "Oryza sativa subsp. japonica"),
    ("SOYBN", 3847, "Glycine max"),
    ("SOLTU", 4113, "Solanum tuberosum"),
    ("SOLLC", 4081, "Solanum lycopersicum"),
    ("CANLF", 9615, "Canis lupus familiaris"),
    ("MACMU", 9544, "Macaca mulatta"),
    ("PANTR", 9598, "Pan troglodytes"),
    ("DICDI", 44689, "Dictyostelium discoideum"),
];

/// Resolves a `UniProt` entry name's species mnemonic (`<ACC>_<SPECIES>/<START>-<END>`) into an
/// NCBI `TaxId` for model organisms or a deterministic base-36 mnemonic ID (`100_000_000 + code`).
#[must_use]
pub fn extract_uniprot_mnemonic_tax_id(seq_name: &str) -> Option<TaxId> {
    let base = seq_name.split('/').next().unwrap_or(seq_name);
    let (_, mnemonic) = base.rsplit_once('_')?;
    if mnemonic.is_empty()
        || mnemonic.len() > 5
        || !mnemonic.bytes().all(|b| b.is_ascii_alphanumeric())
        || !mnemonic.bytes().any(|b| b.is_ascii_alphabetic())
    {
        return None;
    }
    if let Some(ref_table) = uniprot_ref::global_uniprot_reference()
        && let Some(tid) = ref_table.lookup_mnemonic_tax_id(mnemonic)
    {
        return Some(tid);
    }
    for &(canon_mnemonic, tax_id_raw, _) in &CANONICAL_UNIPROT_ORGANISMS {
        if mnemonic.eq_ignore_ascii_case(canon_mnemonic) {
            return TaxId::new(tax_id_raw);
        }
    }
    let mut acc = 0u32;
    for b in mnemonic.bytes() {
        let d = match b {
            b'0'..=b'9' => u32::from(b - b'0'),
            b'A'..=b'Z' => u32::from(b - b'A' + 10),
            b'a'..=b'z' => u32::from(b - b'a' + 10),
            _ => 0,
        };
        acc = acc.saturating_mul(36).saturating_add(d);
    }
    TaxId::new(SYNTHETIC_MNEMONIC_TAX_ID_BASE.saturating_add(acc))
}

/// Resolves a canonical scientific organism name for `tax_id` from [`CANONICAL_UNIPROT_ORGANISMS`]
/// (including species-level synonyms `4932` for `Saccharomyces cerevisiae` and `562` for `Escherichia coli`).
#[must_use]
pub const fn canonical_organism_name_for_tax_id(tax_id: TaxId) -> Option<&'static str> {
    let raw = tax_id.get();
    if raw == 4932 {
        return Some("Saccharomyces cerevisiae");
    }
    if raw == 562 {
        return Some("Escherichia coli");
    }
    let mut i = 0;
    while i < CANONICAL_UNIPROT_ORGANISMS.len() {
        if CANONICAL_UNIPROT_ORGANISMS[i].1 == raw {
            return Some(CANONICAL_UNIPROT_ORGANISMS[i].2);
        }
        i += 1;
    }
    None
}

/// Supplemental common organism aliases and species-level NCBI `TaxId` synonyms paired with
/// [`CANONICAL_UNIPROT_ORGANISMS`] (`INV-SPECIES-MNEMONIC-UNIFIED-8`).
pub const SPECIES_COMMON_ALIASES: [(&str, u32); 10] = [
    ("HSA", 9606),
    ("MMU", 10090),
    ("RNO", 10116),
    ("ZEBRAFISH", 7955),
    ("FRUITFLY", 7227),
    ("WORM", 6239),
    ("SCE", 4932),
    ("SCE", 559_292),
    ("YEAST", 4932),
    ("ECOLI", 562),
];

/// Decodes a synthetic base-36 `UniProt` mnemonic `TaxId` (`>= 100_000_000`) into caller-owned
/// stack buffer `buf` with zero heap allocations (`INV-SPECIES-MNEMONIC-UNIFIED-8`).
#[inline]
#[must_use]
pub fn decode_synthetic_mnemonic_buf(tax_id: TaxId, buf: &mut [u8; 5]) -> Option<&str> {
    let raw = tax_id.get();
    let mut code = raw.checked_sub(SYNTHETIC_MNEMONIC_TAX_ID_BASE)?;
    if code == 0 || code >= 36u32.pow(5) {
        return None;
    }
    let mut len = 0usize;
    while code > 0 && len < 5 {
        let rem = (code % 36) as u8;
        buf[len] = if rem < 10 {
            b'0' + rem
        } else {
            b'A' + (rem - 10)
        };
        len += 1;
        code /= 36;
    }
    if code != 0 {
        return None;
    }
    buf[..len].reverse();
    core::str::from_utf8(&buf[..len]).ok()
}

/// Decodes a synthetic base-36 `UniProt` mnemonic `TaxId` (`>= 100_000_000`) back into its 1..=5 character
/// uppercase ASCII mnemonic.
#[must_use]
pub fn decode_synthetic_mnemonic_tax_id(tax_id: TaxId) -> Option<String> {
    let mut buf = [0u8; 5];
    decode_synthetic_mnemonic_buf(tax_id, &mut buf).map(str::to_owned)
}

/// Formats a `u32` as ASCII decimal into a caller-owned 10-byte stack buffer with zero heap allocations.
#[inline]
#[must_use]
pub fn format_u32_decimal_buf(mut val: u32, buf: &mut [u8; 10]) -> &str {
    if val == 0 {
        buf[9] = b'0';
        return core::str::from_utf8(&buf[9..10]).unwrap_or("0");
    }
    let mut idx = 10usize;
    while val > 0 && idx > 0 {
        idx -= 1;
        let digit = (val % 10) as u8;
        buf[idx] = b'0' + digit;
        val /= 10;
    }
    core::str::from_utf8(&buf[idx..10]).unwrap_or("")
}

/// Pre-resolves all canonical `UniProt` mnemonic, common alias, and loaded `UniProtReferenceTable`
/// `TaxId`s matching `matcher` once per query (`O(N_speclist)` worst-case, `O(|terms|)` for exact
/// lookups; `INV-SPECIES-MNEMONIC-UNIFIED-8`).
#[must_use]
pub fn collect_matching_species_alias_tax_ids(
    exact_terms: Option<&[&str]>,
    mut matcher: impl FnMut(&str) -> bool,
) -> Vec<u32> {
    let mut out = Vec::new();
    for &(mnemonic, tid, _) in &CANONICAL_UNIPROT_ORGANISMS {
        if matcher(mnemonic) {
            out.push(tid);
        }
    }
    for &(alias, tid) in &SPECIES_COMMON_ALIASES {
        if matcher(alias) {
            out.push(tid);
        }
    }
    if let Some(ref_table) = uniprot_ref::global_uniprot_reference() {
        if let Some(terms) = exact_terms {
            for &term in terms {
                if let Some(tid) = ref_table.lookup_mnemonic_tax_id(term) {
                    out.push(tid.get());
                }
            }
        } else {
            ref_table.collect_matching_mnemonic_tax_ids(&mut matcher, &mut out);
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// Evaluates whether the taxon at `(rank_idx, tax_id)` matches `matcher` against its unified label
/// set (`prematched_tax_ids`, indexed organism name, canonical scientific name, stack-decoded
/// synthetic base-36 mnemonic, and optional stack-formatted decimal `tax_id`) with zero per-taxon
/// heap allocations (`INV-SPECIES-MNEMONIC-UNIFIED-8`).
#[inline]
#[must_use]
pub fn species_tax_matches_matcher(
    meta: &MetadataIndex,
    rank_idx: usize,
    tax_id: TaxId,
    prematched_tax_ids: &[u32],
    match_decimal: bool,
    mut matcher: impl FnMut(&str) -> bool,
) -> bool {
    let raw_tid = tax_id.get();
    if prematched_tax_ids.binary_search(&raw_tid).is_ok() {
        return true;
    }
    if meta
        .tax_organism_name_by_rank(rank_idx)
        .is_some_and(&mut matcher)
    {
        return true;
    }
    if canonical_organism_name_for_tax_id(tax_id).is_some_and(&mut matcher) {
        return true;
    }
    let mut mn_buf = [0u8; 5];
    if decode_synthetic_mnemonic_buf(tax_id, &mut mn_buf).is_some_and(&mut matcher) {
        return true;
    }
    if match_decimal {
        let mut dec_buf = [0u8; 10];
        if matcher(format_u32_decimal_buf(raw_tid, &mut dec_buf)) {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::accession::{AccessionRange, DecodedAccessionStemEntry, decompose_accession};
    use super::extract_uniprot_mnemonic_tax_id;
    use pvault_core::types::SeqId;

    #[test]
    fn numeric_metagenomic_contig_suffixes_do_not_pollute_species_or_tax_id() {
        for raw in ["ERR1712226_463459", "SRR5579871_1772", "MGYP001195183329"] {
            let dec = decompose_accession(raw);
            assert_eq!(dec.stem, raw.as_bytes());
            assert_eq!(dec.species, None);
            assert_eq!(dec.range, None);
            assert_eq!(extract_uniprot_mnemonic_tax_id(raw), None);
        }

        let fung = decompose_accession("A0A1R0GM38_9FUNG");
        assert_eq!(fung.stem, b"A0A1R0GM38");
        assert_eq!(fung.species, Some("9FUNG"));
        assert!(extract_uniprot_mnemonic_tax_id("A0A1R0GM38_9FUNG").is_some());

        let hum = decompose_accession("P00533_HUMAN/10-120");
        assert_eq!(hum.stem, b"P00533");
        assert_eq!(hum.species, Some("HUMAN"));
        assert_eq!(
            hum.range,
            Some(AccessionRange {
                start: 10,
                span: 110
            })
        );
        assert_eq!(
            extract_uniprot_mnemonic_tax_id("P00533_HUMAN/10-120").map(super::TaxId::get),
            Some(9606)
        );
    }

    #[test]
    fn decoded_accession_stem_entry_normalizes_uniprot_pipe_with_and_without_range() {
        let sid = SeqId::new(0).expect("valid SeqId");
        let bare_entry = DecodedAccessionStemEntry {
            seq_id: sid,
            stem_with_species: "sp|Q6GZX4|001R_FRG3G",
            domain_range: None,
        };
        let q1 = bare_entry.to_domain_query();
        assert_eq!(q1.bare_accession, "Q6GZX4");
        assert_eq!(q1.stem_without_range, "001R_FRG3G");

        let ranged_entry = DecodedAccessionStemEntry {
            seq_id: sid,
            stem_with_species: "tr|A0A1R0GM38|A0A1R0GM38_9FUNG",
            domain_range: Some(AccessionRange {
                start: 15,
                span: 45,
            }),
        };
        let q2 = ranged_entry.to_domain_query();
        assert_eq!(q2.bare_accession, "A0A1R0GM38");
        assert_eq!(q2.stem_without_range, "A0A1R0GM38_9FUNG");
        assert_eq!(
            q2.domain_range_1based.map(|(s, e)| (s.get(), e.get())),
            Some((15, 60))
        );
    }
}
