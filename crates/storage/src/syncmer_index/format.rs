//! Section 5 (`SyncmerIndex`) Binary Format, Run-Header Codec & Score Types
//! (`pvault_storage::syncmer_index::format`).

use pvault_core::search::SyncmerBucketId;
use pvault_core::types::{
    PVSYNC_MAGIC, RawSyncmerIndexHeader, RawSyncmerShardMeta, SYNCMER_SHARD_CLUSTERS,
};

/// Maximum number of candidate clusters forwarded from Stage 0 (`SyncmerIndex`) to Stage 1 (`QueryKmerScorer`).
pub const SYNCMER_SHORTLIST_GATE: usize = 8_192;

/// Maximum number of candidate chains forwarded from Stage 0 (`Syncmer3DiIndex`) to Stage 1 (`Query3DiScorer`).
///
/// Sized for multi-million-chain hybrid wwPDB + AFDB vaults (`structures.p3d` ~1.31M chains, `CA-2`),
/// pruning `~80%` of the corpus at Stage 0 while preserving high non-redundant CATH-S40 recall
/// under redundant AFDB/PDB cluster competition (`< 45 ms` p50 Stage-0+1+2).
pub const SYNCMER_3DI_SHORTLIST_GATE: usize = 262_144;

const SYNCMER_COMPACT_SHARD_LIMIT: u16 = 0x0FFF;

/// Returns the number of `u16` header words (`1`, `2`, or `3`) required to encode a syncmer
/// posting-list run header (`INV-SYNCMER-COMPACT-RUN-HDR`):
/// - `1` word when `1 <= count <= 15 && shard_id < 0x0FFF` (`hdr0 = shard_id | ((count as u16) << 12)`),
/// - `2` words when `count > 15 && shard_id < 0x0FFF` (`hdr0 = shard_id`, `hdr1 = (count - 1) as u16`),
/// - `3` words when `shard_id >= 0x0FFF` (`hdr0 = 0x0FFF`, `hdr1 = shard_id`, `hdr2 = (count - 1) as u16`).
#[inline]
#[must_use]
pub const fn syncmer_run_header_words(shard_id: u16, count: usize) -> usize {
    if shard_id < SYNCMER_COMPACT_SHARD_LIMIT {
        if count >= 1 && count <= 15 { 1 } else { 2 }
    } else {
        3
    }
}

/// Encodes a syncmer posting-list run header into up to 3 `u16` words (`INV-SYNCMER-COMPACT-RUN-HDR`),
/// returning `(words, word_len)`.
#[inline]
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "count is in 1..=65536 so count - 1 fits in u16 and count <= 15 fits in u16"
)]
pub const fn encode_syncmer_run_header(shard_id: u16, count: usize) -> ([u16; 3], usize) {
    let count_minus_1 = (count - 1) as u16;
    if shard_id < SYNCMER_COMPACT_SHARD_LIMIT {
        if count >= 1 && count <= 15 {
            ([shard_id | ((count as u16) << 12), 0, 0], 1)
        } else {
            ([shard_id, count_minus_1, 0], 2)
        }
    } else {
        ([SYNCMER_COMPACT_SHARD_LIMIT, shard_id, count_minus_1], 3)
    }
}

/// Decodes a compact `1/2/3`-word syncmer posting-list run header starting at `words[pos]`
/// (`INV-SYNCMER-COMPACT-RUN-HDR`), returning `Some((shard_id, count, payload_start_pos))`.
#[inline]
#[must_use]
pub const fn decode_syncmer_run_header(words: &[u16], pos: usize) -> Option<(u16, usize, usize)> {
    if pos >= words.len() {
        return None;
    }
    let hdr0 = words[pos];
    let hi4 = hdr0 >> 12;
    if hi4 != 0 {
        let shard_id = hdr0 & SYNCMER_COMPACT_SHARD_LIMIT;
        let count = hi4 as usize;
        Some((shard_id, count, pos + 1))
    } else if hdr0 < SYNCMER_COMPACT_SHARD_LIMIT {
        if pos + 1 >= words.len() {
            return None;
        }
        let count = (words[pos + 1] as usize) + 1;
        Some((hdr0, count, pos + 2))
    } else {
        if pos + 2 >= words.len() {
            return None;
        }
        let shard_id = words[pos + 1];
        let count = (words[pos + 2] as usize) + 1;
        Some((shard_id, count, pos + 3))
    }
}

/// Zero-copy, bounds-verified view over `SectionKind::SyncmerIndex`.
#[derive(Copy, Clone, Debug)]
pub struct SyncmerIndexView<'a> {
    header: &'a RawSyncmerIndexHeader,
    shards: &'a [RawSyncmerShardMeta],
    bucket_offsets: &'a [u64],
    postings_words: &'a [u16],
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "64-bit SyncmerIndex section offsets map directly into 64-bit host slice indices and num_shards fits in u32"
)]
impl<'a> SyncmerIndexView<'a> {
    /// Parses and validates `SectionKind::SyncmerIndex` bytes (`None` if the section is empty).
    pub fn parse_and_validate(
        raw: &'a [u8],
        expected_clusters: u64,
    ) -> anyhow::Result<Option<Self>> {
        if raw.is_empty() {
            return Ok(None);
        }
        let hdr_size = core::mem::size_of::<RawSyncmerIndexHeader>();
        if raw.len() < hdr_size {
            anyhow::bail!(
                "SyncmerIndex section too small ({}B < {hdr_size}B)",
                raw.len()
            );
        }
        let header: &'a RawSyncmerIndexHeader = bytemuck::try_from_bytes(&raw[..hdr_size])
            .map_err(|e| anyhow::anyhow!("Unaligned RawSyncmerIndexHeader: {e}"))?;
        if header.magic != PVSYNC_MAGIC {
            anyhow::bail!("Invalid SyncmerIndex magic: {:?}", header.magic);
        }
        if header.num_clusters != expected_clusters {
            anyhow::bail!(
                "SyncmerIndex num_clusters {} != expected {expected_clusters}",
                header.num_clusters
            );
        }
        let expected_shards = expected_clusters.div_ceil(SYNCMER_SHARD_CLUSTERS as u64) as u32;
        if header.num_shards != expected_shards {
            anyhow::bail!(
                "SyncmerIndex num_shards {} != expected {expected_shards}",
                header.num_shards
            );
        }
        if header.num_buckets as usize != SyncmerBucketId::SPACE {
            anyhow::bail!(
                "SyncmerIndex num_buckets {} != {}",
                header.num_buckets,
                SyncmerBucketId::SPACE
            );
        }
        if header.reserved != 0 {
            anyhow::bail!(
                "SyncmerIndex reserved header field must be 0, got {}",
                header.reserved
            );
        }

        let shard_start = header.shard_meta_offset as usize;
        let shard_end = shard_start
            .checked_add((header.num_shards as usize) * core::mem::size_of::<RawSyncmerShardMeta>())
            .ok_or_else(|| anyhow::anyhow!("SyncmerIndex shard_meta overflow"))?;
        let shard_bytes = raw
            .get(shard_start..shard_end)
            .ok_or_else(|| anyhow::anyhow!("SyncmerIndex shard_meta out of bounds"))?;
        let shards: &'a [RawSyncmerShardMeta] = if shard_bytes.is_empty() {
            &[]
        } else {
            bytemuck::try_cast_slice(shard_bytes)
                .map_err(|e| anyhow::anyhow!("SyncmerIndex shard_meta cast error: {e}"))?
        };

        let boff_start = header.bucket_offsets_offset as usize;
        let boff_end = boff_start
            .checked_add((SyncmerBucketId::SPACE + 1) * core::mem::size_of::<u64>())
            .ok_or_else(|| anyhow::anyhow!("SyncmerIndex bucket_offsets overflow"))?;
        let boff_bytes = raw
            .get(boff_start..boff_end)
            .ok_or_else(|| anyhow::anyhow!("SyncmerIndex bucket_offsets out of bounds"))?;
        let bucket_offsets: &'a [u64] = bytemuck::try_cast_slice(boff_bytes)
            .map_err(|e| anyhow::anyhow!("SyncmerIndex bucket_offsets cast error: {e}"))?;

        let (post_start, post_len) = (
            header.postings_offset as usize,
            header.postings_byte_len as usize,
        );
        if !post_len.is_multiple_of(2) {
            anyhow::bail!("SyncmerIndex postings_byte_len {post_len} is not 2-byte aligned");
        }
        let post_end = post_start
            .checked_add(post_len)
            .ok_or_else(|| anyhow::anyhow!("SyncmerIndex postings overflow"))?;
        let post_bytes = raw
            .get(post_start..post_end)
            .ok_or_else(|| anyhow::anyhow!("SyncmerIndex postings out of bounds"))?;
        let postings_words: &'a [u16] = if post_bytes.is_empty() {
            &[]
        } else {
            bytemuck::try_cast_slice(post_bytes)
                .map_err(|e| anyhow::anyhow!("SyncmerIndex postings cast error: {e}"))?
        };

        if bucket_offsets.last().copied() != Some(header.postings_byte_len) {
            anyhow::bail!(
                "SyncmerIndex sentinel bucket offset {:?} != postings_byte_len {}",
                bucket_offsets.last(),
                header.postings_byte_len
            );
        }

        Ok(Some(Self {
            header,
            shards,
            bucket_offsets,
            postings_words,
        }))
    }

    /// Reconstructs `SyncmerIndexView` in $O(1)$ from already-validated section bytes.
    #[inline]
    #[must_use]
    pub fn from_validated(raw: &'a [u8]) -> Option<Self> {
        let hdr_size = core::mem::size_of::<RawSyncmerIndexHeader>();
        let header: &'a RawSyncmerIndexHeader = bytemuck::from_bytes(raw.get(..hdr_size)?);
        let shard_start = header.shard_meta_offset as usize;
        let shard_len = (header.num_shards as usize) * core::mem::size_of::<RawSyncmerShardMeta>();
        let shard_bytes = &raw[shard_start..shard_start + shard_len];
        let shards: &'a [RawSyncmerShardMeta] = if shard_bytes.is_empty() {
            &[]
        } else {
            bytemuck::cast_slice(shard_bytes)
        };
        let boff_start = header.bucket_offsets_offset as usize;
        let boff_len = (SyncmerBucketId::SPACE + 1) * core::mem::size_of::<u64>();
        let bucket_offsets: &'a [u64] =
            bytemuck::cast_slice(&raw[boff_start..boff_start + boff_len]);
        let (post_start, post_len) = (
            header.postings_offset as usize,
            header.postings_byte_len as usize,
        );
        let post_bytes = &raw[post_start..post_start + post_len];
        let postings_words: &'a [u16] = if post_bytes.is_empty() {
            &[]
        } else {
            bytemuck::cast_slice(post_bytes)
        };
        Some(Self {
            header,
            shards,
            bucket_offsets,
            postings_words,
        })
    }

    #[inline]
    #[must_use]
    pub const fn header(&self) -> &'a RawSyncmerIndexHeader {
        self.header
    }

    #[inline]
    #[must_use]
    pub const fn shards(&self) -> &'a [RawSyncmerShardMeta] {
        self.shards
    }

    /// Returns the relative byte spans (`directory_span`, `postings_span`) inside
    /// `SectionKind::SyncmerIndex` (`INV-MADVISE-STARTUP-BUDGET-3`).
    #[inline]
    #[must_use]
    pub fn relative_spans(&self) -> (core::ops::Range<usize>, core::ops::Range<usize>) {
        let post_start = self.header.postings_offset as usize;
        let post_end = post_start.saturating_add(self.header.postings_byte_len as usize);
        (0..post_start, post_start..post_end)
    }

    /// Returns the `u16` postings stream `[shard_id: u16, count: u16, local_ids: [u16; count]]*`
    /// for `bucket` in $O(1)$ time.
    #[inline]
    #[must_use]
    pub fn bucket_words(&self, bucket: SyncmerBucketId) -> &'a [u16] {
        let idx = bucket.as_usize();
        let start_word = (self.bucket_offsets[idx] as usize) >> 1;
        let end_word = (self.bucket_offsets[idx + 1] as usize) >> 1;
        self.postings_words.get(start_word..end_word).unwrap_or(&[])
    }
}

/// Half-bit integer IDF weight (`1..=32`) assigned to a query syncmer bucket based on its
/// postings word length relative to the vault's cluster count (`floor(2 * log2(N / df))`,
/// preserving full rare-bucket resolution up to `N / df = 65,536` on multi-million-chain vaults;
/// `INV-PACKED-SYNCMER-SCORE`, `CA-2`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct SyncmerHitWeight(pub(super) std::num::NonZeroU8);

impl SyncmerHitWeight {
    pub const UNIT: Self = Self(std::num::NonZeroU8::MIN);
    pub const MAX_RAW: u8 = 32;

    #[inline]
    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "ilog2 of a u128 ratio squared is at most 127 and is clamped to 1..=32 before u8 cast"
    )]
    pub const fn from_postings_len(words_len: usize, num_clusters: usize) -> Self {
        let df = if words_len == 0 {
            1u128
        } else {
            words_len as u128
        };
        let n = if num_clusters == 0 {
            1u128
        } else {
            num_clusters as u128
        };
        let r2 = (n * n) / (df * df);
        let half_bits = if r2 <= 1 { 1u8 } else { r2.ilog2() as u8 };
        let raw = if half_bits < 1 {
            1
        } else if half_bits > Self::MAX_RAW {
            Self::MAX_RAW
        } else {
            half_bits
        };
        match std::num::NonZeroU8::new(raw) {
            Some(nz) => Self(nz),
            None => Self::UNIT,
        }
    }

    #[inline]
    #[must_use]
    pub const fn get(self) -> u8 {
        self.0.get()
    }

    /// Scales this IDF weight (`1..=32`) by `quarter_scale / 4` (`quarter_scale in 1..=4`,
    /// rounding to nearest with floor `1` and ceiling `32`) so exact seeds retain full IDF weight
    /// while neighbor seeds receive score-proportional weight inside `PackedSyncmerScore`.
    #[inline]
    #[must_use]
    pub const fn scaled_by_quarter(self, quarter_scale: u8) -> Self {
        if quarter_scale >= 4 {
            return self;
        }
        let q = if quarter_scale == 0 { 1 } else { quarter_scale };
        let scaled = ((self.0.get() as u16) * (q as u16) + 2) >> 2;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "self.0 <= 32 and q <= 3 => (32*3 + 2) >> 2 = 24 fits losslessly in u8"
        )]
        let clamped = if scaled < 1 {
            1u8
        } else if scaled > Self::MAX_RAW as u16 {
            Self::MAX_RAW
        } else {
            scaled as u8
        };
        match std::num::NonZeroU8::new(clamped) {
            Some(nz) => Self(nz),
            None => Self::UNIT,
        }
    }
}

/// Bit-packed 2-byte Stage-0 shard accumulator entry (`INV-PACKED-SYNCMER-SCORE`, `CA-2`):
/// - Bit 15 (`0x8000`): `multi_hit_flag` (`true` iff `>= 2` distinct query syncmer buckets matched).
/// - Bits `0..15` (`0x7FFF`): saturating 15-bit integer half-bit IDF score (`0..=32,767`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct PackedSyncmerScore(pub(super) u16);

impl PackedSyncmerScore {
    pub const EMPTY: Self = Self(0);
    pub(super) const MULTI_HIT_MASK: u16 = 0x8000;
    pub const SCORE_MASK: u16 = 0x7FFF;

    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline]
    #[must_use]
    pub const fn is_single_hit(self) -> bool {
        self.0 != 0 && (self.0 & Self::MULTI_HIT_MASK) == 0
    }

    #[inline]
    #[must_use]
    pub const fn is_multi_hit(self) -> bool {
        (self.0 & Self::MULTI_HIT_MASK) != 0
    }

    #[inline]
    #[must_use]
    pub const fn raw_idf_score(self) -> u16 {
        self.0 & Self::SCORE_MASK
    }

    #[inline]
    #[must_use]
    pub const fn record_hit(self, weight: SyncmerHitWeight) -> Self {
        let prev_score = self.0 & Self::SCORE_MASK;
        let next_score = prev_score.saturating_add(weight.get() as u16);
        let capped = if next_score > Self::SCORE_MASK {
            Self::SCORE_MASK
        } else {
            next_score
        };
        let multi_mask = if self.0 != 0 { Self::MULTI_HIT_MASK } else { 0 };
        Self(capped | multi_mask)
    }

    #[inline]
    #[must_use]
    pub const fn meets_min_hits(self, min_hits: u8) -> bool {
        if min_hits >= 2 {
            (self.0 & Self::MULTI_HIT_MASK) != 0
        } else {
            self.0 != 0
        }
    }

    #[inline]
    #[must_use]
    pub const fn ranking_key(self) -> u16 {
        self.0
    }
}
