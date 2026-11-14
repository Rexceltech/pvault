//! Section 5: Context-Free Open Syncmer CSR Index (`SectionKind::SyncmerIndex`).
//!
//! Partitions `0..num_clusters` into `65,536`-cluster (`u16`) logical shards and indexes each
//! centroid's context-free Open Syncmers across `262,144` buckets (`SyncmerBucketId::SPACE`).
//!
//! - **Ingest (`SyncmerIndexSink`):** Accumulates one `65,536`-cluster shard in memory (`< 24 MiB`)
//!   and spills completed shards across `64` bucket-range `BufTempFile` partition spools (`4,096` buckets
//!   per partition). During `finalize_section`, each partition spool is read via a single sequential
//!   `read_to_end`, transposed in memory in one linear CSR pass, and written sequentially to the
//!   section output (`1x` sequential read + `1x` sequential write, zero random seeks, `< 128 MiB` RAM).
//! - **Query Stage 0 (`query_syncmer_shortlist`):** Pre-slices the $M$ query syncmer buckets by
//!   `shard_id` in $O(M \times \text{num\_shards})$ (`< 30 µs`), then accumulates per-cluster hit counts
//!   in parallel across Rayon workers using a thread-local `64 KB` (`[u8; 65_536]`) L1/L2-cache-resident
//!   buffer to select the top `SYNCMER_SHORTLIST_GATE = 8,192` candidate clusters for Stage 1 (`QueryKmerScorer`).

use crate::format::{CACHE_LINE_ALIGN, PinnedIndexView, align_up};
use crate::spool::{BufTempFile, CrcSpool, SectionPayload, write_zero_padding};
use pvault_core::search::{
    SYNCMER_BYPASS_QUERY_LEN, SyncmerBucketId, extract_open_syncmers_residues,
    homolog_centroid_len_bounds,
};
use pvault_core::types::{
    ClusterId, PVSYNC_MAGIC, RawSyncmerIndexHeader, RawSyncmerShardMeta, SYNCMER_SHARD_CLUSTERS,
};
use rayon::prelude::*;
use std::io::{Read, Write};
use std::path::Path;

/// Maximum number of candidate clusters forwarded from Stage 0 (`SyncmerIndex`) to Stage 1 (`QueryKmerScorer`).
pub const SYNCMER_SHORTLIST_GATE: usize = 8_192;

const NUM_BUCKET_PARTITIONS: usize = 64;
const BUCKETS_PER_PARTITION: usize = SyncmerBucketId::SPACE / NUM_BUCKET_PARTITIONS; // 4,096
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
    /// `SectionKind::SyncmerIndex` (`INV-MADVISE-SUBSPAN-LAYOUT-2`).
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

struct SyncmerIndexLayout {
    header: RawSyncmerIndexHeader,
    shards_padded_len: usize,
    boff_padded_len: usize,
    bucket_offsets: Vec<u64>,
    total_section_len: usize,
}

enum FinalizedSyncmerSection {
    Unbuilt,
    InMemory(Vec<u8>),
    Spooled {
        file: std::fs::File,
        byte_len: u64,
        crc32c: u32,
    },
}

/// Bounded-memory streaming builder for `SectionKind::SyncmerIndex`.
pub struct SyncmerIndexSink {
    num_clusters: u64,
    shards_meta: Vec<RawSyncmerShardMeta>,
    cur_shard_count: u32,
    cur_min_len: u16,
    cur_max_len: u16,
    cur_first_seq_hi16: u16,
    /// Active `65,536`-cluster shard postings `(bucket_id, local_cluster_id)`.
    cur_shard_postings: Vec<(u32, u16)>,
    /// Exact byte length accumulated for each of the `262,144` buckets across all flushed shards.
    bucket_byte_lens: Vec<u32>,
    /// `64` bucket-range `BufTempFile` partition spools (`4,096` buckets per partition).
    partition_spools: Vec<Option<BufTempFile>>,
    finalized: FinalizedSyncmerSection,
}

impl Default for SyncmerIndexSink {
    fn default() -> Self {
        Self::new()
    }
}

impl SyncmerIndexSink {
    #[must_use]
    pub fn new() -> Self {
        Self {
            num_clusters: 0,
            shards_meta: Vec::new(),
            cur_shard_count: 0,
            cur_min_len: u16::MAX,
            cur_max_len: 0,
            cur_first_seq_hi16: 0,
            cur_shard_postings: Vec::new(),
            bucket_byte_lens: Vec::new(),
            partition_spools: (0..NUM_BUCKET_PARTITIONS).map(|_| None).collect(),
            finalized: FinalizedSyncmerSection::Unbuilt,
        }
    }

    /// Appends a cluster's pre-extracted Open Syncmer buckets to the active `65,536`-cluster logical shard,
    /// spilling the completed shard across the 64 bucket-range partition spools when full.
    pub fn append_cluster(
        &mut self,
        first_seq_id: u32,
        centroid_len: u16,
        syncmer_buckets: &[SyncmerBucketId],
        spool_dir: Option<&Path>,
    ) -> anyhow::Result<()> {
        if self.cur_shard_count == 0 {
            self.cur_min_len = centroid_len;
            self.cur_max_len = centroid_len;
            self.cur_first_seq_hi16 = (first_seq_id >> 16) as u16;
        } else {
            self.cur_min_len = self.cur_min_len.min(centroid_len);
            self.cur_max_len = self.cur_max_len.max(centroid_len);
        }

        let local_cid = u16::try_from(self.cur_shard_count)?;
        for &b in syncmer_buckets {
            self.cur_shard_postings.push((b.get(), local_cid));
        }

        self.num_clusters += 1;
        self.cur_shard_count += 1;

        if (self.cur_shard_count as usize) == SYNCMER_SHARD_CLUSTERS {
            self.flush_active_shard(spool_dir)?;
        }
        Ok(())
    }

    fn push_active_shard_meta(&mut self) -> anyhow::Result<u16> {
        let shard_id = u16::try_from(self.shards_meta.len())?;
        let cluster_count_minus_1 = u16::try_from(self.cur_shard_count - 1)?;
        self.shards_meta.push(RawSyncmerShardMeta {
            min_centroid_len: if self.cur_min_len == u16::MAX {
                0
            } else {
                self.cur_min_len
            },
            max_centroid_len: self.cur_max_len,
            cluster_count_minus_1,
            first_seq_id_hi16: self.cur_first_seq_hi16,
        });
        self.cur_shard_count = 0;
        self.cur_min_len = u16::MAX;
        self.cur_max_len = 0;
        Ok(shard_id)
    }

    /// Stable $O(N + B)$ counting sort + deduplication of `self.cur_shard_postings` (`(bucket_id, local_cid)`),
    /// exploiting the invariant that `append_cluster_with_terminals` appends clusters in strictly
    /// ascending `local_cid` order (`0..cur_shard_count`).
    ///
    /// Returns the `SyncmerBucketId::SPACE + 1` (`262,145`) prefix-sum offset array into the
    /// sorted & deduplicated `self.cur_shard_postings`.
    fn sort_and_dedup_active_shard_postings(&mut self) -> Vec<usize> {
        let mut counts = vec![0usize; SyncmerBucketId::SPACE];
        for &(b, _) in &self.cur_shard_postings {
            counts[b as usize] += 1;
        }
        let mut starts = vec![0usize; SyncmerBucketId::SPACE + 1];
        let mut sum = 0usize;
        for b in 0..SyncmerBucketId::SPACE {
            starts[b] = sum;
            sum += counts[b];
        }
        starts[SyncmerBucketId::SPACE] = sum;

        let mut cursors = starts[..SyncmerBucketId::SPACE].to_vec();
        let mut last_cid_in_bucket = vec![u16::MAX; SyncmerBucketId::SPACE];
        let mut sorted = vec![(0u32, 0u16); sum];
        let mut has_dups = false;
        for &(b, local_cid) in &self.cur_shard_postings {
            let b_idx = b as usize;
            if last_cid_in_bucket[b_idx] == local_cid {
                has_dups = true;
            } else {
                last_cid_in_bucket[b_idx] = local_cid;
                let dst = cursors[b_idx];
                sorted[dst] = (b, local_cid);
                cursors[b_idx] = dst + 1;
            }
        }
        if has_dups {
            let mut compacted = Vec::with_capacity(sum);
            let mut new_starts = vec![0usize; SyncmerBucketId::SPACE + 1];
            for b in 0..SyncmerBucketId::SPACE {
                new_starts[b] = compacted.len();
                compacted.extend_from_slice(&sorted[starts[b]..cursors[b]]);
            }
            new_starts[SyncmerBucketId::SPACE] = compacted.len();
            self.cur_shard_postings = compacted;
            new_starts
        } else {
            self.cur_shard_postings = sorted;
            starts
        }
    }

    fn flush_active_shard(&mut self, spool_dir: Option<&Path>) -> anyhow::Result<()> {
        if self.cur_shard_count == 0 {
            return Ok(());
        }
        let shard_id = self.push_active_shard_meta()?;
        if self.bucket_byte_lens.is_empty() {
            self.bucket_byte_lens = vec![0u32; SyncmerBucketId::SPACE];
        }
        let bucket_starts = self.sort_and_dedup_active_shard_postings();

        let base_dir = spool_dir.map_or_else(std::env::temp_dir, Path::to_path_buf);
        let postings = &self.cur_shard_postings[..];

        // Frame all 64 partitions and accumulate disjoint 4,096-bucket byte lengths in parallel
        let part_frames: anyhow::Result<Vec<Vec<u16>>> = self
            .bucket_byte_lens
            .par_chunks_mut(BUCKETS_PER_PARTITION)
            .enumerate()
            .map(|(part_idx, part_byte_lens)| -> anyhow::Result<Vec<u16>> {
                let bucket_base = part_idx * BUCKETS_PER_PARTITION;
                let part_start = bucket_starts[bucket_base];
                let part_end = bucket_starts[bucket_base + BUCKETS_PER_PARTITION];
                if part_start == part_end {
                    return Ok(Vec::new());
                }
                let mut frame_words = Vec::with_capacity((part_end - part_start) + 256);
                for (local_idx, byte_len_slot) in part_byte_lens
                    .iter_mut()
                    .enumerate()
                    .take(BUCKETS_PER_PARTITION)
                {
                    let b_idx = bucket_base + local_idx;
                    let i = bucket_starts[b_idx];
                    let j = bucket_starts[b_idx + 1];
                    if i == j {
                        continue;
                    }
                    let count = j - i;
                    let count_minus_1 = u16::try_from(count - 1)?;
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "BUCKETS_PER_PARTITION is 4096 (< u16::MAX)"
                    )]
                    let local_bucket = local_idx as u16;
                    frame_words.extend_from_slice(&[local_bucket, shard_id, count_minus_1]);
                    frame_words.extend(postings[i..j].iter().map(|&(_, local_cid)| local_cid));

                    let hdr_words = syncmer_run_header_words(shard_id, count);
                    let run_bytes = u32::try_from((hdr_words + count) * 2)?;
                    *byte_len_slot = byte_len_slot.checked_add(run_bytes).ok_or_else(|| {
                        anyhow::anyhow!("SyncmerIndex bucket byte length overflow")
                    })?;
                }
                Ok(frame_words)
            })
            .collect();

        for (part_idx, frame_words) in part_frames?.into_iter().enumerate() {
            if frame_words.is_empty() {
                continue;
            }
            let spool = match &mut self.partition_spools[part_idx] {
                Some(s) => s,
                slot @ None => slot.insert(BufTempFile::create(&base_dir)?),
            };
            spool.writer.write_all(bytemuck::cast_slice(&frame_words))?;
        }
        self.cur_shard_postings.clear();
        Ok(())
    }

    /// Finalizes `SectionKind::SyncmerIndex` into either an in-memory byte slice (when `<= 1` shard
    /// and no partition spools were written) or a sequential `CrcSpool` on disk.
    pub fn finalize_section(&mut self, spool_dir: Option<&Path>) -> anyhow::Result<()> {
        if !matches!(self.finalized, FinalizedSyncmerSection::Unbuilt) {
            return Ok(());
        }

        let has_spools = self.partition_spools.iter().any(Option::is_some);
        if !has_spools && self.shards_meta.is_empty() {
            let bytes = self.build_single_shard_in_memory()?;
            self.finalized = FinalizedSyncmerSection::InMemory(bytes);
            return Ok(());
        }

        if self.cur_shard_count > 0 {
            self.flush_active_shard(spool_dir)?;
        }
        if self.bucket_byte_lens.is_empty() {
            self.bucket_byte_lens = vec![0u32; SyncmerBucketId::SPACE];
        }

        let SyncmerIndexLayout {
            header,
            shards_padded_len,
            boff_padded_len,
            bucket_offsets,
            total_section_len,
        } = self.compute_layout_and_header();

        let base_dir = spool_dir.map_or_else(std::env::temp_dir, Path::to_path_buf);
        let mut out_spool = CrcSpool::create(&base_dir)?;

        out_spool
            .writer_mut()
            .write_all(bytemuck::bytes_of(&header))?;

        let shards_bytes: &[u8] = bytemuck::cast_slice(&self.shards_meta);
        out_spool.writer_mut().write_all(shards_bytes)?;
        write_zero_padding(
            out_spool.writer_mut(),
            shards_padded_len - shards_bytes.len(),
        )?;

        let boff_bytes: &[u8] = bytemuck::cast_slice(&bucket_offsets);
        out_spool.writer_mut().write_all(boff_bytes)?;
        write_zero_padding(out_spool.writer_mut(), boff_padded_len - boff_bytes.len())?;

        self.transpose_partitions_into_spool(&mut out_spool)?;

        let written_before_pad =
            usize::try_from(header.postings_offset + header.postings_byte_len)?;
        write_zero_padding(
            out_spool.writer_mut(),
            total_section_len - written_before_pad,
        )?;

        self.bucket_byte_lens = Vec::new();
        let (file, byte_len, crc32c) = out_spool.into_rewound_file()?;
        self.finalized = FinalizedSyncmerSection::Spooled {
            file,
            byte_len,
            crc32c,
        };
        Ok(())
    }

    fn transpose_partitions_into_spool(&mut self, out_spool: &mut CrcSpool) -> anyhow::Result<()> {
        let cfg = crate::config::PvaultResourceConfig::global();
        let max_wave_bytes = cfg.ingest.syncmer_transpose_bytes.get().as_u64();
        let max_wave_parts =
            (cfg.ingest.compute_threads.get().get() * 2).clamp(1, NUM_BUCKET_PARTITIONS);

        let mut group_start = 0usize;
        while group_start < NUM_BUCKET_PARTITIONS {
            let mut group_inputs: Vec<(usize, usize, Vec<usize>, std::fs::File)> =
                Vec::with_capacity(max_wave_parts);
            let mut wave_bytes = 0u64;
            let mut group_end = group_start;

            while group_end < NUM_BUCKET_PARTITIONS && group_inputs.len() < max_wave_parts {
                let part_idx = group_end;
                let bucket_base = part_idx * BUCKETS_PER_PARTITION;
                let mut running_words = 0usize;
                for b_local in 0..BUCKETS_PER_PARTITION {
                    running_words += (self.bucket_byte_lens[bucket_base + b_local] as usize) >> 1;
                }
                if running_words == 0 {
                    group_end += 1;
                    continue;
                }
                // Each partition requires ~2 bytes raw spool + 2 bytes transposed output per word.
                let est_part_bytes = (running_words as u64).saturating_mul(4);
                if !group_inputs.is_empty()
                    && wave_bytes.saturating_add(est_part_bytes) > max_wave_bytes
                {
                    break;
                }

                let mut part_bucket_heads = vec![0usize; BUCKETS_PER_PARTITION + 1];
                let mut head_acc = 0usize;
                for b_local in 0..BUCKETS_PER_PARTITION {
                    head_acc += (self.bucket_byte_lens[bucket_base + b_local] as usize) >> 1;
                    part_bucket_heads[b_local + 1] = head_acc;
                }
                let Some(spool) = self.partition_spools[part_idx].take() else {
                    anyhow::bail!("Missing partition spool {part_idx} with {running_words} words");
                };
                let file = spool.into_file()?;
                group_inputs.push((part_idx, running_words, part_bucket_heads, file));
                wave_bytes = wave_bytes.saturating_add(est_part_bytes);
                group_end += 1;
            }
            group_start = group_end;

            if group_inputs.is_empty() {
                continue;
            }

            let transposed_group: anyhow::Result<Vec<Vec<u16>>> = group_inputs
                .into_par_iter()
                .map(
                    |(part_idx, running_words, mut part_bucket_heads, mut file)| -> anyhow::Result<Vec<u16>> {
                        let mut part_raw_bytes = Vec::with_capacity(running_words * 2);
                        file.read_to_end(&mut part_raw_bytes)?;
                        drop(file);

                        if !part_raw_bytes.len().is_multiple_of(2) {
                            anyhow::bail!("Unaligned partition spool {part_idx} byte length");
                        }
                        let in_words: &[u16] = bytemuck::cast_slice(&part_raw_bytes);
                        let mut part_out_words = vec![0u16; running_words];

                        let mut cur = 0usize;
                        while cur < in_words.len() {
                            let hdr = in_words
                                .get(cur..cur + 3)
                                .ok_or_else(|| anyhow::anyhow!("Truncated partition frame header"))?;
                            let (local_bucket, shard_id, count_minus_1) =
                                (hdr[0] as usize, hdr[1], hdr[2]);
                            let count = (count_minus_1 as usize) + 1;
                            cur += 3;
                            let end = cur
                                .checked_add(count)
                                .ok_or_else(|| anyhow::anyhow!("Partition frame count overflow"))?;
                            let local_ids = in_words.get(cur..end).ok_or_else(|| {
                                anyhow::anyhow!("Truncated partition frame local_ids")
                            })?;
                            cur = end;

                            let dst = part_bucket_heads[local_bucket];
                            let (hdr_buf, hdr_len) = encode_syncmer_run_header(shard_id, count);
                            part_out_words[dst..dst + hdr_len].copy_from_slice(&hdr_buf[..hdr_len]);
                            part_out_words[dst + hdr_len..dst + hdr_len + count]
                                .copy_from_slice(local_ids);
                            part_bucket_heads[local_bucket] = dst + hdr_len + count;
                        }
                        Ok(part_out_words)
                    },
                )
                .collect();

            for part_out_words in transposed_group? {
                out_spool
                    .writer_mut()
                    .write_all(bytemuck::cast_slice(&part_out_words))?;
            }
        }
        Ok(())
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "SyncmerIndex section byte length fits in 64-bit usize and shard/bucket counts fit in u32"
    )]
    fn build_single_shard_in_memory(&mut self) -> anyhow::Result<Vec<u8>> {
        let active_shard_id = if self.cur_shard_count > 0 {
            self.push_active_shard_meta()?
        } else {
            0
        };
        if self.cur_shard_postings.len() >= 65_536 {
            self.cur_shard_postings.par_sort_unstable();
        } else {
            self.cur_shard_postings.sort_unstable();
        }
        self.cur_shard_postings.dedup();

        let postings = &self.cur_shard_postings[..];
        let mut bucket_offsets = vec![0u64; SyncmerBucketId::SPACE + 1];
        let mut running_bytes = 0u64;
        let mut prev_b = 0usize;
        let mut i = 0usize;
        while i < postings.len() {
            let b_idx = postings[i].0 as usize;
            let mut j = i + 1;
            while j < postings.len() && (postings[j].0 as usize) == b_idx {
                j += 1;
            }
            bucket_offsets[prev_b + 1..=b_idx].fill(running_bytes);
            let count = j - i;
            let hdr_words = syncmer_run_header_words(active_shard_id, count);
            running_bytes += ((hdr_words + count) * 2) as u64;
            prev_b = b_idx;
            i = j;
        }
        bucket_offsets[prev_b + 1..=SyncmerBucketId::SPACE].fill(running_bytes);

        let hdr_size = core::mem::size_of::<RawSyncmerIndexHeader>();
        let shards_padded_len = align_up(
            self.shards_meta.len() * core::mem::size_of::<RawSyncmerShardMeta>(),
            CACHE_LINE_ALIGN,
        );
        let boff_padded_len = align_up(
            (SyncmerBucketId::SPACE + 1) * core::mem::size_of::<u64>(),
            CACHE_LINE_ALIGN,
        );
        let shard_meta_offset = hdr_size as u64;
        let bucket_offsets_offset = shard_meta_offset + (shards_padded_len as u64);
        let postings_offset = bucket_offsets_offset + (boff_padded_len as u64);
        let total_section_len =
            align_up((postings_offset + running_bytes) as usize, CACHE_LINE_ALIGN);
        let header = RawSyncmerIndexHeader {
            magic: PVSYNC_MAGIC,
            num_clusters: self.num_clusters,
            num_shards: self.shards_meta.len() as u32,
            num_buckets: SyncmerBucketId::SPACE as u32,
            shard_meta_offset,
            bucket_offsets_offset,
            postings_offset,
            postings_byte_len: running_bytes,
            reserved: 0,
        };

        let mut out = Vec::with_capacity(total_section_len);
        out.extend_from_slice(bytemuck::bytes_of(&header));
        let shards_bytes: &[u8] = bytemuck::cast_slice(&self.shards_meta);
        out.extend_from_slice(shards_bytes);
        out.resize(out.len() + (shards_padded_len - shards_bytes.len()), 0);
        let boff_bytes: &[u8] = bytemuck::cast_slice(&bucket_offsets);
        out.extend_from_slice(boff_bytes);
        out.resize(out.len() + (boff_padded_len - boff_bytes.len()), 0);
        drop(bucket_offsets);

        let mut cur = 0usize;
        while cur < postings.len() {
            let b_u32 = postings[cur].0;
            let mut end = cur + 1;
            while end < postings.len() && postings[end].0 == b_u32 {
                end += 1;
            }
            let count = end - cur;
            let _ = u16::try_from(count - 1)?;
            let (hdr_buf, hdr_len) = encode_syncmer_run_header(active_shard_id, count);
            for &w in &hdr_buf[..hdr_len] {
                out.extend_from_slice(&w.to_le_bytes());
            }
            for &(_, local_cid) in &postings[cur..end] {
                out.extend_from_slice(&local_cid.to_le_bytes());
            }
            cur = end;
        }
        out.resize(total_section_len, 0);
        debug_assert_eq!(out.len(), total_section_len);
        self.cur_shard_postings = Vec::new();
        self.bucket_byte_lens = Vec::new();
        Ok(out)
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "SyncmerIndex section byte length fits in 64-bit usize and shard/bucket counts fit in u32"
    )]
    fn compute_layout_and_header(&self) -> SyncmerIndexLayout {
        let hdr_size = core::mem::size_of::<RawSyncmerIndexHeader>(); // 64B
        let shards_padded_len = align_up(
            self.shards_meta.len() * core::mem::size_of::<RawSyncmerShardMeta>(),
            CACHE_LINE_ALIGN,
        );
        let boff_padded_len = align_up(
            (SyncmerBucketId::SPACE + 1) * core::mem::size_of::<u64>(),
            CACHE_LINE_ALIGN,
        );
        let shard_meta_offset = hdr_size as u64;
        let bucket_offsets_offset = shard_meta_offset + (shards_padded_len as u64);
        let postings_offset = bucket_offsets_offset + (boff_padded_len as u64);

        let mut bucket_offsets = Vec::with_capacity(SyncmerBucketId::SPACE + 1);
        let mut running_bytes = 0u64;
        bucket_offsets.push(0u64);
        for &b_len in &self.bucket_byte_lens {
            running_bytes += u64::from(b_len);
            bucket_offsets.push(running_bytes);
        }
        let total_section_len =
            align_up((postings_offset + running_bytes) as usize, CACHE_LINE_ALIGN);
        let header = RawSyncmerIndexHeader {
            magic: PVSYNC_MAGIC,
            num_clusters: self.num_clusters,
            num_shards: self.shards_meta.len() as u32,
            num_buckets: SyncmerBucketId::SPACE as u32,
            shard_meta_offset,
            bucket_offsets_offset,
            postings_offset,
            postings_byte_len: running_bytes,
            reserved: 0,
        };
        SyncmerIndexLayout {
            header,
            shards_padded_len,
            boff_padded_len,
            bucket_offsets,
            total_section_len,
        }
    }

    #[must_use]
    pub fn byte_len(&self) -> u64 {
        match &self.finalized {
            FinalizedSyncmerSection::Unbuilt => 0,
            FinalizedSyncmerSection::InMemory(bytes) => bytes.len() as u64,
            FinalizedSyncmerSection::Spooled { byte_len, .. } => *byte_len,
        }
    }

    #[must_use]
    pub fn as_payload(&self) -> SectionPayload<'_> {
        match &self.finalized {
            FinalizedSyncmerSection::Unbuilt => SectionPayload::Slice(&[]),
            FinalizedSyncmerSection::InMemory(bytes) => SectionPayload::Slice(bytes),
            FinalizedSyncmerSection::Spooled {
                file,
                byte_len,
                crc32c,
            } => SectionPayload::Spool {
                file,
                byte_len: *byte_len,
                crc32c: *crc32c,
            },
        }
    }
}

/// Bounded integer IDF weight (`1..=8`) assigned to a query syncmer bucket based on its
/// postings word length relative to the vault's cluster count (`INV-PACKED-SYNCMER-SCORE`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct SyncmerHitWeight(std::num::NonZeroU8);

impl SyncmerHitWeight {
    pub const UNIT: Self = Self(std::num::NonZeroU8::MIN);

    #[inline]
    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "ilog2 of a usize is at most 63, which fits in u8 before clamping to 1..=8"
    )]
    pub const fn from_postings_len(words_len: usize, num_clusters: usize) -> Self {
        let df = if words_len == 0 { 1 } else { words_len };
        let n = if num_clusters == 0 { 1 } else { num_clusters };
        let ratio = n / df;
        let clamped_ratio = if ratio == 0 { 1 } else { ratio };
        let log_w = clamped_ratio.ilog2() as u8;
        let raw = if log_w < 1 {
            1
        } else if log_w > 8 {
            8
        } else {
            log_w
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
}

/// Bit-packed 1-byte Stage-0 shard accumulator entry (`INV-PACKED-SYNCMER-SCORE`):
/// - Bit 7 (`0x80`): `multi_hit_flag` (`true` iff `>= 2` distinct query syncmer buckets matched).
/// - Bits `0..7` (`0x7F`): saturating 7-bit integer IDF score (`1..=127`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct PackedSyncmerScore(u8);

impl PackedSyncmerScore {
    pub const EMPTY: Self = Self(0);
    const MULTI_HIT_MASK: u8 = 0x80;
    const SCORE_MASK: u8 = 0x7F;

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
    pub const fn record_hit(self, weight: SyncmerHitWeight) -> Self {
        let prev_score = self.0 & Self::SCORE_MASK;
        let next_score = prev_score.saturating_add(weight.get());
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
    pub const fn ranking_key(self) -> u8 {
        self.0
    }
}

/// Borrowed slice of sorted shard-local cluster IDs (`0..65,536`) paired with its bucket's
/// integer IDF weight (`SyncmerHitWeight`).
#[derive(Copy, Clone, Debug)]
pub struct ShardRunSlice<'a> {
    pub local_ids: &'a [u16],
    pub weight: SyncmerHitWeight,
}

/// Cohesive CSR table of pre-sliced shard postings runs (`shard_offsets` + `runs`).
#[derive(Debug, Default)]
pub struct PreslicedShardRuns<'a> {
    pub shard_offsets: Vec<u32>,
    pub runs: Vec<ShardRunSlice<'a>>,
}

impl<'a> PreslicedShardRuns<'a> {
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.runs.is_empty()
    }

    #[inline]
    #[must_use]
    pub fn shard_runs(&self, shard_id: usize) -> &[ShardRunSlice<'a>] {
        let start = self.shard_offsets.get(shard_id).copied().unwrap_or(0) as usize;
        let end = self.shard_offsets.get(shard_id + 1).copied().unwrap_or(0) as usize;
        self.runs.get(start..end).unwrap_or(&[])
    }
}

/// Pre-slices the $M$ deduplicated query syncmer buckets by `shard_id` in $O(M \times \text{num\_shards})$
/// time into a flat CSR [`PreslicedShardRuns`] table with integer IDF weights.
fn preslice_bucket_runs_by_shard<'a>(
    view: SyncmerIndexView<'a>,
    query_buckets: &[SyncmerBucketId],
    num_shards: usize,
    num_clusters: usize,
) -> PreslicedShardRuns<'a> {
    let bucket_slices: Vec<(&'a [u16], SyncmerHitWeight)> = query_buckets
        .iter()
        .filter_map(|&b| {
            let words = view.bucket_words(b);
            (!words.is_empty()).then(|| {
                (
                    words,
                    SyncmerHitWeight::from_postings_len(words.len(), num_clusters),
                )
            })
        })
        .collect();
    if bucket_slices.is_empty() {
        return PreslicedShardRuns::default();
    }

    let mut shard_offsets = vec![0u32; num_shards + 1];
    for &(words, _) in &bucket_slices {
        let mut pos = 0usize;
        while let Some((shard_u16, count, payload_pos)) = decode_syncmer_run_header(words, pos) {
            let shard_id = shard_u16 as usize;
            let next_pos = payload_pos.saturating_add(count);
            if next_pos > words.len() {
                break;
            }
            if shard_id < num_shards {
                shard_offsets[shard_id + 1] += 1;
            }
            pos = next_pos;
        }
    }

    let mut total_runs = 0u32;
    for slot in &mut shard_offsets {
        total_runs += *slot;
        *slot = total_runs;
    }
    if total_runs == 0 {
        return PreslicedShardRuns::default();
    }

    let mut runs: Vec<ShardRunSlice<'a>> = vec![
        ShardRunSlice {
            local_ids: &[],
            weight: SyncmerHitWeight::UNIT,
        };
        total_runs as usize
    ];
    for &(words, weight) in &bucket_slices {
        let mut pos = 0usize;
        while let Some((shard_u16, count, payload_pos)) = decode_syncmer_run_header(words, pos) {
            let shard_id = shard_u16 as usize;
            let next_pos = payload_pos.saturating_add(count);
            if next_pos > words.len() {
                break;
            }
            if shard_id < num_shards {
                let dst = shard_offsets[shard_id] as usize;
                runs[dst] = ShardRunSlice {
                    local_ids: &words[payload_pos..next_pos],
                    weight,
                };
                shard_offsets[shard_id] += 1;
            }
            pos = next_pos;
        }
    }
    shard_offsets.copy_within(0..num_shards, 1);
    shard_offsets[0] = 0;
    PreslicedShardRuns {
        shard_offsets,
        runs,
    }
}

/// Outcome of evaluating a 65,536-cluster shard against an optional `candidate_seqs`
/// `RoaringBitmap` (`INV-SHARD-SEQ-RANGE-MONOTONIC` & `INV-SHARD-INVERTED-INTERSECTION-PARITY`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum ShardCandidateGate {
    /// No `candidate_seqs` filter was supplied (`None`).
    Unconstrained,
    /// `candidate_seqs` has zero sequences in the shard's `[start_seq..end_seq)` span.
    Empty,
    /// `candidate_seqs` has `seq_count >= 1` sequences in `[start_seq..end_seq)`.
    Active {
        seq_count: std::num::NonZeroU64,
        start_seq: u32,
        end_seq: u32,
    },
}

/// Evaluates in $O(\log C_{\text{roaring}})$ (`< 50 ns`) whether shard `shard_id` spanning
/// `shard_base..shard_end` intersects `candidate_seqs`, returning its exact
/// in-shard sequence cardinality (`ShardCandidateGate`).
#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "cluster count is bounded by u32::MAX"
)]
fn evaluate_shard_candidate_gate<I: SyncmerClusterIndex + ?Sized>(
    index: &I,
    shard_base: usize,
    shard_cluster_count: usize,
    candidate_seqs: Option<&roaring::RoaringBitmap>,
) -> ShardCandidateGate {
    let total_clusters = index.num_clusters();
    if shard_base >= total_clusters || shard_cluster_count == 0 {
        return ShardCandidateGate::Empty;
    }
    let Some(filter_bm) = candidate_seqs else {
        return ShardCandidateGate::Unconstrained;
    };
    let shard_end = shard_base
        .saturating_add(shard_cluster_count)
        .min(total_clusters);
    let Some(first_cid) = ClusterId::new(shard_base as u32) else {
        return ShardCandidateGate::Empty;
    };
    let Some(last_cid) = ClusterId::new((shard_end - 1) as u32) else {
        return ShardCandidateGate::Empty;
    };
    let start_seq = index.cluster_seq_id_range(first_cid).start;
    let end_seq = index.cluster_seq_id_range(last_cid).end;
    if start_seq >= end_seq {
        return ShardCandidateGate::Empty;
    }
    match std::num::NonZeroU64::new(filter_bm.range_cardinality(start_seq..end_seq)) {
        Some(seq_count) => ShardCandidateGate::Active {
            seq_count,
            start_seq,
            end_seq,
        },
        None => ShardCandidateGate::Empty,
    }
}

/// Resolves the shard-local cluster `0..shard_len` containing `raw_seq_id` starting
/// from the monotonic cursor `*cur_local` using L2-resident exponential (galloping) search.
#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "cluster count is bounded by u32::MAX"
)]
fn advance_shard_cluster_gallop<I: SyncmerClusterIndex + ?Sized>(
    index: &I,
    shard_base: usize,
    shard_len: usize,
    cur_local: &mut usize,
    raw_seq_id: u32,
) -> Option<(usize, core::ops::Range<u32>, u16)> {
    if *cur_local >= shard_len {
        return None;
    }
    let range_at = |local_idx: usize| -> core::ops::Range<u32> {
        ClusterId::new((shard_base + local_idx) as u32)
            .map_or(0..0, |cid| index.cluster_seq_id_range(cid))
    };
    let len_at = |local_idx: usize| -> Option<u16> {
        ClusterId::new((shard_base + local_idx) as u32)
            .and_then(|cid| index.cluster_centroid_len(cid))
    };

    let first_range = range_at(*cur_local);
    if raw_seq_id < first_range.start {
        let mut l = 0usize;
        let mut r = *cur_local;
        while l < r {
            let mid = l + (r - l) / 2;
            if range_at(mid).start <= raw_seq_id {
                l = mid + 1;
            } else {
                r = mid;
            }
        }
        let local_cid = l.checked_sub(1)?;
        let rng = range_at(local_cid);
        if raw_seq_id < rng.end {
            *cur_local = local_cid + 1;
            return Some((local_cid, rng, len_at(local_cid)?));
        }
        return None;
    }
    if raw_seq_id < first_range.end {
        let local_cid = *cur_local;
        *cur_local = local_cid + 1;
        return Some((local_cid, first_range, len_at(local_cid)?));
    }

    let mut lo = *cur_local;
    let mut step = 1usize;
    let mut hi = (lo + step).min(shard_len);
    while hi < shard_len && range_at(hi).start <= raw_seq_id {
        lo = hi;
        step <<= 1;
        hi = (lo + step).min(shard_len);
    }
    let mut l = lo + 1;
    let mut r = hi;
    while l < r {
        let mid = l + (r - l) / 2;
        if range_at(mid).start <= raw_seq_id {
            l = mid + 1;
        } else {
            r = mid;
        }
    }
    let local_cid = l - 1;
    let rng = range_at(local_cid);
    *cur_local = local_cid + 1;
    if raw_seq_id < rng.end {
        Some((local_cid, rng, len_at(local_cid)?))
    } else {
        None
    }
}

/// Generation-stamped Stage-0 shard accumulator entry (`INV-SYNCMER-GEN-SCRATCH-U16-1`):
/// - Bits `8..16`: 8-bit shard evaluation generation tag (`1..=u8::MAX`; `0` = empty/unvisited).
/// - Bits `0..8`: [`PackedSyncmerScore`] (`bit 7` = multi-hit flag, `bits 0..7` = saturating 7-bit IDF score).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
struct StampedSyncmerScore(u16);

impl StampedSyncmerScore {
    const EMPTY: Self = Self(0);

    #[inline]
    const fn first_hit(gen_prefix: u16, weight: u8) -> Self {
        Self(gen_prefix | (weight as u16))
    }

    #[inline]
    const fn with_gen_score(gen_prefix: u16, score: PackedSyncmerScore) -> Self {
        Self(gen_prefix | (score.0 as u16))
    }

    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "diff < 256 guarantees the low 8 bits fit losslessly in u8"
    )]
    const fn unpack_if_gen(self, gen_prefix: u16) -> Option<PackedSyncmerScore> {
        let diff = self.0 ^ gen_prefix;
        if diff < 256 {
            Some(PackedSyncmerScore(diff as u8))
        } else {
            None
        }
    }

    #[inline]
    const fn score_in_gen(self, gen_prefix: u16) -> PackedSyncmerScore {
        match self.unpack_if_gen(gen_prefix) {
            Some(score) => score,
            None => PackedSyncmerScore::EMPTY,
        }
    }

    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "PackedSyncmerScore occupies the low 8 bits of StampedSyncmerScore"
    )]
    const fn active_gen_score(self) -> PackedSyncmerScore {
        PackedSyncmerScore(self.0 as u8)
    }
}

struct SyncmerThreadScratch {
    entries: Box<[StampedSyncmerScore; SYNCMER_SHARD_CLUSTERS]>,
    cur_gen: u8,
    qualified: Box<[u16; SYNCMER_SHARD_CLUSTERS]>,
    qualified_len: usize,
    prosite_scratch: Vec<u16>,
}

impl SyncmerThreadScratch {
    #[inline]
    fn new() -> Self {
        let Ok(entries) = vec![StampedSyncmerScore::EMPTY; SYNCMER_SHARD_CLUSTERS]
            .into_boxed_slice()
            .try_into()
        else {
            unreachable!("vec of length SYNCMER_SHARD_CLUSTERS always converts to boxed array")
        };
        let Ok(qualified) = vec![0u16; SYNCMER_SHARD_CLUSTERS]
            .into_boxed_slice()
            .try_into()
        else {
            unreachable!("vec of length SYNCMER_SHARD_CLUSTERS always converts to boxed array")
        };
        Self {
            entries,
            cur_gen: 1,
            qualified,
            qualified_len: 0,
            prosite_scratch: Vec::with_capacity(256),
        }
    }

    #[inline]
    const fn gen_prefix(&self) -> u16 {
        (self.cur_gen as u16) << 8
    }

    #[inline]
    fn score_at(&self, local_cid: usize) -> PackedSyncmerScore {
        self.entries[local_cid].score_in_gen(self.gen_prefix())
    }

    #[inline]
    fn qualified_slice(&self) -> &[u16] {
        &self.qualified[..self.qualified_len]
    }

    #[inline]
    fn advance_generation(&mut self) {
        if self.cur_gen == u8::MAX {
            self.entries.fill(StampedSyncmerScore::EMPTY);
            self.cur_gen = 1;
        } else {
            self.cur_gen += 1;
        }
        self.qualified_len = 0;
    }

    #[inline]
    fn clear_and_trim_high_water(&mut self) {
        self.advance_generation();
        if self.prosite_scratch.capacity() > SYNCMER_SHARD_CLUSTERS {
            self.prosite_scratch.shrink_to(256);
        }
    }

    #[inline]
    fn accumulate_shard_runs(&mut self, shard_runs: &[ShardRunSlice<'_>], min_syncmer_hits: u8) {
        if min_syncmer_hits >= 2 {
            if min_syncmer_hits == 2 && shard_runs.len() == 2 {
                self.accumulate_two_runs_intersect(shard_runs[0], shard_runs[1]);
            } else {
                self.accumulate_multi_hit_runs(shard_runs);
            }
        } else {
            self.accumulate_single_hit_runs(shard_runs);
        }
    }

    #[inline]
    fn accumulate_two_runs_intersect(&mut self, run0: ShardRunSlice<'_>, run1: ShardRunSlice<'_>) {
        let a = run0.local_ids;
        let b = run1.local_ids;
        let (Some(&a_first), Some(&a_last), Some(&b_first), Some(&b_last)) =
            (a.first(), a.last(), b.first(), b.last())
        else {
            return;
        };
        if a_last < b_first || b_last < a_first {
            return;
        }
        let gen_prefix = self.gen_prefix();
        let combined_score = PackedSyncmerScore::EMPTY
            .record_hit(run0.weight)
            .record_hit(run1.weight);
        let stamped = StampedSyncmerScore::with_gen_score(gen_prefix, combined_score);
        let (small, large) = if a.len() <= b.len() { (a, b) } else { (b, a) };
        let q_len = if large.len() > small.len().saturating_mul(8) {
            intersect_two_runs_gallop(
                small,
                large,
                stamped,
                &mut self.entries,
                &mut self.qualified,
            )
        } else {
            intersect_two_runs_linear(
                small,
                large,
                stamped,
                &mut self.entries,
                &mut self.qualified,
            )
        };
        self.qualified_len = q_len;
    }

    /// Evaluates multi-hit shards (`min_syncmer_hits >= 2`) in a single pass with branchless
    /// qualification append (`INV-SYNCMER-GEN-SCRATCH-U16-1`, `INV-SYNCMER-BRANCHLESS-QUAL-2`,
    /// & `INV-WAVE6-SYNCMER-BRANCHLESS-1`).
    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "low 8 bits of StampedSyncmerScore hold PackedSyncmerScore, and i < SYNCMER_SHARD_CLUSTERS (65,536) fits in u16"
    )]
    fn accumulate_multi_hit_runs(&mut self, shard_runs: &[ShardRunSlice<'_>]) {
        let mut valid_runs = 0usize;
        let mut max_len = 0usize;
        let mut max_run_idx = 0usize;
        let mut second_len = 0usize;
        let mut second_run_idx = 0usize;
        for (r_idx, run) in shard_runs.iter().enumerate() {
            let len = run.local_ids.len();
            if len > 0 {
                valid_runs += 1;
                if len > max_len {
                    second_len = max_len;
                    second_run_idx = max_run_idx;
                    max_len = len;
                    max_run_idx = r_idx;
                } else if len > second_len {
                    second_len = len;
                    second_run_idx = r_idx;
                }
            }
        }
        if valid_runs < 2 {
            return;
        }
        // Assign the largest run (`max_len`) to `first_run_idx` (unconditional seed write with zero
        // reads and zero branches) and the second-largest run to `last_run_idx` (read-only skip when
        // `diff >= 256`).
        let first_run_idx = max_run_idx;
        let last_run_idx = second_run_idx;

        let gen_prefix = self.gen_prefix();
        let entries = &mut *self.entries;
        let qualified = &mut *self.qualified;

        let first_run = &shard_runs[first_run_idx];
        let first_seed_val = StampedSyncmerScore::first_hit(gen_prefix, first_run.weight.get());
        for &local_cid in first_run.local_ids {
            entries[usize::from(local_cid)] = first_seed_val;
        }

        let mut q_len = 0usize;
        for (r_idx, run) in shard_runs.iter().enumerate() {
            if r_idx == first_run_idx || r_idx == last_run_idx {
                continue;
            }
            let w = run.weight.get();
            let w32 = u32::from(w);
            let first_val = StampedSyncmerScore::first_hit(gen_prefix, w);
            for &local_cid in run.local_ids {
                let idx = usize::from(local_cid);
                let raw = entries[idx].0;
                let diff = raw ^ gen_prefix;
                if diff < 256 {
                    qualified[q_len & (SYNCMER_SHARD_CLUSTERS - 1)] = local_cid;
                    q_len += usize::from(diff < 128);
                    let base = ((u32::from(raw) & 0x7F) | 0x80) + w32;
                    let clamp_mask = (base >> 8).wrapping_neg();
                    let multi_low = ((base | clamp_mask) & 0xFF) as u16;
                    entries[idx] = StampedSyncmerScore(gen_prefix | multi_low);
                } else {
                    entries[idx] = first_val;
                }
            }
        }

        let last_run = &shard_runs[last_run_idx];
        let last_w32 = u32::from(last_run.weight.get());
        for &local_cid in last_run.local_ids {
            let idx = usize::from(local_cid);
            let raw = entries[idx].0;
            let diff = raw ^ gen_prefix;
            if diff < 256 {
                qualified[q_len & (SYNCMER_SHARD_CLUSTERS - 1)] = local_cid;
                q_len += usize::from(diff < 128);
                let base = ((u32::from(raw) & 0x7F) | 0x80) + last_w32;
                let clamp_mask = (base >> 8).wrapping_neg();
                let multi_low = ((base | clamp_mask) & 0xFF) as u16;
                entries[idx] = StampedSyncmerScore(gen_prefix | multi_low);
            }
        }

        if q_len == SYNCMER_SHARD_CLUSTERS {
            for (i, slot) in qualified.iter_mut().enumerate() {
                *slot = i as u16;
            }
        }
        self.qualified_len = q_len;
    }

    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "low 8 bits of StampedSyncmerScore hold PackedSyncmerScore"
    )]
    fn accumulate_single_hit_runs(&mut self, shard_runs: &[ShardRunSlice<'_>]) {
        let gen_prefix = self.gen_prefix();
        let entries = &mut *self.entries;
        let qualified = &mut *self.qualified;
        let mut q_len = 0usize;
        for run in shard_runs {
            let w = run.weight.get();
            let first_val = StampedSyncmerScore::first_hit(gen_prefix, w);
            for &local_cid in run.local_ids {
                let idx = usize::from(local_cid);
                let raw = entries[idx].0;
                let diff = raw ^ gen_prefix;
                if diff < 256 {
                    let multi_low =
                        ((raw as u8) | PackedSyncmerScore::MULTI_HIT_MASK).saturating_add(w);
                    entries[idx] = StampedSyncmerScore(gen_prefix | u16::from(multi_low));
                } else {
                    qualified[q_len & (SYNCMER_SHARD_CLUSTERS - 1)] = local_cid;
                    q_len += 1;
                    entries[idx] = first_val;
                }
            }
        }
        self.qualified_len = q_len;
    }
}

#[inline]
fn intersect_two_runs_linear(
    small: &[u16],
    large: &[u16],
    stamped: StampedSyncmerScore,
    entries: &mut [StampedSyncmerScore; SYNCMER_SHARD_CLUSTERS],
    qualified: &mut [u16; SYNCMER_SHARD_CLUSTERS],
) -> usize {
    let (mut i, mut j, mut q_len) = (0usize, 0usize, 0usize);
    while i < small.len() && j < large.len() {
        let va = small[i];
        let vb = large[j];
        if va == vb {
            entries[usize::from(va)] = stamped;
            qualified[q_len & (SYNCMER_SHARD_CLUSTERS - 1)] = va;
            q_len += 1;
            i += 1;
            j += 1;
        } else {
            let a_lt_b = va < vb;
            i += usize::from(a_lt_b);
            j += usize::from(!a_lt_b);
        }
    }
    q_len
}

#[inline]
fn intersect_two_runs_gallop(
    small: &[u16],
    large: &[u16],
    stamped: StampedSyncmerScore,
    entries: &mut [StampedSyncmerScore; SYNCMER_SHARD_CLUSTERS],
    qualified: &mut [u16; SYNCMER_SHARD_CLUSTERS],
) -> usize {
    let (mut j, mut q_len) = (0usize, 0usize);
    for &target in small {
        if j >= large.len() {
            break;
        }
        if large[j] < target {
            let mut step = 1usize;
            let mut lo = j;
            let mut hi = (j + step).min(large.len());
            while hi < large.len() && large[hi] < target {
                lo = hi;
                step <<= 1;
                hi = (lo + step).min(large.len());
            }
            let mut l = lo + 1;
            let mut r = hi;
            while l < r {
                let mid = l + (r - l) / 2;
                if large[mid] < target {
                    l = mid + 1;
                } else {
                    r = mid;
                }
            }
            j = l;
            if j >= large.len() {
                break;
            }
        }
        if large[j] == target {
            entries[usize::from(target)] = stamped;
            qualified[q_len & (SYNCMER_SHARD_CLUSTERS - 1)] = target;
            q_len += 1;
            j += 1;
        }
    }
    q_len
}

thread_local! {
    static TLS_SYNCMER_SCRATCH: std::cell::Cell<Option<SyncmerThreadScratch>> =
        const { std::cell::Cell::new(None) };
}

struct TlsSyncmerScratchGuard {
    scratch: Option<SyncmerThreadScratch>,
}

impl TlsSyncmerScratchGuard {
    #[inline]
    fn acquire() -> Self {
        let scratch = TLS_SYNCMER_SCRATCH
            .with(std::cell::Cell::take)
            .unwrap_or_else(SyncmerThreadScratch::new);
        Self {
            scratch: Some(scratch),
        }
    }

    #[inline]
    fn get_mut(&mut self) -> &mut SyncmerThreadScratch {
        match self.scratch.as_mut() {
            Some(s) => s,
            None => unreachable!("TlsSyncmerScratchGuard always holds Some until Drop"),
        }
    }
}

impl Drop for TlsSyncmerScratchGuard {
    #[inline]
    fn drop(&mut self) {
        if let Some(mut scratch) = self.scratch.take() {
            scratch.clear_and_trim_high_water();
            TLS_SYNCMER_SCRATCH.with(|cell| cell.set(Some(scratch)));
        }
    }
}

#[inline]
fn with_tls_syncmer_scratch<R, F: FnOnce(&mut SyncmerThreadScratch) -> R>(f: F) -> R {
    let mut guard = TlsSyncmerScratchGuard::acquire();
    f(guard.get_mut())
}

struct SyncmerShardQueryCtx<'a, I: SyncmerClusterIndex + ?Sized> {
    index: &'a I,
    candidate_seqs: Option<&'a roaring::RoaringBitmap>,
    excluded_clusters: Option<&'a roaring::RoaringBitmap>,
    min_syncmer_hits: u8,
    min_centroid_len: u16,
    max_centroid_len: u16,
}

/// Evaluates the shard intersection from the `candidate_seqs` side (`seq_count < active_cids.len()`)
/// in $O(|S_{\text{shard}}| \log(\Delta c))$ time (`INV-SHARD-INVERTED-INTERSECTION-PARITY`).
#[expect(
    clippy::cast_possible_truncation,
    reason = "shard_base + local_cid is bounded by total cluster count <= u32::MAX"
)]
fn collect_shard_hits_by_candidates<I: SyncmerClusterIndex + ?Sized>(
    ctx: &SyncmerShardQueryCtx<'_, I>,
    shard_base: usize,
    shard_len: usize,
    state: &SyncmerThreadScratch,
    bm: &roaring::RoaringBitmap,
    seq_bounds: (u32, u32),
    out_hits: &mut pvault_core::sort::TopKU64Selector,
) {
    let (start_seq, end_seq) = seq_bounds;
    let mut cur_local = 0usize;
    let mut iter = bm.iter();
    if start_seq > 0 {
        iter.advance_to(start_seq);
    }
    let mut pending_seq = iter.next();
    while let Some(raw_seq_id) = pending_seq {
        if raw_seq_id >= end_seq {
            break;
        }
        let Some((local_cid, rng, centroid_len)) = advance_shard_cluster_gallop(
            ctx.index,
            shard_base,
            shard_len,
            &mut cur_local,
            raw_seq_id,
        ) else {
            pending_seq = iter.next();
            continue;
        };
        let score = state.score_at(local_cid);
        let c_idx_u32 = (shard_base + local_cid) as u32;
        if score.meets_min_hits(ctx.min_syncmer_hits)
            && (ctx.min_centroid_len..=ctx.max_centroid_len).contains(&centroid_len)
            && ctx
                .excluded_clusters
                .is_none_or(|ex| !ex.contains(c_idx_u32))
        {
            out_hits.push(u32::from(!score.ranking_key()), c_idx_u32);
        }
        let cluster_end_seq = rng.end;
        if cluster_end_seq >= end_seq {
            break;
        }
        let next_cand = iter.next();
        if next_cand.is_some_and(|cand| cand < cluster_end_seq) {
            iter.advance_to(cluster_end_seq);
            pending_seq = iter.next();
        } else {
            pending_seq = next_cand;
        }
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "c_idx = shard_base + idx is bounded by total cluster count <= u32::MAX"
)]
fn evaluate_syncmer_shard_with_cached_gate<I: SyncmerClusterIndex + ?Sized>(
    state: &mut SyncmerThreadScratch,
    out_hits: &mut pvault_core::sort::TopKU64Selector,
    ctx: &SyncmerShardQueryCtx<'_, I>,
    shard_id: usize,
    shard_info: RawSyncmerShardMeta,
    shard_runs: &[ShardRunSlice<'_>],
    cached_gate: &mut Option<ShardCandidateGate>,
) {
    if shard_runs.len() < usize::from(ctx.min_syncmer_hits)
        || shard_info.max_centroid_len < ctx.min_centroid_len
        || shard_info.min_centroid_len > ctx.max_centroid_len
    {
        return;
    }
    let shard_base = shard_id * SYNCMER_SHARD_CLUSTERS;
    let shard_count = shard_info.cluster_count() as usize;
    let gate = *cached_gate.get_or_insert_with(|| {
        evaluate_shard_candidate_gate(ctx.index, shard_base, shard_count, ctx.candidate_seqs)
    });
    if matches!(gate, ShardCandidateGate::Empty) {
        return;
    }

    state.accumulate_shard_runs(shard_runs, ctx.min_syncmer_hits);

    let active_len = state.qualified_len;
    if active_len > 0 {
        if let ShardCandidateGate::Active {
            seq_count,
            start_seq,
            end_seq,
        } = gate
            && let Some(bm) = ctx.candidate_seqs
            && seq_count.get() < active_len as u64
        {
            let shard_len = shard_base
                .saturating_add(shard_count)
                .min(ctx.index.num_clusters())
                .saturating_sub(shard_base);
            collect_shard_hits_by_candidates(
                ctx,
                shard_base,
                shard_len,
                state,
                bm,
                (start_seq, end_seq),
                out_hits,
            );
        } else {
            for &local_cid in state.qualified_slice() {
                let idx = local_cid as usize;
                let score = state.entries[idx].active_gen_score();
                debug_assert_eq!(score, state.score_at(idx));
                let c_idx = shard_base + idx;
                let c_idx_u32 = c_idx as u32;
                let primary = u32::from(!score.ranking_key());
                let key = (u64::from(primary) << 32) | u64::from(c_idx_u32);
                if key >= out_hits.threshold() {
                    continue;
                }
                if ctx
                    .excluded_clusters
                    .is_some_and(|ex| ex.contains(c_idx_u32))
                {
                    continue;
                }
                let Some(cid) = ClusterId::new(c_idx_u32) else {
                    continue;
                };
                if let Some(c_len) = ctx.index.cluster_centroid_len(cid)
                    && (ctx.min_centroid_len..=ctx.max_centroid_len).contains(&c_len)
                    && ctx.candidate_seqs.is_none_or(|bm| {
                        bm.range_cardinality(ctx.index.cluster_seq_id_range(cid)) > 0
                    })
                {
                    out_hits.push_raw_u64(key);
                }
            }
        }
    }

    state.advance_generation();
}

#[inline]
fn evaluate_syncmer_shard<I: SyncmerClusterIndex + ?Sized>(
    state: &mut SyncmerThreadScratch,
    out_hits: &mut pvault_core::sort::TopKU64Selector,
    ctx: &SyncmerShardQueryCtx<'_, I>,
    shard_id: usize,
    shard_info: RawSyncmerShardMeta,
    shard_runs: &[ShardRunSlice<'_>],
) {
    let mut cached_gate = None;
    evaluate_syncmer_shard_with_cached_gate(
        state,
        out_hits,
        ctx,
        shard_id,
        shard_info,
        shard_runs,
        &mut cached_gate,
    );
}

/// Trait abstracting `PinnedIndexView` or raw `&[RawClusterMeta]` slices for `SyncmerIndex` Stage 0 prefiltering.
pub trait SyncmerClusterIndex: Sync {
    fn num_clusters(&self) -> usize;
    fn cluster_centroid_len(&self, cid: ClusterId) -> Option<u16>;
    fn cluster_seq_id_range(&self, cid: ClusterId) -> core::ops::Range<u32>;
}

impl SyncmerClusterIndex for PinnedIndexView<'_> {
    #[inline]
    fn num_clusters(&self) -> usize {
        Self::num_clusters(self)
    }

    #[inline]
    fn cluster_centroid_len(&self, cid: ClusterId) -> Option<u16> {
        Self::cluster_centroid_len(self, cid)
    }

    #[inline]
    fn cluster_seq_id_range(&self, cid: ClusterId) -> core::ops::Range<u32> {
        Self::cluster_seq_id_range(self, cid)
    }
}

impl SyncmerClusterIndex for [pvault_core::types::RawClusterMeta] {
    #[inline]
    fn num_clusters(&self) -> usize {
        self.len()
    }

    #[inline]
    fn cluster_centroid_len(&self, cid: ClusterId) -> Option<u16> {
        self.get(cid.get() as usize).map(|m| m.centroid_len)
    }

    #[inline]
    fn cluster_seq_id_range(&self, cid: ClusterId) -> core::ops::Range<u32> {
        self.get(cid.get() as usize)
            .map_or(0..0, pvault_core::types::RawClusterMeta::seq_id_range)
    }
}

impl SyncmerClusterIndex for Vec<pvault_core::types::RawClusterMeta> {
    #[inline]
    fn num_clusters(&self) -> usize {
        self.as_slice().len()
    }

    #[inline]
    fn cluster_centroid_len(&self, cid: ClusterId) -> Option<u16> {
        self.as_slice().cluster_centroid_len(cid)
    }

    #[inline]
    fn cluster_seq_id_range(&self, cid: ClusterId) -> core::ops::Range<u32> {
        self.as_slice().cluster_seq_id_range(cid)
    }
}

/// Specification for a single Stage-0 syncmer bucket query within a fused batch
/// (`INV-SYNCMER-FUSED-STAGE0-1`).
#[derive(Copy, Clone, Debug)]
pub struct SyncmerBatchQuerySpec<'a> {
    pub buckets: &'a [SyncmerBucketId],
    pub query_len: usize,
    pub centroid_len_bounds: Option<(u16, u16)>,
    pub excluded_clusters: Option<&'a roaring::RoaringBitmap>,
    pub shortlist_gate: usize,
}

struct PreslicedBatchShardRuns<'a> {
    cell_offsets: Vec<u32>,
    runs: Vec<ShardRunSlice<'a>>,
    num_queries: usize,
}

impl<'a> PreslicedBatchShardRuns<'a> {
    #[inline]
    fn shard_has_any_runs(&self, shard_id: usize) -> bool {
        let base = shard_id * self.num_queries;
        let start = self.cell_offsets.get(base).copied().unwrap_or(0);
        let end = self
            .cell_offsets
            .get(base + self.num_queries)
            .copied()
            .unwrap_or(0);
        start < end
    }

    #[inline]
    fn cell_runs(&self, shard_id: usize, query_idx: usize) -> &[ShardRunSlice<'a>] {
        let cell = shard_id * self.num_queries + query_idx;
        let start = self.cell_offsets.get(cell).copied().unwrap_or(0) as usize;
        let end = self.cell_offsets.get(cell + 1).copied().unwrap_or(0) as usize;
        self.runs.get(start..end).unwrap_or(&[])
    }
}

struct UniqueBatchBucket<'a> {
    words: &'a [u16],
    weight: SyncmerHitWeight,
    group_start: usize,
    group_end: usize,
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "active query count in a Stage-0 batch is <= u16::MAX"
)]
fn collect_unique_batch_buckets<'a>(
    view: SyncmerIndexView<'a>,
    specs: &[SyncmerBatchQuerySpec<'_>],
    active_indices: &[usize],
    num_clusters: usize,
) -> (Vec<(SyncmerBucketId, u16)>, Vec<UniqueBatchBucket<'a>>) {
    let total_bucket_refs: usize = active_indices
        .iter()
        .map(|&idx| specs[idx].buckets.len())
        .sum();
    let mut pairs: Vec<(SyncmerBucketId, u16)> = Vec::with_capacity(total_bucket_refs);
    for (q_idx, &spec_idx) in active_indices.iter().enumerate() {
        let q_u16 = q_idx as u16;
        for &b in specs[spec_idx].buckets {
            pairs.push((b, q_u16));
        }
    }
    pairs.sort_unstable_by_key(|&(b, q_u16)| (b.get(), q_u16));

    let mut unique_buckets: Vec<UniqueBatchBucket<'a>> = Vec::with_capacity(pairs.len());
    let mut i = 0usize;
    while i < pairs.len() {
        let b = pairs[i].0;
        let mut j = i + 1;
        while j < pairs.len() && pairs[j].0 == b {
            j += 1;
        }
        let words = view.bucket_words(b);
        if !words.is_empty() {
            let weight = SyncmerHitWeight::from_postings_len(words.len(), num_clusters);
            unique_buckets.push(UniqueBatchBucket {
                words,
                weight,
                group_start: i,
                group_end: j,
            });
        }
        i = j;
    }
    (pairs, unique_buckets)
}

#[derive(Copy, Clone)]
struct DecodedBucketShardRun<'a> {
    shard_id: u16,
    slice: ShardRunSlice<'a>,
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "total decoded shard runs across unique batch buckets fits in u32"
)]
fn preslice_batch_bucket_runs_by_shard<'a>(
    view: SyncmerIndexView<'a>,
    specs: &[SyncmerBatchQuerySpec<'_>],
    active_indices: &[usize],
    num_shards: usize,
    num_clusters: usize,
) -> PreslicedBatchShardRuns<'a> {
    let num_queries = active_indices.len();
    let (pairs, unique_buckets) =
        collect_unique_batch_buckets(view, specs, active_indices, num_clusters);

    let num_cells = num_shards * num_queries;
    let mut cell_offsets = vec![0u32; num_cells + 1];
    let mut bucket_run_offsets: Vec<u32> = Vec::with_capacity(unique_buckets.len() + 1);
    let mut decoded_runs: Vec<DecodedBucketShardRun<'a>> =
        Vec::with_capacity(unique_buckets.len().saturating_mul(32));
    bucket_run_offsets.push(0);

    for ub in &unique_buckets {
        let group = &pairs[ub.group_start..ub.group_end];
        let mut pos = 0usize;
        while let Some((shard_u16, count, payload_pos)) = decode_syncmer_run_header(ub.words, pos) {
            let shard_id = shard_u16 as usize;
            let next_pos = payload_pos.saturating_add(count);
            if next_pos > ub.words.len() {
                break;
            }
            if shard_id < num_shards {
                decoded_runs.push(DecodedBucketShardRun {
                    shard_id: shard_u16,
                    slice: ShardRunSlice {
                        local_ids: &ub.words[payload_pos..next_pos],
                        weight: ub.weight,
                    },
                });
                let row_base = shard_id * num_queries;
                for &(_, q_u16) in group {
                    cell_offsets[row_base + usize::from(q_u16) + 1] += 1;
                }
            }
            pos = next_pos;
        }
        bucket_run_offsets.push(decoded_runs.len() as u32);
    }

    let mut total_runs = 0u32;
    for slot in &mut cell_offsets {
        total_runs += *slot;
        *slot = total_runs;
    }
    if total_runs == 0 {
        return PreslicedBatchShardRuns {
            cell_offsets,
            runs: Vec::new(),
            num_queries,
        };
    }

    let mut runs: Vec<ShardRunSlice<'a>> = vec![
        ShardRunSlice {
            local_ids: &[],
            weight: SyncmerHitWeight::UNIT,
        };
        total_runs as usize
    ];
    for (ub_idx, ub) in unique_buckets.iter().enumerate() {
        let group = &pairs[ub.group_start..ub.group_end];
        let run_start = bucket_run_offsets[ub_idx] as usize;
        let run_end = bucket_run_offsets[ub_idx + 1] as usize;
        for decoded in &decoded_runs[run_start..run_end] {
            let row_base = (decoded.shard_id as usize) * num_queries;
            for &(_, q_u16) in group {
                let cell = row_base + usize::from(q_u16);
                let dst = cell_offsets[cell] as usize;
                runs[dst] = decoded.slice;
                cell_offsets[cell] += 1;
            }
        }
    }
    cell_offsets.copy_within(0..num_cells, 1);
    cell_offsets[0] = 0;

    PreslicedBatchShardRuns {
        cell_offsets,
        runs,
        num_queries,
    }
}

fn build_batch_query_ctxs<'a, I: SyncmerClusterIndex + ?Sized>(
    specs: &[SyncmerBatchQuerySpec<'a>],
    active_indices: &[usize],
    index: &'a I,
    candidate_seqs: Option<&'a roaring::RoaringBitmap>,
    total_clusters: usize,
) -> Vec<SyncmerShardQueryCtx<'a, I>> {
    active_indices
        .iter()
        .map(|&spec_idx| {
            let spec = &specs[spec_idx];
            let (min_centroid_len, max_centroid_len) = spec
                .centroid_len_bounds
                .unwrap_or_else(|| homolog_centroid_len_bounds(spec.query_len));
            let min_syncmer_hits: u8 =
                if spec.buckets.len() >= 12 && total_clusters > SYNCMER_SHARD_CLUSTERS {
                    2
                } else {
                    1
                };
            SyncmerShardQueryCtx {
                index,
                candidate_seqs,
                excluded_clusters: spec.excluded_clusters,
                min_syncmer_hits,
                min_centroid_len,
                max_centroid_len,
            }
        })
        .collect()
}

/// Evaluates a batch of Stage-0 `SyncmerIndex` bucket queries in a single deduplicated preslicing
/// pass and a single `(0..num_shards)` Rayon parallel loop (`INV-SYNCMER-FUSED-STAGE0-1`).
///
/// Shares `evaluate_shard_candidate_gate` and L2/L3-resident `ClusterDir` metadata across all
/// queries in each shard while producing per-query candidate lists identical to calling
/// [`query_syncmer_shortlist_from_buckets`] individually.
#[must_use]
pub fn query_syncmer_shortlist_batch<I: SyncmerClusterIndex + ?Sized>(
    view: SyncmerIndexView<'_>,
    specs: &[SyncmerBatchQuerySpec<'_>],
    index: &I,
    candidate_seqs: Option<&roaring::RoaringBitmap>,
) -> Vec<Option<Vec<usize>>> {
    let mut results: Vec<Option<Vec<usize>>> = vec![None; specs.len()];
    let total_clusters = index.num_clusters();
    let num_shards = view.shards().len();
    if specs.is_empty() || num_shards == 0 {
        return results;
    }

    let active_indices: Vec<usize> = specs
        .iter()
        .enumerate()
        .filter_map(|(idx, spec)| {
            (spec.query_len >= SYNCMER_BYPASS_QUERY_LEN
                && total_clusters > spec.shortlist_gate
                && !spec.buckets.is_empty())
            .then_some(idx)
        })
        .collect();
    if active_indices.is_empty() {
        return results;
    }

    let presliced = preslice_batch_bucket_runs_by_shard(
        view,
        specs,
        &active_indices,
        num_shards,
        total_clusters,
    );
    if presliced.runs.is_empty() {
        for &spec_idx in &active_indices {
            results[spec_idx] = Some(Vec::new());
        }
        return results;
    }

    let query_ctxs = build_batch_query_ctxs(
        specs,
        &active_indices,
        index,
        candidate_seqs,
        total_clusters,
    );
    let init_selectors = || -> Vec<pvault_core::sort::TopKU64Selector> {
        active_indices
            .iter()
            .map(|&spec_idx| {
                pvault_core::sort::TopKU64Selector::with_capacity(specs[spec_idx].shortlist_gate)
            })
            .collect()
    };

    let shards_meta = view.shards();
    let merged_selectors = (0..num_shards)
        .into_par_iter()
        .with_min_len(16)
        .fold(init_selectors, |mut out_selectors, shard_id| {
            if !presliced.shard_has_any_runs(shard_id) {
                return out_selectors;
            }
            let shard_info = shards_meta[shard_id];
            with_tls_syncmer_scratch(|state| {
                let mut cached_gate: Option<ShardCandidateGate> = None;
                for (q_idx, (ctx, sel)) in
                    query_ctxs.iter().zip(out_selectors.iter_mut()).enumerate()
                {
                    let runs = presliced.cell_runs(shard_id, q_idx);
                    if runs.is_empty() {
                        continue;
                    }
                    evaluate_syncmer_shard_with_cached_gate(
                        state,
                        sel,
                        ctx,
                        shard_id,
                        shard_info,
                        runs,
                        &mut cached_gate,
                    );
                    if matches!(cached_gate, Some(ShardCandidateGate::Empty)) {
                        break;
                    }
                }
            });
            out_selectors
        })
        .reduce(init_selectors, |lhs, rhs| {
            lhs.into_iter()
                .zip(rhs)
                .map(|(a, b)| pvault_core::sort::TopKU64Selector::merge(a, b))
                .collect()
        });

    for (spec_idx, sel) in active_indices.into_iter().zip(merged_selectors) {
        results[spec_idx] = Some(sel.into_id_sorted_usize_vec());
    }
    results
}

/// Evaluates Stage-0 `SyncmerIndex` shortlisting from a [`SyncmerBatchQuerySpec`], honoring
/// explicit `centroid_len_bounds` when set (`INV-MULTIDOMAIN-QUERY-COVERAGE`).
#[must_use]
pub fn query_syncmer_shortlist_for_spec<I: SyncmerClusterIndex + ?Sized>(
    view: SyncmerIndexView<'_>,
    spec: &SyncmerBatchQuerySpec<'_>,
    index: &I,
    candidate_seqs: Option<&roaring::RoaringBitmap>,
) -> Option<Vec<usize>> {
    let total_clusters = index.num_clusters();
    if spec.query_len < SYNCMER_BYPASS_QUERY_LEN || total_clusters <= spec.shortlist_gate {
        return None;
    }
    let num_shards = view.shards().len();
    if spec.buckets.is_empty() || num_shards == 0 {
        return None;
    }
    let presliced = preslice_bucket_runs_by_shard(view, spec.buckets, num_shards, total_clusters);
    if presliced.is_empty() {
        return Some(Vec::new());
    }
    let (min_centroid_len, max_centroid_len) = spec
        .centroid_len_bounds
        .unwrap_or_else(|| homolog_centroid_len_bounds(spec.query_len));
    let min_syncmer_hits: u8 =
        if spec.buckets.len() >= 12 && total_clusters > SYNCMER_SHARD_CLUSTERS {
            2
        } else {
            1
        };
    let shards_meta = view.shards();
    let query_ctx = SyncmerShardQueryCtx {
        index,
        candidate_seqs,
        excluded_clusters: spec.excluded_clusters,
        min_syncmer_hits,
        min_centroid_len,
        max_centroid_len,
    };

    let shortlist_gate = spec.shortlist_gate;
    let merged_selector = (0..num_shards)
        .into_par_iter()
        .with_min_len(16)
        .fold(
            || pvault_core::sort::TopKU64Selector::with_capacity(shortlist_gate),
            |mut out_hits, shard_id| {
                with_tls_syncmer_scratch(|state| {
                    evaluate_syncmer_shard(
                        state,
                        &mut out_hits,
                        &query_ctx,
                        shard_id,
                        shards_meta[shard_id],
                        presliced.shard_runs(shard_id),
                    );
                });
                out_hits
            },
        )
        .reduce(
            || pvault_core::sort::TopKU64Selector::with_capacity(shortlist_gate),
            pvault_core::sort::TopKU64Selector::merge,
        );

    Some(merged_selector.into_id_sorted_usize_vec())
}

/// Evaluates Stage-0 `SyncmerIndex` shortlisting from pre-extracted (or PSSM-expanded / `State3Di`)
/// deduplicated `query_buckets` with optional `candidate_seqs` and `excluded_clusters` filtering
/// (`INV-PASS2-PSSM-SYNCMER-EXPAND-3` & `INV-P3D-3DI-SYNCMER-SHORTLIST-1`).
#[must_use]
pub fn query_syncmer_shortlist_from_buckets<I: SyncmerClusterIndex + ?Sized>(
    view: SyncmerIndexView<'_>,
    query_buckets: &[SyncmerBucketId],
    query_len: usize,
    index: &I,
    candidate_seqs: Option<&roaring::RoaringBitmap>,
    excluded_clusters: Option<&roaring::RoaringBitmap>,
    shortlist_gate: usize,
) -> Option<Vec<usize>> {
    let spec = SyncmerBatchQuerySpec {
        buckets: query_buckets,
        query_len,
        centroid_len_bounds: None,
        excluded_clusters,
        shortlist_gate,
    };
    query_syncmer_shortlist_for_spec(view, &spec, index, candidate_seqs)
}

#[must_use]
pub fn query_syncmer_shortlist<I: SyncmerClusterIndex + ?Sized>(
    view: SyncmerIndexView<'_>,
    query: &[pvault_core::types::Residue],
    index: &I,
    candidate_seqs: Option<&roaring::RoaringBitmap>,
) -> Option<Vec<usize>> {
    query_syncmer_shortlist_with_gate(view, query, index, candidate_seqs, SYNCMER_SHORTLIST_GATE)
}

#[must_use]
pub fn query_syncmer_shortlist_with_bounds<I: SyncmerClusterIndex + ?Sized>(
    view: SyncmerIndexView<'_>,
    query: &[pvault_core::types::Residue],
    index: &I,
    candidate_seqs: Option<&roaring::RoaringBitmap>,
    centroid_len_bounds: (u16, u16),
    shortlist_gate: usize,
) -> Option<Vec<usize>> {
    let total_clusters = index.num_clusters();
    if query.len() < SYNCMER_BYPASS_QUERY_LEN || total_clusters <= shortlist_gate {
        return None;
    }
    let mut query_buckets = Vec::with_capacity(query.len());
    extract_open_syncmers_residues(query, &mut query_buckets);
    let spec = SyncmerBatchQuerySpec {
        buckets: &query_buckets,
        query_len: query.len(),
        centroid_len_bounds: Some(centroid_len_bounds),
        excluded_clusters: None,
        shortlist_gate,
    };
    query_syncmer_shortlist_for_spec(view, &spec, index, candidate_seqs)
}

#[must_use]
pub fn query_syncmer_shortlist_with_gate<I: SyncmerClusterIndex + ?Sized>(
    view: SyncmerIndexView<'_>,
    query: &[pvault_core::types::Residue],
    index: &I,
    candidate_seqs: Option<&roaring::RoaringBitmap>,
    shortlist_gate: usize,
) -> Option<Vec<usize>> {
    query_syncmer_shortlist_with_bounds(
        view,
        query,
        index,
        candidate_seqs,
        homolog_centroid_len_bounds(query.len()),
        shortlist_gate,
    )
}

#[inline]
fn intersect_sorted_u16_slices(a: &[u16], b: &[u16], out: &mut Vec<u16>) {
    out.clear();
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        let (va, vb) = (a[i], b[j]);
        match va.cmp(&vb) {
            core::cmp::Ordering::Equal => {
                out.push(va);
                i += 1;
                j += 1;
            }
            core::cmp::Ordering::Less => i += 1,
            core::cmp::Ordering::Greater => j += 1,
        }
    }
}

#[inline]
fn retain_sorted_u16_intersection(acc: &mut Vec<u16>, other: &[u16]) {
    let mut j = 0usize;
    acc.retain(|&v| {
        while j < other.len() && other[j] < v {
            j += 1;
        }
        j < other.len() && other[j] == v
    });
}

struct PrositeStrictAnchorShardCtx<'a> {
    index: &'a PinnedIndexView<'a>,
    candidate_seqs: Option<&'a roaring::RoaringBitmap>,
    req_runs: usize,
    min_len_u16: u16,
}

fn evaluate_prosite_strict_anchor_shard(
    ctx: &PrositeStrictAnchorShardCtx<'_>,
    shard_id: usize,
    shard_info: RawSyncmerShardMeta,
    shard_runs: &[ShardRunSlice<'_>],
    scratch_ids: &mut Vec<u16>,
    out_hits: &mut Vec<usize>,
) {
    if shard_info.max_centroid_len < ctx.min_len_u16 || shard_runs.len() < ctx.req_runs {
        return;
    }

    let active_local_ids: &[u16] = if ctx.req_runs == 1 {
        shard_runs[0].local_ids
    } else {
        let mut min_idx = 0usize;
        let mut second_idx = 1usize;
        if shard_runs[1].local_ids.len() < shard_runs[0].local_ids.len() {
            min_idx = 1;
            second_idx = 0;
        }
        for (idx, r) in shard_runs.iter().enumerate().skip(2) {
            if r.local_ids.len() < shard_runs[min_idx].local_ids.len() {
                second_idx = min_idx;
                min_idx = idx;
            } else if r.local_ids.len() < shard_runs[second_idx].local_ids.len() {
                second_idx = idx;
            }
        }
        intersect_sorted_u16_slices(
            shard_runs[min_idx].local_ids,
            shard_runs[second_idx].local_ids,
            scratch_ids,
        );
        for (idx, r) in shard_runs.iter().enumerate() {
            if scratch_ids.is_empty() {
                break;
            }
            if idx != min_idx && idx != second_idx {
                retain_sorted_u16_intersection(scratch_ids, r.local_ids);
            }
        }
        scratch_ids.as_slice()
    };
    if active_local_ids.is_empty() {
        return;
    }

    let shard_base = shard_id * SYNCMER_SHARD_CLUSTERS;
    if active_local_ids.len() > 4
        && matches!(
            evaluate_shard_candidate_gate(
                ctx.index,
                shard_base,
                shard_info.cluster_count() as usize,
                ctx.candidate_seqs,
            ),
            ShardCandidateGate::Empty
        )
    {
        return;
    }

    for &local_cid in active_local_ids {
        let c_idx = shard_base + (local_cid as usize);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "cluster count is bounded by u32::MAX"
        )]
        let Some(cid) = ClusterId::new(c_idx as u32) else {
            continue;
        };
        if let Some(c_len) = ctx.index.cluster_centroid_len(cid)
            && c_len >= ctx.min_len_u16
            && ctx
                .candidate_seqs
                .is_none_or(|bm| bm.range_cardinality(ctx.index.cluster_seq_id_range(cid)) > 0)
        {
            out_hits.push(c_idx);
        }
    }
}

/// Exact context-free `SyncmerIndex` intersection prefilter for PROSITE patterns that contain
/// `>= 1` strictly context-free (`t = 2`) Open Syncmer anchors.
///
/// Scans only shards with `max_centroid_len >= pattern_min_len` that contain **all** `strict_anchors`
/// (with zero upper centroid length bound and zero `SYNCMER_SHORTLIST_GATE` truncation), returning
/// candidate cluster indices in strictly ascending order.
#[must_use]
pub fn query_prosite_strict_anchor_clusters(
    view: SyncmerIndexView<'_>,
    strict_anchors: &[SyncmerBucketId],
    pattern_min_len: usize,
    index: &PinnedIndexView<'_>,
    candidate_seqs: Option<&roaring::RoaringBitmap>,
) -> Option<Vec<usize>> {
    let num_shards = view.shards().len();
    if strict_anchors.is_empty() || num_shards == 0 {
        return None;
    }
    for &b in strict_anchors {
        if view.bucket_words(b).is_empty() {
            return Some(Vec::new());
        }
    }
    let presliced =
        preslice_bucket_runs_by_shard(view, strict_anchors, num_shards, index.num_clusters());
    if presliced.is_empty() {
        return Some(Vec::new());
    }

    let shard_ctx = PrositeStrictAnchorShardCtx {
        index,
        candidate_seqs,
        req_runs: strict_anchors.len(),
        min_len_u16: u16::try_from(pattern_min_len).unwrap_or(u16::MAX),
    };
    let shards_meta = view.shards();

    let candidates: Vec<usize> = (0..num_shards)
        .into_par_iter()
        .with_min_len(16)
        .fold(
            || Vec::with_capacity(256),
            |mut out_hits, shard_id| {
                with_tls_syncmer_scratch(|state| {
                    evaluate_prosite_strict_anchor_shard(
                        &shard_ctx,
                        shard_id,
                        shards_meta[shard_id],
                        presliced.shard_runs(shard_id),
                        &mut state.prosite_scratch,
                        &mut out_hits,
                    );
                });
                out_hits
            },
        )
        .reduce(Vec::new, |mut a, mut b| {
            a.append(&mut b);
            a
        });

    Some(candidates)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pvault_core::types::RawClusterMeta;

    #[test]
    fn test_packed_syncmer_score_multi_hit_and_saturation() {
        assert_eq!(core::mem::size_of::<Option<SyncmerHitWeight>>(), 1);
        let w_max = SyncmerHitWeight::from_postings_len(1, 1_000_000);
        assert_eq!(w_max.get(), 8);
        let w_min = SyncmerHitWeight::from_postings_len(1_000_000, 1_000);
        assert_eq!(w_min.get(), 1);

        let mut score = PackedSyncmerScore::EMPTY;
        assert!(score.is_empty());
        assert!(!score.meets_min_hits(1));
        assert!(!score.meets_min_hits(2));

        // Single rare bucket hit (weight = 8) must NOT satisfy min_hits = 2!
        score = score.record_hit(w_max);
        assert!(!score.is_empty());
        assert!(score.meets_min_hits(1));
        assert!(!score.meets_min_hits(2));
        assert_eq!(score.ranking_key(), 8);

        // Second distinct bucket hit sets bit 7 (0x80) and satisfies min_hits = 2
        score = score.record_hit(w_min);
        assert!(score.meets_min_hits(2));
        assert_eq!(score.ranking_key(), 0x80 | 9);

        // Saturate 7-bit score without overflowing or clearing bit 7
        for _ in 0..32 {
            score = score.record_hit(w_max);
        }
        assert!(score.meets_min_hits(2));
        assert_eq!(score.ranking_key(), 0xFF);
    }

    #[test]
    fn test_evaluate_shard_candidate_gate_and_smaller_side_parity() {
        let clusters: Vec<RawClusterMeta> = (0..32u32)
            .map(|c| RawClusterMeta {
                first_seq_id: c * 10,
                member_count: 10,
                centroid_len: if c % 3 == 0 { 15 } else { 120 },
                delta_shard_id: 0,
                delta_block_len: 0,
                delta_block_offset: 0,
                centroid_data_offset: 0,
            })
            .collect();

        let mut bm = roaring::RoaringBitmap::new();
        // Insert multiple sequences in cluster 2 ([20..30)), cluster 3 ([30..40), centroid_len=15),
        // and cluster 17 ([170..180))
        bm.insert(21);
        bm.insert(27);
        bm.insert(35);
        bm.insert(174);

        assert_eq!(
            evaluate_shard_candidate_gate(&clusters, 0, 32, None),
            ShardCandidateGate::Unconstrained
        );
        assert_eq!(
            evaluate_shard_candidate_gate(&clusters, 4, 10, Some(&bm)),
            ShardCandidateGate::Empty
        );
        assert_eq!(
            evaluate_shard_candidate_gate(&clusters, 0, 32, Some(&bm)),
            ShardCandidateGate::Active {
                seq_count: std::num::NonZeroU64::new(4).expect("non-zero"),
                start_seq: 0,
                end_seq: 320,
            }
        );

        let mut state = SyncmerThreadScratch::new();
        let w = SyncmerHitWeight::from_postings_len(10, 1_000);
        let run0_ids: Vec<u16> = (0..20u16).collect();
        let run1_ids = [1u16, 2, 3, 17, 25];
        let shard_runs = [
            ShardRunSlice {
                local_ids: &run0_ids,
                weight: w,
            },
            ShardRunSlice {
                local_ids: &run1_ids,
                weight: w,
            },
        ];
        state.accumulate_shard_runs(&shard_runs, 2);

        let mut shard_hits = pvault_core::sort::TopKU64Selector::with_capacity(16);
        let ctx = SyncmerShardQueryCtx {
            index: &clusters,
            min_syncmer_hits: 2,
            min_centroid_len: 50,
            max_centroid_len: 250,
            candidate_seqs: Some(&bm),
            excluded_clusters: None,
        };
        collect_shard_hits_by_candidates(
            &ctx,
            0,
            clusters.len(),
            &state,
            &bm,
            (0, 320),
            &mut shard_hits,
        );
        // Only clusters 2 and 17 satisfy: in `bm`, >= 2 syncmer hits, and centroid_len in 50..=250
        // (cluster 3 has centroid_len=15 < 50). Each is emitted once despite cluster 2 having 2 seqs in `bm`.
        assert_eq!(shard_hits.into_id_sorted_usize_vec(), vec![2, 17]);
    }

    #[test]
    fn test_syncmer_thread_scratch_generation_wraparound_and_two_run_fast_path() {
        assert_eq!(core::mem::size_of::<StampedSyncmerScore>(), 2);
        let mut scratch = SyncmerThreadScratch::new();
        let w0 = SyncmerHitWeight::from_postings_len(5, 100_000);
        let w1 = SyncmerHitWeight::from_postings_len(500, 100_000);

        // 1. Test 2-run linear intersection vs general multi-hit accumulator
        let r0 = [3u16, 9, 15, 42, 100, 512];
        let r1 = [1u16, 9, 20, 42, 512, 999];
        let runs_linear = [
            ShardRunSlice {
                local_ids: &r0,
                weight: w0,
            },
            ShardRunSlice {
                local_ids: &r1,
                weight: w1,
            },
        ];
        scratch.accumulate_shard_runs(&runs_linear, 2);
        assert_eq!(scratch.qualified_slice(), &[9, 42, 512]);
        let expected_combined = PackedSyncmerScore::EMPTY.record_hit(w0).record_hit(w1);
        for &cid in &[9usize, 42, 512] {
            assert_eq!(scratch.score_at(cid), expected_combined);
        }
        assert_eq!(scratch.score_at(3), PackedSyncmerScore::EMPTY);
        scratch.advance_generation();
        assert_eq!(scratch.score_at(9), PackedSyncmerScore::EMPTY);

        // 2. Test 2-run galloping intersection (> 8x length ratio) vs multi-hit accumulator
        let small = [17u16, 250, 4096];
        let large: Vec<u16> = (0..5000u16).step_by(2).chain([17u16]).collect();
        let mut sorted_large = large;
        sorted_large.sort_unstable();
        sorted_large.dedup();
        let runs_gallop = [
            ShardRunSlice {
                local_ids: &small,
                weight: w0,
            },
            ShardRunSlice {
                local_ids: &sorted_large,
                weight: w1,
            },
        ];
        scratch.accumulate_shard_runs(&runs_gallop, 2);
        assert_eq!(scratch.qualified_slice(), &[17, 250, 4096]);
        for &cid in &[17usize, 250, 4096] {
            assert_eq!(scratch.score_at(cid), expected_combined);
        }
        scratch.advance_generation();
    }

    #[test]
    fn test_syncmer_thread_scratch_multi_hit_and_generation_wraparound() {
        let mut scratch = SyncmerThreadScratch::new();
        let w0 = SyncmerHitWeight::from_postings_len(5, 100_000);
        let w1 = SyncmerHitWeight::from_postings_len(500, 100_000);

        // 3. Test 4-run and 10-run multi-hit parity across shard cluster range
        let stripe_runs_data: [Vec<u16>; 10] = [
            vec![5, 8191, 8192, 16384, 32768, 65535],
            vec![5, 100, 8192, 24576, 65535],
            vec![100, 8191, 16384, 40000],
            vec![5, 8192, 50000],
            vec![200, 16384, 65535],
            vec![300, 24576],
            vec![400, 32768],
            vec![500, 40000],
            vec![600, 50000],
            vec![700, 65535],
        ];
        let stripe_runs: Vec<ShardRunSlice<'_>> = stripe_runs_data
            .iter()
            .enumerate()
            .map(|(i, ids)| ShardRunSlice {
                local_ids: ids.as_slice(),
                weight: if i % 2 == 0 { w0 } else { w1 },
            })
            .collect();
        scratch.accumulate_shard_runs(&stripe_runs[..4], 2);
        let mut qual4 = scratch.qualified_slice().to_vec();
        qual4.sort_unstable();
        assert_eq!(qual4, vec![5, 100, 8191, 8192, 16384, 65535]);
        assert_eq!(
            scratch.score_at(5),
            PackedSyncmerScore::EMPTY
                .record_hit(w0)
                .record_hit(w1)
                .record_hit(w1)
        );
        scratch.advance_generation();

        // All 10 runs across all 8 8,192-cluster stripes
        scratch.accumulate_shard_runs(&stripe_runs, 2);
        let mut striped_qual = scratch.qualified_slice().to_vec();
        striped_qual.sort_unstable();
        assert_eq!(
            striped_qual,
            vec![5, 100, 8191, 8192, 16384, 24576, 32768, 40000, 50000, 65535]
        );
        assert_eq!(
            scratch.score_at(65535),
            PackedSyncmerScore::EMPTY
                .record_hit(w0)
                .record_hit(w1)
                .record_hit(w0)
                .record_hit(w1)
        );
        scratch.advance_generation();

        // 4. Test u8::MAX -> 1 wraparound clears stale entries so generation 1 never aliases
        scratch.cur_gen = u8::MAX;
        let single_stripe_runs = [
            ShardRunSlice {
                local_ids: &[5, 100],
                weight: w0,
            },
            ShardRunSlice {
                local_ids: &[5, 200],
                weight: w1,
            },
            ShardRunSlice {
                local_ids: &[300],
                weight: w0,
            },
        ];
        scratch.accumulate_shard_runs(&single_stripe_runs, 2);
        assert_eq!(scratch.qualified_slice(), &[5]);
        scratch.advance_generation();
        assert_eq!(scratch.cur_gen, 1);
        assert!(
            scratch
                .entries
                .iter()
                .all(|&e| e == StampedSyncmerScore::EMPTY)
        );
        assert_eq!(scratch.score_at(5), PackedSyncmerScore::EMPTY);
    }

    #[test]
    fn test_query_syncmer_shortlist_batch_matches_sequential_per_query_shortlists() {
        use pvault_core::search::extract_open_syncmers_residues;
        use pvault_core::types::Residue;

        let parse_seq =
            |s: &str| -> Vec<Residue> { s.bytes().filter_map(Residue::from_ascii).collect() };
        let c0 = parse_seq("MKWVTFISLLFLFSSAYSRGVFRRDAHKSEVAHRFKDLGEENFKALVLIAFAQYLQQCP");
        let c1 = parse_seq("MGDVEKGKKIFIMKCSQCHTVEKGGKHKTGPNLHGLFGRKTGQAPGYSYTAANKNKGII");
        let c2 = parse_seq("ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVW");
        let centroids = [&c0[..], &c1[..], &c2[..]];

        let mut sink = SyncmerIndexSink::new();
        let mut clusters = Vec::new();
        let mut buckets_buf = Vec::new();
        for (i, c) in centroids.iter().enumerate() {
            let first_seq_id = u32::try_from(i).expect("fits") * 10;
            let centroid_len = u16::try_from(c.len()).expect("fits");
            extract_open_syncmers_residues(c, &mut buckets_buf);
            sink.append_cluster(first_seq_id, centroid_len, &buckets_buf, None)
                .expect("append_cluster");
            clusters.push(RawClusterMeta {
                first_seq_id,
                member_count: 10,
                centroid_len,
                delta_shard_id: 0,
                delta_block_len: 0,
                delta_block_offset: 0,
                centroid_data_offset: 0,
            });
        }

        let index_bytes = sink
            .build_single_shard_in_memory()
            .expect("build in memory");
        let view = SyncmerIndexView::from_validated(&index_bytes).expect("valid SyncmerIndexView");

        let mut b0 = Vec::new();
        let mut b1 = Vec::new();
        let mut b2 = Vec::new();
        extract_open_syncmers_residues(&c0, &mut b0);
        extract_open_syncmers_residues(&c1, &mut b1);
        extract_open_syncmers_residues(&c2, &mut b2);

        let specs = [
            SyncmerBatchQuerySpec {
                buckets: &b0,
                query_len: c0.len(),
                centroid_len_bounds: None,
                excluded_clusters: None,
                shortlist_gate: 1,
            },
            SyncmerBatchQuerySpec {
                buckets: &b1,
                query_len: c1.len(),
                centroid_len_bounds: None,
                excluded_clusters: None,
                shortlist_gate: 1,
            },
            SyncmerBatchQuerySpec {
                buckets: &b2,
                query_len: c2.len(),
                centroid_len_bounds: None,
                excluded_clusters: None,
                shortlist_gate: 1,
            },
        ];

        let expected: Vec<Option<Vec<usize>>> = specs
            .iter()
            .map(|sp| query_syncmer_shortlist_for_spec(view, sp, &clusters, None))
            .collect();

        let actual = query_syncmer_shortlist_batch(view, &specs, &clusters, None);
        assert_eq!(actual, expected);
    }

    #[test]
    fn test_query_syncmer_shortlist_with_bounds_recalls_short_repeat_centroid_above_gate() {
        let mut sink = SyncmerIndexSink::new();
        let mut clusters: Vec<RawClusterMeta> = Vec::new();
        let repeat_unit: Vec<pvault_core::types::Residue> =
            b"MKWVTFISLLFLFSSAYSRGVFRRDAHKSEVAHRFKDLGEENFKALVLIAFAQYL"
                .iter()
                .map(|&b| pvault_core::types::Residue::from_ascii(b).expect("ascii"))
                .collect();
        assert_eq!(repeat_unit.len(), 55);

        let mut buckets_buf = Vec::new();
        // Cluster 0: 55-aa repeat unit centroid.
        extract_open_syncmers_residues(&repeat_unit, &mut buckets_buf);
        sink.append_cluster(0, 55, &buckets_buf, None)
            .expect("append repeat cluster");
        clusters.push(RawClusterMeta {
            first_seq_id: 0,
            member_count: 10,
            centroid_len: 55,
            delta_shard_id: 0,
            delta_block_len: 0,
            delta_block_offset: 0,
            centroid_data_offset: 0,
        });

        // Add 9 unrelated 180-aa decoy clusters so total_clusters (10) > shortlist_gate (2).
        let alphabet = b"ACDEFGHIKLMNPQRSTVWY";
        for decoy_idx in 1..10u32 {
            let decoy: Vec<pvault_core::types::Residue> = (0..180usize)
                .map(|p| {
                    let b = alphabet[(p * 7 + decoy_idx as usize * 3) % alphabet.len()];
                    pvault_core::types::Residue::from_ascii(b).expect("ascii")
                })
                .collect();
            extract_open_syncmers_residues(&decoy, &mut buckets_buf);
            sink.append_cluster(decoy_idx * 10, 180, &buckets_buf, None)
                .expect("append decoy");
            clusters.push(RawClusterMeta {
                first_seq_id: decoy_idx * 10,
                member_count: 10,
                centroid_len: 180,
                delta_shard_id: 0,
                delta_block_len: 0,
                delta_block_offset: 0,
                centroid_data_offset: 0,
            });
        }

        let index_bytes = sink
            .build_single_shard_in_memory()
            .expect("build in memory");
        let view = SyncmerIndexView::from_validated(&index_bytes).expect("valid SyncmerIndexView");

        // Build a 180-aa tandem-repeat query: 3x 55-aa repeat + 15-aa GS linker.
        let mut query = Vec::with_capacity(180);
        query.extend_from_slice(&repeat_unit);
        query.extend(
            b"GGGGSGGGGS"
                .iter()
                .map(|&b| pvault_core::types::Residue::from_ascii(b).expect("ascii")),
        );
        query.extend_from_slice(&repeat_unit);
        query.extend(
            b"GGGGS"
                .iter()
                .map(|&b| pvault_core::types::Residue::from_ascii(b).expect("ascii")),
        );
        query.extend_from_slice(&repeat_unit);
        assert_eq!(query.len(), 180);

        // Default homolog_centroid_len_bounds(180) = (72, 450), which filters out the 55-aa repeat!
        let default_shortlist = query_syncmer_shortlist_with_gate(view, &query, &clusters, None, 2)
            .expect("shortlist active");
        assert!(
            !default_shortlist.contains(&0),
            "default Stage-0 bounds (72..=450) prune 55-aa repeat centroid on 180-aa query"
        );

        // Explicit fallback bounds (20, 450) propagate through Stage-0 and recall cluster 0!
        let rescued_shortlist =
            query_syncmer_shortlist_with_bounds(view, &query, &clusters, None, (20, 450), 2)
                .expect("shortlist active");
        assert!(
            rescued_shortlist.contains(&0),
            "explicit (20..=450) Stage-0 bounds must recall 55-aa repeat centroid"
        );
    }

    #[test]
    fn compact_syncmer_run_header_roundtrips_1_2_and_3_word_classes() {
        // Class 1: 1-word header (1 <= count <= 15 && shard_id < 0x0FFF)
        for &shard_id in &[0u16, 1, 42, 0x0FFE] {
            for count in 1..=15usize {
                let (buf, len) = encode_syncmer_run_header(shard_id, count);
                assert_eq!(len, 1);
                let mut words = Vec::with_capacity(len + count);
                words.extend_from_slice(&buf[..len]);
                for c in 0..count {
                    words.push(u16::try_from(c).expect("fits"));
                }
                let (dec_shard, dec_count, hdr_words) =
                    decode_syncmer_run_header(&words, 0).expect("decode 1-word");
                assert_eq!(dec_shard, shard_id);
                assert_eq!(dec_count, count);
                assert_eq!(hdr_words, 1);
            }
        }

        // Class 2: 2-word header (count > 15 && shard_id < 0x0FFF)
        for &shard_id in &[0u16, 7, 0x0FFE] {
            for &count in &[16usize, 17, 255, 4096, 65_536] {
                let (buf, len) = encode_syncmer_run_header(shard_id, count);
                assert_eq!(len, 2);
                let (dec_shard, dec_count, hdr_words) =
                    decode_syncmer_run_header(&buf[..len], 0).expect("decode 2-word");
                assert_eq!(dec_shard, shard_id);
                assert_eq!(dec_count, count);
                assert_eq!(hdr_words, 2);
            }
        }

        // Class 3: 3-word header (shard_id >= 0x0FFF)
        for &shard_id in &[0x0FFFu16, 0x1000, u16::MAX] {
            for &count in &[1usize, 15, 16, 1024, 65_536] {
                let (buf, len) = encode_syncmer_run_header(shard_id, count);
                assert_eq!(len, 3);
                let (dec_shard, dec_count, hdr_words) =
                    decode_syncmer_run_header(&buf[..len], 0).expect("decode 3-word");
                assert_eq!(dec_shard, shard_id);
                assert_eq!(dec_count, count);
                assert_eq!(hdr_words, 3);
            }
        }
    }

    #[test]
    fn accumulate_multi_hit_runs_branchless_clamping_and_gen_wrap() {
        let mut scratch = SyncmerThreadScratch::new();
        let w1 = SyncmerHitWeight(std::num::NonZeroU8::new(1).expect("nz 1"));
        let w16 = SyncmerHitWeight(std::num::NonZeroU8::new(16).expect("nz 16"));
        let r0 = [10u16, 20, 30];
        let r1 = [20u16, 30, 40, 50, 60, 70];
        let r2 = [30u16, 50];
        let runs = [
            ShardRunSlice {
                local_ids: &r0,
                weight: w1,
            },
            ShardRunSlice {
                local_ids: &r1,
                weight: w16,
            },
            ShardRunSlice {
                local_ids: &r2,
                weight: w16,
            },
        ];

        for _ in 0..260 {
            scratch.advance_generation();
            scratch.accumulate_multi_hit_runs(&runs);
            let mut qual = scratch.qualified_slice().to_vec();
            qual.sort_unstable();
            assert_eq!(qual, vec![20, 30, 50]);
            assert_eq!(scratch.score_at(40).ranking_key() & 0x7F, 16);
            assert!(scratch.score_at(40).is_single_hit());
            assert_eq!(scratch.score_at(20).ranking_key() & 0x7F, 17);
            assert!(scratch.score_at(20).meets_min_hits(2));
            assert_eq!(scratch.score_at(30).ranking_key() & 0x7F, 33);
            assert!(scratch.score_at(30).meets_min_hits(2));
            assert_eq!(scratch.score_at(50).ranking_key() & 0x7F, 32);
            assert!(scratch.score_at(50).meets_min_hits(2));
        }

        // Verify clamping at 127 across 10 heavy runs.
        let heavy_ids = [7u16, 9u16];
        let heavy_runs = [ShardRunSlice {
            local_ids: &heavy_ids,
            weight: w16,
        }; 10];
        scratch.advance_generation();
        scratch.accumulate_multi_hit_runs(&heavy_runs);
        assert_eq!(scratch.score_at(7).ranking_key() & 0x7F, 127);
        assert!(scratch.score_at(7).meets_min_hits(2));
    }
}
