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
    PrositePattern, SYNCMER_BYPASS_QUERY_LEN, SyncmerBucketId, TerminalSignatureQuery,
    extract_open_syncmers_residues, homolog_centroid_len_bounds,
};
use pvault_core::types::{
    ClusterId, PVSYNC_MAGIC, PVTERM_MAGIC, RawSyncmerIndexHeader, RawSyncmerShardMeta,
    RawTerminalArenaHeader, SYNCMER_SHARD_CLUSTERS, TerminalSignatureKey,
};
use rayon::prelude::*;
use std::io::{Read, Write};
use std::path::Path;

/// Maximum number of candidate clusters forwarded from Stage 0 (`SyncmerIndex`) to Stage 1 (`QueryKmerScorer`).
pub const SYNCMER_SHORTLIST_GATE: usize = 8_192;

const NUM_BUCKET_PARTITIONS: usize = 64;
const BUCKETS_PER_PARTITION: usize = SyncmerBucketId::SPACE / NUM_BUCKET_PARTITIONS; // 4,096
const TERMINAL_OFFSETS_LEN: usize = TerminalSignatureKey::SPACE + 1; // 801
const TERMINAL_OFFSETS_PADDED_BYTES: usize = align_up(
    TERMINAL_OFFSETS_LEN * core::mem::size_of::<u64>(),
    CACHE_LINE_ALIGN,
);

/// Zero-copy, bounds-verified view over `SectionKind::SyncmerIndex`.
#[derive(Copy, Clone, Debug)]
pub struct SyncmerIndexView<'a> {
    header: &'a RawSyncmerIndexHeader,
    shards: &'a [RawSyncmerShardMeta],
    bucket_offsets: &'a [u64],
    postings_words: &'a [u16],
    terminal_offsets: &'a [u64],
    terminal_postings: &'a [u8],
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::too_many_lines,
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

        let term_start = header.terminal_arena_offset as usize;
        let min_term_start = align_up(post_end, CACHE_LINE_ALIGN);
        if term_start < min_term_start || !term_start.is_multiple_of(CACHE_LINE_ALIGN) {
            anyhow::bail!(
                "SyncmerIndex terminal_arena_offset {term_start} invalid (min {min_term_start})"
            );
        }
        let term_hdr_size = core::mem::size_of::<RawTerminalArenaHeader>();
        let term_hdr_end = term_start
            .checked_add(term_hdr_size)
            .ok_or_else(|| anyhow::anyhow!("SyncmerIndex terminal header overflow"))?;
        let term_hdr_bytes = raw
            .get(term_start..term_hdr_end)
            .ok_or_else(|| anyhow::anyhow!("SyncmerIndex terminal header out of bounds"))?;
        let term_hdr: &'a RawTerminalArenaHeader = bytemuck::try_from_bytes(term_hdr_bytes)
            .map_err(|e| anyhow::anyhow!("Unaligned RawTerminalArenaHeader: {e}"))?;
        if term_hdr.magic != PVTERM_MAGIC {
            anyhow::bail!("Invalid TerminalArena magic: {:?}", term_hdr.magic);
        }
        if term_hdr.num_buckets as usize != TerminalSignatureKey::SPACE {
            anyhow::bail!(
                "TerminalArena num_buckets {} != {}",
                term_hdr.num_buckets,
                TerminalSignatureKey::SPACE
            );
        }
        let toff_bytes_len = TERMINAL_OFFSETS_LEN * core::mem::size_of::<u64>();
        let toff_end = term_hdr_end
            .checked_add(toff_bytes_len)
            .ok_or_else(|| anyhow::anyhow!("TerminalArena offsets overflow"))?;
        let toff_bytes = raw
            .get(term_hdr_end..toff_end)
            .ok_or_else(|| anyhow::anyhow!("TerminalArena offsets out of bounds"))?;
        let terminal_offsets: &'a [u64] = bytemuck::try_cast_slice(toff_bytes)
            .map_err(|e| anyhow::anyhow!("TerminalArena offsets cast error: {e}"))?;
        if terminal_offsets.last().copied() != Some(term_hdr.postings_byte_len) {
            anyhow::bail!(
                "TerminalArena sentinel offset {:?} != postings_byte_len {}",
                terminal_offsets.last(),
                term_hdr.postings_byte_len
            );
        }
        let tpost_start = term_hdr_end
            .checked_add(TERMINAL_OFFSETS_PADDED_BYTES)
            .ok_or_else(|| anyhow::anyhow!("TerminalArena postings start overflow"))?;
        let tpost_end = tpost_start
            .checked_add(term_hdr.postings_byte_len as usize)
            .ok_or_else(|| anyhow::anyhow!("TerminalArena postings end overflow"))?;
        let terminal_postings = raw
            .get(tpost_start..tpost_end)
            .ok_or_else(|| anyhow::anyhow!("TerminalArena postings out of bounds"))?;

        Ok(Some(Self {
            header,
            shards,
            bucket_offsets,
            postings_words,
            terminal_offsets,
            terminal_postings,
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
        let term_start = header.terminal_arena_offset as usize;
        let term_hdr_size = core::mem::size_of::<RawTerminalArenaHeader>();
        let term_hdr: &'a RawTerminalArenaHeader =
            bytemuck::from_bytes(&raw[term_start..term_start + term_hdr_size]);
        let toff_start = term_start + term_hdr_size;
        let toff_len = TERMINAL_OFFSETS_LEN * core::mem::size_of::<u64>();
        let terminal_offsets: &'a [u64] =
            bytemuck::cast_slice(&raw[toff_start..toff_start + toff_len]);
        let tpost_start = toff_start + TERMINAL_OFFSETS_PADDED_BYTES;
        let tpost_len = term_hdr.postings_byte_len as usize;
        let terminal_postings = &raw[tpost_start..tpost_start + tpost_len];
        Some(Self {
            header,
            shards,
            bucket_offsets,
            postings_words,
            terminal_offsets,
            terminal_postings,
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

    /// Deserializes the `RoaringBitmap` of cluster IDs containing `key` in the `TerminalSignatureSubArena`.
    #[inline]
    #[must_use]
    pub fn terminal_bucket_bitmap(
        &self,
        key: TerminalSignatureKey,
    ) -> Option<roaring::RoaringBitmap> {
        let idx = key.as_usize();
        let start = *self.terminal_offsets.get(idx)? as usize;
        let end = *self.terminal_offsets.get(idx + 1)? as usize;
        if start >= end {
            return Some(roaring::RoaringBitmap::new());
        }
        let slice = self.terminal_postings.get(start..end)?;
        roaring::RoaringBitmap::deserialize_from(slice).ok()
    }

    fn union_n_term_dimer(&self, first_mask20: u32, second_mask20: u32) -> roaring::RoaringBitmap {
        let mut bm = roaring::RoaringBitmap::new();
        for aa0 in 0u8..20 {
            if (first_mask20 & (1u32 << aa0)) == 0 {
                continue;
            }
            for aa1 in 0u8..20 {
                if (second_mask20 & (1u32 << aa1)) != 0
                    && let Some(key) = TerminalSignatureKey::n_term(aa0, aa1)
                    && let Some(b) = self.terminal_bucket_bitmap(key)
                {
                    bm |= b;
                }
            }
        }
        bm
    }

    fn union_c_term_dimer(&self, penult_mask20: u32, last_mask20: u32) -> roaring::RoaringBitmap {
        let mut bm = roaring::RoaringBitmap::new();
        for penult in 0u8..20 {
            if (penult_mask20 & (1u32 << penult)) == 0 {
                continue;
            }
            for last in 0u8..20 {
                if (last_mask20 & (1u32 << last)) != 0
                    && let Some(key) = TerminalSignatureKey::c_term(penult, last)
                    && let Some(b) = self.terminal_bucket_bitmap(key)
                {
                    bm |= b;
                }
            }
        }
        bm
    }

    /// Unions (or intersects for `BothTermini`) the `RoaringBitmap`s for all `TerminalSignatureKey`s in `query`.
    #[must_use]
    pub fn query_terminal_signature(
        &self,
        query: &TerminalSignatureQuery,
    ) -> Option<roaring::RoaringBitmap> {
        match *query {
            TerminalSignatureQuery::None => None,
            TerminalSignatureQuery::NTerminalDimer {
                allowed_first_mask20,
                allowed_second_mask20,
            } => Some(self.union_n_term_dimer(allowed_first_mask20, allowed_second_mask20)),
            TerminalSignatureQuery::CTerminalDimer {
                allowed_penult_mask20,
                allowed_last_mask20,
            } => Some(self.union_c_term_dimer(allowed_penult_mask20, allowed_last_mask20)),
            TerminalSignatureQuery::BothTermini {
                n_first_mask20,
                n_second_mask20,
                c_penult_mask20,
                c_last_mask20,
            } => {
                let mut n_bm = self.union_n_term_dimer(n_first_mask20, n_second_mask20);
                let c_bm = self.union_c_term_dimer(c_penult_mask20, c_last_mask20);
                n_bm &= c_bm;
                Some(n_bm)
            }
        }
    }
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
    /// `800` terminal di-residue signature buckets (`0..400` N-terminal, `400..800` C-terminal).
    terminal_buckets: Vec<roaring::RoaringBitmap>,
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
            terminal_buckets: (0..TerminalSignatureKey::SPACE)
                .map(|_| roaring::RoaringBitmap::new())
                .collect(),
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
        self.append_cluster_with_terminals(
            first_seq_id,
            centroid_len,
            syncmer_buckets,
            &[],
            spool_dir,
        )
    }

    /// Appends a cluster's pre-extracted Open Syncmer buckets and cluster-union terminal di-residue
    /// keys to the active `65,536`-cluster logical shard and `TerminalSignatureSubArena`.
    pub fn append_cluster_with_terminals(
        &mut self,
        first_seq_id: u32,
        centroid_len: u16,
        syncmer_buckets: &[SyncmerBucketId],
        terminal_keys: &[TerminalSignatureKey],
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

        let cid_u32 = u32::try_from(self.num_clusters)?;
        for &key in terminal_keys {
            self.terminal_buckets[key.as_usize()].insert(cid_u32);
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

                    let run_bytes = u32::try_from((2 + count) * 2)?;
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
        if !has_spools && spool_dir.is_none() {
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

        let terminal_arena_bytes = self.serialize_terminal_arena()?;
        let (header, shards_padded_len, boff_padded_len, bucket_offsets, _) =
            self.compute_layout_and_header(terminal_arena_bytes.len());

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

        let written_before_term =
            usize::try_from(header.postings_offset + header.postings_byte_len)?;
        let term_start = usize::try_from(header.terminal_arena_offset)?;
        write_zero_padding(out_spool.writer_mut(), term_start - written_before_term)?;
        out_spool.writer_mut().write_all(&terminal_arena_bytes)?;

        self.bucket_byte_lens = Vec::new();
        self.terminal_buckets = Vec::new();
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
                            part_out_words[dst] = shard_id;
                            part_out_words[dst + 1] = count_minus_1;
                            part_out_words[dst + 2..dst + 2 + count].copy_from_slice(local_ids);
                            part_bucket_heads[local_bucket] = dst + 2 + count;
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

    fn build_single_shard_in_memory(&mut self) -> anyhow::Result<Vec<u8>> {
        if self.cur_shard_count > 0 {
            let _ = self.push_active_shard_meta()?;
        }
        let bucket_starts = self.sort_and_dedup_active_shard_postings();
        self.bucket_byte_lens = vec![0u32; SyncmerBucketId::SPACE];

        let postings = &self.cur_shard_postings[..];
        for b_idx in 0..SyncmerBucketId::SPACE {
            let count = bucket_starts[b_idx + 1] - bucket_starts[b_idx];
            if count > 0 {
                self.bucket_byte_lens[b_idx] = u32::try_from((2 + count) * 2)?;
            }
        }

        let terminal_arena_bytes = self.serialize_terminal_arena()?;
        let (header, shards_padded_len, boff_padded_len, bucket_offsets, total_section_len) =
            self.compute_layout_and_header(terminal_arena_bytes.len());
        let mut out = Vec::with_capacity(total_section_len);
        out.extend_from_slice(bytemuck::bytes_of(&header));
        let shards_bytes: &[u8] = bytemuck::cast_slice(&self.shards_meta);
        out.extend_from_slice(shards_bytes);
        out.resize(out.len() + (shards_padded_len - shards_bytes.len()), 0);
        let boff_bytes: &[u8] = bytemuck::cast_slice(&bucket_offsets);
        out.extend_from_slice(boff_bytes);
        out.resize(out.len() + (boff_padded_len - boff_bytes.len()), 0);

        for b_idx in 0..SyncmerBucketId::SPACE {
            let i = bucket_starts[b_idx];
            let j = bucket_starts[b_idx + 1];
            if i == j {
                continue;
            }
            let count_minus_1 = u16::try_from((j - i) - 1)?;
            out.extend_from_slice(&0u16.to_le_bytes()); // shard_id = 0
            out.extend_from_slice(&count_minus_1.to_le_bytes());
            for &(_, local_cid) in &postings[i..j] {
                out.extend_from_slice(&local_cid.to_le_bytes());
            }
        }
        let term_start = usize::try_from(header.terminal_arena_offset)?;
        out.resize(term_start, 0);
        out.extend_from_slice(&terminal_arena_bytes);
        debug_assert_eq!(out.len(), total_section_len);
        self.cur_shard_postings = Vec::new();
        self.bucket_byte_lens = Vec::new();
        self.terminal_buckets = Vec::new();
        Ok(out)
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "TerminalSignatureKey::SPACE is 800 (< u32::MAX)"
    )]
    fn serialize_terminal_arena(&self) -> anyhow::Result<Vec<u8>> {
        let mut terminal_offsets = Vec::with_capacity(TERMINAL_OFFSETS_LEN);
        let mut postings_buf = Vec::new();
        terminal_offsets.push(0u64);
        for bm in &self.terminal_buckets {
            if !bm.is_empty() {
                bm.serialize_into(&mut postings_buf)?;
            }
            terminal_offsets.push(postings_buf.len() as u64);
        }
        while terminal_offsets.len() < TERMINAL_OFFSETS_LEN {
            terminal_offsets.push(postings_buf.len() as u64);
        }
        let postings_byte_len = postings_buf.len() as u64;
        let postings_padded_len = align_up(postings_buf.len(), CACHE_LINE_ALIGN);
        let hdr = RawTerminalArenaHeader {
            magic: PVTERM_MAGIC,
            num_buckets: TerminalSignatureKey::SPACE as u32,
            flags: 0,
            offsets_byte_offset: core::mem::size_of::<RawTerminalArenaHeader>() as u64,
            postings_byte_offset: (core::mem::size_of::<RawTerminalArenaHeader>()
                + TERMINAL_OFFSETS_PADDED_BYTES) as u64,
            postings_byte_len,
            reserved: [0; 24],
        };
        let total_len = core::mem::size_of::<RawTerminalArenaHeader>()
            + TERMINAL_OFFSETS_PADDED_BYTES
            + postings_padded_len;
        let mut out = Vec::with_capacity(total_len);
        out.extend_from_slice(bytemuck::bytes_of(&hdr));
        let off_bytes: &[u8] = bytemuck::cast_slice(&terminal_offsets);
        out.extend_from_slice(off_bytes);
        out.resize(
            core::mem::size_of::<RawTerminalArenaHeader>() + TERMINAL_OFFSETS_PADDED_BYTES,
            0,
        );
        out.extend_from_slice(&postings_buf);
        out.resize(total_len, 0);
        Ok(out)
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "SyncmerIndex section byte length fits in 64-bit usize and shard/bucket counts fit in u32"
    )]
    fn compute_layout_and_header(
        &self,
        terminal_arena_len: usize,
    ) -> (RawSyncmerIndexHeader, usize, usize, Vec<u64>, usize) {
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
        let postings_end_aligned =
            align_up((postings_offset + running_bytes) as usize, CACHE_LINE_ALIGN);
        let terminal_arena_offset = postings_end_aligned as u64;
        let total_section_len =
            align_up(postings_end_aligned + terminal_arena_len, CACHE_LINE_ALIGN);
        let header = RawSyncmerIndexHeader {
            magic: PVSYNC_MAGIC,
            num_clusters: self.num_clusters,
            num_shards: self.shards_meta.len() as u32,
            num_buckets: SyncmerBucketId::SPACE as u32,
            shard_meta_offset,
            bucket_offsets_offset,
            postings_offset,
            postings_byte_len: running_bytes,
            terminal_arena_offset,
        };
        (
            header,
            shards_padded_len,
            boff_padded_len,
            bucket_offsets,
            total_section_len,
        )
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
        while pos + 2 <= words.len() {
            let (shard_id, count) = (words[pos] as usize, (words[pos + 1] as usize) + 1);
            pos += 2;
            let next_pos = pos.saturating_add(count);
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
        while pos + 2 <= words.len() {
            let shard_id = words[pos] as usize;
            let count = (words[pos + 1] as usize) + 1;
            pos += 2;
            let next_pos = pos.saturating_add(count);
            if next_pos > words.len() {
                break;
            }
            if shard_id < num_shards {
                let dst = shard_offsets[shard_id] as usize;
                runs[dst] = ShardRunSlice {
                    local_ids: &words[pos..next_pos],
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

struct SyncmerThreadScratch {
    scores: Vec<PackedSyncmerScore>,
    touched: Vec<u16>,
    qualified: Vec<u16>,
}

impl SyncmerThreadScratch {
    #[inline]
    fn new() -> Self {
        Self {
            scores: vec![PackedSyncmerScore::EMPTY; SYNCMER_SHARD_CLUSTERS],
            touched: Vec::with_capacity(1024),
            qualified: Vec::with_capacity(128),
        }
    }

    #[inline]
    fn clear_and_trim_high_water(&mut self) {
        for &local_cid in &self.touched {
            self.scores[local_cid as usize] = PackedSyncmerScore::EMPTY;
        }
        self.touched.clear();
        if self.touched.capacity() > SYNCMER_SHARD_CLUSTERS {
            self.touched.shrink_to(1024);
        }
        self.qualified.clear();
        if self.qualified.capacity() > SYNCMER_SHARD_CLUSTERS {
            self.qualified.shrink_to(128);
        }
    }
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
    scores: &[PackedSyncmerScore],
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
        let score = scores[local_cid];
        if score.meets_min_hits(ctx.min_syncmer_hits)
            && (ctx.min_centroid_len..=ctx.max_centroid_len).contains(&centroid_len)
        {
            out_hits.push(
                u32::from(!score.ranking_key()),
                (shard_base + local_cid) as u32,
            );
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

#[inline]
fn accumulate_shard_runs(
    scores: &mut [PackedSyncmerScore],
    touched: &mut Vec<u16>,
    qualified: &mut Vec<u16>,
    shard_runs: &[ShardRunSlice<'_>],
    min_syncmer_hits: u8,
) {
    if min_syncmer_hits >= 2 {
        let mut max_run_idx = 0usize;
        let mut max_run_len = shard_runs[0].local_ids.len();
        for (idx, run) in shard_runs.iter().enumerate().skip(1) {
            if run.local_ids.len() > max_run_len {
                max_run_len = run.local_ids.len();
                max_run_idx = idx;
            }
        }
        for (r_idx, run) in shard_runs.iter().enumerate() {
            if r_idx == max_run_idx {
                continue;
            }
            for &local_cid in run.local_ids {
                let idx = local_cid as usize;
                let prev = scores[idx];
                if prev.is_empty() {
                    touched.push(local_cid);
                } else if prev.is_single_hit() {
                    qualified.push(local_cid);
                }
                scores[idx] = prev.record_hit(run.weight);
            }
        }
        if !touched.is_empty() {
            let last_run = &shard_runs[max_run_idx];
            for &local_cid in last_run.local_ids {
                let idx = local_cid as usize;
                let prev = scores[idx];
                if !prev.is_empty() {
                    if prev.is_single_hit() {
                        qualified.push(local_cid);
                    }
                    scores[idx] = prev.record_hit(last_run.weight);
                }
            }
        }
    } else {
        for run in shard_runs {
            for &local_cid in run.local_ids {
                let idx = local_cid as usize;
                let prev = scores[idx];
                if prev.is_empty() {
                    touched.push(local_cid);
                }
                scores[idx] = prev.record_hit(run.weight);
            }
        }
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "c_idx = shard_base + idx is bounded by total cluster count <= u32::MAX"
)]
fn evaluate_syncmer_shard<I: SyncmerClusterIndex + ?Sized>(
    state: &mut SyncmerThreadScratch,
    out_hits: &mut pvault_core::sort::TopKU64Selector,
    ctx: &SyncmerShardQueryCtx<'_, I>,
    shard_id: usize,
    shard_info: RawSyncmerShardMeta,
    shard_runs: &[ShardRunSlice<'_>],
) {
    if shard_runs.len() < usize::from(ctx.min_syncmer_hits)
        || shard_info.max_centroid_len < ctx.min_centroid_len
        || shard_info.min_centroid_len > ctx.max_centroid_len
    {
        return;
    }
    let shard_base = shard_id * SYNCMER_SHARD_CLUSTERS;
    let shard_count = shard_info.cluster_count() as usize;
    let gate =
        evaluate_shard_candidate_gate(ctx.index, shard_base, shard_count, ctx.candidate_seqs);
    if matches!(gate, ShardCandidateGate::Empty) {
        return;
    }

    accumulate_shard_runs(
        &mut state.scores,
        &mut state.touched,
        &mut state.qualified,
        shard_runs,
        ctx.min_syncmer_hits,
    );

    let active_cids: &[u16] = if ctx.min_syncmer_hits >= 2 {
        state.qualified.as_slice()
    } else {
        state.touched.as_slice()
    };

    if !active_cids.is_empty() {
        if let ShardCandidateGate::Active {
            seq_count,
            start_seq,
            end_seq,
        } = gate
            && let Some(bm) = ctx.candidate_seqs
            && seq_count.get() < active_cids.len() as u64
        {
            let shard_len = shard_base
                .saturating_add(shard_count)
                .min(ctx.index.num_clusters())
                .saturating_sub(shard_base);
            collect_shard_hits_by_candidates(
                ctx,
                shard_base,
                shard_len,
                &state.scores,
                bm,
                (start_seq, end_seq),
                out_hits,
            );
        } else {
            for &local_cid in active_cids {
                let idx = local_cid as usize;
                let score = state.scores[idx];
                let c_idx = shard_base + idx;
                let primary = u32::from(!score.ranking_key());
                let key = (u64::from(primary) << 32) | u64::from(c_idx as u32);
                if key >= out_hits.threshold() {
                    continue;
                }
                let Some(cid) = ClusterId::new(c_idx as u32) else {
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

    for &local_cid in &state.touched {
        state.scores[local_cid as usize] = PackedSyncmerScore::EMPTY;
    }
    state.touched.clear();
    state.qualified.clear();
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
pub fn query_syncmer_shortlist_with_gate<I: SyncmerClusterIndex + ?Sized>(
    view: SyncmerIndexView<'_>,
    query: &[pvault_core::types::Residue],
    index: &I,
    candidate_seqs: Option<&roaring::RoaringBitmap>,
    shortlist_gate: usize,
) -> Option<Vec<usize>> {
    let total_clusters = index.num_clusters();
    if query.len() < SYNCMER_BYPASS_QUERY_LEN || total_clusters <= shortlist_gate {
        return None;
    }
    let mut query_buckets = Vec::with_capacity(query.len());
    extract_open_syncmers_residues(query, &mut query_buckets);
    let num_shards = view.shards().len();
    if query_buckets.is_empty() || num_shards == 0 {
        return None;
    }
    let presliced = preslice_bucket_runs_by_shard(view, &query_buckets, num_shards, total_clusters);
    if presliced.is_empty() {
        return Some(Vec::new());
    }
    let (min_centroid_len, max_centroid_len) = homolog_centroid_len_bounds(query.len());
    let min_syncmer_hits: u8 =
        if query_buckets.len() >= 12 && total_clusters > SYNCMER_SHARD_CLUSTERS {
            2
        } else {
            1
        };
    let shards_meta = view.shards();
    let query_ctx = SyncmerShardQueryCtx {
        index,
        candidate_seqs,
        min_syncmer_hits,
        min_centroid_len,
        max_centroid_len,
    };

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
                        &mut state.qualified,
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

/// Combined `SyncmerIndex` + `TerminalSignatureSubArena` prefilter for `PrositePattern`
/// (supporting single-branch and multi-branch `(A|B)` PROSITE and ELM patterns).
///
/// Returns `Some(sorted_cluster_indices)` when **every** branch of `pattern` is index-selective
/// via either strict 7-mer Open Syncmer anchors (`strict_syncmer_anchors`) or an exact N/C-terminal
/// di-residue signature (`terminal_signature`). Returns `None` when any branch requires a full scan.
#[must_use]
pub fn query_prosite_candidate_clusters(
    view: SyncmerIndexView<'_>,
    pattern: &PrositePattern,
    index: &PinnedIndexView<'_>,
    candidate_seqs: Option<&roaring::RoaringBitmap>,
) -> Option<Vec<usize>> {
    let branches = pattern.branches();
    if branches.is_empty()
        || !branches
            .iter()
            .all(|b| !b.strict_syncmer_anchors().is_empty() || b.terminal_query().is_some())
    {
        return None;
    }

    let mut all_candidates = Vec::new();
    for branch in branches {
        let min_len_u16 = u16::try_from(branch.min_len()).unwrap_or(u16::MAX);
        match (
            branch.strict_syncmer_anchors(),
            branch.terminal_query().is_some(),
        ) {
            (anchors, true) if !anchors.is_empty() => {
                let term_bm = view.query_terminal_signature(branch.terminal_query())?;
                if term_bm.is_empty() {
                    continue;
                }
                let mut sync_cids = query_prosite_strict_anchor_clusters(
                    view,
                    anchors,
                    branch.min_len(),
                    index,
                    candidate_seqs,
                )?;
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "cluster count is bounded by u32::MAX"
                )]
                sync_cids.retain(|&c_idx| term_bm.contains(c_idx as u32));
                all_candidates.extend(sync_cids);
            }
            (anchors, false) if !anchors.is_empty() => {
                let sync_cids = query_prosite_strict_anchor_clusters(
                    view,
                    anchors,
                    branch.min_len(),
                    index,
                    candidate_seqs,
                )?;
                all_candidates.extend(sync_cids);
            }
            (_, true) => {
                let term_bm = view.query_terminal_signature(branch.terminal_query())?;
                collect_terminal_branch_clusters(
                    &term_bm,
                    min_len_u16,
                    index,
                    candidate_seqs,
                    &mut all_candidates,
                )?;
            }
            _ => return None,
        }
    }

    if branches.len() > 1 {
        all_candidates.sort_unstable();
        all_candidates.dedup();
    }
    Some(all_candidates)
}

fn collect_terminal_branch_clusters(
    term_bm: &roaring::RoaringBitmap,
    min_len_u16: u16,
    index: &PinnedIndexView<'_>,
    candidate_seqs: Option<&roaring::RoaringBitmap>,
    all_candidates: &mut Vec<usize>,
) -> Option<()> {
    let max_terminal_shortlist = (index.num_clusters() / 8).max(4096) as u64;
    if term_bm.len() > max_terminal_shortlist
        && candidate_seqs.is_none_or(|bm| bm.len() > max_terminal_shortlist)
    {
        return None;
    }
    if let Some(filter_bm) = candidate_seqs
        && filter_bm.len() < term_bm.len()
    {
        let mut cursor_cluster_idx = 0usize;
        let mut last_cid = u32::MAX;
        for raw_seq_id in filter_bm {
            let Some(seq_id) = pvault_core::types::SeqId::new(raw_seq_id) else {
                continue;
            };
            let Some((cid, meta)) = index.cluster_id_for_seq_from(seq_id, cursor_cluster_idx)
            else {
                continue;
            };
            cursor_cluster_idx = cid.get() as usize;
            if cid.get() != last_cid {
                last_cid = cid.get();
                if meta.centroid_len >= min_len_u16 && term_bm.contains(cid.get()) {
                    all_candidates.push(cid.get() as usize);
                }
            }
        }
        return Some(());
    }
    let raw_cids: Vec<u32> = term_bm.iter().collect();
    if raw_cids.len() >= 4096 {
        let filtered: Vec<usize> = raw_cids
            .par_chunks(2048)
            .map(|chunk| {
                let mut local = Vec::with_capacity(chunk.len());
                for &cid_raw in chunk {
                    let Some(cid) = ClusterId::new(cid_raw) else {
                        continue;
                    };
                    if let Some(c_len) = index.cluster_centroid_len(cid)
                        && c_len >= min_len_u16
                        && candidate_seqs.is_none_or(|bm| {
                            bm.range_cardinality(index.cluster_seq_id_range(cid)) > 0
                        })
                    {
                        local.push(cid_raw as usize);
                    }
                }
                local
            })
            .reduce(Vec::new, |mut a, mut b| {
                a.append(&mut b);
                a
            });
        all_candidates.extend(filtered);
    } else {
        for cid_raw in raw_cids {
            let Some(cid) = ClusterId::new(cid_raw) else {
                continue;
            };
            if let Some(c_len) = index.cluster_centroid_len(cid)
                && c_len >= min_len_u16
                && candidate_seqs
                    .is_none_or(|bm| bm.range_cardinality(index.cluster_seq_id_range(cid)) > 0)
            {
                all_candidates.push(cid_raw as usize);
            }
        }
    }
    Some(())
}

/// Exact cluster-union terminal-signature prefilter for Pass 3A exact-member evaluation:
/// when every branch of `pattern` has a `TerminalSignatureQuery`, intersects `candidate_seqs`
/// with the sequence ranges of clusters present in the `TerminalSignatureSubArena`.
#[must_use]
pub fn filter_seq_bitmap_by_terminal_signature(
    view: SyncmerIndexView<'_>,
    pattern: &PrositePattern,
    index: &PinnedIndexView<'_>,
    candidate_seqs: &roaring::RoaringBitmap,
) -> Option<roaring::RoaringBitmap> {
    let branches = pattern.branches();
    if branches.is_empty() || !branches.iter().all(|b| b.terminal_query().is_some()) {
        return None;
    }
    let mut cluster_bm = roaring::RoaringBitmap::new();
    for branch in branches {
        if let Some(bm) = view.query_terminal_signature(branch.terminal_query()) {
            cluster_bm |= bm;
        }
    }
    if cluster_bm.is_empty() {
        return Some(roaring::RoaringBitmap::new());
    }
    let max_terminal_shortlist = (index.num_clusters() / 8).max(4096) as u64;
    if cluster_bm.len() > max_terminal_shortlist && candidate_seqs.len() > max_terminal_shortlist {
        return None;
    }
    if candidate_seqs.len() <= cluster_bm.len() {
        let mut out = roaring::RoaringBitmap::new();
        let mut cursor_cluster_idx = 0usize;
        for raw_seq_id in candidate_seqs {
            let Some(seq_id) = pvault_core::types::SeqId::new(raw_seq_id) else {
                continue;
            };
            let Some((cid, _)) = index.cluster_id_for_seq_from(seq_id, cursor_cluster_idx) else {
                continue;
            };
            cursor_cluster_idx = cid.get() as usize;
            if cluster_bm.contains(cid.get()) {
                out.insert(raw_seq_id);
            }
        }
        return Some(out);
    }
    let mut seq_mask = roaring::RoaringBitmap::new();
    for cid_raw in cluster_bm {
        let Some(cid) = ClusterId::new(cid_raw) else {
            continue;
        };
        let seq_range = index.cluster_seq_id_range(cid);
        if seq_range.start < seq_range.end
            && candidate_seqs.range_cardinality(seq_range.clone()) > 0
        {
            seq_mask.insert_range(seq_range);
        }
    }
    seq_mask &= candidate_seqs;
    Some(seq_mask)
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

        let mut scores = vec![PackedSyncmerScore::EMPTY; SYNCMER_SHARD_CLUSTERS];
        let mut touched = Vec::new();
        let w = SyncmerHitWeight::from_postings_len(10, 1_000);
        // Touch 20 clusters (>= 2 hits on clusters 1, 2, 3, 17, 25; 1 hit on others)
        for cid in 0..20u16 {
            touched.push(cid);
            scores[cid as usize] = scores[cid as usize].record_hit(w);
        }
        for &cid in &[1u16, 2, 3, 17, 25] {
            scores[cid as usize] = scores[cid as usize].record_hit(w);
        }

        let mut shard_hits = pvault_core::sort::TopKU64Selector::with_capacity(16);
        let ctx = SyncmerShardQueryCtx {
            index: &clusters,
            min_syncmer_hits: 2,
            min_centroid_len: 50,
            max_centroid_len: 250,
            candidate_seqs: Some(&bm),
        };
        collect_shard_hits_by_candidates(
            &ctx,
            0,
            clusters.len(),
            &scores,
            &bm,
            (0, 320),
            &mut shard_hits,
        );
        // Only clusters 2 and 17 satisfy: in `bm`, >= 2 syncmer hits, and centroid_len in 50..=250
        // (cluster 3 has centroid_len=15 < 50). Each is emitted once despite cluster 2 having 2 seqs in `bm`.
        assert_eq!(shard_hits.into_id_sorted_usize_vec(), vec![2, 17]);
    }
}
