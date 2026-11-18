//! Bounded-Memory Partitioned Streaming Builder for `SectionKind::SyncmerIndex`
//! (`pvault_storage::syncmer_index::builder`).

use super::format::{encode_syncmer_run_header, syncmer_run_header_words};
use crate::format::{CACHE_LINE_ALIGN, align_up};
use crate::spool::{BufTempFile, CrcSpool, SectionPayload, write_zero_padding};
use pvault_core::search::SyncmerBucketId;
use pvault_core::types::{
    PVSYNC_MAGIC, RawSyncmerIndexHeader, RawSyncmerShardMeta, SYNCMER_SHARD_CLUSTERS,
};
use rayon::prelude::*;
use std::io::{Read, Write};
use std::path::Path;

const NUM_BUCKET_PARTITIONS: usize = 64;
const BUCKETS_PER_PARTITION: usize = SyncmerBucketId::SPACE / NUM_BUCKET_PARTITIONS; // 4,096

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
    pub(super) fn build_single_shard_in_memory(&mut self) -> anyhow::Result<Vec<u8>> {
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
