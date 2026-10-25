//! 64-Bucket Sequential Spool & 4-File `ColabFold` Quartet Execution Engine
//! (`pvault_ingest::a3m_ingest::quartet_spool`).

use super::cigar_batch::{
    BatchRecordSource, CigarClusterBatch, CompactCigarRow, InMemoryQuartetCorpus,
    build_cigar_batch_clusters_from_source, encode_cigar_batch_directly_parallel,
    read_next_bucket_aln_batch_with_scratch, read_next_cigar_batch,
};
use super::orphan_headers::{
    HeaderStreamBatch, HeaderStreamCursor, OrphanHeaderBuilder, OrphanHeaderStore,
    stream_headers_to_channel_deferred,
};
use super::quartet_types::{
    ColabFoldTsvQuartet, MemberSeqId, PackedRecordSpan, QuartetCorpusLimits,
    encode_unified_spool_payload, resolve_writable_spool_dir,
};
use super::{MAX_DENSE_ROUTER_MID, open_buffered_stream, parse_ascii_u32, trim_ascii_slice};
use pvault_core::types::Residue;
use pvault_storage::stockholm::IngestCluster;
use pvault_storage::writer::VaultWriter;
use rayon::prelude::*;
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;

/// Strongly-typed 6-bit cluster partition bucket identifier (`0..64`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ClusterBucketId(u8);

impl ClusterBucketId {
    pub const COUNT: usize = 64;
    pub const MASK: usize = Self::COUNT - 1;

    #[inline]
    #[must_use]
    pub const fn new(raw: u8) -> Option<Self> {
        if (raw as usize) < Self::COUNT {
            Some(Self(raw))
        } else {
            None
        }
    }

    #[inline]
    #[must_use]
    pub const fn from_ordinal(cluster_ordinal: usize) -> Self {
        #[expect(clippy::cast_possible_truncation, reason = "Self::MASK is 63")]
        Self((cluster_ordinal & Self::MASK) as u8)
    }

    #[inline]
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self.0
    }

    #[inline]
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }

    #[inline]
    #[must_use]
    pub const fn bit_mask(self) -> u64 {
        1u64 << self.0
    }
}

/// Compact 1-byte routing slot for a `MemberSeqId` across the 64 cluster buckets.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct MidBucketSlot(u8);

impl MidBucketSlot {
    pub const UNASSIGNED: Self = Self(0xFF);
    const MULTI_FLAG: u8 = 0x80;

    #[inline]
    #[must_use]
    pub const fn single(bucket: ClusterBucketId) -> Self {
        Self(bucket.as_u8())
    }

    #[inline]
    #[must_use]
    pub const fn multi(first_bucket: ClusterBucketId) -> Self {
        Self(Self::MULTI_FLAG | first_bucket.as_u8())
    }

    #[inline]
    #[must_use]
    pub const fn as_single(self) -> Option<ClusterBucketId> {
        ClusterBucketId::new(self.0)
    }

    #[inline]
    #[must_use]
    pub const fn is_multi(self) -> bool {
        self.0 != 0xFF && (self.0 & Self::MULTI_FLAG) != 0
    }
}

const _: () = {
    assert!(core::mem::size_of::<ClusterBucketId>() == 1);
    assert!(core::mem::size_of::<MidBucketSlot>() == 1);
};

/// Routes each `MemberSeqId` to the exact subset of the 64 cluster buckets that reference it.
#[derive(Default)]
pub struct MidBucketRouter {
    slots: Vec<MidBucketSlot>,
    overflow_masks: std::collections::HashMap<MemberSeqId, u64>,
}

impl MidBucketRouter {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn assign(&mut self, mid: MemberSeqId, bucket: ClusterBucketId) {
        let idx = mid.0 as usize;
        if idx <= MAX_DENSE_ROUTER_MID {
            if self.slots.len() <= idx {
                self.slots.resize(idx + 1, MidBucketSlot::UNASSIGNED);
            }
            let cur = self.slots[idx];
            if cur == MidBucketSlot::UNASSIGNED {
                self.slots[idx] = MidBucketSlot::single(bucket);
            } else if let Some(first) = cur.as_single() {
                if first != bucket {
                    let mask = first.bit_mask() | bucket.bit_mask();
                    self.overflow_masks.insert(mid, mask);
                    self.slots[idx] = MidBucketSlot::multi(first);
                }
            } else {
                *self.overflow_masks.entry(mid).or_insert(0) |= bucket.bit_mask();
            }
        } else {
            *self.overflow_masks.entry(mid).or_insert(0) |= bucket.bit_mask();
        }
    }

    #[inline]
    #[must_use]
    pub fn bucket_mask(&self, mid: MemberSeqId) -> u64 {
        let idx = mid.0 as usize;
        if let Some(&slot) = self.slots.get(idx) {
            if slot == MidBucketSlot::UNASSIGNED {
                0
            } else if let Some(b) = slot.as_single() {
                b.bit_mask()
            } else {
                self.overflow_masks.get(&mid).copied().unwrap_or(0)
            }
        } else {
            self.overflow_masks.get(&mid).copied().unwrap_or(0)
        }
    }
}

/// Sequential binary alignment spool for one of the 64 cluster buckets.
struct BucketAlnSpool {
    spool: Option<pvault_storage::spool::BufTempFile>,
    cluster_count: usize,
}

impl BucketAlnSpool {
    const fn new() -> Self {
        Self {
            spool: None,
            cluster_count: 0,
        }
    }

    fn write_cluster(
        &mut self,
        spool_dir: &Path,
        cid: MemberSeqId,
        rows: &[CompactCigarRow],
        batch_cigar_arena: &[u8],
        write_scratch: &mut Vec<u8>,
    ) -> anyhow::Result<()> {
        if self.spool.is_none() {
            self.spool = Some(pvault_storage::spool::BufTempFile::create(spool_dir)?);
        }
        let Some(spool) = &mut self.spool else {
            unreachable!()
        };
        let row_count = u32::try_from(rows.len())?;
        let mut cluster_arena_len = 0u32;
        for r in rows {
            cluster_arena_len = cluster_arena_len
                .checked_add(u32::from(r.cigar_len.get()))
                .ok_or_else(|| anyhow::anyhow!("Cluster CIGAR arena length overflow"))?;
        }
        let total_cluster_bytes = 12usize
            .saturating_add(rows.len().saturating_mul(16))
            .saturating_add(cluster_arena_len as usize);
        write_scratch.clear();
        write_scratch.reserve(total_cluster_bytes);
        write_scratch.extend_from_slice(&cid.0.to_le_bytes());
        write_scratch.extend_from_slice(&row_count.to_le_bytes());
        write_scratch.extend_from_slice(&cluster_arena_len.to_le_bytes());

        let mut local_cigar_off = 0u32;
        for row in rows {
            write_scratch.extend_from_slice(&row.mid.0.to_le_bytes());
            write_scratch.extend_from_slice(&local_cigar_off.to_le_bytes());
            write_scratch.extend_from_slice(&row.q_start.0.to_le_bytes());
            write_scratch.extend_from_slice(&row.t_start.to_le_bytes());
            write_scratch.extend_from_slice(&row.t_end.to_le_bytes());
            write_scratch.extend_from_slice(&row.cigar_len.get().to_le_bytes());
            local_cigar_off += u32::from(row.cigar_len.get());
        }
        for row in rows {
            let s = row.cigar_offset as usize;
            let e = s + usize::from(row.cigar_len.get());
            write_scratch.extend_from_slice(&batch_cigar_arena[s..e]);
        }
        spool.writer.write_all(write_scratch)?;
        self.cluster_count += 1;
        Ok(())
    }

    fn into_reader(self) -> anyhow::Result<Option<BufReader<File>>> {
        let Some(spool) = self.spool else {
            return Ok(None);
        };
        Ok(Some(spool.into_reader()?))
    }
}

/// Target uncompressed block size (`1 MiB`) per bucket before parallel `LZ4` block compression
/// ($64 \times 1\text{ MiB} = 64\text{ MiB}$ max total uncompressed staging across all 64 buckets).
const BUCKET_BLOCK_TARGET_BYTES: usize = 1024 * 1024;

/// Phase-stagger step (`16 KiB = 1 MiB / 64`) separating initial bucket flush thresholds so the
/// 64 buckets never flush simultaneously on the same Pass 2 batch.
const BUCKET_FLUSH_STAGGER_STEP_BYTES: usize = BUCKET_BLOCK_TARGET_BYTES / ClusterBucketId::COUNT;

/// Fixed `12-byte` little-endian frame header (`[uncomp_len: u32][comp_len: u32][rec_count: u32]`)
/// for each contiguous `LZ4` block frame in [`BucketSeqSpool`].
const SPOOL_FRAME_HEADER_BYTES: usize = 12;

/// Validated `12-byte` frame header for a contiguous `LZ4` block in [`BucketSeqSpool`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct SpoolFrameHeader {
    uncomp_len: u32,
    comp_len: u32,
    rec_count: u32,
}

impl SpoolFrameHeader {
    #[inline]
    const fn to_le_bytes(self) -> [u8; SPOOL_FRAME_HEADER_BYTES] {
        let h0 = self.uncomp_len.to_le_bytes();
        let h1 = self.comp_len.to_le_bytes();
        let h2 = self.rec_count.to_le_bytes();
        [
            h0[0], h0[1], h0[2], h0[3], h1[0], h1[1], h1[2], h1[3], h2[0], h2[1], h2[2], h2[3],
        ]
    }

    #[inline]
    const fn from_le_bytes(b: [u8; SPOOL_FRAME_HEADER_BYTES]) -> Self {
        Self {
            uncomp_len: u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            comp_len: u32::from_le_bytes([b[4], b[5], b[6], b[7]]),
            rec_count: u32::from_le_bytes([b[8], b[9], b[10], b[11]]),
        }
    }
}

/// Per-bucket compressed `LZ4` frame buffer shipped to [`Pass2SpoolWriter`] (`0` `slot_spool` files).
#[derive(Default)]
struct Pass2IoBucketBuf {
    comp_payload: Vec<u8>,
}

impl Pass2IoBucketBuf {
    const fn new() -> Self {
        Self {
            comp_payload: Vec::new(),
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.comp_payload.clear();
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.comp_payload.is_empty()
    }
}

/// Recycled 64-bucket I/O batch exchanged between Rayon `flush_pass2_batch` workers and the
/// single background [`Pass2SpoolWriter`] thread.
struct Pass2IoBatch {
    buckets: [Pass2IoBucketBuf; ClusterBucketId::COUNT],
}

impl Pass2IoBatch {
    fn new() -> Self {
        Self {
            buckets: core::array::from_fn(|_| Pass2IoBucketBuf::new()),
        }
    }

    #[inline]
    fn clear(&mut self) {
        for b in &mut self.buckets {
            b.clear();
        }
    }
}

/// Physical temporary payload spool file owned exclusively by the [`Pass2SpoolWriter`] thread
/// during Pass 2 (`0` `slot_spool` files).
#[derive(Default)]
struct BucketSpoolFiles {
    payload_spool: Option<pvault_storage::spool::BufTempFile>,
}

impl BucketSpoolFiles {
    const fn new() -> Self {
        Self {
            payload_spool: None,
        }
    }

    fn write_bucket_buf(&mut self, spool_dir: &Path, buf: &Pass2IoBucketBuf) -> anyhow::Result<()> {
        if buf.is_empty() {
            return Ok(());
        }
        if self.payload_spool.is_none() {
            self.payload_spool = Some(pvault_storage::spool::BufTempFile::create(spool_dir)?);
        }
        let Some(payload_spool) = &mut self.payload_spool else {
            unreachable!()
        };
        payload_spool.writer.write_all(&buf.comp_payload)?;
        Ok(())
    }
}

/// Dedicated single-thread Pass 2 background spool writer (`"pvault-p2-io"`).
///
/// Owns all 64 bucket payload temporary files (`0` `slot_spool` files) during Pass 2 and executes
/// sequential `write_all` calls per bucket while the `_seq.tsv.gz` `gunzip` reader and 8 Rayon
/// compute threads prepare and `LZ4`-compress the next batch in memory.
struct Pass2SpoolWriter {
    work_tx: Option<std::sync::mpsc::SyncSender<Pass2IoBatch>>,
    free_rx: Option<std::sync::mpsc::Receiver<Pass2IoBatch>>,
    handle:
        Option<std::thread::JoinHandle<anyhow::Result<[BucketSpoolFiles; ClusterBucketId::COUNT]>>>,
}

impl Pass2SpoolWriter {
    fn spawn(spool_dir: &Path) -> anyhow::Result<Self> {
        let (work_tx, work_rx) = std::sync::mpsc::sync_channel::<Pass2IoBatch>(2);
        let (free_tx, free_rx) = std::sync::mpsc::sync_channel::<Pass2IoBatch>(2);
        let _ = free_tx.send(Pass2IoBatch::new());
        let _ = free_tx.send(Pass2IoBatch::new());

        let spool_dir_owned = spool_dir.to_path_buf();
        let handle = std::thread::Builder::new()
            .name("pvault-p2-io".into())
            .spawn(
                move || -> anyhow::Result<[BucketSpoolFiles; ClusterBucketId::COUNT]> {
                    let mut files: [BucketSpoolFiles; ClusterBucketId::COUNT] =
                        core::array::from_fn(|_| BucketSpoolFiles::new());
                    while let Ok(batch) = work_rx.recv() {
                        for (b_idx, bucket_buf) in batch.buckets.iter().enumerate() {
                            files[b_idx].write_bucket_buf(&spool_dir_owned, bucket_buf)?;
                        }
                        let _ = free_tx.send(batch);
                    }
                    Ok(files)
                },
            )?;

        Ok(Self {
            work_tx: Some(work_tx),
            free_rx: Some(free_rx),
            handle: Some(handle),
        })
    }

    fn checkout_batch(&mut self) -> anyhow::Result<Pass2IoBatch> {
        let Some(ref rx) = self.free_rx else {
            anyhow::bail!("Pass2SpoolWriter free_rx already closed");
        };
        if let Ok(mut batch) = rx.recv() {
            batch.clear();
            return Ok(batch);
        }
        self.join_and_propagate_err()?;
        anyhow::bail!("Pass2SpoolWriter background thread exited unexpectedly")
    }

    fn submit_batch(&mut self, batch: Pass2IoBatch) -> anyhow::Result<()> {
        let has_work = batch.buckets.iter().any(|b| !b.is_empty());
        if !has_work {
            let Some(ref tx) = self.work_tx else {
                anyhow::bail!("Pass2SpoolWriter work_tx already closed");
            };
            if tx.send(batch).is_err() {
                self.join_and_propagate_err()?;
                anyhow::bail!(
                    "Pass2SpoolWriter background thread exited during empty batch return"
                );
            }
            return Ok(());
        }
        let Some(ref tx) = self.work_tx else {
            anyhow::bail!("Pass2SpoolWriter work_tx already closed");
        };
        if tx.send(batch).is_err() {
            self.join_and_propagate_err()?;
            anyhow::bail!("Pass2SpoolWriter background thread exited during submit_batch");
        }
        Ok(())
    }

    fn join_and_propagate_err(&mut self) -> anyhow::Result<()> {
        let _ = self.work_tx.take();
        let _ = self.free_rx.take();
        if let Some(handle) = self.handle.take() {
            let _ = handle
                .join()
                .map_err(|_| anyhow::anyhow!("Pass2SpoolWriter thread panicked"))??;
        }
        Ok(())
    }

    fn finish(mut self) -> anyhow::Result<[BucketSpoolFiles; ClusterBucketId::COUNT]> {
        let _ = self.work_tx.take();
        let _ = self.free_rx.take();
        let Some(handle) = self.handle.take() else {
            anyhow::bail!("Pass2SpoolWriter handle already consumed");
        };
        handle
            .join()
            .map_err(|_| anyhow::anyhow!("Pass2SpoolWriter thread panicked"))?
    }
}

impl Drop for Pass2SpoolWriter {
    fn drop(&mut self) {
        let _ = self.work_tx.take();
        let _ = self.free_rx.take();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// Self-indexing, contiguous `1 MiB` `LZ4`-compressed payload spool for one of the 64 cluster
/// buckets.
struct BucketSeqSpool {
    payload_spool: Option<pvault_storage::spool::BufTempFile>,
    staging_payload: Vec<u8>,
    staging_rec_count: usize,
    next_flush_target_bytes: usize,
    record_count: usize,
    payload_bytes: usize,
    comp_payload_bytes: usize,
    frame_count: usize,
}

impl BucketSeqSpool {
    const fn new(bucket_idx: usize) -> Self {
        let initial_target = (bucket_idx + 1) * BUCKET_FLUSH_STAGGER_STEP_BYTES;
        Self {
            payload_spool: None,
            staging_payload: Vec::new(),
            staging_rec_count: 0,
            next_flush_target_bytes: if initial_target > 0
                && initial_target <= BUCKET_BLOCK_TARGET_BYTES
            {
                initial_target
            } else {
                BUCKET_BLOCK_TARGET_BYTES
            },
            record_count: 0,
            payload_bytes: 0,
            comp_payload_bytes: 0,
            frame_count: 0,
        }
    }

    /// Compresses `self.staging_payload` into a `12-byte`-framed `LZ4` block appended directly to
    /// `out_bucket.comp_payload` (`0` Rayon I/O syscalls, `0` columnar transposition).
    fn compress_staging_into_io_bucket(
        &mut self,
        out_bucket: &mut Pass2IoBucketBuf,
    ) -> anyhow::Result<()> {
        if self.staging_payload.is_empty() {
            anyhow::ensure!(
                self.staging_rec_count == 0,
                "BucketSeqSpool non-zero staging_rec_count ({}) with empty staging_payload",
                self.staging_rec_count
            );
            return Ok(());
        }
        anyhow::ensure!(
            self.staging_rec_count > 0,
            "BucketSeqSpool non-empty staging_payload ({} B) with zero staging_rec_count",
            self.staging_payload.len()
        );
        let uncomp_len = self.staging_payload.len();
        let uncomp_u32 = u32::try_from(uncomp_len).map_err(|_| {
            anyhow::anyhow!("BucketSeqSpool LZ4 uncompressed block exceeds u32::MAX")
        })?;
        let rec_count_u32 = u32::try_from(self.staging_rec_count)
            .map_err(|_| anyhow::anyhow!("BucketSeqSpool block record count exceeds u32::MAX"))?;
        let max_comp = lz4_flex::block::get_maximum_output_size(uncomp_len);
        let start = out_bucket.comp_payload.len();
        out_bucket
            .comp_payload
            .resize(start + SPOOL_FRAME_HEADER_BYTES + max_comp, 0);
        let comp_len = lz4_flex::block::compress_into(
            &self.staging_payload,
            &mut out_bucket.comp_payload[start + SPOOL_FRAME_HEADER_BYTES..],
        )
        .map_err(|e| anyhow::anyhow!("BucketSeqSpool LZ4 compress failed: {e}"))?;
        let comp_u32 = u32::try_from(comp_len)
            .map_err(|_| anyhow::anyhow!("BucketSeqSpool LZ4 compressed block exceeds u32::MAX"))?;
        let frame_hdr = SpoolFrameHeader {
            uncomp_len: uncomp_u32,
            comp_len: comp_u32,
            rec_count: rec_count_u32,
        };
        out_bucket.comp_payload[start..start + SPOOL_FRAME_HEADER_BYTES]
            .copy_from_slice(&frame_hdr.to_le_bytes());
        let framed_len = SPOOL_FRAME_HEADER_BYTES + comp_len;
        out_bucket.comp_payload.truncate(start + framed_len);
        self.comp_payload_bytes = self
            .comp_payload_bytes
            .checked_add(framed_len)
            .ok_or_else(|| anyhow::anyhow!("BucketSeqSpool compressed byte count overflow"))?;
        self.frame_count = self
            .frame_count
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("BucketSeqSpool LZ4 frame count overflow"))?;
        self.staging_payload.clear();
        self.staging_rec_count = 0;
        self.next_flush_target_bytes = BUCKET_BLOCK_TARGET_BYTES;
        Ok(())
    }

    fn write_batch(
        &mut self,
        batch_payload: &[u8],
        batch_rec_count: usize,
        out_bucket: &mut Pass2IoBucketBuf,
    ) -> anyhow::Result<()> {
        if batch_rec_count == 0 {
            anyhow::ensure!(
                batch_payload.is_empty(),
                "BucketSeqSpool::write_batch called with 0 records but {} payload bytes",
                batch_payload.len()
            );
            return Ok(());
        }
        self.record_count = self
            .record_count
            .checked_add(batch_rec_count)
            .ok_or_else(|| anyhow::anyhow!("BucketSeqSpool record count overflow"))?;
        self.payload_bytes = self
            .payload_bytes
            .checked_add(batch_payload.len())
            .ok_or_else(|| anyhow::anyhow!("BucketSeqSpool payload byte count overflow"))?;

        let target_cap = BUCKET_BLOCK_TARGET_BYTES.saturating_mul(2);
        if self.staging_payload.capacity() < target_cap {
            self.staging_payload
                .reserve(target_cap - self.staging_payload.len());
        }
        self.staging_payload.extend_from_slice(batch_payload);
        self.staging_rec_count = self
            .staging_rec_count
            .checked_add(batch_rec_count)
            .ok_or_else(|| anyhow::anyhow!("BucketSeqSpool staging record count overflow"))?;
        if self.staging_payload.len() >= self.next_flush_target_bytes {
            self.compress_staging_into_io_bucket(out_bucket)?;
        }
        Ok(())
    }

    fn finish_pass2_into_io_bucket(
        &mut self,
        out_bucket: &mut Pass2IoBucketBuf,
    ) -> anyhow::Result<()> {
        self.compress_staging_into_io_bucket(out_bucket)?;
        self.staging_payload = Vec::new();
        Ok(())
    }

    /// Reads the raw `LZ4`-framed payload spool into `comp_slab` on `"pvault-bkt-pre"` and indexes
    /// all `12-byte` [`SpoolFrameHeader`]s without decompressing on the prefetcher thread.
    fn read_into_compressed_slab(
        self,
        comp_slab: &mut CompressedBucketSlab,
        soft_max_bytes: usize,
    ) -> anyhow::Result<()> {
        comp_slab.read_and_index_from_spool(
            self.payload_spool,
            self.comp_payload_bytes,
            self.payload_bytes,
            self.record_count,
            self.frame_count,
            soft_max_bytes,
        )
    }
}

/// Validated byte and record span for a single `LZ4` block frame inside [`CompressedBucketSlab`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct SpoolFrameSpan {
    comp_offset: usize,
    comp_len: usize,
    uncomp_offset: usize,
    uncomp_len: usize,
    rec_offset: usize,
    rec_count: usize,
}

/// Reusable compressed `LZ4` bucket slab and validated frame offset directory populated by
/// [`BucketArenaPrefetcher`] (`"pvault-bkt-pre"`), decompressed in parallel across Rayon worker
/// threads, and immediately recycled before slot sorting and cluster encoding.
struct CompressedBucketSlab {
    raw_bytes: Vec<u8>,
    frames: Vec<SpoolFrameSpan>,
    uncomp_total_bytes: usize,
    total_records: usize,
}

impl CompressedBucketSlab {
    fn with_capacity(max_comp_bytes: usize, max_frames: usize) -> Self {
        let mut raw_bytes = Vec::new();
        raw_bytes.reserve_exact(max_comp_bytes);
        let mut frames = Vec::new();
        frames.reserve_exact(max_frames);
        Self {
            raw_bytes,
            frames,
            uncomp_total_bytes: 0,
            total_records: 0,
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.raw_bytes.clear();
        self.frames.clear();
        self.uncomp_total_bytes = 0;
        self.total_records = 0;
    }

    fn read_and_index_from_spool(
        &mut self,
        payload_spool: Option<pvault_storage::spool::BufTempFile>,
        expected_comp_bytes: usize,
        expected_uncomp_bytes: usize,
        expected_records: usize,
        expected_frames: usize,
        soft_max_bytes: usize,
    ) -> anyhow::Result<()> {
        self.clear();
        if self.raw_bytes.capacity() > soft_max_bytes && expected_comp_bytes <= soft_max_bytes {
            self.raw_bytes.shrink_to(expected_comp_bytes);
        }
        if expected_comp_bytes > self.raw_bytes.capacity() {
            self.raw_bytes
                .reserve_exact(expected_comp_bytes - self.raw_bytes.len());
        }
        if expected_frames > self.frames.capacity() {
            self.frames
                .reserve_exact(expected_frames - self.frames.len());
        }
        self.uncomp_total_bytes = expected_uncomp_bytes;
        self.total_records = expected_records;

        if expected_uncomp_bytes == 0 {
            anyhow::ensure!(
                expected_comp_bytes == 0 && expected_records == 0 && expected_frames == 0,
                "Empty bucket uncompressed payload with non-zero metadata (comp={expected_comp_bytes}, recs={expected_records}, frames={expected_frames})"
            );
            return Ok(());
        }

        let Some(spool) = payload_spool else {
            anyhow::bail!(
                "BucketSeqSpool missing payload_spool for non-empty bucket (uncomp={expected_uncomp_bytes})"
            );
        };
        let mut payload_file = spool.into_file()?;
        self.raw_bytes.resize(expected_comp_bytes, 0);
        payload_file.read_exact(&mut self.raw_bytes)?;
        drop(payload_file);

        self.parse_frame_index(expected_uncomp_bytes, expected_records, expected_frames)
    }

    fn parse_frame_index(
        &mut self,
        expected_uncomp_bytes: usize,
        expected_records: usize,
        expected_frames: usize,
    ) -> anyhow::Result<()> {
        self.frames.clear();
        self.uncomp_total_bytes = expected_uncomp_bytes;
        self.total_records = expected_records;
        let total_comp = self.raw_bytes.len();
        let mut comp_cursor = 0usize;
        let mut uncomp_cursor = 0usize;
        let mut rec_cursor = 0usize;

        while comp_cursor < total_comp {
            let hdr_end = comp_cursor
                .checked_add(SPOOL_FRAME_HEADER_BYTES)
                .ok_or_else(|| anyhow::anyhow!("BucketSeqSpool LZ4 header offset overflow"))?;
            let Some(hdr_slice) = self.raw_bytes.get(comp_cursor..hdr_end) else {
                anyhow::bail!(
                    "BucketSeqSpool truncated LZ4 12-byte frame header at offset {comp_cursor} (total_comp={total_comp})"
                );
            };
            let mut hdr_bytes = [0u8; SPOOL_FRAME_HEADER_BYTES];
            hdr_bytes.copy_from_slice(hdr_slice);
            let hdr = SpoolFrameHeader::from_le_bytes(hdr_bytes);
            let uncomp_len = hdr.uncomp_len as usize;
            let comp_len = hdr.comp_len as usize;
            let rec_count = hdr.rec_count as usize;
            if uncomp_len == 0 || comp_len == 0 || rec_count == 0 {
                anyhow::bail!(
                    "BucketSeqSpool invalid LZ4 frame at offset {comp_cursor} (uncomp={uncomp_len}, comp={comp_len}, recs={rec_count})"
                );
            }
            let comp_end = hdr_end
                .checked_add(comp_len)
                .ok_or_else(|| anyhow::anyhow!("BucketSeqSpool LZ4 compressed frame overflow"))?;
            if comp_end > total_comp {
                anyhow::bail!(
                    "BucketSeqSpool LZ4 frame compressed payload overruns slab ({comp_end} > {total_comp})"
                );
            }
            let uncomp_end = uncomp_cursor
                .checked_add(uncomp_len)
                .ok_or_else(|| anyhow::anyhow!("BucketSeqSpool LZ4 uncompressed frame overflow"))?;
            if uncomp_end > expected_uncomp_bytes {
                anyhow::bail!(
                    "BucketSeqSpool LZ4 frame overruns uncompressed arena ({uncomp_end} > {expected_uncomp_bytes})"
                );
            }
            let rec_end = rec_cursor
                .checked_add(rec_count)
                .ok_or_else(|| anyhow::anyhow!("BucketSeqSpool LZ4 frame record count overflow"))?;
            if rec_end > expected_records {
                anyhow::bail!(
                    "BucketSeqSpool LZ4 frame overruns bucket record count ({rec_end} > {expected_records})"
                );
            }
            self.frames.push(SpoolFrameSpan {
                comp_offset: hdr_end,
                comp_len,
                uncomp_offset: uncomp_cursor,
                uncomp_len,
                rec_offset: rec_cursor,
                rec_count,
            });
            comp_cursor = comp_end;
            uncomp_cursor = uncomp_end;
            rec_cursor = rec_end;
        }

        anyhow::ensure!(
            uncomp_cursor == expected_uncomp_bytes,
            "BucketSeqSpool LZ4 total uncompressed bytes mismatch: expected {expected_uncomp_bytes}, indexed {uncomp_cursor}"
        );
        anyhow::ensure!(
            rec_cursor == expected_records,
            "BucketSeqSpool LZ4 total record count mismatch: expected {expected_records}, indexed {rec_cursor}"
        );
        anyhow::ensure!(
            self.frames.len() == expected_frames,
            "BucketSeqSpool LZ4 frame count mismatch: expected {expected_frames}, indexed {}",
            self.frames.len()
        );
        Ok(())
    }
}

/// Safe divide-and-conquer parallel `LZ4` frame decompression and in-cache `14-byte`
/// `UnifiedSpoolRecord` prefix hop (`0` `unsafe`, `0` intermediate buffer, `0` `memcpy` re-interleave).
fn decompress_and_index_lz4_frames_dc(
    raw_bytes: &[u8],
    frames: &[SpoolFrameSpan],
    base_uncomp_offset: usize,
    base_rec_offset: usize,
    out_payload: &mut [u8],
    out_slots: &mut [BucketArenaSlot],
) -> anyhow::Result<()> {
    if frames.len() <= 2 {
        for frame in frames {
            let local_uncomp_start = frame
                .uncomp_offset
                .checked_sub(base_uncomp_offset)
                .ok_or_else(|| anyhow::anyhow!("LZ4 frame uncompressed offset underflow"))?;
            let local_uncomp_end = local_uncomp_start
                .checked_add(frame.uncomp_len)
                .ok_or_else(|| anyhow::anyhow!("LZ4 frame uncompressed end overflow"))?;
            let local_rec_start = frame
                .rec_offset
                .checked_sub(base_rec_offset)
                .ok_or_else(|| anyhow::anyhow!("LZ4 frame record offset underflow"))?;
            let local_rec_end = local_rec_start
                .checked_add(frame.rec_count)
                .ok_or_else(|| anyhow::anyhow!("LZ4 frame record end overflow"))?;
            let comp_end = frame
                .comp_offset
                .checked_add(frame.comp_len)
                .ok_or_else(|| anyhow::anyhow!("LZ4 frame compressed end overflow"))?;
            let Some(comp_slice) = raw_bytes.get(frame.comp_offset..comp_end) else {
                anyhow::bail!("LZ4 frame compressed slice out of bounds");
            };
            let Some(dst_payload) = out_payload.get_mut(local_uncomp_start..local_uncomp_end)
            else {
                anyhow::bail!("LZ4 frame destination payload slice out of bounds");
            };
            let Some(dst_slots) = out_slots.get_mut(local_rec_start..local_rec_end) else {
                anyhow::bail!("LZ4 frame destination slot slice out of bounds");
            };
            let written = lz4_flex::block::decompress_into(comp_slice, dst_payload)
                .map_err(|e| anyhow::anyhow!("BucketSeqSpool LZ4 decompress failed: {e}"))?;
            if written != frame.uncomp_len {
                anyhow::bail!(
                    "BucketSeqSpool LZ4 decompressed length mismatch: expected {}, got {written}",
                    frame.uncomp_len
                );
            }
            index_decompressed_frame_records_in_cache(dst_payload, frame.uncomp_offset, dst_slots)?;
        }
        return Ok(());
    }

    let mid = frames.len() / 2;
    let (left_frames, right_frames) = frames.split_at(mid);
    let right_first = &right_frames[0];
    let split_uncomp_pos = right_first
        .uncomp_offset
        .checked_sub(base_uncomp_offset)
        .ok_or_else(|| anyhow::anyhow!("LZ4 frame split uncompressed offset underflow"))?;
    let split_rec_pos = right_first
        .rec_offset
        .checked_sub(base_rec_offset)
        .ok_or_else(|| anyhow::anyhow!("LZ4 frame split record offset underflow"))?;
    if split_uncomp_pos > out_payload.len() || split_rec_pos > out_slots.len() {
        anyhow::bail!("LZ4 frame split offset exceeds output slice bounds");
    }
    let (left_payload, right_payload) = out_payload.split_at_mut(split_uncomp_pos);
    let (left_slots, right_slots) = out_slots.split_at_mut(split_rec_pos);
    let (res_l, res_r) = rayon::join(
        || {
            decompress_and_index_lz4_frames_dc(
                raw_bytes,
                left_frames,
                base_uncomp_offset,
                base_rec_offset,
                left_payload,
                left_slots,
            )
        },
        || {
            decompress_and_index_lz4_frames_dc(
                raw_bytes,
                right_frames,
                right_first.uncomp_offset,
                right_first.rec_offset,
                right_payload,
                right_slots,
            )
        },
    );
    res_l?;
    res_r
}

/// Walks a newly decompressed `~1 MiB` frame slice warm in L1/L2 cache using 14-byte header hops
/// (`0` `memcpy`) to populate `dst_slots`.
#[inline]
fn index_decompressed_frame_records_in_cache(
    dst_payload: &[u8],
    frame_uncomp_offset: usize,
    dst_slots: &mut [BucketArenaSlot],
) -> anyhow::Result<()> {
    let mut cur = 0usize;
    for slot_out in dst_slots.iter_mut() {
        let Some(rem) = dst_payload.get(cur..) else {
            anyhow::bail!("BucketSeqSpool record cursor out of bounds in frame");
        };
        let hdr = super::quartet_types::inspect_unified_spool_record_header(rem)?;
        let next_cur = cur
            .checked_add(hdr.total_byte_len)
            .ok_or_else(|| anyhow::anyhow!("BucketSeqSpool frame record cursor overflow"))?;
        if next_cur > dst_payload.len() {
            anyhow::bail!(
                "Truncated UnifiedSpoolRecord in frame ({next_cur} > {})",
                dst_payload.len()
            );
        }
        let abs_off = (frame_uncomp_offset + cur) as u64;
        let span = PackedRecordSpan::new(abs_off, hdr.total_byte_len)?;
        *slot_out = BucketArenaSlot::new(MemberSeqId(hdr.mid), span);
        cur = next_cur;
    }
    anyhow::ensure!(
        cur == dst_payload.len(),
        "Frame record scan consumed {cur} bytes, expected {}",
        dst_payload.len()
    );
    Ok(())
}

const ARENA_PREFIX_BUCKETS: usize = 65_536;

#[inline]
const fn compute_arena_prefix_shift(max_mid: u32) -> u32 {
    let span = (max_mid as u64) + 1;
    let per_bucket = span.div_ceil(ARENA_PREFIX_BUCKETS as u64);
    if per_bucket <= (1u64 << 13) {
        13
    } else {
        let shift = per_bucket.next_power_of_two().trailing_zeros();
        if shift < 13 { 13 } else { shift }
    }
}

#[inline]
const fn arena_prefix_idx(mid: MemberSeqId, shift: u32) -> usize {
    let shifted = (mid.0 as usize) >> shift;
    if shifted < ARENA_PREFIX_BUCKETS {
        shifted
    } else {
        ARENA_PREFIX_BUCKETS - 1
    }
}

/// 16-byte `#[repr(C)]` `Pod + Zeroable` bucket arena index slot.
///
/// Uses an explicit zeroed `_pad: u32` field and a plain `raw_span: u64` field so bulk file reads
/// into `&mut [BucketArenaSlot]` never produce uninitialized padding or `NonZeroU64` zero-init UB.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
struct BucketArenaSlot {
    mid: MemberSeqId,
    _pad: u32,
    raw_span: u64,
}

const _: () = assert!(core::mem::size_of::<BucketArenaSlot>() == 16);

impl BucketArenaSlot {
    #[inline]
    const fn new(mid: MemberSeqId, span: PackedRecordSpan) -> Self {
        Self {
            mid,
            _pad: 0,
            raw_span: span.raw_u64(),
        }
    }

    #[inline]
    const fn offset(self) -> u64 {
        self.raw_span >> PackedRecordSpan::LEN_BITS
    }

    #[inline]
    fn span(self) -> Option<PackedRecordSpan> {
        PackedRecordSpan::from_raw_u64(self.raw_span)
    }
}

/// Contiguous in-RAM sequence+header arena for a single active cluster bucket
pub(crate) struct BucketRecordArena {
    payload_arena: Vec<u8>,
    slots: Vec<BucketArenaSlot>,
    prefix_offsets: Vec<u32>,
    prefix_shift: u32,
}

impl BucketRecordArena {
    pub(crate) fn with_capacity(max_payload_bytes: usize, max_records: usize) -> Self {
        let mut payload_arena = Vec::new();
        payload_arena.reserve_exact(max_payload_bytes);
        let mut slots = Vec::new();
        slots.reserve_exact(max_records);
        Self {
            payload_arena,
            slots,
            prefix_offsets: vec![0u32; ARENA_PREFIX_BUCKETS + 1],
            prefix_shift: 13,
        }
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        self.payload_arena.clear();
        self.slots.clear();
        self.prefix_offsets.clear();
        self.prefix_shift = 13;
    }

    #[inline]
    pub(crate) fn prepare_for_bucket(
        &mut self,
        expected_payload_bytes: usize,
        expected_records: usize,
        soft_max_bytes: usize,
    ) {
        self.clear();
        if self.payload_arena.capacity() > soft_max_bytes
            && expected_payload_bytes <= soft_max_bytes
        {
            self.payload_arena.shrink_to(expected_payload_bytes);
        }
        if expected_payload_bytes > self.payload_arena.capacity() {
            self.payload_arena
                .reserve_exact(expected_payload_bytes - self.payload_arena.len());
        }
        if expected_records > self.slots.capacity() {
            self.slots
                .reserve_exact(expected_records - self.slots.len());
        }
    }

    /// Decompresses all `LZ4` frames from `comp_slab` directly into `self.payload_arena` and
    /// populates `self.slots` in parallel across Rayon worker threads using safe divide-and-conquer
    /// slice splitting and in-cache 14-byte header hops.
    fn decompress_and_index_from_slab_parallel(
        &mut self,
        comp_slab: &CompressedBucketSlab,
        soft_max_bytes: usize,
    ) -> anyhow::Result<()> {
        self.prepare_for_bucket(
            comp_slab.uncomp_total_bytes,
            comp_slab.total_records,
            soft_max_bytes,
        );
        if comp_slab.uncomp_total_bytes == 0 {
            anyhow::ensure!(
                comp_slab.frames.is_empty() && comp_slab.total_records == 0,
                "Empty bucket uncompressed total with non-empty frames ({}) or records ({})",
                comp_slab.frames.len(),
                comp_slab.total_records
            );
            self.rebuild_prefix_directory();
            return Ok(());
        }
        self.payload_arena.resize(comp_slab.uncomp_total_bytes, 0);
        self.slots
            .resize(comp_slab.total_records, bytemuck::Zeroable::zeroed());
        decompress_and_index_lz4_frames_dc(
            &comp_slab.raw_bytes,
            &comp_slab.frames,
            0,
            0,
            &mut self.payload_arena,
            &mut self.slots,
        )
    }

    /// Sorts `self.slots` by `(mid, offset)` in parallel across Rayon workers, deduplicates any
    /// duplicate `mid` rows deterministically, and builds the 65,536-entry prefix directory in a
    /// single linear pass.
    pub(crate) fn sort_and_build_prefix_directory(&mut self) {
        if !self.slots.is_sorted_by_key(|s| (s.mid, s.offset())) {
            self.slots.par_sort_unstable_by_key(|s| (s.mid, s.offset()));
        }
        let has_dups = self.slots.windows(2).any(|w| w[0].mid == w[1].mid);
        if has_dups {
            self.slots.dedup_by(|a, b| {
                if a.mid == b.mid {
                    *b = *a;
                    true
                } else {
                    false
                }
            });
        }
        self.rebuild_prefix_directory();
    }

    pub(crate) fn rebuild_prefix_directory(&mut self) {
        self.prefix_offsets.clear();
        self.prefix_offsets.resize(ARENA_PREFIX_BUCKETS + 1, 0);
        let Some(last_slot) = self.slots.last() else {
            self.prefix_shift = 13;
            return;
        };
        let shift = compute_arena_prefix_shift(last_slot.mid.0);
        self.prefix_shift = shift;
        for slot in &self.slots {
            let p = arena_prefix_idx(slot.mid, shift);
            self.prefix_offsets[p + 1] += 1;
        }
        let mut running = 0u32;
        for off in &mut self.prefix_offsets {
            running += *off;
            *off = running;
        }
    }

    #[inline]
    pub(crate) fn get_raw_record(&self, mid: MemberSeqId) -> Option<&[u8]> {
        let window = if self.prefix_offsets.len() == ARENA_PREFIX_BUCKETS + 1 {
            let p = arena_prefix_idx(mid, self.prefix_shift);
            let start = self.prefix_offsets[p] as usize;
            let end = self.prefix_offsets[p + 1] as usize;
            self.slots.get(start..end)?
        } else {
            &self.slots[..]
        };
        let idx = window.binary_search_by_key(&mid, |s| s.mid).ok()?;
        let span = window[idx].span()?;
        let s = usize::try_from(span.offset()).ok()?;
        let e = s.checked_add(span.byte_len())?;
        self.payload_arena.get(s..e)
    }
}

fn partition_aln_into_buckets(
    aln_path: &Path,
    spool_dir: &Path,
) -> anyhow::Result<(
    MidBucketRouter,
    [BucketAlnSpool; ClusterBucketId::COUNT],
    usize,
)> {
    let mut aln_reader = open_buffered_stream(aln_path)?;
    let mut raw_line = Vec::with_capacity(512);
    let mut cur_cid = None;
    let mut pending_first_row = None;
    let mut batch = CigarClusterBatch::new();
    let mut router = MidBucketRouter::new();
    let mut aln_spools: [BucketAlnSpool; ClusterBucketId::COUNT] =
        core::array::from_fn(|_| BucketAlnSpool::new());
    let mut cluster_ordinal = 0usize;
    let mut write_scratch = Vec::with_capacity(64 * 1024);

    loop {
        batch.clear();
        let eof = read_next_cigar_batch(
            &mut aln_reader,
            &mut raw_line,
            &mut cur_cid,
            &mut pending_first_row,
            &mut batch,
        )?;
        for (c_idx, &cid) in batch.cluster_cids.iter().enumerate() {
            let bucket = ClusterBucketId::from_ordinal(cluster_ordinal);
            cluster_ordinal += 1;
            let s = batch.cluster_offsets[c_idx] as usize;
            let e = batch.cluster_offsets[c_idx + 1] as usize;
            let rows = &batch.rows[s..e];
            router.assign(cid, bucket);
            for row in rows {
                router.assign(row.mid, bucket);
            }
            aln_spools[bucket.as_usize()].write_cluster(
                spool_dir,
                cid,
                rows,
                &batch.cigar_arena,
                &mut write_scratch,
            )?;
        }
        if eof {
            break;
        }
    }

    Ok((router, aln_spools, cluster_ordinal))
}

const PASS2_PARALLEL_BATCH_ROWS: usize = 32_768;
const PASS2_CHUNK_ROWS: usize = 4_096;

#[derive(Copy, Clone)]
struct Pass2StagedRow {
    mid: u32,
    mask: u64,
    seq_start: u32,
    seq_end: u32,
    acc_start: u32,
    acc_end: u32,
    desc_start: u32,
    desc_end: u32,
    has_hdr: bool,
    tax_id: Option<pvault_core::types::TaxId>,
}

struct Pass2ChunkBuckets {
    payloads: [Vec<u8>; ClusterBucketId::COUNT],
    rec_counts: [usize; ClusterBucketId::COUNT],
}

impl Pass2ChunkBuckets {
    fn new() -> Self {
        Self {
            payloads: core::array::from_fn(|_| Vec::new()),
            rec_counts: [0; ClusterBucketId::COUNT],
        }
    }
}

fn flush_pass2_batch(
    staged_rows: &[Pass2StagedRow],
    staged_bytes: &[u8],
    seq_spools: &mut [BucketSeqSpool; ClusterBucketId::COUNT],
    spool_writer: &mut Pass2SpoolWriter,
) -> anyhow::Result<()> {
    if staged_rows.is_empty() {
        return Ok(());
    }
    let chunk_outputs: Vec<Pass2ChunkBuckets> = staged_rows
        .par_chunks(PASS2_CHUNK_ROWS)
        .map(|chunk| -> anyhow::Result<Pass2ChunkBuckets> {
            let mut out = Pass2ChunkBuckets::new();
            let mut row_seq_scratch = Vec::with_capacity(1024);
            let mut packed_seq_scratch = Vec::with_capacity(512);
            let mut record_scratch = Vec::with_capacity(1024);
            for row in chunk {
                let seq_raw = &staged_bytes[row.seq_start as usize..row.seq_end as usize];
                row_seq_scratch.clear();
                row_seq_scratch.reserve(seq_raw.len());
                row_seq_scratch.extend(seq_raw.iter().filter_map(|&b| Residue::from_ascii(b)));
                if row_seq_scratch.is_empty() || u16::try_from(row_seq_scratch.len()).is_err() {
                    continue;
                }
                let hdr_ref = if row.has_hdr {
                    let acc = &staged_bytes[row.acc_start as usize..row.acc_end as usize];
                    let desc = &staged_bytes[row.desc_start as usize..row.desc_end as usize];
                    Some((acc, desc, row.tax_id))
                } else {
                    None
                };
                if !encode_unified_spool_payload(
                    &mut record_scratch,
                    &mut packed_seq_scratch,
                    row.mid,
                    hdr_ref,
                    &row_seq_scratch,
                )? {
                    continue;
                }
                let _ = PackedRecordSpan::new(0, record_scratch.len())?;
                let mut mask = row.mask;
                while mask != 0 {
                    let b_idx = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    out.payloads[b_idx].extend_from_slice(&record_scratch);
                    out.rec_counts[b_idx] += 1;
                }
            }
            Ok(out)
        })
        .collect::<anyhow::Result<Vec<_>>>()?;

    let mut io_batch = spool_writer.checkout_batch()?;
    seq_spools
        .par_iter_mut()
        .zip(io_batch.buckets.par_iter_mut())
        .enumerate()
        .try_for_each(|(b_idx, (spool, out_bucket))| -> anyhow::Result<()> {
            for chunk in &chunk_outputs {
                spool.write_batch(&chunk.payloads[b_idx], chunk.rec_counts[b_idx], out_bucket)?;
            }
            Ok(())
        })?;
    spool_writer.submit_batch(io_batch)
}

#[expect(
    clippy::too_many_lines,
    reason = "Cohesive Pass 2 header+sequence lockstep staging and parallel bucket routing"
)]
fn route_sequences_and_headers_into_buckets(
    header_path: &Path,
    seq_path: &Path,
    spool_dir: &Path,
    router: &MidBucketRouter,
) -> anyhow::Result<([BucketSeqSpool; ClusterBucketId::COUNT], OrphanHeaderStore)> {
    let pass2_trigger = pvault_storage::config::PvaultResourceConfig::global()
        .ingest
        .pass2_spool_trigger();
    let (tx, rx) = std::sync::mpsc::sync_channel::<anyhow::Result<HeaderStreamBatch>>(8);
    std::thread::scope(
        |s| -> anyhow::Result<([BucketSeqSpool; ClusterBucketId::COUNT], OrphanHeaderStore)> {
            s.spawn(move || {
                let tx_owned = tx;
                stream_headers_to_channel_deferred(header_path, &tx_owned);
            });

            let mut hdr_cursor = HeaderStreamCursor::new(rx);
            let mut orphan_headers = OrphanHeaderBuilder::new();
            let mut seq_spools: [BucketSeqSpool; ClusterBucketId::COUNT] =
                core::array::from_fn(BucketSeqSpool::new);
            let mut spool_writer = Pass2SpoolWriter::spawn(spool_dir)?;
            let mut seq_reader = open_buffered_stream(seq_path)?;
            let mut raw_line = Vec::with_capacity(1024);
            let mut staged_rows = Vec::with_capacity(
                pass2_trigger
                    .max_items
                    .get()
                    .min(PASS2_PARALLEL_BATCH_ROWS * 2),
            );
            let mut staged_bytes =
                Vec::with_capacity(pass2_trigger.max_bytes.as_usize().min(64 * 1024 * 1024));

            loop {
                raw_line.clear();
                if seq_reader.read_until(b'\n', &mut raw_line)? == 0 {
                    break;
                }
                let trimmed = trim_ascii_slice(&raw_line);
                let Some(tab_pos) = trimmed.iter().position(|&b| b == b'\t') else {
                    continue;
                };
                let Some(mid) = parse_ascii_u32(&trimmed[..tab_pos]) else {
                    continue;
                };
                let seq_raw = trim_ascii_slice(&trimmed[tab_pos + 1..]);

                let row_byte_start = staged_bytes.len();
                let matched_hdr = hdr_cursor.append_matching_or_stash_into(
                    mid,
                    &mut staged_bytes,
                    |stashed_mid, view| orphan_headers.insert(stashed_mid, view, spool_dir),
                )?;

                let mask = router.bucket_mask(MemberSeqId(mid));
                if mask == 0 || seq_raw.is_empty() {
                    staged_bytes.truncate(row_byte_start);
                    continue;
                }

                let (has_hdr, acc_start, acc_end, desc_start, desc_end, tax_id) =
                    if let Some((acc_len, desc_len, tax_id)) = matched_hdr {
                        let a_s = u32::try_from(row_byte_start)?;
                        let a_e = a_s + u32::from(acc_len);
                        let d_s = a_e;
                        let d_e = d_s + u32::from(desc_len);
                        (true, a_s, a_e, d_s, d_e, tax_id)
                    } else if let Some(v) = orphan_headers.get_in_memory(MemberSeqId(mid)) {
                        let acc_b = v.accession.as_bytes();
                        let desc_b = v.description.as_bytes();
                        let acc_len = u16::try_from(acc_b.len()).unwrap_or(u16::MAX);
                        let desc_len = u16::try_from(desc_b.len()).unwrap_or(u16::MAX);
                        let a_s = u32::try_from(staged_bytes.len())?;
                        staged_bytes.extend_from_slice(&acc_b[..usize::from(acc_len)]);
                        let a_e = u32::try_from(staged_bytes.len())?;
                        let d_s = a_e;
                        staged_bytes.extend_from_slice(&desc_b[..usize::from(desc_len)]);
                        let d_e = u32::try_from(staged_bytes.len())?;
                        (true, a_s, a_e, d_s, d_e, v.tax_id)
                    } else {
                        (false, 0, 0, 0, 0, None)
                    };

                let seq_start = u32::try_from(staged_bytes.len())?;
                staged_bytes.extend_from_slice(seq_raw);
                let seq_end = u32::try_from(staged_bytes.len())?;

                staged_rows.push(Pass2StagedRow {
                    mid,
                    mask,
                    seq_start,
                    seq_end,
                    acc_start,
                    acc_end,
                    desc_start,
                    desc_end,
                    has_hdr,
                    tax_id,
                });

                if pass2_trigger.should_flush(staged_bytes.len() as u64, staged_rows.len()) {
                    flush_pass2_batch(
                        &staged_rows,
                        &staged_bytes,
                        &mut seq_spools,
                        &mut spool_writer,
                    )?;
                    staged_rows.clear();
                    staged_bytes.clear();
                }
            }

            if !staged_rows.is_empty() {
                flush_pass2_batch(
                    &staged_rows,
                    &staged_bytes,
                    &mut seq_spools,
                    &mut spool_writer,
                )?;
                staged_rows.clear();
                staged_bytes.clear();
            }

            let mut final_batch = spool_writer.checkout_batch()?;
            seq_spools
                .par_iter_mut()
                .zip(final_batch.buckets.par_iter_mut())
                .try_for_each(|(spool, out_bucket)| {
                    spool.finish_pass2_into_io_bucket(out_bucket)
                })?;
            spool_writer.submit_batch(final_batch)?;
            let spool_files = spool_writer.finish()?;
            for (spool, files) in seq_spools.iter_mut().zip(spool_files) {
                spool.payload_spool = files.payload_spool;
            }

            hdr_cursor
                .drain_remaining(|rem_mid, view| orphan_headers.insert(rem_mid, view, spool_dir))?;

            Ok((seq_spools, orphan_headers.finish()?))
        },
    )
}

/// Prefetched bucket alignment spool and compressed `LZ4` slab delivered by
/// [`BucketArenaPrefetcher`] to the main Pass 3 loop.
struct PrefetchedBucket {
    aln_spool: BucketAlnSpool,
    comp_slab: CompressedBucketSlab,
}

/// Background compressed-bucket slab prefetcher (`"pvault-bkt-pre"`).
///
/// Performs a single sequential `read_exact` of each bucket's compressed `LZ4` payload file into
/// the recycled [`CompressedBucketSlab`] and indexes its `12-byte` [`SpoolFrameHeader`]s (`0` CPU
/// decompression or sorting on the I/O thread) while the 8 Rayon compute threads sort slots and
/// encode clusters for the previous bucket into the single main-loop [`BucketRecordArena`].
struct BucketArenaPrefetcher {
    ready_rx: Option<std::sync::mpsc::Receiver<anyhow::Result<PrefetchedBucket>>>,
    free_slab_tx: Option<std::sync::mpsc::SyncSender<CompressedBucketSlab>>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl BucketArenaPrefetcher {
    fn spawn(
        buckets: Vec<(BucketAlnSpool, BucketSeqSpool)>,
        comp_slab: CompressedBucketSlab,
        soft_max_bytes: usize,
    ) -> anyhow::Result<Self> {
        let (ready_tx, ready_rx) =
            std::sync::mpsc::sync_channel::<anyhow::Result<PrefetchedBucket>>(1);
        let (free_slab_tx, free_slab_rx) = std::sync::mpsc::sync_channel::<CompressedBucketSlab>(1);
        let _ = free_slab_tx.send(comp_slab);

        let handle = std::thread::Builder::new()
            .name("pvault-bkt-pre".into())
            .spawn(move || {
                for (aln_spool, seq_spool) in buckets {
                    let Ok(mut slab) = free_slab_rx.recv() else {
                        return;
                    };
                    match seq_spool.read_into_compressed_slab(&mut slab, soft_max_bytes) {
                        Ok(()) => {
                            if ready_tx
                                .send(Ok(PrefetchedBucket {
                                    aln_spool,
                                    comp_slab: slab,
                                }))
                                .is_err()
                            {
                                return;
                            }
                        }
                        Err(e) => {
                            let _ = ready_tx.send(Err(e));
                            return;
                        }
                    }
                }
            })?;

        Ok(Self {
            ready_rx: Some(ready_rx),
            free_slab_tx: Some(free_slab_tx),
            handle: Some(handle),
        })
    }

    fn next_bucket(&self) -> anyhow::Result<Option<PrefetchedBucket>> {
        let Some(ref rx) = self.ready_rx else {
            return Ok(None);
        };
        match rx.recv() {
            Ok(res) => res.map(Some),
            Err(_) => Ok(None),
        }
    }

    fn recycle_comp_slab(&self, comp_slab: CompressedBucketSlab) {
        if let Some(ref tx) = self.free_slab_tx {
            let _ = tx.send(comp_slab);
        }
    }
}

impl Drop for BucketArenaPrefetcher {
    fn drop(&mut self) {
        let _ = self.ready_rx.take();
        let _ = self.free_slab_tx.take();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// Dedicated background `BucketAlnSpool` batch reader.
///
/// Reads `CigarClusterBatch`es on a dedicated I/O thread (`"pvault-aln-pre"`) outside `rayon::join`
/// using a persistent `raw_rows_scratch: Vec<u8>` buffer (`0` per-cluster `Vec` heap allocations),
/// freeing all $T$ Rayon compute threads exclusively for parallel cluster encoding.
struct BucketAlnBatchReader {
    ready_rx: Option<std::sync::mpsc::Receiver<anyhow::Result<CigarClusterBatch>>>,
    free_tx: Option<std::sync::mpsc::SyncSender<CigarClusterBatch>>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl BucketAlnBatchReader {
    fn spawn(mut reader: BufReader<File>) -> anyhow::Result<Self> {
        let (ready_tx, ready_rx) =
            std::sync::mpsc::sync_channel::<anyhow::Result<CigarClusterBatch>>(2);
        let (free_tx, free_rx) = std::sync::mpsc::sync_channel::<CigarClusterBatch>(3);
        for _ in 0..3 {
            let _ = free_tx.send(CigarClusterBatch::new());
        }

        let handle = std::thread::Builder::new()
            .name("pvault-aln-pre".into())
            .spawn(move || {
                let mut raw_rows_scratch = Vec::with_capacity(64 * 1024);
                loop {
                    let Ok(mut batch) = free_rx.recv() else {
                        return;
                    };
                    batch.clear();
                    match read_next_bucket_aln_batch_with_scratch(
                        &mut reader,
                        &mut batch,
                        &mut raw_rows_scratch,
                    ) {
                        Ok(eof) => {
                            if !batch.is_empty() && ready_tx.send(Ok(batch)).is_err() {
                                return;
                            }
                            if eof {
                                return;
                            }
                        }
                        Err(e) => {
                            let _ = ready_tx.send(Err(e));
                            return;
                        }
                    }
                }
            })?;

        Ok(Self {
            ready_rx: Some(ready_rx),
            free_tx: Some(free_tx),
            handle: Some(handle),
        })
    }

    fn next_batch(&self) -> anyhow::Result<Option<CigarClusterBatch>> {
        let Some(ref rx) = self.ready_rx else {
            return Ok(None);
        };
        match rx.recv() {
            Ok(res) => res.map(Some),
            Err(_) => Ok(None),
        }
    }

    fn recycle_batch(&self, batch: CigarClusterBatch) {
        if let Some(ref tx) = self.free_tx {
            let _ = tx.send(batch);
        }
    }
}

impl Drop for BucketAlnBatchReader {
    fn drop(&mut self) {
        let _ = self.ready_rx.take();
        let _ = self.free_tx.take();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// Sink abstraction unifying callback-based `IngestCluster` consumers with direct fused
/// [`VaultWriter`] batch encoding.
pub(crate) trait QuartetClusterSink {
    fn emit_batch_from_source(
        &mut self,
        source: &BatchRecordSource<'_>,
        batch: &CigarClusterBatch,
    ) -> anyhow::Result<usize>;
}

impl<F> QuartetClusterSink for F
where
    F: FnMut(IngestCluster) -> anyhow::Result<()>,
{
    fn emit_batch_from_source(
        &mut self,
        source: &BatchRecordSource<'_>,
        batch: &CigarClusterBatch,
    ) -> anyhow::Result<usize> {
        let built = build_cigar_batch_clusters_from_source(source, batch)?;
        let mut count = 0usize;
        for cluster in built.into_iter().flatten() {
            self(cluster)?;
            count += 1;
        }
        Ok(count)
    }
}

impl QuartetClusterSink for VaultWriter {
    fn emit_batch_from_source(
        &mut self,
        source: &BatchRecordSource<'_>,
        batch: &CigarClusterBatch,
    ) -> anyhow::Result<usize> {
        if let Some(&tables) = self.calibrated_tables() {
            let encoded = encode_cigar_batch_directly_parallel(source, batch, &tables)?;
            let count = encoded.len();
            self.submit_encoded_batch(encoded)?;
            return Ok(count);
        }
        let built = build_cigar_batch_clusters_from_source(source, batch)?;
        let mut count = 0usize;
        for cluster in built.into_iter().flatten() {
            self.add_cluster(cluster)?;
            count += 1;
        }
        if self.has_calibrated_tables() {
            self.flush_pending_now()?;
        }
        Ok(count)
    }
}

fn parse_colabfold_tsv_quartet_bucketed_sequential_into_sink<S: QuartetClusterSink + ?Sized>(
    quartet: &ColabFoldTsvQuartet,
    spool_dir: &Path,
    sink: &mut S,
) -> anyhow::Result<usize> {
    let (router, aln_spools, total_aln_clusters) =
        partition_aln_into_buckets(&quartet.aln, spool_dir)?;
    if total_aln_clusters == 0 {
        return Ok(0);
    }

    let (seq_spools, orphan_headers) = route_sequences_and_headers_into_buckets(
        &quartet.header,
        &quartet.seq,
        spool_dir,
        &router,
    )?;
    drop(router);

    let active_buckets: Vec<(BucketAlnSpool, BucketSeqSpool)> = aln_spools
        .into_iter()
        .zip(seq_spools)
        .filter(|(aln_spool, _)| aln_spool.cluster_count > 0)
        .collect();
    if active_buckets.is_empty() {
        return Ok(0);
    }

    let first_bucket_bytes = active_buckets.first().map_or(0, |(_, s)| s.payload_bytes);
    let first_bucket_records = active_buckets.first().map_or(0, |(_, s)| s.record_count);
    let first_bucket_comp_bytes = active_buckets
        .first()
        .map_or(0, |(_, s)| s.comp_payload_bytes);
    let first_bucket_frames = active_buckets.first().map_or(0, |(_, s)| s.frame_count);

    let mut bucket_arena =
        BucketRecordArena::with_capacity(first_bucket_bytes, first_bucket_records);
    let comp_slab =
        CompressedBucketSlab::with_capacity(first_bucket_comp_bytes, first_bucket_frames);
    let soft_max_bytes = pvault_storage::config::PvaultResourceConfig::global()
        .ingest
        .pass3_bucket_arena_max_bytes
        .get()
        .as_usize();

    let prefetcher = BucketArenaPrefetcher::spawn(active_buckets, comp_slab, soft_max_bytes)?;
    let mut cluster_count = 0usize;

    while let Some(PrefetchedBucket {
        aln_spool,
        comp_slab,
    }) = prefetcher.next_bucket()?
    {
        bucket_arena.decompress_and_index_from_slab_parallel(&comp_slab, soft_max_bytes)?;
        // Return `comp_slab` immediately after
        // parallel LZ4 decompression + in-cache 14-byte header hop (~100 ms) so `"pvault-bkt-pre"`
        // can read bucket `b + 1` while the 8 Rayon threads sort slots and encode clusters for `b`.
        prefetcher.recycle_comp_slab(comp_slab);
        bucket_arena.sort_and_build_prefix_directory();
        if let Some(aln_reader) = aln_spool.into_reader()? {
            let source = BatchRecordSource::BucketArena {
                arena: &bucket_arena,
                orphan_headers: &orphan_headers,
            };
            let batch_reader = BucketAlnBatchReader::spawn(aln_reader)?;
            while let Some(batch) = batch_reader.next_batch()? {
                cluster_count += sink.emit_batch_from_source(&source, &batch)?;
                batch_reader.recycle_batch(batch);
            }
        }
    }
    Ok(cluster_count)
}

pub(crate) fn parse_colabfold_tsv_quartet_into_sink_with_limits<S: QuartetClusterSink + ?Sized>(
    quartet: &ColabFoldTsvQuartet,
    spool_dir: &Path,
    limits: QuartetCorpusLimits,
    sink: &mut S,
) -> anyhow::Result<usize> {
    if let Some(in_mem) = InMemoryQuartetCorpus::try_load(&quartet.header, &quartet.seq, limits)? {
        let mut aln_reader = open_buffered_stream(&quartet.aln)?;
        let mut raw_line = Vec::with_capacity(512);
        let (mut cur_cid, mut pending_first_row) = (None, None);
        let mut batch = CigarClusterBatch::new();
        let source = BatchRecordSource::InMemory {
            hdr_arena: &in_mem.hdr_arena,
            hdr_spans: &in_mem.hdr_spans,
            hdr_index: &in_mem.hdr_index,
            seq_arena: &in_mem.seq_arena,
            seq_spans: &in_mem.seq_spans,
            seq_index: &in_mem.seq_index,
        };
        let mut cluster_count = 0usize;
        loop {
            batch.clear();
            let eof = read_next_cigar_batch(
                &mut aln_reader,
                &mut raw_line,
                &mut cur_cid,
                &mut pending_first_row,
                &mut batch,
            )?;
            if !batch.is_empty() {
                cluster_count += sink.emit_batch_from_source(&source, &batch)?;
            }
            if eof {
                break;
            }
        }
        return Ok(cluster_count);
    }
    parse_colabfold_tsv_quartet_bucketed_sequential_into_sink(quartet, spool_dir, sink)
}

/// Streams a 4-file `ColabFold` `tsv2exprofiledb` quartet (`<prefix>_h.tsv`, `<prefix>_seq.tsv`, `<prefix>_aln.tsv`)
/// directly into a [`VaultWriter`] using fused single-pass Pass 3 encoding.
pub fn parse_colabfold_tsv_quartet_into_writer_with_limits(
    quartet: &ColabFoldTsvQuartet,
    spool_dir: &Path,
    limits: QuartetCorpusLimits,
    writer: &mut VaultWriter,
) -> anyhow::Result<usize> {
    parse_colabfold_tsv_quartet_into_sink_with_limits(quartet, spool_dir, limits, writer)
}

/// Streams a 4-file `ColabFold` `tsv2exprofiledb` quartet (`<prefix>_h.tsv`, `<prefix>_seq.tsv`, `<prefix>_aln.tsv`)
/// directly into a [`VaultWriter`] using fused single-pass Pass 3 encoding.
pub fn parse_colabfold_tsv_quartet_into_writer(
    quartet: &ColabFoldTsvQuartet,
    writer: &mut VaultWriter,
) -> anyhow::Result<usize> {
    let dir = resolve_writable_spool_dir(writer.spool_dir_path().or_else(|| quartet.aln.parent()));
    parse_colabfold_tsv_quartet_into_writer_with_limits(
        quartet,
        &dir,
        QuartetCorpusLimits::default(),
        writer,
    )
}

/// Streams a 4-file `ColabFold` `tsv2exprofiledb` quartet (`<prefix>_h.tsv`, `<prefix>_seq.tsv`, `<prefix>_aln.tsv`)
/// with custom corpus memory/density limits.
pub fn parse_colabfold_tsv_quartet_with_limits<F>(
    quartet: &ColabFoldTsvQuartet,
    spool_dir: &Path,
    limits: QuartetCorpusLimits,
    mut on_cluster: F,
) -> anyhow::Result<usize>
where
    F: FnMut(IngestCluster) -> anyhow::Result<()>,
{
    parse_colabfold_tsv_quartet_into_sink_with_limits(quartet, spool_dir, limits, &mut on_cluster)
}

/// Streams a 4-file `ColabFold` `tsv2exprofiledb` quartet (`<prefix>_h.tsv`, `<prefix>_seq.tsv`, `<prefix>_aln.tsv`).
pub fn parse_colabfold_tsv_quartet<F>(
    quartet: &ColabFoldTsvQuartet,
    on_cluster: F,
) -> anyhow::Result<usize>
where
    F: FnMut(IngestCluster) -> anyhow::Result<()>,
{
    let dir = resolve_writable_spool_dir(quartet.aln.parent());
    parse_colabfold_tsv_quartet_with_limits(
        quartet,
        &dir,
        QuartetCorpusLimits::default(),
        on_cluster,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dynamic_prefix_shift_scales_past_536m_cliff() {
        assert_eq!(compute_arena_prefix_shift(0), 13);
        assert_eq!(compute_arena_prefix_shift(238_429_350), 13);
        assert_eq!(compute_arena_prefix_shift(536_870_911), 13);
        // 536,870,912 and colabfold_envdb_202108 (738.69M) shift by 14 bits -> < 65,536 buckets
        assert_eq!(compute_arena_prefix_shift(536_870_912), 14);
        assert_eq!(compute_arena_prefix_shift(738_695_000), 14);
        assert!(arena_prefix_idx(MemberSeqId(738_695_000), 14) < ARENA_PREFIX_BUCKETS - 1);

        let mut arena = BucketRecordArena::with_capacity(64, 4);
        let mids = [10u32, 536_870_912u32, 738_695_000u32, 1_000_000_000u32];
        for (idx, &m) in mids.iter().enumerate() {
            let off = (idx * 4) as u64;
            arena.payload_arena.extend_from_slice(&m.to_le_bytes());
            arena.slots.push(BucketArenaSlot::new(
                MemberSeqId(m),
                PackedRecordSpan::new(off, 4).unwrap(),
            ));
        }
        arena.rebuild_prefix_directory();
        assert_eq!(arena.prefix_shift, 14);
        for &m in &mids {
            let slice = arena.get_raw_record(MemberSeqId(m)).unwrap();
            assert_eq!(slice, &m.to_le_bytes());
        }
        assert!(arena.get_raw_record(MemberSeqId(738_695_001)).is_none());
    }

    #[test]
    fn test_staggered_contiguous_lz4_async_spool_and_parallel_decode_bijection() {
        let dir = tempfile::tempdir().unwrap();
        // Verify phase-staggered initial thresholds across bucket 0..64
        let spool0 = BucketSeqSpool::new(0);
        let spool63 = BucketSeqSpool::new(63);
        assert_eq!(
            spool0.next_flush_target_bytes,
            BUCKET_FLUSH_STAGGER_STEP_BYTES
        );
        assert_eq!(spool63.next_flush_target_bytes, BUCKET_BLOCK_TARGET_BYTES);

        let mut spool = BucketSeqSpool::new(0);
        let mut spool_writer = Pass2SpoolWriter::spawn(dir.path()).unwrap();
        let mut record_scratch = Vec::new();
        let mut packed_seq_scratch = Vec::new();
        let seq: Vec<Residue> = b"ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY"
            .iter()
            .filter_map(|&b| Residue::from_ascii(b))
            .collect();

        // Write 16,000 records across 4 batches (~2.2 MiB uncompressed) exceeding both the
        // initial staggered threshold (16 KiB) and subsequent BUCKET_BLOCK_TARGET_BYTES (1 MiB).
        for batch_idx in 0u32..4 {
            let mut batch_payload = Vec::new();
            let base_i = batch_idx * 4_000;
            for offset_i in 0u32..4_000 {
                let i = base_i + offset_i;
                let acc = format!("UniRef100_A0A{i:05}_ECOLI/10-50");
                let desc = format!(
                    "Cluster: Kinase {i} n=1 Tax=Escherichia coli TaxID=562 RepID=A0A{i:05}_ECOLI"
                );
                assert!(
                    encode_unified_spool_payload(
                        &mut record_scratch,
                        &mut packed_seq_scratch,
                        i,
                        Some((acc.as_bytes(), desc.as_bytes(), None)),
                        &seq,
                    )
                    .unwrap()
                );
                batch_payload.extend_from_slice(&record_scratch);
            }
            let mut io_batch = spool_writer.checkout_batch().unwrap();
            spool
                .write_batch(&batch_payload, 4_000, &mut io_batch.buckets[0])
                .unwrap();
            spool_writer.submit_batch(io_batch).unwrap();
        }
        let mut final_batch = spool_writer.checkout_batch().unwrap();
        spool
            .finish_pass2_into_io_bucket(&mut final_batch.buckets[0])
            .unwrap();
        spool_writer.submit_batch(final_batch).unwrap();
        let mut spool_files = spool_writer.finish().unwrap();
        spool.payload_spool = spool_files[0].payload_spool.take();

        assert!(
            spool.frame_count >= 2,
            "Expected multiple contiguous LZ4 frames, got {}",
            spool.frame_count
        );
        assert_eq!(spool.record_count, 16_000);
        assert_eq!(spool.next_flush_target_bytes, BUCKET_BLOCK_TARGET_BYTES);

        let mut arena = BucketRecordArena::with_capacity(spool.payload_bytes, spool.record_count);
        let mut comp_slab =
            CompressedBucketSlab::with_capacity(spool.comp_payload_bytes, spool.frame_count);
        spool
            .read_into_compressed_slab(&mut comp_slab, usize::MAX)
            .unwrap();
        assert_eq!(comp_slab.frames.len(), comp_slab.frames.capacity());
        arena
            .decompress_and_index_from_slab_parallel(&comp_slab, usize::MAX)
            .unwrap();
        arena.sort_and_build_prefix_directory();
        assert_eq!(arena.slots.len(), 16_000);

        let mut decoded_seq = Vec::new();
        for i in [0u32, 17, 7999, 8000, 12345, 15999] {
            let raw = arena.get_raw_record(MemberSeqId(i)).unwrap();
            let view =
                super::super::quartet_types::decode_unified_spool_record(raw, &mut decoded_seq)
                    .unwrap()
                    .unwrap();
            let expected_acc = format!("UniRef100_A0A{i:05}_ECOLI/10-50");
            let expected_desc = format!(
                "Cluster: Kinase {i} n=1 Tax=Escherichia coli TaxID=562 RepID=A0A{i:05}_ECOLI"
            );
            assert_eq!(view.accession, expected_acc);
            assert_eq!(view.description, expected_desc);
            assert_eq!(view.tax_id, pvault_core::types::TaxId::new(562));
            assert_eq!(decoded_seq, seq);
            let expected_pre = pvault_storage::metadata::PreDecomposedMemberMeta::from_member(
                &expected_acc,
                &expected_desc,
                view.tax_id,
            );
            assert_eq!(view.pre_meta, Some(expected_pre));
        }
    }

    #[test]
    fn test_corrupt_lz4_frame_header_and_decompress_fail_closed() {
        // Header claims comp_len = 100 inside a 12-byte buffer -> must fail closed
        let hdr = SpoolFrameHeader {
            uncomp_len: 64,
            comp_len: 100,
            rec_count: 1,
        };
        let mut slab = CompressedBucketSlab {
            raw_bytes: hdr.to_le_bytes().to_vec(),
            frames: Vec::new(),
            uncomp_total_bytes: 0,
            total_records: 0,
        };
        assert!(slab.parse_frame_index(64, 1, 1).is_err());

        // Valid 12-byte header bounds but invalid LZ4 payload -> must fail closed during parallel decode
        let bad_hdr = SpoolFrameHeader {
            uncomp_len: 64,
            comp_len: 4,
            rec_count: 1,
        };
        let mut raw_bytes = Vec::with_capacity(16);
        raw_bytes.extend_from_slice(&bad_hdr.to_le_bytes());
        raw_bytes.extend_from_slice(&[0xFF, 0xFF, 0xFF, 0xFF]);
        let mut bad_slab = CompressedBucketSlab {
            raw_bytes,
            frames: Vec::new(),
            uncomp_total_bytes: 0,
            total_records: 0,
        };
        bad_slab.parse_frame_index(64, 1, 1).unwrap();
        let mut arena = BucketRecordArena::with_capacity(64, 1);
        assert!(
            arena
                .decompress_and_index_from_slab_parallel(&bad_slab, usize::MAX)
                .is_err()
        );
    }
}
